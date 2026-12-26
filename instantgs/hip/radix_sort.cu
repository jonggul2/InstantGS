// AMD version of the device-count radix sort.
//
// The CUDA original drives CUB's onesweep agent with decoupled lookback, which needs CUB internals
// hipcub does not have and blocks that spin on earlier blocks. This version keeps the interface and
// the scratch buffer but sorts each 8-bit pass with four plain kernels and no waiting between blocks:
//   tileCounts   digit histogram of every 4096-key tile
//   chunkScan    running sum of those histograms inside each chunk of 64 tiles
//   globalScan   running sum across chunks, plus the digit bases, in one block
//   scatter      stable rank inside the tile (hipcub BlockRadixRank), then write to the output
// Every pass is a stable least-significant-digit pass, so the result is the fully stable order.
#include "common/radix_sort.h"
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <hipcub/hipcub.hpp>

#include "common/cuda.cuh"

namespace radix_sort {

constexpr int kBlockThreads = kRadixDigits;
constexpr int kItemsPerThread = kTileItems / kBlockThreads;
static_assert(kBlockThreads == 256 && kItemsPerThread * kBlockThreads == kTileItems, "one thread per digit");
constexpr int kMaxGrid = 2048;

__device__ __forceinline__ unsigned int digitOf(const KeyT key, const int bit, const unsigned int mask)
{
	return (unsigned int)(key >> bit) & mask;
}

__device__ __forceinline__ int tileRows(const int n) { return (n + kTileItems - 1) / kTileItems; }

__global__ void __launch_bounds__(kBlockThreads)
tileCountsKernel(int* d_rows, const KeyT* d_keys_in, const unsigned int* d_count, unsigned int cap,
	int current_bit, int num_bits)
{
	__shared__ int histogram[kRadixDigits];
	const int n = (int)clampedCount(d_count, cap);
	const unsigned int mask = (1u << num_bits) - 1u;
	for (int tile = blockIdx.x; (long long)tile * kTileItems < (long long)n; tile += gridDim.x)
	{
		histogram[threadIdx.x] = 0;
		__syncthreads();
		const int tile_offset = tile * kTileItems;
		#pragma unroll
		for (int u = 0; u < kItemsPerThread; ++u)
		{
			const int at = tile_offset + u * kBlockThreads + (int)threadIdx.x;
			if (at < n)
				atomicAdd(histogram + digitOf(d_keys_in[at], current_bit, mask), 1);
		}
		__syncthreads();
		d_rows[(size_t)tile * kRadixDigits + threadIdx.x] = histogram[threadIdx.x];
		__syncthreads();
	}
}

// Thread d turns its digit's counts into exclusive sums inside the chunk and leaves the chunk total.
__global__ void __launch_bounds__(kBlockThreads)
chunkScanKernel(int* d_rows, int* d_chunks, const unsigned int* d_count, unsigned int cap)
{
	const int rows = tileRows((int)clampedCount(d_count, cap));
	for (int chunk = blockIdx.x; chunk * kChunkTiles < rows; chunk += gridDim.x)
	{
		const int end = min(rows, (chunk + 1) * kChunkTiles);
		int run = 0;
		for (int row = chunk * kChunkTiles; row < end; ++row)
		{
			int* const cell = d_rows + (size_t)row * kRadixDigits + threadIdx.x;
			const int count = *cell;
			*cell = run;
			run += count;
		}
		d_chunks[(size_t)chunk * kRadixDigits + threadIdx.x] = run;
	}
}

// One block. Thread d sums its digit over the chunks, the block scans the digit totals, and each
// chunk row ends up holding the output position where that chunk's keys of that digit begin.
__global__ void __launch_bounds__(kBlockThreads)
globalScanKernel(int* d_chunks, const unsigned int* d_count, unsigned int cap)
{
	__shared__ int warp_total[kBlockThreads / 32];
	const int rows = tileRows((int)clampedCount(d_count, cap));
	const int chunks = (rows + kChunkTiles - 1) / kChunkTiles;
	int total = 0;
	for (int chunk = 0; chunk < chunks; ++chunk)
		total += d_chunks[(size_t)chunk * kRadixDigits + threadIdx.x];
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int inclusive = warpInclusiveSum(total, lane);
	if (lane == 31)
		warp_total[warp] = inclusive;
	__syncthreads();
	int base = inclusive - total;
	for (int w = 0; w < warp; ++w)
		base += warp_total[w];
	int run = base;
	for (int chunk = 0; chunk < chunks; ++chunk)
	{
		int* const cell = d_chunks + (size_t)chunk * kRadixDigits + threadIdx.x;
		const int count = *cell;
		*cell = run;
		run += count;
	}
}

// Ranking a tile by a whole 8-bit digit needs more shared memory than the 64 KiB a block gets on
// this hardware, so the tile is ranked by the low nibble, permuted in shared memory, and ranked
// again by the high nibble. Both steps are stable, so the result is the stable order by the digit.
constexpr int kNibbleBits = 4;
using BlockRank = hipcub::BlockRadixRank<kBlockThreads, kNibbleBits, false>;

struct ScatterShared
{
	KeyT keys[kTileItems];
	int first[kRadixDigits];
	int shift[kRadixDigits];
};

__global__ void __launch_bounds__(kBlockThreads)
scatterKernel(const int* d_rows, const int* d_chunks, KeyT* d_keys_out, const KeyT* d_keys_in,
	const unsigned int* d_count, unsigned int cap, int current_bit, int num_bits)
{
	__shared__ typename BlockRank::TempStorage rank_storage;
	__shared__ ScatterShared sh;
	const int n = (int)clampedCount(d_count, cap);
	const unsigned int mask = (1u << num_bits) - 1u;
	const int low_bits = min(num_bits, kNibbleBits), high_bits = num_bits - low_bits;
	for (int tile = blockIdx.x; (long long)tile * kTileItems < (long long)n; tile += gridDim.x)
	{
		const int tile_offset = tile * kTileItems;
		const int members = min(kTileItems, n - tile_offset);
		KeyT keys[kItemsPerThread];
		int ranks[kItemsPerThread];
		// Blocked layout: thread t holds items t*16 .. t*16+15, the order BlockRadixRank ranks in.
		// Slots past the count take the all-ones key, which ranks after every real key of the tile.
		#pragma unroll
		for (int u = 0; u < kItemsPerThread; ++u)
		{
			const int at = (int)threadIdx.x * kItemsPerThread + u;
			keys[u] = at < members ? d_keys_in[tile_offset + at] : ~KeyT(0);
		}
		BlockRank(rank_storage).RankKeys(keys, ranks,
			hipcub::ShiftDigitExtractor<KeyT>((uint32_t)current_bit, (uint32_t)low_bits));
		__syncthreads();
		if (high_bits > 0)
		{
			#pragma unroll
			for (int u = 0; u < kItemsPerThread; ++u)
				sh.keys[ranks[u]] = keys[u];
			__syncthreads();
			#pragma unroll
			for (int u = 0; u < kItemsPerThread; ++u)
				keys[u] = sh.keys[(int)threadIdx.x * kItemsPerThread + u];
			__syncthreads();
			BlockRank(rank_storage).RankKeys(keys, ranks,
				hipcub::ShiftDigitExtractor<KeyT>((uint32_t)(current_bit + low_bits), (uint32_t)high_bits));
			__syncthreads();
		}
		// A digit's first rank in the tile is its exclusive prefix there. The padding keys rank last
		// and are never written, so they only ever raise a digit's first rank past its real keys.
		sh.first[threadIdx.x] = kTileItems;
		__syncthreads();
		#pragma unroll
		for (int u = 0; u < kItemsPerThread; ++u)
			if (ranks[u] < members)
				atomicMin(sh.first + digitOf(keys[u], current_bit, mask), ranks[u]);
		__syncthreads();
		sh.shift[threadIdx.x] = d_chunks[(size_t)(tile / kChunkTiles) * kRadixDigits + threadIdx.x]
			+ d_rows[(size_t)tile * kRadixDigits + threadIdx.x] - sh.first[threadIdx.x];
		__syncthreads();
		#pragma unroll
		for (int u = 0; u < kItemsPerThread; ++u)
			if (ranks[u] < members)
				d_keys_out[ranks[u] + sh.shift[digitOf(keys[u], current_bit, mask)]] = keys[u];
		__syncthreads();
	}
}

// Faster scatter for hardware where a shared-memory atomic add hands the lanes of a wave their old
// values in lane order (gfx1201 does; laneOrderedAtomics() checks at start-up). Wave w of the block
// takes keys w*512 .. w*512+511 of the tile, 32 per round, so one atomic add per key on the wave's
// own digit histogram returns the key's stable rank inside the wave. A running sum over the eight
// waves and the tile's digit bases then gives every key its output position.
constexpr int kWaves = kBlockThreads / 32;
constexpr int kWaveItems = kTileItems / kWaves;
constexpr int kWaveRounds = kWaveItems / 32;
static_assert(kWaves * 32 == kBlockThreads && kWaveRounds * 32 * kWaves == kTileItems, "whole waves and rounds");

__global__ void __launch_bounds__(kBlockThreads)
scatterOrderedKernel(const int* d_rows, const int* d_chunks, KeyT* d_keys_out, const KeyT* d_keys_in,
	const unsigned int* d_count, unsigned int cap, int current_bit, int num_bits)
{
	__shared__ int histogram[kWaves][kRadixDigits];
	const int n = (int)clampedCount(d_count, cap);
	const unsigned int mask = (1u << num_bits) - 1u;
	const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
	for (int tile = blockIdx.x; (long long)tile * kTileItems < (long long)n; tile += gridDim.x)
	{
		const int tile_offset = tile * kTileItems;
		const int members = min(kTileItems, n - tile_offset);
		#pragma unroll
		for (int i = 0; i < kRadixDigits / 32; ++i)
			histogram[wave][i * 32 + lane] = 0;
		__syncthreads();
		KeyT keys[kWaveRounds];
		int ranks[kWaveRounds];
		#pragma unroll
		for (int u = 0; u < kWaveRounds; ++u)
		{
			const int at = wave * kWaveItems + u * 32 + lane;
			if (at < members)
			{
				keys[u] = d_keys_in[tile_offset + at];
				ranks[u] = atomicAdd(&histogram[wave][digitOf(keys[u], current_bit, mask)], 1);
			}
		}
		__syncthreads();
		// Thread d: digit d's first output position for each wave of this tile.
		int run = d_chunks[(size_t)(tile / kChunkTiles) * kRadixDigits + threadIdx.x]
			+ d_rows[(size_t)tile * kRadixDigits + threadIdx.x];
		#pragma unroll
		for (int w = 0; w < kWaves; ++w)
		{
			const int count = histogram[w][threadIdx.x];
			histogram[w][threadIdx.x] = run;
			run += count;
		}
		__syncthreads();
		#pragma unroll
		for (int u = 0; u < kWaveRounds; ++u)
		{
			const int at = wave * kWaveItems + u * 32 + lane;
			if (at < members)
				d_keys_out[histogram[wave][digitOf(keys[u], current_bit, mask)] + ranks[u]] = keys[u];
		}
		__syncthreads();
	}
}

// Start-up check for scatterOrderedKernel: every lane adds to shared words chosen by a hash and
// compares the returned value with the count of lower lanes that picked the same word.
__global__ void __launch_bounds__(kBlockThreads) laneOrderProbeKernel(unsigned int* d_bad)
{
	__shared__ int words[kWaves][kRadixDigits];
	__shared__ unsigned char picked[kWaves][32];
	const unsigned int lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
	unsigned int bad = 0u;
	for (unsigned int round = 0; round < 64u; ++round)
	{
		#pragma unroll
		for (int i = 0; i < kRadixDigits / 32; ++i)
			words[wave][i * 32 + lane] = 0;
		unsigned int h = (blockIdx.x * 7919u + round * 131u + threadIdx.x) * 0x9E3779B1u;
		h ^= h >> 15;
		const unsigned int digit = (h * 0x85EBCA77u >> 24) % (round % 4u == 0u ? 1u : round % 4u == 1u ? 3u : 256u);
		picked[wave][lane] = (unsigned char)digit;
		__syncthreads();
		const int got = atomicAdd(&words[wave][digit], 1);
		int lower = 0;
		for (unsigned int l = 0; l < lane; ++l)
			lower += picked[wave][l] == digit ? 1 : 0;
		bad += got != lower ? 1u : 0u;
		__syncthreads();
	}
	if (bad != 0u)
		atomicAdd(d_bad, bad);
}

static bool laneOrderedAtomics()
{
	static const bool ordered = [] {
		if (std::getenv("INSTANTGS_SORT_REFERENCE") != nullptr)
			return false;
		unsigned int* d_bad = nullptr;
		unsigned int bad = 1u;
		if (cudaMalloc(&d_bad, sizeof(unsigned int)) != cudaSuccess)
			return false;
		bool ran = cudaMemset(d_bad, 0, sizeof(unsigned int)) == cudaSuccess;
		if (ran)
		{
			launch_graph::launchKernel(nullptr, laneOrderProbeKernel, dim3(512), dim3(kBlockThreads), 0u, d_bad);
			ran = cudaMemcpy(&bad, d_bad, sizeof bad, cudaMemcpyDeviceToHost) == cudaSuccess;
		}
		cudaFree(d_bad);
		return ran && bad == 0u;
	}();
	return ordered;
}

template <class Launch>
static void sortKeysWith(Launch&& launch, const SortScratch& scratch,
	const KeyT* d_keys_in, KeyT* d_keys_out, KeyT* d_keys_spare,
	unsigned int cap, const unsigned int* d_count, int begin_bit, int end_bit)
{
	const auto& [L, storage, num_passes] = scratch;
	const size_t tiles = std::max<size_t>(1, onesweepBlocks(cap));
	const int tile_grid = (int)std::min<size_t>(tiles, kMaxGrid);
	const int chunk_grid = (int)std::min<size_t>(chunkRows(tiles), kMaxGrid);
	const dim3 block(kBlockThreads);
	const bool ordered = laneOrderedAtomics();

	const KeyT* kin = d_keys_in;
	for (int pass = 0, bit = begin_bit; bit < end_bit; bit += kRadixBits, ++pass)
	{
		const int num_bits = std::min(end_bit - bit, kRadixBits);
		const bool to_out = (((num_passes - 1 - pass) % 2) == 0);
		KeyT* kout = to_out ? d_keys_out : d_keys_spare;
		int* const rows = reinterpret_cast<int*>(
			reinterpret_cast<char*>(storage.lookback) + (size_t)pass * L.lookback_bytes);
		int* const chunks = rows + tiles * kRadixDigits;
		launch(tileCountsKernel, dim3(tile_grid), block, 0u, rows, kin, d_count, cap, bit, num_bits);
		launch(chunkScanKernel, dim3(chunk_grid), block, 0u, rows, chunks, d_count, cap);
		launch(globalScanKernel, dim3(1), block, 0u, chunks, d_count, cap);
		launch(ordered ? scatterOrderedKernel : scatterKernel, dim3(tile_grid), block, 0u, (const int*)rows,
			(const int*)chunks, kout, kin, d_count, cap, bit, num_bits);
		kin = kout;
	}
}

void record(launch_graph::List& list, const SortScratch& scratch, const KeyT* d_keys_in, KeyT* d_keys_out,
	KeyT* d_keys_spare, unsigned int cap, const unsigned int* d_count, int begin_bit, int end_bit)
{
	sortKeysWith(launch_graph::Recorder{list}, scratch, d_keys_in, d_keys_out, d_keys_spare, cap,
		d_count, begin_bit, end_bit);
}

void sortKeys(void* d_temp, Scratch, const KeyT* d_keys_in, KeyT* d_keys_out, KeyT* d_keys_spare,
	unsigned int cap, const unsigned int* d_count, int begin_bit, int end_bit, cudaStream_t stream)
{
	const auto scratch_layout = bindScratch(d_temp, cap, begin_bit, end_bit);
	sortKeysWith([stream](auto kernel, dim3 grid, dim3 block, unsigned int smem, auto... args)
		{ launch_graph::launchKernel(stream, kernel, grid, block, smem, args...); },
		scratch_layout, d_keys_in, d_keys_out, d_keys_spare, cap, d_count, begin_bit, end_bit);
}

void loadRecordKernels() {}
void loadSortKeysKernels() {}

}
