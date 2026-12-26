// Force-included into every translation unit: maps the CUDA names InstantGS uses onto HIP.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_cooperative_groups.h>
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorNotReady hipErrorNotReady
#define cudaError_t hipError_t
#define cudaFree hipFree
#define cudaFreeHost hipFreeHost
#define cudaGetDevice hipGetDevice
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphAddKernelNode hipGraphAddKernelNode
#define cudaGraphCreate hipGraphCreate
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExecKernelNodeSetParams hipGraphExecKernelNodeSetParams
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphInstantiateFlagUseNodePriority hipGraphInstantiateFlagUseNodePriority
#define cudaGraphKernelNodeSetAttribute hipGraphKernelNodeSetAttribute
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphNode_t hipGraphNode_t
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc hipHostAlloc
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaKernelNodeAttributePriority hipKernelNodeAttributePriority
#define cudaKernelNodeAttrValue hipKernelNodeAttrValue
#define cudaKernelNodeParams hipKernelNodeParams
#define cudaLaunchKernel hipLaunchKernel
#define cudaMalloc hipMalloc
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaSetDevice hipSetDevice
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess
#define CUDART_INF_F __builtin_huge_valf()
#define CUDART_VERSION 12090
// CUDA driver API virtual-memory names
#define CUresult hipError_t
#define CUDA_SUCCESS hipSuccess
#define CUDA_ERROR_OUT_OF_MEMORY hipErrorOutOfMemory
#define CUdeviceptr hipDeviceptr_t
#define CUmemGenericAllocationHandle hipMemGenericAllocationHandle_t
#define CUmemAllocationProp hipMemAllocationProp
#define CUmemAccessDesc hipMemAccessDesc
#define CU_MEM_ALLOCATION_TYPE_PINNED hipMemAllocationTypePinned
#define CU_MEM_LOCATION_TYPE_DEVICE hipMemLocationTypeDevice
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE hipMemAccessFlagsProtReadWrite
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM hipMemAllocationGranularityMinimum
#define cuMemCreate hipMemCreate
#define cuMemRelease hipMemRelease
#define cuMemMap hipMemMap
#define cuMemUnmap hipMemUnmap
#define cuMemSetAccess hipMemSetAccess
#define cuMemAddressReserve hipMemAddressReserve
#define cuMemAddressFree hipMemAddressFree
#define cuMemGetAllocationGranularity hipMemGetAllocationGranularity
#define cuGetErrorString(status, text) (*(text) = hipGetErrorString(status), hipSuccess)

#define __grid_constant__
#define cudaGraphInstantiate(exec, graph, flags) hipGraphInstantiateWithFlags(exec, graph, flags)

// Kernel attribute queries take a module function on HIP, not a kernel pointer. InstantGS only uses
// them to force a kernel to load early and to size persistent grids, so both become local answers.
struct cudaFuncAttributesStub {};
#define cudaFuncAttributes cudaFuncAttributesStub
template <typename Attributes, typename Kernel>
inline hipError_t cudaFuncGetAttributes(Attributes*, Kernel) { return hipSuccess; }
int amdBlocksPerUnit(int block_threads);
template <typename Kernel>
inline hipError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, Kernel, int block_threads, size_t)
{
	*blocks = amdBlocksPerUnit(block_threads);
	return hipSuccess;
}

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
// HIP's warp intrinsics insist on a 64-bit mask and return 64-bit ballots; CUDA's are 32-bit.
// gfx12 runs 32-lane waves, so the 32-bit forms carry over unchanged.
// A full-wave shuffle from one constant lane is a readlane broadcast.
template <typename T> __device__ __forceinline__ T __shfl_sync(unsigned int mask, T v, int lane, int width = 32)
{
	if constexpr (__hip_internal::is_same<T, int>::value || __hip_internal::is_same<T, unsigned int>::value
		|| __hip_internal::is_same<T, float>::value)
	{
		if (__builtin_constant_p(lane) && __builtin_constant_p(width) && __builtin_constant_p(mask)
			&& width == 32 && mask == 0xffffffffu && lane >= 0 && lane < 32)
		{
			int bits;
			__builtin_memcpy(&bits, &v, sizeof bits);
			bits = __builtin_amdgcn_readlane(bits, lane);
			T out;
			__builtin_memcpy(&out, &bits, sizeof out);
			return out;
		}
	}
	return __shfl_sync<unsigned long long, T>(mask, v, lane, width);
}
template <typename T> __device__ inline T __shfl_up_sync(unsigned int mask, T v, unsigned int delta, int width = 32)
{ return __shfl_up_sync<unsigned long long, T>(mask, v, delta, width); }
template <typename T> __device__ inline T __shfl_down_sync(unsigned int mask, T v, unsigned int delta, int width = 32)
{ return __shfl_down_sync<unsigned long long, T>(mask, v, delta, width); }
template <unsigned int N, typename T> __device__ __forceinline__ T amdLaneXor(T value);
// A full-wave xor shuffle whose distance folds to a constant becomes one DPP / permlane instruction
// (amdLaneXor below); everything else stays the ds_bpermute shuffle.
template <typename T> __device__ __forceinline__ T __shfl_xor_sync(unsigned int mask, T v, int lane_mask, int width = 32)
{
	if constexpr (__hip_internal::is_same<T, int>::value || __hip_internal::is_same<T, unsigned int>::value
		|| __hip_internal::is_same<T, float>::value)
	{
		if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) && __builtin_constant_p(mask)
			&& width == 32 && mask == 0xffffffffu)
		{
			switch (lane_mask)
			{
			case 1: return amdLaneXor<1u>(v);
			case 2: return amdLaneXor<2u>(v);
			case 3: return amdLaneXor<3u>(v);
			case 4: return amdLaneXor<4u>(v);
			case 5: return amdLaneXor<5u>(v);
			case 6: return amdLaneXor<6u>(v);
			case 7: return amdLaneXor<7u>(v);
			case 8: return amdLaneXor<8u>(v);
			case 16: return amdLaneXor<16u>(v);
			default: break;
			}
		}
	}
	return __shfl_xor_sync<unsigned long long, T>(mask, v, lane_mask, width);
}
__device__ inline unsigned int __ballot_sync(unsigned int mask, int pred)
{ return (unsigned int)__ballot_sync<unsigned long long>(mask, pred); }
__device__ inline int __any_sync(unsigned int mask, int pred) { return __any_sync<unsigned long long>(mask, pred); }
__device__ inline int __all_sync(unsigned int mask, int pred) { return __all_sync<unsigned long long>(mask, pred); }
template <typename T> __device__ inline unsigned int __match_any_sync(unsigned int mask, T value)
{ return (unsigned int)__match_any_sync<unsigned long long, T>(mask, value); }
__device__ inline int __reduce_min_sync(unsigned int mask, int value)
{ return __reduce_min_sync((unsigned long long)mask, value); }
__device__ inline int __reduce_max_sync(unsigned int mask, int value)
{ return __reduce_max_sync((unsigned long long)mask, value); }
__device__ inline unsigned int __reduce_min_sync(unsigned int mask, unsigned int value)
{ return __reduce_min_sync((unsigned long long)mask, value); }
__device__ inline unsigned int __reduce_max_sync(unsigned int mask, unsigned int value)
{ return __reduce_max_sync((unsigned long long)mask, value); }
__device__ inline void __syncwarp(unsigned int) {}

// Directed rounding. HIP has only round-to-nearest, so these start from it. The add, subtract, multiply and
// square-root forms then step one ulp outward unconditionally: never on the wrong side of the exact value, at
// most one ulp further out than a true directed operation, which is all their callers (search bounds) need.
// The fused forms are exact whenever the product is, because their callers take floorf of the result.
__device__ __host__ inline float amdBelow(float x)
{
	if (!(x == x) || x == -__builtin_huge_valf()) return x;
	unsigned int b = __builtin_bit_cast(unsigned int, x);
	if (x == 0.0f) return __builtin_bit_cast(float, 0x80000001u);
	return __builtin_bit_cast(float, x > 0.0f ? b - 1u : b + 1u);
}
__device__ __host__ inline float amdAbove(float x) { return -amdBelow(-x); }
// When the product is exact (the callers multiply by a power of two), r is the rounded sum p + c and two-sum gives
// that sum's rounding error t exactly, so the result steps only if r is on the wrong side. This needs
// -ffp-contract=off. Anything else (an inexact product, overflow, NaN) steps unconditionally.
__device__ __forceinline__ float amdFusedError(const float a, const float b, const float c, const float r, bool& exact)
{
	const float p = __fmul_rn(a, b), v = r - p, t = (p - (r - v)) + (c - v);
	// A product near the subnormals can hide its own rounding error, so it only counts as exact well above them.
	exact = __fmaf_rn(a, b, -p) == 0.0f && r == p + c && (fabsf(p) > 1e-30f || a == 0.0f || b == 0.0f);
	return t;
}
__device__ inline float __fmaf_rd(float a, float b, float c)
{
	const float r = __fmaf_rn(a, b, c);
	bool exact;
	const float t = amdFusedError(a, b, c, r, exact);
	return exact && t >= 0.0f ? r : amdBelow(r);
}
__device__ inline float __fmaf_ru(float a, float b, float c)
{
	const float r = __fmaf_rn(a, b, c);
	bool exact;
	const float t = amdFusedError(a, b, c, r, exact);
	return exact && t <= 0.0f ? r : amdAbove(r);
}
__device__ inline float __fadd_rd(float a, float b) { return amdBelow(__fadd_rn(a, b)); }
__device__ inline float __fadd_ru(float a, float b) { return amdAbove(__fadd_rn(a, b)); }
__device__ inline float __fsub_rd(float a, float b) { return amdBelow(__fsub_rn(a, b)); }
__device__ inline float __fsub_ru(float a, float b) { return amdAbove(__fsub_rn(a, b)); }
__device__ inline float __fmul_rd(float a, float b) { return amdBelow(__fmul_rn(a, b)); }
__device__ inline float __fmul_ru(float a, float b) { return amdAbove(__fmul_rn(a, b)); }
__device__ inline float __fsqrt_rd(float a) { return amdBelow(__fsqrt_rn(a)); }
__device__ inline float __fsqrt_ru(float a) { return amdAbove(__fsqrt_rn(a)); }
// ld.cg reads past the per-SM cache, for data another block has just written. gfx12 loads default to a
// compute-unit cache scope and can likewise return a stale copy, so this is a device-scope atomic load.
template <typename T> __device__ __forceinline__ T __ldcg(const T* p)
{
	T value;
	if constexpr (sizeof(T) == 2)
	{
		const unsigned short bits = __hip_atomic_load(reinterpret_cast<const unsigned short*>(p),
			__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
		__builtin_memcpy(&value, &bits, sizeof value);
	}
	else if constexpr (sizeof(T) == 4)
	{
		const unsigned int bits = __hip_atomic_load(reinterpret_cast<const unsigned int*>(p),
			__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
		__builtin_memcpy(&value, &bits, sizeof value);
	}
	else if constexpr (sizeof(T) == 8)
	{
		const unsigned long long bits = __hip_atomic_load(reinterpret_cast<const unsigned long long*>(p),
			__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
		__builtin_memcpy(&value, &bits, sizeof value);
	}
	else
	{
		static_assert(sizeof(T) == 1, "unsupported ld.cg width");
		const unsigned char bits = __hip_atomic_load(reinterpret_cast<const unsigned char*>(p),
			__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
		__builtin_memcpy(&value, &bits, sizeof value);
	}
	return value;
}
__device__ inline void __nanosleep(unsigned int) {}
#endif

// Float atomic add as a compare-and-swap loop on the bits. On gfx1201 this measured far faster than the float
// atomicAdd that HIP provides, and the backward pass is bound by it.
__device__ __forceinline__ float amdAtomicAdd(float* const address, const float value)
{
	unsigned int* const word = reinterpret_cast<unsigned int*>(address);
	unsigned int seen = *word;
	for (;;)
	{
		const unsigned int got = atomicCAS(word, seen, __float_as_uint(__uint_as_float(seen) + value));
		if (got == seen)
			return __uint_as_float(seen);
		seen = got;
	}
}
template <typename T, typename V>
__device__ __forceinline__ auto amdAtomicAdd(T* const address, const V value)
{
	return ::atomicAdd(address, value);
}
#define atomicAdd amdAtomicAdd

// Lane permutations with a fixed pattern. __shfl* compiles to ds_bpermute, which was the largest cost of the
// backward pass on gfx1201 when used there; these are single DPP / permlane instructions.
// amdLaneXor<N>(v): the value of lane (lane ^ N), for N in 1, 2, 4, 8, 16 (or sums of 1, 2, 4).
__device__ __forceinline__ int amdBits(const int v) { return v; }
__device__ __forceinline__ int amdBits(const unsigned int v) { return (int)v; }
__device__ __forceinline__ int amdBits(const float v) { return __float_as_int(v); }
__device__ __forceinline__ void amdFromBits(const int b, int& v) { v = b; }
__device__ __forceinline__ void amdFromBits(const int b, unsigned int& v) { v = (unsigned int)b; }
__device__ __forceinline__ void amdFromBits(const int b, float& v) { v = __int_as_float(b); }
template <unsigned int N, typename T>
__device__ __forceinline__ T amdLaneXor(const T value)
{
	static_assert(N == 8u || N == 16u || (N >= 1u && N < 8u), "unsupported lane distance");
	const int bits = amdBits(value);
	int moved;
	if constexpr (N == 16u)
		moved = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
	else if constexpr (N == 8u)
		moved = __builtin_amdgcn_update_dpp(bits, bits, 0x128, 0xf, 0xf, false); // rotate each row of 16 by 8
	else
	{
		constexpr auto s = [](const unsigned int i) { return (i ^ N) << (3u * i); };
		moved = __builtin_amdgcn_mov_dpp8(bits, s(0) | s(1) | s(2) | s(3) | s(4) | s(5) | s(6) | s(7));
	}
	T out;
	amdFromBits(moved, out);
	return out;
}
