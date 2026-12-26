# AMD build

`setup_hip.py` compiles the CUDA build's sources with `hipcc`, apart from `interface/context.cpp` (HIP has no driver
context to retain) and `common/radix_sort.cu` (replaced by `hip/radix_sort.cu`), and adds `hip/occupancy.cpp`.
Nothing is translated ahead of time: `compat.h` is force-included into every file and maps the CUDA runtime, driver
and intrinsic names the code uses onto HIP, and `include/` stands in for the CUDA, CUB and PyTorch CUDA headers,
forwarding to a HIP counterpart where one exists. Code that has no HIP counterpart is written out in both forms under
`#ifdef __HIP_PLATFORM_AMD__`, with the CUDA form left exactly as it was.

| CUDA | AMD |
|---|---|
| Inline PTX (`mul.wide`, `selp`, ballots, approximate math, prefetch) | C++ and `__builtin_amdgcn_*` (`v_rcp_f32`, `v_rsq_f32`, `v_exp_f32`, `v_log_f32`); no prefetch |
| Tensor-core `mma.sync` reduction of a bucket's sums (`backward.cu`) | Each lane forms its own moments and a four-round halving tree sums them, 13 lane exchanges |
| CUB onesweep radix sort with decoupled lookback (`common/radix_sort.cu`) | `hip/radix_sort.cu`: four kernels a pass (tile counts, chunk scan, global scan, scatter), no waiting between blocks |
| CUDA graphs with node priorities (`launch_graph.h`) | The recorded kernels are launched in order on the stream |
| `red.relaxed` float atomics | A compare-and-swap loop on the bits, which measured far faster on gfx1201 than HIP's float `atomicAdd` |
| Warp shuffles | A full-warp `__shfl_xor_sync` by a constant 1 to 8 or 16 is one DPP or `permlane` instruction and a `__shfl_sync` from a constant lane is a `readlane`; the rest are `ds_bpermute` |
| `ld.cg` | A device-scope atomic load: a plain load can return a stale copy of what another block wrote |
| `cuda::atomic_ref`, `__pipeline_memcpy_async` | A fenced exchange and load (`include/cuda/atomic`); a plain copy (`include/cuda_pipeline.h`) |
| FP8 (E4M3) conversions, directed rounding, `__half2` compares | Written out in `include/cuda_fp8.h`, `compat.h` and `include/cuda_fp16.h` |
| Occupancy and kernel attribute queries | A fixed number of threads per compute unit (`hip/occupancy.cpp`), a tuning value |
| Driver virtual memory through `libcuda` (`tensors.cpp`) | The `hipMem*` calls, with released address ranges pooled and reused |

Behaviour that differs from the CUDA build:

- State-buffer memory is not returned to the device between scenes of one process: released ranges stay mapped in a
  pool (see below), so memory use and `peak_memory_bytes` in a multi-scene run include what earlier scenes needed.
- `waitForMappedWord` gives up after 60 s instead of waiting for ever. After a device fault a card can stop
  delivering work, and the wait would otherwise spin.
- The device code is compiled with `-ffp-contract=off`, because HIP's `__fmul_rn` and friends are plain operators
  that the compiler would otherwise fuse. Results therefore differ from the CUDA build in rounding.

Two workarounds are for ROCm 7.1 itself, both seen on gfx1201:

- Memory mapped into an address range that was freed with `hipMemAddressFree` and reserved again faults on its
  first write, and unmapping without freeing the range does not return the memory, so `tensors.cpp` keeps released
  ranges, memory and all, for later buffers.
- With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, PyTorch returns wrong data the first time a segment
  grows, with or without this extension loaded, so `utils/scene_manager.py` leaves that setting alone on ROCm.

Environment variables:

| Variable | When | Effect |
|---|---|---|
| `HIPCC` | build | The compiler, if `hipcc` is not on the path |
| `INSTANTGS_HIP_ARCH` | build | The architecture to compile for (for example `gfx1201`) instead of the visible GPU's |
| `INSTANTGS_THREADS_PER_UNIT` | run | Threads per compute unit for the persistent grids (default 2048) |
| `INSTANTGS_SORT_REFERENCE` | run | Use the scatter kernel that ranks with hipcub. The default kernel relies on shared-memory atomic adds returning values in lane order, which a probe checks at start-up; if the probe fails, this kernel is used anyway |

The kernels assume 32-lane waves, and all visible GPUs must share one architecture. Only gfx1201 (RX 9070 XT) has
been tested.
