#pragma once
// CUDA's async copies into shared memory become plain copies; commit and wait have nothing to do.
__device__ inline void __pipeline_memcpy_async(void* dst, const void* src, const unsigned int bytes)
{
	__builtin_memcpy(dst, src, bytes);
}
__device__ inline void __pipeline_commit() {}
__device__ inline void __pipeline_wait_prior(unsigned int) {}
