#pragma once
#include <hip/hip_fp16.h>
// Half-pair helpers CUDA has and HIP lacks, on the native packed f16 type. A mask is 0xFFFF in the
// low or high 16 bits per true lane, which is what a vector compare produces.
template <typename V>
__device__ __forceinline__ unsigned int amdHalf2Mask(const V lanes)
{
	static_assert(sizeof(V) == sizeof(unsigned int), "two 16-bit lanes");
	unsigned int mask;
	__builtin_memcpy(&mask, &lanes, sizeof mask);
	return mask;
}
__device__ __forceinline__ unsigned int __hge2_mask(const __half2 a, const __half2 b)
{
	return amdHalf2Mask(a.data >= b.data);
}
__device__ __forceinline__ unsigned int __hgt2_mask(const __half2 a, const __half2 b)
{
	return amdHalf2Mask(a.data > b.data);
}
__device__ __forceinline__ unsigned int __hlt2_mask(const __half2 a, const __half2 b)
{
	return amdHalf2Mask(a.data < b.data);
}
__device__ __forceinline__ unsigned int __hle2_mask(const __half2 a, const __half2 b)
{
	return amdHalf2Mask(a.data <= b.data);
}
// CUDA's min returns the other operand when one is NaN, as fminf does.
__device__ __forceinline__ __half2 __hmin2(const __half2 a, const __half2 b)
{
	return __half2{__builtin_elementwise_minnum(a.data, b.data)};
}
