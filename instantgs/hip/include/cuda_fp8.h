#pragma once
// OCP E4M3 8-bit floats (1 sign, 4 exponent bits biased by 7, 3 mantissa bits), written out by hand:
// HIP has no fp8 conversions. Pairs keep CUDA's layout, x in the low byte and y in the high byte.
typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };

__device__ __host__ inline float amdE4m3ToFloat(const unsigned int byte)
{
	const unsigned int exponent = (byte >> 3) & 15u, mantissa = byte & 7u;
	// Normal: (8 + m) * 2^(e - 10). Subnormal: m * 2^-9. The all-ones magnitude is NaN.
	const unsigned int magnitude = exponent == 0u ? mantissa : 8u + mantissa;
	const int power = exponent == 0u ? -9 : (int)exponent - 10;
	float value = (float)magnitude * __builtin_bit_cast(float, (unsigned int)(127 + power) << 23);
	if ((byte & 0x7fu) == 0x7fu)
		value = __builtin_nanf("");
	return (byte & 0x80u) ? -value : value;
}

// Round to nearest even, saturating finite overflow to the largest magnitude (448).
__device__ __host__ inline unsigned int amdFloatToE4m3(const float x)
{
	const unsigned int bits = __builtin_bit_cast(unsigned int, x);
	const unsigned int sign = (bits >> 24) & 0x80u;
	const float a = __builtin_fabsf(x);
	if (!(a == a))
		return sign | 0x7fu;
	if (a >= 448.0f)
		return sign | 0x7eu;
	if (a < 0.015625f)
		return sign | (unsigned int)__builtin_rintf(a * 512.0f);
	int e = (int)((bits >> 23) & 0xffu) - 127;
	const float mantissa = __builtin_bit_cast(float, (bits & 0x007fffffu) | 0x3f800000u);
	unsigned int q = (unsigned int)__builtin_rintf((mantissa - 1.0f) * 8.0f);
	if (q == 8u)
	{
		q = 0u;
		++e;
	}
	if (e > 8)
		return sign | 0x7eu;
	return sign | ((unsigned int)(e + 7) << 3) | q;
}

__device__ __host__ inline __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(const float2 v, __nv_saturation_t,
	__nv_fp8_interpretation_t)
{
	return (__nv_fp8x2_storage_t)(amdFloatToE4m3(v.x) | (amdFloatToE4m3(v.y) << 8));
}

// Stands in for __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(word, __NV_E4M3))): every E4M3
// value is exact in both half and float, so going straight to float gives the same numbers.
__device__ __host__ inline float2 amdFp8x2ToFloat2(const unsigned int word)
{
	return make_float2(amdE4m3ToFloat(word & 0xffu), amdE4m3ToFloat((word >> 8) & 0xffu));
}
