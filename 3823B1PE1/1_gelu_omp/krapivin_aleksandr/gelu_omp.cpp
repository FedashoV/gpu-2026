#include "gelu_omp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define GELU_AVX2 __attribute__((target("avx2,fma")))
#elif defined(__AVX2__)
#define GELU_AVX2
#endif

#ifdef GELU_AVX2
#include <immintrin.h>
#endif

namespace {

constexpr float scale = 1.59576912f;
constexpr float cubic = 0.044715f;

#ifdef GELU_AVX2
GELU_AVX2 inline __m256 ExpNegative(__m256 z) {
    const auto k = _mm256_round_ps(_mm256_mul_ps(z, _mm256_set1_ps(1.44269504f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.69314718f), z);
    const auto exponent = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    const auto power = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));

    auto polynomial = _mm256_set1_ps(1.0f / 5040.0f);
    constexpr float coefficients[] = {1.0f / 720, 1.0f / 120, 1.0f / 24,
                                      1.0f / 6, 0.5f, 1.0f, 1.0f};
    for (const float coefficient : coefficients) {
        polynomial = _mm256_fmadd_ps(polynomial, r, _mm256_set1_ps(coefficient));
    }
    return _mm256_mul_ps(polynomial, power);
}

GELU_AVX2 void GeluRange(const float* input, float* output, std::ptrdiff_t size) {
    const auto one = _mm256_set1_ps(1.0f);
    const auto negative_zero = _mm256_set1_ps(-0.0f);
    for (std::ptrdiff_t i = 0; i < size; i += 8) {
        const auto x = _mm256_loadu_ps(input + i);
        const auto magnitude = _mm256_min_ps(_mm256_andnot_ps(negative_zero, x),
                                             _mm256_set1_ps(10.0f));
        const auto square = _mm256_mul_ps(magnitude, magnitude);
        const auto z = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(-scale), magnitude),
                                     _mm256_fmadd_ps(_mm256_set1_ps(cubic), square, one));
        const auto e = ExpNegative(z);
        const auto numerator = _mm256_blendv_ps(one, e, _mm256_cmp_ps(x, negative_zero, _CMP_LT_OQ));
        const auto gelu = _mm256_mul_ps(x, _mm256_div_ps(numerator, _mm256_add_ps(one, e)));
        const auto saturated = _mm256_cmp_ps(x, _mm256_set1_ps(-10.0f), _CMP_LT_OQ);
        _mm256_storeu_ps(output + i, _mm256_blendv_ps(gelu, negative_zero, saturated));
    }
}
#endif

}

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());
    const auto size = static_cast<std::ptrdiff_t>(input.size());
#ifdef GELU_AVX2
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    const bool simd = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    const bool simd = true;
#endif
#endif
    constexpr std::ptrdiff_t chunk = 4096;
#pragma omp parallel for schedule(static) if (size >= 32768)
    for (std::ptrdiff_t start = 0; start < size; start += chunk) {
        const auto count = std::min(chunk, size - start);
        auto i = start;
#ifdef GELU_AVX2
        if (simd) {
            const auto bulk = count - count % 8;
            GeluRange(input.data() + start, output.data() + start, bulk);
            i += bulk;
        }
#endif
        for (; i < start + count; ++i) {
            const float x = input[i];
            const float z = scale * x * (1.0f + cubic * x * x);
            const float e = std::exp(-std::abs(z));
            output[i] = x < -10.0f ? -0.0f : x * ((x < 0.0f ? e : 1.0f) / (1.0f + e));
        }
    }
    return output;
}
