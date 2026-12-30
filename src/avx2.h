// What src/neon.h has, for x86 with AVX2 and FMA. There is no arithmetic with 16-bit floats, so maps and weights hold 32-bit ones: a register
// still has 8 channels, and maps have the same shape as on Arm. The names of NEON stand for the same operation on 8 values.
#pragma once
#include <immintrin.h>
#include <cstddef>
#include <cstdint>

namespace rpy {
using f16 = float;
using V = __m256;
using float16x8_t = __m256;

inline V vld1q_f16(const f16* p) { return _mm256_loadu_ps(p); }
inline void vst1q_f16(f16* p, V v) { _mm256_storeu_ps(p, v); }
inline V vdupq_n_f16(f16 v) { return _mm256_set1_ps(v); }
inline V vaddq_f16(V a, V b) { return _mm256_add_ps(a, b); }
inline V vsubq_f16(V a, V b) { return _mm256_sub_ps(a, b); }
inline V vmulq_f16(V a, V b) { return _mm256_mul_ps(a, b); }
inline V vmulq_n_f16(V a, f16 b) { return _mm256_mul_ps(a, _mm256_set1_ps(b)); }
inline V vfmaq_f16(V a, V b, V c) { return _mm256_fmadd_ps(b, c, a); }
inline V vmaxq_f16(V a, V b) { return _mm256_max_ps(a, b); }
inline V vminq_f16(V a, V b) { return _mm256_min_ps(a, b); }
inline V vabsq_f16(V a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), a); }

// While this object lives, subnormal numbers count as zero on this thread: they would take a hundred times as long.
class FlushSubnormals {
    unsigned old_ = _mm_getcsr();
public:
    FlushSubnormals() { _mm_setcsr(old_ | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(old_); }
    FlushSubnormals(const FlushSubnormals&) = delete;
};

// x / (1 + e^-x). e^y = 2^n e^r with |r| <= ln 2 / 2, where the first 7 terms of the series are exact to a unit in the last place.
struct Silu {
    V operator()(V x) const {
        const V one = _mm256_set1_ps(1), y = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), _mm256_set1_ps(-87)), _mm256_set1_ps(87));
        const V n = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const V r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), y));
        V p = _mm256_fmadd_ps(r, _mm256_set1_ps(1 / 720.f), _mm256_set1_ps(1 / 120.f));
        for (float c : {1 / 24.f, 1 / 6.f, 0.5f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        const V power = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
        return _mm256_div_ps(x, _mm256_fmadd_ps(p, power, one));
    }
};
}  // namespace rpy
