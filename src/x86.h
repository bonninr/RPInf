// What src/neon.h has, for x86 with AVX2 and FMA, or with SSE4.1. There is no arithmetic with 16-bit floats, so maps and weights hold 32-bit ones: 8 channels
// are one register of AVX2 or two of SSE, and maps have the same shape as on Arm. The names of NEON stand for the same operation on 8 values.
#pragma once
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rpy {
using f16 = float;
#ifdef __AVX2__
using V = __m256;
inline V vld1q_f16(const f16* p) { return _mm256_loadu_ps(p); }
inline void vst1q_f16(f16* p, V v) { _mm256_storeu_ps(p, v); }
inline V vdupq_n_f16(f16 v) { return _mm256_set1_ps(v); }
inline V vaddq_f16(V a, V b) { return _mm256_add_ps(a, b); }
inline V vsubq_f16(V a, V b) { return _mm256_sub_ps(a, b); }
inline V vmulq_f16(V a, V b) { return _mm256_mul_ps(a, b); }
inline V vmaxq_f16(V a, V b) { return _mm256_max_ps(a, b); }
inline V vminq_f16(V a, V b) { return _mm256_min_ps(a, b); }
inline V vfmaq_f16(V a, V b, V c) { return _mm256_fmadd_ps(b, c, a); }     // a + b c
inline V vfmsq_f16(V a, V b, V c) { return _mm256_fnmadd_ps(b, c, a); }    // a - b c
inline V vdivq_f16(V a, V b) { return _mm256_div_ps(a, b); }
inline V vabsq_f16(V a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), a); }
inline V vrndnq_f16(V a) { return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline V two_to(V n) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)); }   // n: whole numbers
// Sums of products of 16-bit integers: twice as many at once as with floats.
using Sums = __m256i;
inline Sums no_sums() { return _mm256_setzero_si256(); }
inline void in_register(Sums& s) { asm("" : "+x"(s)); }
inline Sums two_values(const int16_t* p) { return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(p))); }    // straight from memory
inline Sums add_products(Sums s, Sums x, const int16_t* w) { return _mm256_add_epi32(s, _mm256_madd_epi16(x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)))); }
inline V as_floats(Sums s) { return _mm256_cvtepi32_ps(s); }
inline void store_rounded(int16_t* p, V v) { const __m256i i = _mm256_cvtps_epi32(v); _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1))); }
#else
// SSE4.1: two registers for 8 values, and products are rounded before they are added.
struct V { __m128 l, h; };
inline V vld1q_f16(const f16* p) { return {_mm_loadu_ps(p), _mm_loadu_ps(p + 4)}; }
inline void vst1q_f16(f16* p, V v) { _mm_storeu_ps(p, v.l), _mm_storeu_ps(p + 4, v.h); }
inline V vdupq_n_f16(f16 v) { const __m128 a = _mm_set1_ps(v); return {a, a}; }
inline V vaddq_f16(V a, V b) { return {_mm_add_ps(a.l, b.l), _mm_add_ps(a.h, b.h)}; }
inline V vsubq_f16(V a, V b) { return {_mm_sub_ps(a.l, b.l), _mm_sub_ps(a.h, b.h)}; }
inline V vmulq_f16(V a, V b) { return {_mm_mul_ps(a.l, b.l), _mm_mul_ps(a.h, b.h)}; }
inline V vmaxq_f16(V a, V b) { return {_mm_max_ps(a.l, b.l), _mm_max_ps(a.h, b.h)}; }
inline V vminq_f16(V a, V b) { return {_mm_min_ps(a.l, b.l), _mm_min_ps(a.h, b.h)}; }
inline V vfmaq_f16(V a, V b, V c) { return vaddq_f16(a, vmulq_f16(b, c)); }
inline V vfmsq_f16(V a, V b, V c) { return vsubq_f16(a, vmulq_f16(b, c)); }
inline V vdivq_f16(V a, V b) { return {_mm_div_ps(a.l, b.l), _mm_div_ps(a.h, b.h)}; }
inline V vabsq_f16(V a) { const __m128 s = _mm_set1_ps(-0.f); return {_mm_andnot_ps(s, a.l), _mm_andnot_ps(s, a.h)}; }
inline V vrndnq_f16(V a) { constexpr int k = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC; return {_mm_round_ps(a.l, k), _mm_round_ps(a.h, k)}; }
inline V two_to(V n) {
    auto f = [](__m128 v) { return _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(v), _mm_set1_epi32(127)), 23)); };
    return {f(n.l), f(n.h)};
}
struct Sums { __m128i l, h; };
inline Sums no_sums() { return {_mm_setzero_si128(), _mm_setzero_si128()}; }
inline void in_register(Sums& s) { asm("" : "+x"(s.l), "+x"(s.h)); }
inline Sums two_values(const int16_t* p) { int v; memcpy(&v, p, 4); const __m128i a = _mm_set1_epi32(v); return {a, a}; }      // p may be odd: a pixel has three
inline Sums add_products(Sums s, Sums x, const int16_t* w) {
    auto f = [&](__m128i a, __m128i b, const int16_t* q) { return _mm_add_epi32(a, _mm_madd_epi16(b, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)))); };
    return {f(s.l, x.l, w), f(s.h, x.h, w + 8)};
}
inline V as_floats(Sums s) { return {_mm_cvtepi32_ps(s.l), _mm_cvtepi32_ps(s.h)}; }
inline void store_rounded(int16_t* p, V v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_packs_epi32(_mm_cvtps_epi32(v.l), _mm_cvtps_epi32(v.h))); }
#endif
#ifdef __AVX2__
inline bool any_above(V a, f16 limit) { return _mm256_movemask_ps(_mm256_cmp_ps(a, _mm256_set1_ps(limit), _CMP_GT_OQ)); }
#else
inline bool any_above(V a, f16 limit) { return _mm_movemask_ps(_mm_cmpgt_ps(_mm_max_ps(a.l, a.h), _mm_set1_ps(limit))); }
#endif
using float16x8_t = V;
inline f16 vmaxvq_f16(V a) { f16 v[8]; vst1q_f16(v, a); for (int i = 1; i < 8; i++) v[0] = v[0] < v[i] ? v[i] : v[0]; return v[0]; }
inline f16 vaddvq_f16(V a) { f16 v[8], s = 0; vst1q_f16(v, a); for (f16 u : v) s += u; return s; }
inline V vmulq_n_f16(V a, f16 b) { return vmulq_f16(a, vdupq_n_f16(b)); }

// While this object lives, subnormal numbers count as zero on this thread: they would take a hundred times as long.
class FlushSubnormals {
    unsigned old_ = _mm_getcsr();
public:
    FlushSubnormals() { _mm_setcsr(old_ | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(old_); }
    FlushSubnormals(const FlushSubnormals&) = delete;
};

// e^y = 2^n e^r with |r| <= ln 2 / 2, where the first 7 terms of the series are exact to a unit in the last place.
struct Exp { V power, rest; };          // 2^n, e^r
inline Exp exp_parts(V v) {
    const V y = vminq_f16(vmaxq_f16(v, vdupq_n_f16(-87)), vdupq_n_f16(87));
    const V n = vrndnq_f16(vmulq_n_f16(y, 1.44269504f));
    const V r = vfmsq_f16(vfmsq_f16(y, n, vdupq_n_f16(0.693359375f)), n, vdupq_n_f16(-2.12194440e-4f));
    V p = vfmaq_f16(vdupq_n_f16(1 / 120.f), r, vdupq_n_f16(1 / 720.f));
    for (float c : {1 / 24.f, 1 / 6.f, 0.5f, 1.f, 1.f}) p = vfmaq_f16(vdupq_n_f16(c), p, r);
    return {two_to(n), p};
}
inline V exp_of(V v) { const Exp e = exp_parts(v); return vmulq_f16(e.power, e.rest); }
// x / (1 + e^-x)
struct Silu {
    V operator()(V x) const { const Exp e = exp_parts(vsubq_f16(vdupq_n_f16(0), x)); return vdivq_f16(x, vfmaq_f16(vdupq_n_f16(1), e.rest, e.power)); }
};
}  // namespace rpy
