// What src/neon.h has, for processors without arithmetic on 16-bit floats: Arm before version 8.2, such as the Cortex-A72 of the Raspberry Pi 4, and x86 with AVX2 and
// FMA or with SSE4.1. Maps and weights hold 32-bit floats: 8 channels are one register of AVX2 or two of the others, and maps have the same shape
// everywhere. The names of NEON stand for the same operation on 8 values.
#pragma once
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rpy {
using f16 = float;
#ifdef __aarch64__
struct V { float32x4_t l, h; };
inline V vld1q_f16(const f16* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
inline void vst1q_f16(f16* p, V v) { vst1q_f32(p, v.l), vst1q_f32(p + 4, v.h); }
inline V vdupq_n_f16(f16 v) { const float32x4_t a = vdupq_n_f32(v); return {a, a}; }
inline V vaddq_f16(V a, V b) { return {vaddq_f32(a.l, b.l), vaddq_f32(a.h, b.h)}; }
inline V vsubq_f16(V a, V b) { return {vsubq_f32(a.l, b.l), vsubq_f32(a.h, b.h)}; }
inline V vmulq_f16(V a, V b) { return {vmulq_f32(a.l, b.l), vmulq_f32(a.h, b.h)}; }
inline V vmaxq_f16(V a, V b) { return {vmaxq_f32(a.l, b.l), vmaxq_f32(a.h, b.h)}; }
inline V vminq_f16(V a, V b) { return {vminq_f32(a.l, b.l), vminq_f32(a.h, b.h)}; }
inline V vfmaq_f16(V a, V b, V c) { return {vfmaq_f32(a.l, b.l, c.l), vfmaq_f32(a.h, b.h, c.h)}; }
inline V vfmsq_f16(V a, V b, V c) { return {vfmsq_f32(a.l, b.l, c.l), vfmsq_f32(a.h, b.h, c.h)}; }
inline V vabsq_f16(V a) { return {vabsq_f32(a.l), vabsq_f32(a.h)}; }
inline V vrndnq_f16(V a) { return {vrndnq_f32(a.l), vrndnq_f32(a.h)}; }
inline V two_to(V n) {
    auto f = [](float32x4_t v) { return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(v), vdupq_n_s32(127)), 23)); };
    return {f(n.l), f(n.h)};
}
struct Sums { int32x4_t l, h; };
inline Sums no_sums() { return {vdupq_n_s32(0), vdupq_n_s32(0)}; }
inline void in_register(Sums& s) { asm("" : "+w"(s.l), "+w"(s.h)); }
struct Two { int16x4_t v; };
inline Two two_values(const int16_t* p) { int32_t v; memcpy(&v, p, 4); return {vreinterpret_s16_s32(vdup_n_s32(v))}; }
inline Sums add_products(Sums s, Two x, const int16_t* w) {
    const int16x8_t a = vld1q_s16(w), b = vld1q_s16(w + 8), first = vuzp1q_s16(a, b), second = vuzp2q_s16(a, b);
    return {vmlal_lane_s16(vmlal_lane_s16(s.l, vget_low_s16(first), x.v, 0), vget_low_s16(second), x.v, 1),
            vmlal_high_lane_s16(vmlal_high_lane_s16(s.h, first, x.v, 0), second, x.v, 1)};
}
inline V as_floats(Sums s) { return {vcvtq_f32_s32(s.l), vcvtq_f32_s32(s.h)}; }
inline void store_rounded(int16_t* p, V v) { vst1q_s16(p, vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(v.l)), vcvtnq_s32_f32(v.h))); }
inline bool any_above(V a, f16 limit) { return vmaxvq_f32(vmaxq_f32(a.l, a.h)) > limit; }
#elif defined __AVX2__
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
using Sums = __m256i; using Two = Sums;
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
struct Sums { __m128i l, h; }; using Two = Sums;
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
#ifdef __aarch64__
#elif defined __AVX2__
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
#ifdef __aarch64__
    uint64_t old_;
public:
    FlushSubnormals() { asm volatile("mrs %0, fpcr" : "=r"(old_)); asm volatile("msr fpcr, %0" :: "r"(old_ | uint64_t(1) << 24)); }
    ~FlushSubnormals() { asm volatile("msr fpcr, %0" :: "r"(old_)); }
#else
    unsigned old_ = _mm_getcsr();
public:
    FlushSubnormals() { _mm_setcsr(old_ | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(old_); }
#endif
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
#ifdef __aarch64__
// A Cortex-A72 does one of these operations a cycle, and roundings, conversions and above all divisions take it longer: adding a large number rounds, the bits
// of the result are the exponent, and a step of Newton makes the estimate of 1 / d exact to 2^-16. The cubic for e^r is off by 1e-4 at most.
struct Power { float32x4_t two, rest; };                    // e^-x = two * rest
inline Power short_exp(float32x4_t x) {
    const float32x4_t large = vdupq_n_f32(12582912 + 127), y = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87)), vdupq_n_f32(87));
    const float32x4_t z = vfmsq_f32(large, y, vdupq_n_f32(1.44269504f)), r = vfmaq_f32(y, vsubq_f32(z, large), vdupq_n_f32(0.693147181f));    // -y = n ln 2 - r
    const float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.00016415f), r, vfmaq_f32(vdupq_n_f32(0.50496334f), r, vdupq_n_f32(-0.16566846f)));          // for |r| <= ln 2 / 2
    return {vreinterpretq_f32_s32(vshlq_n_s32(vreinterpretq_s32_f32(z), 23)), vfmaq_f32(vdupq_n_f32(0.99992806f), r, p)};
}
inline float32x4_t inverse(float32x4_t d) { const float32x4_t e = vrecpeq_f32(d); return vmulq_f32(e, vrecpsq_f32(d, e)); }
struct Silu {
    V operator()(V v) const { return {of(v.l), of(v.h)}; }
private:
    static float32x4_t of(float32x4_t x) { const Power e = short_exp(x); return vmulq_f32(x, inverse(vfmaq_f32(vdupq_n_f32(1), e.two, e.rest))); }
};
// x Phi(x) = max(x, 0) - a / 2 (1 + c1 a + ... + c6 a^6)^-16 with a = |x|: Abramowitz and Stegun 26.2.19.
struct Gelu {
    V operator()(V v) const { return {of(v.l), of(v.h)}; }
private:
    static float32x4_t of(float32x4_t x) {
        const float32x4_t a = vabsq_f32(x);
        float32x4_t p = vdupq_n_f32(5.3830e-6f);
        for (float c : {4.88906e-5f, 3.80036e-5f, 3.2776263e-3f, 2.11410061e-2f, 4.98673470e-2f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, a);
        p = inverse(p);
        for (int i = 0; i < 4; i++) p = vmulq_f32(p, p);
        return vfmsq_f32(vmaxq_f32(x, vdupq_n_f32(0)), vmulq_n_f32(a, 0.5f), p);
    }
};
#else
// The exponential with fewer steps, as above: relative error of 1e-4 at most.
#ifdef __AVX2__
inline V to_exponent(V z) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23)); }
#else
inline V to_exponent(V z) { auto f = [](__m128 v) { return _mm_castsi128_ps(_mm_slli_epi32(_mm_castps_si128(v), 23)); }; return {f(z.l), f(z.h)}; }
#endif
inline Exp short_exp(V x) {                                 // e^-x = power * rest
    const V large = vdupq_n_f16(12582912 + 127), y = vminq_f16(vmaxq_f16(x, vdupq_n_f16(-87)), vdupq_n_f16(87));
    const V z = vfmsq_f16(large, y, vdupq_n_f16(1.44269504f)), r = vfmaq_f16(y, vsubq_f16(z, large), vdupq_n_f16(0.693147181f));
    const V p = vfmaq_f16(vdupq_n_f16(-1.00016415f), r, vfmaq_f16(vdupq_n_f16(0.50496334f), r, vdupq_n_f16(-0.16566846f)));
    return {to_exponent(z), vfmaq_f16(vdupq_n_f16(0.99992806f), r, p)};
}
struct Silu {
    V operator()(V x) const { const Exp e = short_exp(x); return vdivq_f16(x, vfmaq_f16(vdupq_n_f16(1), e.rest, e.power)); }
};
struct Gelu {       // as above
    V operator()(V x) const {
        const V a = vabsq_f16(x);
        V p = vdupq_n_f16(5.3830e-6f);
        for (float c : {4.88906e-5f, 3.80036e-5f, 3.2776263e-3f, 2.11410061e-2f, 4.98673470e-2f, 1.f}) p = vfmaq_f16(vdupq_n_f16(c), p, a);
        for (int i = 0; i < 4; i++) p = vmulq_f16(p, p);
        return vsubq_f16(vmaxq_f16(x, vdupq_n_f16(0)), vdivq_f16(vmulq_n_f16(a, 0.5f), p));
    }
};
#endif
}  // namespace rpy
