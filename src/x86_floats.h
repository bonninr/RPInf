// The operations on 4 floats or whole numbers that src/tokens.h uses, for SSE4.1 (with FMA where the compiler may use it), under their names of NEON.
#pragma once
#include "x86_bytes.h"

namespace rpy {
using float32x4_t = __m128; using float64x2_t = __m128d; using int32x4_t = __m128i;
struct float32x4x2_t { __m128 val[2]; };
struct int32x4x4_t { __m128i val[4]; };

inline __m128 vld1q_f32(const float* p) { return _mm_loadu_ps(p); }
inline void vst1q_f32(float* p, __m128 v) { _mm_storeu_ps(p, v); }
inline __m128 vdupq_n_f32(float v) { return _mm_set1_ps(v); }
inline __m128 vaddq_f32(__m128 a, __m128 b) { return _mm_add_ps(a, b); }
inline __m128 vsubq_f32(__m128 a, __m128 b) { return _mm_sub_ps(a, b); }
inline __m128 vmulq_f32(__m128 a, __m128 b) { return _mm_mul_ps(a, b); }
inline __m128 vdivq_f32(__m128 a, __m128 b) { return _mm_div_ps(a, b); }
inline __m128 vmaxq_f32(__m128 a, __m128 b) { return _mm_max_ps(a, b); }
inline __m128 vminq_f32(__m128 a, __m128 b) { return _mm_min_ps(a, b); }
#ifdef __FMA__
inline __m128 vfmaq_f32(__m128 a, __m128 b, __m128 c) { return _mm_fmadd_ps(b, c, a); }     // a + b c
inline __m128 vfmsq_f32(__m128 a, __m128 b, __m128 c) { return _mm_fnmadd_ps(b, c, a); }    // a - b c
#else
inline __m128 vfmaq_f32(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(a, _mm_mul_ps(b, c)); }
inline __m128 vfmsq_f32(__m128 a, __m128 b, __m128 c) { return _mm_sub_ps(a, _mm_mul_ps(b, c)); }
#endif
inline __m128 vmulq_n_f32(__m128 a, float b) { return _mm_mul_ps(a, _mm_set1_ps(b)); }
inline __m128 vfmaq_n_f32(__m128 a, __m128 b, float c) { return vfmaq_f32(a, b, _mm_set1_ps(c)); }
inline __m128 vfmsq_n_f32(__m128 a, __m128 b, float c) { return vfmsq_f32(a, b, _mm_set1_ps(c)); }
inline __m128 vabsq_f32(__m128 a) { return _mm_andnot_ps(_mm_set1_ps(-0.f), a); }
inline __m128 vnegq_f32(__m128 a) { return _mm_xor_ps(_mm_set1_ps(-0.f), a); }
inline __m128 vrndnq_f32(__m128 a) { return _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline float vaddvq_f32(__m128 a) { const __m128 b = _mm_hadd_ps(a, a); return _mm_cvtss_f32(_mm_hadd_ps(b, b)); }
inline float vgetq_lane_f32(__m128 a, int i) { float v[4]; _mm_storeu_ps(v, a); return v[i]; }
inline __m128i vcgtq_f32(__m128 a, __m128 b) { return _mm_castps_si128(_mm_cmpgt_ps(a, b)); }
inline __m128i vcgtzq_f32(__m128 a) { return vcgtq_f32(a, _mm_setzero_ps()); }
inline __m128 vbslq_f32(__m128i which, __m128 a, __m128 b) { return _mm_blendv_ps(b, a, _mm_castsi128_ps(which)); }

inline __m128i vdupq_n_s32(int32_t v) { return _mm_set1_epi32(v); }
inline __m128i vaddq_s32(__m128i a, __m128i b) { return _mm_add_epi32(a, b); }
inline __m128i vaddq_u32(__m128i a, __m128i b) { return _mm_add_epi32(a, b); }
inline __m128i vandq_u32(__m128i a, __m128i b) { return _mm_and_si128(a, b); }
inline __m128i veorq_s32(__m128i a, __m128i b) { return _mm_xor_si128(a, b); }
inline __m128i vminq_s32(__m128i a, __m128i b) { return _mm_min_epi32(a, b); }
inline __m128i vmaxq_s32(__m128i a, __m128i b) { return _mm_max_epi32(a, b); }
inline __m128i vceqq_s32(__m128i a, __m128i b) { return _mm_cmpeq_epi32(a, b); }
inline __m128i vmulq_n_s32(__m128i a, int32_t b) { return _mm_mullo_epi32(a, _mm_set1_epi32(b)); }
inline __m128i vmlaq_n_s32(__m128i a, __m128i b, int32_t c) { return _mm_add_epi32(a, vmulq_n_s32(b, c)); }
inline __m128i vshlq_n_s32(__m128i a, int n) { return _mm_slli_epi32(a, n); }
inline __m128i vcvtq_s32_f32(__m128 a) { return _mm_cvttps_epi32(a); }                      // towards 0
inline __m128i vcvtmq_s32_f32(__m128 a) { return _mm_cvttps_epi32(_mm_floor_ps(a)); }
inline __m128 vcvtq_f32_s32(__m128i a) { return _mm_cvtepi32_ps(a); }
inline __m128 vreinterpretq_f32_s32(__m128i a) { return _mm_castsi128_ps(a); }
inline __m128 vreinterpretq_f32_u32(__m128i a) { return _mm_castsi128_ps(a); }
inline __m128i vreinterpretq_s32_f32(__m128 a) { return _mm_castps_si128(a); }
inline __m128i vreinterpretq_u32_f32(__m128 a) { return _mm_castps_si128(a); }
inline __m128i vreinterpretq_u32_s32(__m128i a) { return a; }

// 4 x 4 numbers turned: v[i][j] becomes v[j][i].
inline void turn(__m128* v) { _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]); }
inline float32x4x2_t vld2q_f32(const float* p) { const __m128 a = vld1q_f32(p), b = vld1q_f32(p + 4); return {{_mm_shuffle_ps(a, b, 0x88), _mm_shuffle_ps(a, b, 0xdd)}}; }
inline void vst4q_s32(int32_t* p, const int32x4x4_t& v) {
    __m128 a[4];
    for (int i = 0; i < 4; i++) a[i] = _mm_castsi128_ps(v.val[i]);
    turn(a);
    for (int i = 0; i < 4; i++) _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 4 * i), _mm_castps_si128(a[i]));
}
}  // namespace rpy
