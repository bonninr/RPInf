// The operations on bytes that src/picture.h and src/watch.h use, for SSE4.1, under their names of NEON. Registers of 8 bytes are the lower half of one of 16.
#pragma once
#include <immintrin.h>
#include <cstdint>

namespace rpy {
using uint8x16_t = __m128i; using int8x16_t = __m128i; using uint16x8_t = __m128i; using int16x8_t = __m128i; using uint32x4_t = __m128i;
using uint8x8_t = __m128i;
struct uint8x8x2_t { __m128i val[2]; };
struct uint8x16x2_t { __m128i val[2]; };
struct uint8x16x3_t { __m128i val[3]; };
struct int8x16x3_t { __m128i val[3]; };

inline __m128i vld1q_u8(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }
inline __m128i vld1q_u16(const void* p) { return vld1q_u8(p); }
inline void vst1q_u8(void* p, __m128i v) { _mm_storeu_si128(static_cast<__m128i*>(p), v); }
inline void vst1q_u16(void* p, __m128i v) { vst1q_u8(p, v); }
inline __m128i vdupq_n_u8(uint8_t v) { return _mm_set1_epi8(char(v)); }
inline __m128i vdup_n_u8(uint8_t v) { return vdupq_n_u8(v); }
inline __m128i vdupq_n_u16(uint16_t v) { return _mm_set1_epi16(short(v)); }
inline __m128i vdupq_n_u32(uint32_t v) { return _mm_set1_epi32(int(v)); }
inline __m128i vget_low_u8(__m128i v) { return v; }
inline __m128i veorq_u8(__m128i a, __m128i b) { return _mm_xor_si128(a, b); }
inline __m128i vaddq_u16(__m128i a, __m128i b) { return _mm_add_epi16(a, b); }
inline __m128i vsubq_u16(__m128i a, __m128i b) { return _mm_sub_epi16(a, b); }
inline __m128i vqaddq_s16(__m128i a, __m128i b) { return _mm_adds_epi16(a, b); }
inline __m128i vmull_u8(__m128i a, __m128i b) { return _mm_mullo_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b)); }
inline __m128i vmull_high_u8(__m128i a, __m128i b) { const __m128i z = _mm_setzero_si128(); return _mm_mullo_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z)); }
inline __m128i vmlal_u8(__m128i s, __m128i a, __m128i b) { return _mm_add_epi16(s, vmull_u8(a, b)); }
inline __m128i vmlal_high_u8(__m128i s, __m128i a, __m128i b) { return _mm_add_epi16(s, vmull_high_u8(a, b)); }
inline __m128i vuzp2q_u8(__m128i a, __m128i b) { return _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8)); }
inline __m128i vuzp1q_u16(__m128i a, __m128i b) { const __m128i z = _mm_setzero_si128(); return _mm_packus_epi32(_mm_blend_epi16(a, z, 0xaa), _mm_blend_epi16(b, z, 0xaa)); }
inline __m128i vzip1q_s16(__m128i a, __m128i b) { return _mm_unpacklo_epi16(a, b); }
inline __m128i vzip2q_s16(__m128i a, __m128i b) { return _mm_unpackhi_epi16(a, b); }
inline __m128i vpaddlq_u8(__m128i a) { return _mm_maddubs_epi16(a, _mm_set1_epi8(1)); }
inline __m128i vpaddq_u16(__m128i a, __m128i b) { return _mm_hadd_epi16(a, b); }
// Sums of 4 products each, all numbers without signs.
inline __m128i vdotq_u32(__m128i s, __m128i a, __m128i b) {
    const __m128i z = _mm_setzero_si128();
    return _mm_add_epi32(s, _mm_hadd_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z)), _mm_madd_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z))));
}
// Bytes number i of 32, i below 32.
inline __m128i vqtbl2q_u8(const uint8x16x2_t& t, __m128i i) {
    return _mm_or_si128(_mm_shuffle_epi8(t.val[0], _mm_adds_epu8(i, _mm_set1_epi8(0x70))), _mm_shuffle_epi8(t.val[1], _mm_sub_epi8(i, _mm_set1_epi8(16))));
}
#define RPY_SAME(name) inline __m128i name(__m128i v) { return v; }
RPY_SAME(vreinterpretq_u8_u16) RPY_SAME(vreinterpretq_u16_u32) RPY_SAME(vreinterpretq_s16_u16) RPY_SAME(vreinterpretq_u8_s16) RPY_SAME(vreinterpretq_s8_u8)
#undef RPY_SAME

inline uint8x16x2_t vld2q_u8(const uint8_t* p) {
    const __m128i a = vld1q_u8(p), b = vld1q_u8(p + 16), low = _mm_set1_epi16(255);
    return {{_mm_packus_epi16(_mm_and_si128(a, low), _mm_and_si128(b, low)), vuzp2q_u8(a, b)}};
}
inline uint8x8x2_t vld2_u8(const uint8_t* p) {
    const __m128i a = vld1q_u8(p), b = _mm_and_si128(a, _mm_set1_epi16(255));
    return {{_mm_packus_epi16(b, b), vuzp2q_u8(a, a)}};
}
inline void vst2q_u8(uint8_t* p, const uint8x16x2_t& v) { vst1q_u8(p, _mm_unpacklo_epi8(v.val[0], v.val[1])), vst1q_u8(p + 16, _mm_unpackhi_epi8(v.val[0], v.val[1])); }

// 48 bytes that take turns: where those of a result lie in each of the three registers, or 128.
struct Turns {
    alignas(16) uint8_t apart[3][3][16] = {}, together[3][3][16] = {};       // [result][register][byte]
    constexpr Turns() {
        for (int r = 0; r < 3; r++) for (int s = 0; s < 3; s++) for (int i = 0; i < 16; i++) {
            const int from = 3 * i + r, to = 16 * r + i;
            apart[r][s][i] = uint8_t(from / 16 == s ? from % 16 : 128), together[r][s][i] = uint8_t(to % 3 == s ? to / 3 : 128);
        }
    }
};
inline constexpr Turns kTurns;
inline __m128i turned_bytes(const __m128i* v, const uint8_t (*at)[16]) {
    return _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v[0], vld1q_u8(at[0])), _mm_shuffle_epi8(v[1], vld1q_u8(at[1]))), _mm_shuffle_epi8(v[2], vld1q_u8(at[2])));
}
inline uint8x16x3_t vld3q_u8(const uint8_t* p) {
    const __m128i v[3] = {vld1q_u8(p), vld1q_u8(p + 16), vld1q_u8(p + 32)};
    return {{turned_bytes(v, kTurns.apart[0]), turned_bytes(v, kTurns.apart[1]), turned_bytes(v, kTurns.apart[2])}};
}
inline void vst3q_s8(int8_t* p, const int8x16x3_t& v) { for (int r = 0; r < 3; r++) vst1q_u8(p + 16 * r, turned_bytes(v.val, kTurns.together[r])); }
}  // namespace rpy
