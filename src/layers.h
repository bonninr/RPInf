// The layers around the convolutions, on maps stored pixel by pixel. Each computes output rows [r0, r1).
#pragma once
#include <cmath>
#include <vector>

#include "nhwc.h"

namespace rpy {
inline f16* scratch(size_t n) {  // per thread, reused across layers
    thread_local std::vector<f16> v;
    if (v.size() < n + 64) v.resize(n + 64);
    return reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
}
inline f16* at(const Map& m, int y, int x) { return m.row(y) + ptrdiff_t(x) * m.cs; }

inline f16* pixel(const Map& m, int p) { return m.p + ptrdiff_t(p) * m.cs; }

inline void add(const Map& a, const Map& b, const Map& y, int r0, int r1) {
    const int C = round_up(y.c, 8);
    for (int p = r0 * y.w; p < r1 * y.w; p++) {
        const f16 *s = pixel(a, p), *t = pixel(b, p);
        f16* d = pixel(y, p);
        for (int c = 0; c < C; c += 8) vst1q_f16(d + c, vaddq_f16(vld1q_f16(s + c), vld1q_f16(t + c)));
    }
}
inline void copy(const Map& a, const Map& y, int r0, int r1) {
    for (int p = r0 * y.w; p < r1 * y.w; p++) memcpy(pixel(y, p), pixel(a, p), size_t(round_up(y.c, 8)) * kSize);
}
inline void up2(const Map& a, const Map& y, int r0, int r1) {
    for (int r = r0; r < r1; r++)
        for (int x = 0; x < a.w; x++)
            for (int c = 0; c < y.c; c += 8) {
                const V v = vld1q_f16(at(a, r / 2, x) + c);
                vst1q_f16(at(y, r, 2 * x) + c, v);
                vst1q_f16(at(y, r, 2 * x + 1) + c, v);
            }
}
// Channels of a hold the 2 x 2 output pixels one after the other, each rounded up to 8 channels.
inline void shuffle2(const Map& a, const Map& y, int r0, int r1) {
    for (int r = r0; r < r1; r++)
        for (int x = 0; x < y.w; x++)
            for (int c = 0; c < y.c; c += 8) vst1q_f16(at(y, r, x) + c, vld1q_f16(at(a, r / 2, x / 2) + (r % 2 * 2 + x % 2) * round_up(y.c, 8) + c));
}
inline void avgpool2(const Map& a, const Map& y, int r0, int r1) {
    const int C = round_up(y.c, 8);
    for (int r = r0; r < r1; r++) {
        const f16 *p = at(a, r, 0), *q = at(a, r + 1, 0);
        f16* d = at(y, r, 0);
        for (int x = 0; x < y.w; x++, p += a.cs, q += a.cs, d += y.cs)
            for (int c = 0; c < C; c += 8) {
                const V left = vaddq_f16(vld1q_f16(p + c), vld1q_f16(q + c)), right = vaddq_f16(vld1q_f16(p + a.cs + c), vld1q_f16(q + a.cs + c));
                vst1q_f16(d + c, vmulq_n_f16(vaddq_f16(left, right), f16(0.25)));
            }
    }
}
// Mean, then maximum, of the channels of a over tiles of 4 x 4 pixels, smaller at the right and the lower edge.
inline void tilepool4(const Map& a, const Map& y, int r0, int r1, int x0 = 0, int x1 = 1 << 30) {
    const int C = y.c / 2;
    for (int r = r0; r < r1; r++)
        for (int x = x0; x < std::min(x1, y.w); x++) {
            const int h = std::min(4, a.h - 4 * r), w = std::min(4, a.w - 4 * x);
            for (int c = 0; c < C; c += 8) {
                V sum = vdupq_n_f16(0), top = vdupq_n_f16(-65504);
                for (int j = 0; j < h; j++) {
                    const f16* p = at(a, 4 * r + j, 4 * x) + c;
                    for (int i = 0; i < w; i++, p += a.cs) { const V v = vld1q_f16(p); sum = vaddq_f16(sum, v), top = vmaxq_f16(top, v); }
                }
                vst1q_f16(at(y, r, x) + c, vmulq_n_f16(sum, f16(1.f / float(h * w))));
                vst1q_f16(at(y, r, x) + C + c, top);
            }
        }
}
inline void maxpool5(const Map& a, const Map& y, int r0, int r1) {  // columns first, then rows
    const int C = round_up(y.c, 8);
    f16* const t = scratch(size_t(a.w + 4) * C) + 2 * C;    // two pixels more on both sides
    auto largest = [C](const f16* const* p, f16* d) {
        for (int c = 0; c < C; c += 8) {
            const V v = vmaxq_f16(vld1q_f16(p[0] + c), vld1q_f16(p[1] + c)), w = vmaxq_f16(vld1q_f16(p[2] + c), vld1q_f16(p[3] + c));
            vst1q_f16(d + c, vmaxq_f16(vmaxq_f16(v, w), vld1q_f16(p[4] + c)));
        }
    };
    for (int x : {-2, -1, a.w, a.w + 1}) std::fill_n(t + ptrdiff_t(x) * C, C, f16(-65504));
    for (int r = r0; r < r1; r++) {
        const f16* p[5];
        for (int j = 0; j < 5; j++) p[j] = at(a, std::clamp(r - 2 + j, 0, a.h - 1), 0);
        for (int x = 0; x < a.w; x++) { largest(p, t + ptrdiff_t(x) * C); for (auto& q : p) q += a.cs; }
        for (int j = 0; j < 5; j++) p[j] = t + ptrdiff_t(j - 2) * C;
        for (int x = 0; x < a.w; x++) { largest(p, at(y, r, x)); for (auto& q : p) q += C; }
    }
}
// 2 x 2 pixels, zeros beyond the right and the lower edge.
inline void maxpool2(const Map& a, const Map& y, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const bool last = r + 1 == a.h;
        const f16 *p = a.row(r), *q = last ? p : a.row(r + 1);
        f16* d = y.row(r);
        for (int c = 0; c < y.c; c += 8) {
            const V zero = vdupq_n_f16(0), least = last ? zero : vdupq_n_f16(-65504);
            auto column = [&](int x) { const ptrdiff_t i = ptrdiff_t(x) * a.cs + c; return vmaxq_f16(vmaxq_f16(vld1q_f16(p + i), vld1q_f16(q + i)), least); };
            V left = column(0);
            for (int x = 0; x < y.w; x++) {
                const V right = x + 1 < a.w ? column(x + 1) : zero;
                vst1q_f16(d + ptrdiff_t(x) * y.cs + c, vmaxq_f16(left, right));
                left = right;
            }
        }
    }
}
// 3 x 3 pixels with stride 2. Neighbours share a column: its maximum is carried along the row.
inline void maxpool3(const Map& a, const Map& y, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const f16 *p = a.row(std::max(0, 2 * r - 1)), *q = a.row(2 * r), *s = a.row(std::min(a.h - 1, 2 * r + 1));
        f16* d = y.row(r);
        for (int c = 0; c < y.c; c += 8) {
            auto column = [&](int x) {
                const ptrdiff_t i = ptrdiff_t(x) * a.cs + c;
                return vmaxq_f16(vmaxq_f16(vld1q_f16(p + i), vld1q_f16(q + i)), vld1q_f16(s + i));
            };
            V left = column(0);
            for (int x = 0; x < y.w; x++) {
                const V right = column(std::min(a.w - 1, 2 * x + 1));
                vst1q_f16(d + ptrdiff_t(x) * y.cs + c, vmaxq_f16(vmaxq_f16(left, column(2 * x)), right));
                left = right;
            }
        }
    }
}

using Depthwise = void(const f16* const* rows, const f16* w, f16* out, size_t step_bytes, size_t out_step_bytes, size_t n, const size_t* row_step_bytes, f16 floor);
extern "C" Depthwise rpy_dw3s1, rpy_dw3s1_silu, rpy_dw3s1_relu, rpy_dw3s2, rpy_dw3s2_silu, rpy_dw3s2_relu, rpy_dw5s1, rpy_dw5s1_silu, rpy_dw5s1_relu, rpy_dw5s2, rpy_dw5s2_silu, rpy_dw5s2_relu;

// k x k, k = 3 or 5, stride s = 1 or 2, padding k / 2. Weights: per 8 channels, k * k taps and the bias, 8 values each. Only the columns [x0, x1).
// Next to the left and the right edge, and in narrow maps everywhere, the inputs are copied to a strip with zeros around it.
constexpr int kNarrow = 32;
inline void depthwise(const Map& x, const Map& y, int k, int s, const f16* w, Act act, int r0, int r1, int x0, int x1) {
    static constexpr Depthwise* kernel[2][2][3] = {{{rpy_dw3s1, rpy_dw3s1_silu, rpy_dw3s1_relu}, {rpy_dw3s2, rpy_dw3s2_silu, rpy_dw3s2_relu}},
                                                   {{rpy_dw5s1, rpy_dw5s1_silu, rpy_dw5s1_relu}, {rpy_dw5s2, rpy_dw5s2_silu, rpy_dw5s2_relu}}};
    Depthwise* const row = kernel[k == 5][s - 1][act];
    const int pad = k / 2, first = r0 * s - pad, rows = (r1 - r0 - 1) * s + k;  // of the input
    const size_t step = size_t(x.cs) * kSize, out_step = size_t(y.cs) * kSize;
    // Columns that see only pixels inside: [in0, in1). A narrow map goes through one strip as a whole.
    int in0 = std::clamp((pad + s - 1) / s, x0, x1), in1 = std::clamp((x.w - k + pad) / s + 1, in0, x1);
    if (x.w <= kNarrow) in0 = in1 = x1;
    f16* const strip = scratch(size_t(rows) * size_t(kNarrow + k) * 8);
    auto inside = [&](int c, int r, int a, int b) {
        const f16* p[5];
        size_t steps[5];
        for (int j = 0; j < k; j++) {
            const int i = r * s - pad + j;
            const bool in = i >= 0 && i < x.h;
            p[j] = in ? at(x, i, a * s - pad) + c : kZeros, steps[j] = in ? step : 0;
        }
        row(p, w + c * (k * k + 1), at(y, r, a) + c, step, out_step, size_t(b - a), steps, act.floor);
    };
    for (int c = 0; c < y.c; c += 8) {  // along the rows, so that the weights stay in registers
        const f16* const v = w + c * (k * k + 1);
        auto edge = [&](int a, int b) {
            if (a >= b) return;
            const int left = a * s - pad, n = (b - a - 1) * s + k;
            for (int j = 0; j < rows; j++) {
                f16* d = strip + size_t(j) * size_t(n) * 8;
                const int r = first + j;
                const f16* const p = r >= 0 && r < x.h ? x.row(r) + c : nullptr;
                for (int i = left; i < left + n; i++, d += 8) vst1q_f16(d, p && i >= 0 && i < x.w ? vld1q_f16(p + size_t(i) * size_t(x.cs)) : vdupq_n_f16(0));
            }
            const size_t steps[5] = {8 * kSize, 8 * kSize, 8 * kSize, 8 * kSize, 8 * kSize};
            for (int r = r0; r < r1; r++) {
                const f16* p[5];
                for (int j = 0; j < k; j++) p[j] = strip + size_t((r - r0) * s + j) * size_t(n) * 8;
                row(p, v, at(y, r, a) + c, 8 * kSize, out_step, size_t(b - a), steps, act.floor);
            }
        };
        edge(x0, in0);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        for (int r = r0; r < r1 && in0 < in1; r++) inside(c, r, in0, in1);
#endif
        edge(in1, x1);
    }
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC     // a few pixels of all channels: those of a whole row are a power of two apart and push each other out of the first cache
    for (int r = r0; r < r1; r++) for (int a = in0; a < in1; a += 8) for (int c = 0; c < y.c; c += 8) inside(c, r, a, std::min(in1, a + 8));
#endif
}
inline void depthwise(const Map& x, const Map& y, int k, int s, const f16* w, Act act, int r0, int r1) { depthwise(x, y, k, s, w, act, r0, r1, 0, y.w); }

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
// Mean of every channel over the whole map.
inline void mean(const Map& x, const Map& y) {
    const float32x4_t share = vdupq_n_f32(1 / float(x.h * x.w));
    for (int c = 0; c < y.c; c += 8) {
        float32x4_t low = vdupq_n_f32(0), high = low;       // fp16 would lose a part of long sums
        for (int r = 0; r < x.h; r++) {
            const f16* p = x.row(r) + c;
            for (int i = 0; i < x.w; i++, p += x.cs) { const V v = vld1q_f16(p); low = vaddq_f32(low, vcvt_f32_f16(vget_low_f16(v))), high = vaddq_f32(high, vcvt_high_f32_f16(v)); }
        }
        vst1q_f16(y.p + c, vcvt_high_f16_f32(vcvt_f16_f32(vmulq_f32(low, share)), vmulq_f32(high, share)));
    }
}

// ---- attention in 8 bits ----
// out(i) = sum over j of softmax_j(query_i . key_j * scale) value_j. A token is a pixel with, per head, kd channels of its query, kd
// of its key and dv of its value. Keys and values are prepared once for all stripes of queries, one block of memory per head.
struct Keys {
    int tokens;                 // rounded up
    float &scale;               // of the quantized keys
    float *unit, *low;          // per channel of the values: value = low + unit * q
    char *k, *v;                // packed as weights of 8-bit convolutions: tokens are the outputs of k and the inputs of v
    Keys(f16* p, int n, int kd, int dv) : tokens(round_up(n, 16)), scale(*reinterpret_cast<float*>(p)), unit(&scale + 16), low(unit + dv),
        k(reinterpret_cast<char*>(low + dv)), v(k + size_t(tokens) * (12 + kd)) {}
    static int size(int n, int kd, int dv) { return round_up(32 + 4 * dv + (round_up(n, 16) * (12 + kd) + dv * (12 + round_up(n, 16))) / 2, 32); }  // in fp16 numbers
};

// k, v: kd and dv channels of the first of n tokens, which are ks and vs elements apart. centred: what all keys have in common is taken away
// before their scale is chosen. It adds the same to all scores of a query, which changes nothing behind the softmax.
inline void prepare_keys(const f16* k, size_t ks, const f16* v, size_t vs, int n, f16* to, int kd, int dv, bool centred = false) {
    const int all = kd + dv;
    const Keys keys(to, n, kd, dv);
    const int N = keys.tokens;
    f16* const scales = scratch(size_t(2 * all) + size_t(N) * all / 2);
    V top = vdupq_n_f16(0);
    for (int c = 0; c < kd; c += 8) {
        V lo = vld1q_f16(k + c), hi = lo;
        for (int j = 1; j < n; j++) { const V u = vld1q_f16(k + size_t(j) * ks + c); lo = vminq_f16(lo, u), hi = vmaxq_f16(hi, u); }
        const V half = vdupq_n_f16(0.5), middle = centred ? vaddq_f16(vmulq_f16(lo, half), vmulq_f16(hi, half)) : vdupq_n_f16(0);
        top = vmaxq_f16(top, vmaxq_f16(vsubq_f16(hi, middle), vsubq_f16(middle, lo)));
        vst1q_f16(scales + 2 * c, middle);
    }
    keys.scale = float(127 - centred) / std::max(float(vmaxvq_f16(top)), 0.004f);
    for (int c = 0; c < kd; c++) scales[c / 8 * 16 + c % 8] = f16(1536 - std::nearbyint(float(scales[c / 8 * 16 + c % 8]) * keys.scale)), scales[c / 8 * 16 + 8 + c % 8] = f16(keys.scale);
    for (int c = 0; c < dv; c += 8) {
        V lo = vdupq_n_f16(0), hi = lo;
        const f16* p = v + c;
        for (int j = 0; j < n; j++, p += vs) { const V u = vld1q_f16(p); lo = vminq_f16(lo, u), hi = vmaxq_f16(hi, u); }
        for (int i = 0; i < 8; i++) {
            const float a = float(lo[i]), inv = float(f16(255 / std::max(float(hi[i]) - a, 0.02f))), z = std::round(-128 - a * inv);
            scales[2 * (kd + c) + i] = f16(1536 + z), scales[2 * (kd + c) + 8 + i] = f16(inv);
            keys.unit[c + i] = 1 / inv, keys.low[c + i] = -(z + 128) / inv;
        }
    }
    uint8_t* const q = reinterpret_cast<uint8_t*>(scales + 2 * all);
    rpy_quantize(k, reinterpret_cast<int8_t*>(q), size_t(n), size_t(kd / 8), (ks - size_t(kd)) * 2, scales, size_t(dv));
    rpy_quantize(v, reinterpret_cast<int8_t*>(q) + kd, size_t(n), size_t(dv / 8), (vs - size_t(dv)) * 2, scales + 2 * kd, size_t(kd));
    memset(q + size_t(n) * all, 0, size_t(N - n) * all);
    // [16 tokens][4 channels]
    for (int g = 0; g < N; g += 16) {
        char* d = keys.k + size_t(g) * (12 + kd);
        memset(d, 0, 64);           // the sums start with 0
        d += 12 * 16;
        for (int c = 0; c < kd; c += 16, d += 256)
            for (int j = 0; j < 4; j++) {
                uint32x4_t r[4];
                for (int i = 0; i < 4; i++) r[i] = vreinterpretq_u32_u8(c + 16 <= kd ? vld1q_u8(q + size_t(g + 4 * j + i) * all + c) : vcombine_u8(vld1_u8(q + size_t(g + 4 * j + i) * all + c), vdup_n_u8(0)));
                const uint32x4x2_t a = vzipq_u32(r[0], r[2]), b = vzipq_u32(r[1], r[3]), e = vzipq_u32(a.val[0], b.val[0]), f = vzipq_u32(a.val[1], b.val[1]);
                const uint32x4_t out[4] = {e.val[0], e.val[1], f.val[0], f.val[1]};
                for (int i = 0; i < (c + 16 <= kd ? 4 : 2); i++) vst1q_u32(reinterpret_cast<uint32_t*>(d + 64 * i + 16 * j), out[i]);
            }
    }
    // [16 channels][4 tokens]
    dot_groups(N, dv, keys.v, [&](int c, bool eight, const char* p) {
        uint8_t* d = reinterpret_cast<uint8_t*>(const_cast<char*>(p));
        const int m = eight ? 8 : 16;
        memset(d, 0, size_t(m) * 4);
        d += 12 * m;
        const uint8x16_t sign = vdupq_n_u8(128);
        for (int j = 0; j < N; j += 4, d += 4 * m) {
            uint8x16_t r[4];
            for (int i = 0; i < 4; i++) { const uint8_t* s = q + size_t(j + i) * all + kd + c; r[i] = veorq_u8(eight ? vcombine_u8(vld1_u8(s), vdup_n_u8(0)) : vld1q_u8(s), sign); }
            const uint8x16x2_t a = vzipq_u8(r[0], r[2]), b = vzipq_u8(r[1], r[3]), e = vzipq_u8(a.val[0], b.val[0]), f = vzipq_u8(a.val[1], b.val[1]);
            vst1q_u8_x2(d, e);
            if (!eight) vst1q_u8_x2(d + 32, f);
        }
    });
}
inline void prepare_keys(const Map& x, f16* to, int kd, int dv, int h) {
    const f16* const k = x.p + h * (2 * kd + dv) + kd;
    prepare_keys(k, size_t(x.cs), k + kd, size_t(x.cs), x.w * x.h, to, kd, dv);
}

// p = 255 exp((s - largest s) unit) of n sums, n a multiple of 16, where exp(-unit 2^shift) = 2^(-1/16). Returns the sum of p.
// rest: the sum of all that is rounded to 0, times 512.
inline uint32_t softmax(const int32_t* s, uint8_t* p, int n, int shift, uint32_t* rest = nullptr) {
    alignas(16) static const uint8_t power[16] = {255, 244, 234, 224, 214, 205, 197, 188, 180, 173, 165, 158, 152, 145, 139, 133};   // 255 * 2^(-i / 16)
    int32x4_t top[4];
    for (int i = 0; i < 4; i++) top[i] = vld1q_s32(s + 4 * i);
    for (int j = 16; j < n; j += 16) for (int i = 0; i < 4; i++) top[i] = vmaxq_s32(top[i], vld1q_s32(s + j + 4 * i));
    const int32x4_t most = vdupq_n_s32(vmaxvq_s32(vmaxq_s32(vmaxq_s32(top[0], top[1]), vmaxq_s32(top[2], top[3]))) + (shift > 0 ? 1 << (shift - 1) : 0)), by = vdupq_n_s32(-shift);
    // 512 * 255 * 2^(-i / 16) for i from 144 on, the mean of 4 neighbours. Numbers below 144 have to find 0 there, after the subtraction they wrap.
    alignas(16) static const uint8_t faint[32] = {239, 201, 169, 142, 120, 101, 85, 71, 60, 50, 42, 36, 30, 25, 21, 18,
        15, 13, 11, 9, 7, 6, 5, 4, 4, 3, 3, 2, 0, 0, 0, 0};
    const uint8x16_t table = vld1q_u8(power);
    const uint8x16x2_t faints = {{vld1q_u8(faint), vld1q_u8(faint + 16)}};
    uint32x4_t sum = vdupq_n_u32(0), small = sum;
    for (int j = 0; j < n; j += 16) {
        uint32x4_t d[4];                // distances in sixteenths of an octave
        for (int i = 0; i < 4; i++) d[i] = vminq_u32(vshlq_u32(vreinterpretq_u32_s32(vsubq_s32(most, vld1q_s32(s + j + 4 * i))), by), vdupq_n_u32(255));
        const uint16x8_t a = vuzp1q_u16(vreinterpretq_u16_u32(d[0]), vreinterpretq_u16_u32(d[1])), b = vuzp1q_u16(vreinterpretq_u16_u32(d[2]), vreinterpretq_u16_u32(d[3]));
        const uint8x16_t e = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        const uint8x16_t v = vrshlq_u8(vqtbl1q_u8(table, vandq_u8(e, vdupq_n_u8(15))), vnegq_s8(vreinterpretq_s8_u8(vshrq_n_u8(e, 4))));
        vst1q_u8(p + j, v);
        sum = vdotq_u32(sum, v, vdupq_n_u8(1));
        if (rest) small = vdotq_u32(small, vqtbl2q_u8(faints, vshrq_n_u8(vsubq_u8(e, vdupq_n_u8(144)), 2)), vdupq_n_u8(1));
    }
    if (rest) *rest = vaddvq_u32(small);
    return vaddvq_u32(sum);
}

inline void attention(const Map& x, const Map& prepared, const Map& y, int heads, int kd, float scale, int r0, int r1) {
    constexpr int M = 8;                // queries at once
    const int n = x.w * x.h, dv = y.c / heads, n1 = r1 * y.w;
    const int N = round_up(n, 16);
    int32_t* const s = reinterpret_cast<int32_t*>(scratch(size_t(M) * (2 * N + N / 2 + 32 + kd / 2) + 2 * kd));
    int32_t* const sums = s + M * N;
    uint8_t* const p = reinterpret_cast<uint8_t*>(sums + M * 16);
    int8_t* const q = reinterpret_cast<int8_t*>(p + M * N);
    f16* const scales = reinterpret_cast<f16*>(q + M * kd);
    const double sixteenths = scale * 16 * 1.4426950408889634;
    for (int h = 0; h < heads; h++) {
        const Keys keys(prepared.row(h), n, kd, dv);
        for (int i = r0 * y.w; i < n1; i += M) {
            const int T = std::min(M, n1 - i);
            const f16* const a = x.p + size_t(i) * x.cs + h * (2 * kd + dv);
            V top = vdupq_n_f16(0);
            for (int t = 0; t < T; t++) for (int c = 0; c < kd; c += 8) top = vmaxq_f16(top, vabsq_f16(vld1q_f16(a + size_t(t) * x.cs + c)));
            // the largest scale up to 127 / top that makes a step of the softmax a power of two
            const int shift = std::min(20, int(std::floor(std::log2(double(127 / std::max(float(vmaxvq_f16(top)), 0.004f)) * keys.scale / sixteenths))));
            const f16 inv = f16(std::ldexp(sixteenths, shift) / keys.scale);
            for (int c = 0; c < kd; c++) scales[c / 8 * 16 + c % 8] = f16(1536), scales[c / 8 * 16 + 8 + c % 8] = inv;
            rpy_quantize(a, q, size_t(T), size_t(kd / 8), size_t(x.cs - kd) * 2, scales);
            const DotShape of_keys{1, size_t(kd / 8), size_t(kd), size_t(N) * 4, 0};
            for (int g = 0; g < N; g += 16) dot_pixels(SUMS, false, of_keys, &q, keys.k + size_t(g) * (12 + kd), s + g, T);
            float share[M];
            for (int t = 0; t < T; t++) {
                for (int j = n; j < N; j++) s[t * N + j] = -(1 << 30);
                share[t] = 1 / float(softmax(s + t * N, p + t * N, N, shift));
            }
            dot_groups(N, dv, keys.v, [&](int c, bool eight, const char* w) {
                const int8_t* const in = reinterpret_cast<const int8_t*>(p);
                dot_pixels(UNSIGNED_SUMS, eight, {1, size_t(N / 8), size_t(N), eight ? size_t(32) : size_t(64), 0}, &in, w, sums, T);
                for (int t = 0, m = eight ? 8 : 16; t < T; t++)
                    for (int k = 0; k < m; k += 8) {
                        auto four = [&](int f) { return vfmaq_f32(vld1q_f32(keys.low + c + f), vcvtq_f32_s32(vld1q_s32(sums + t * m + f)), vmulq_n_f32(vld1q_f32(keys.unit + c + f), share[t])); };
                        vst1q_f16(y.p + size_t(i + t) * y.cs + h * dv + c + k, vcvt_high_f16_f32(vcvt_f16_f32(four(k)), four(k + 4)));
                    }
            });
        }
    }
}
#else
inline void mean(const Map& x, const Map& y) {
    const V share = vdupq_n_f16(1 / float(x.h * x.w));
    for (int c = 0; c < y.c; c += 8) {
        V sum = vdupq_n_f16(0);
        for (int r = 0; r < x.h; r++) {
            const f16* p = x.row(r) + c;
            for (int i = 0; i < x.w; i++, p += x.cs) sum = vaddq_f16(sum, vld1q_f16(p));
        }
        vst1q_f16(y.p + c, vmulq_f16(sum, share));
    }
}

// ---- attention ----
// out(i) = sum over j of softmax_j(query_i . key_j * scale) value_j. A token is a pixel with, per head, kd channels of its query, kd of its key and dv of its
// value. Both products are 1 x 1 convolutions: tokens are the outputs of the keys and the inputs of the values, which are packed as weights without biases.
struct Keys {
    static int size(int n, int kd, int dv) { const int N = round_up(n, 16); return round_up(N * (kd + 1) + dv * (N + 1), 32); }
};
inline void prepare_keys(const Map& x, f16* to, int kd, int dv, int h) {
    const int n = x.w * x.h, N = round_up(n, 16);
    const f16* const k = x.p + h * (2 * kd + dv) + kd;
    for (int g = 0; g < N; g += 16) {
        for (int j = 0; j < 16; j++) *to++ = 0;
        for (int c = 0; c < kd; c++) for (int j = g; j < g + 16; j++) *to++ = j < n ? k[size_t(j) * size_t(x.cs) + size_t(c)] : 0;
    }
    for (int o = 0, m; o < dv; o += m) {
        m = dv - o <= 8 ? 8 : 16;
        for (int j = 0; j < m; j++) *to++ = 0;
        for (int j = 0; j < N; j++, to += m) if (j < n) memcpy(to, k + size_t(j) * size_t(x.cs) + kd + o, size_t(m) * kSize); else std::fill_n(to, m, 0.f);
    }
}
// Of the first n of N numbers times scale, N a multiple of 8; the others become 0.
inline void softmax(f16* s, int n, int N, float scale) {
    std::fill(s + n, s + N, -INFINITY);
    V top = vdupq_n_f16(-INFINITY), sum = vdupq_n_f16(0);
    const V by = vdupq_n_f16(scale);
    for (int j = 0; j < N; j += 8) top = vmaxq_f16(top, vld1q_f16(s + j));
    const V most = vdupq_n_f16(vmaxvq_f16(top));
    for (int j = 0; j < N; j += 8) { const V e = exp_of(vmulq_f16(vsubq_f16(vld1q_f16(s + j), most), by)); sum = vaddq_f16(sum, e), vst1q_f16(s + j, e); }
    const V share = vdupq_n_f16(1 / vaddvq_f16(sum));
    for (int j = 0; j < N; j += 8) vst1q_f16(s + j, vmulq_f16(vld1q_f16(s + j), share));
    std::fill(s + n, s + N, 0.f);
}
inline void attention(const Map& x, const Map& prepared, const Map& y, int heads, int kd, float scale, int r0, int r1) {
    const int n = x.w * x.h, N = round_up(n, 16), dv = y.c / heads, n1 = r1 * y.w;
    f16* const s = scratch(size_t(kRun) * size_t(N));
    for (int h = 0; h < heads; h++) {
        const f16 *const keys = prepared.row(h), *const values = keys + size_t(N) * size_t(kd + 1);
        for (int i = r0 * y.w; i < n1; i += kRun) {
            const int T = std::min(kRun, n1 - i);
            const f16* rows[kRun];
            for (int t = 0; t < T; t++) rows[t] = pixel(x, i + t) + h * (2 * kd + dv);
            for (int g = 0; g < N; g += 16) gemm_fn(0, false, T)(rows, 1, size_t(kd / 8), keys + size_t(g) * size_t(kd + 1), s + g, size_t(N) * kSize, 0);
            for (int t = 0; t < T; t++) rows[t] = s + size_t(t) * size_t(N), softmax(s + size_t(t) * size_t(N), n, N, scale);
            for (int o = 0, m; o < dv; o += m) {
                m = dv - o <= 8 ? 8 : 16;
                gemm_fn(0, m == 8, T)(rows, 1, size_t(N / 8), values + size_t(o) * size_t(N + 1), pixel(y, i) + h * dv + o, size_t(y.cs) * kSize, 0);
            }
        }
    }
}
#endif
}  // namespace rpy
