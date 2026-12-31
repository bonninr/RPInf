// Layers of transformer networks. A map of tokens has one token per row and a width of 1; where a network attends within
// windows, their tokens come one window after the other, so that a window is a range of rows. Each function computes the
// output pixels [p0, p1), counted in raster order.
#pragma once
#include "layers.h"
#ifndef __aarch64__
#include "x86_floats.h"
#endif

namespace rpy {
// Half of a V, and the same in fp32: without fp16 there is no difference.
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
using Four = float16x4_t;
inline Four load4(const f16* p) { return vld1_f16(p); }
inline void store4(f16* p, Four v) { vst1_f16(p, v); }
inline float32x4_t wide(Four v) { return vcvt_f32_f16(v); }
inline Four narrow(float32x4_t v) { return vcvt_f16_f32(v); }
inline V both(Four l, Four h) { return vcombine_f16(l, h); }
inline Four low4(V v) { return vget_low_f16(v); }
inline Four high4(V v) { return vget_high_f16(v); }
template <int L> V add_lane(V sum, V v, Four by) { return vfmaq_lane_f16(sum, v, by, L); }
inline float16x4x2_t load_pairs(const f16* p) { return vld2_f16(p); }
inline void store_quads(f16* p, Four a, Four b, Four c, Four d) { vst4_f16(p, (float16x4x4_t{{a, b, c, d}})); }
#else
using Four = float32x4_t;
inline Four load4(const f16* p) { return vld1q_f32(p); }
inline void store4(f16* p, Four v) { vst1q_f32(p, v); }
inline float32x4_t wide(Four v) { return v; }
inline Four narrow(float32x4_t v) { return v; }
inline float32x4x2_t load_pairs(const f16* p) { return vld2q_f32(p); }
#ifdef __AVX2__
inline V both(Four l, Four h) { return _mm256_set_m128(h, l); }
inline Four low4(V v) { return _mm256_castps256_ps128(v); }
inline Four high4(V v) { return _mm256_extractf128_ps(v, 1); }
#else
inline V both(Four l, Four h) { return {l, h}; }
inline Four low4(V v) { return v.l; }
inline Four high4(V v) { return v.h; }
#endif
#ifdef __aarch64__
template <int L> V add_lane(V sum, V v, Four by) { return {vfmaq_laneq_f32(sum.l, v.l, by, L), vfmaq_laneq_f32(sum.h, v.h, by, L)}; }
inline void store_quads(f16* p, Four a, Four b, Four c, Four d) { vst4q_f32(p, (float32x4x4_t{{a, b, c, d}})); }
#else
template <int L> V add_lane(V sum, V v, Four by) { const Four w = _mm_shuffle_ps(by, by, L * 0x55); return vfmaq_f16(sum, v, both(w, w)); }
inline void store_quads(f16* p, Four a, Four b, Four c, Four d) { Four v[4] = {a, b, c, d}; turn(v); for (int i = 0; i < 4; i++) store4(p + 4 * i, v[i]); }
#endif
#endif
constexpr int kTokens = 64;             // at most so many go through a product at once: each group of weights is read once for all of them

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
// x * Phi(x) = max(x, 0) - r(|x|) like Silu, with other quadratics: at most 0.0013 off up to 8, where rounding the exact value costs 0.001.
struct Gelu {
    uint8x16x2_t c[3];
    V one; uint8x16_t index;
    Gelu() : one(vdupq_n_f16(1)), index(vld1q_u8(rpy_silu_constants + 112)) {
        static const uint16_t k[3][16] = {
            {0x010a, 0x1af0, 0x2631, 0x2cff, 0x32d1, 0x3654, 0x367c, 0x3439, 0x2d00, 0x1cdf, 0x05d9, 0, 0, 0, 0, 0},
            {0x37fc, 0x3796, 0x3647, 0x33f7, 0xa1a9, 0xb431, 0xb46a, 0xb13a, 0xa931, 0x9818, 0x820c, 0, 0, 0, 0, 0},
            {0xb644, 0xb585, 0xb439, 0xb163, 0xa97e, 0x2991, 0x2a26, 0x268c, 0x1d67, 0x0ae2, 0, 0, 0, 0, 0, 0}};
        for (int i = 0; i < 3; i++) {
            const uint8x16_t a = vreinterpretq_u8_u16(vld1q_u16(k[i])), b = vreinterpretq_u8_u16(vld1q_u16(k[i] + 8));
            c[i] = {{vuzp1q_u8(a, b), vuzp2q_u8(a, b)}};
        }
    }
    V operator()(V x) const {
        const V a = vabsq_f16(x);
        const uint8x16_t t = vreinterpretq_u8_f16(vaddq_f16(a, one)), i = vaddq_u8(vtrn2q_u8(t, t), index);
        auto at = [&](int j) { return vreinterpretq_f16_u8(vqtbl2q_u8(c[j], i)); };
        return vsubq_f16(vmaxq_f16(x, vdupq_n_f16(0)), vfmaq_f16(at(0), vfmaq_f16(at(1), at(2), a), a));
    }
};
#endif
template <class F> inline void each(f16* p, size_t n, const F& f) { for (size_t i = 0; i < n; i += 8) vst1q_f16(p + i, f(vld1q_f16(p + i))); }
inline void activate(int act, f16* p, size_t n) {       // n: a multiple of 8
    if (act == SILU) each(p, n, Silu());
    if (act == RELU) each(p, n, [](V x) { return vmaxq_f16(x, vdupq_n_f16(0)); });
    if (act == GELU) each(p, n, Gelu());
}

// y = (x - mean) / deviation * g + h over the c channels of a pixel, a multiple of 8. w: g, h, then epsilon as f32.
// Squares are summed in fp32: values reach 1000.
inline void normalize(const f16* x, f16* y, int c, const f16* w) {
    float32x4_t sum[2] = {vdupq_n_f32(0), vdupq_n_f32(0)}, squares[2] = {sum[0], sum[0]};
    for (int i = 0; i < c; i += 8) {
        const float32x4_t a = wide(load4(x + i)), b = wide(load4(x + i + 4));
        sum[0] = vaddq_f32(sum[0], a), sum[1] = vaddq_f32(sum[1], b);
        squares[0] = vfmaq_f32(squares[0], a, a), squares[1] = vfmaq_f32(squares[1], b, b);
    }
    float epsilon;
    memcpy(&epsilon, w + 2 * c, 4);
    const float mean = vaddvq_f32(vaddq_f32(sum[0], sum[1])) / float(c), var = vaddvq_f32(vaddq_f32(squares[0], squares[1])) / float(c) - mean * mean;
    const V m = vdupq_n_f16(f16(mean)), by = vdupq_n_f16(f16(1 / std::sqrt(std::max(var, 0.f) + epsilon)));
    for (int i = 0; i < c; i += 8) vst1q_f16(y + i, vfmaq_f16(vld1q_f16(w + c + i), vmulq_f16(vsubq_f16(vld1q_f16(x + i), m), by), vld1q_f16(w + i)));
}
inline size_t norm_size(int c) { return size_t(2 * c + 32); }
inline void norm(const Map& x, const Map& y, const f16* w, int act, int p0, int p1) {
    for (int p = p0; p < p1; p++) normalize(pixel(x, p), pixel(y, p), y.c, w), activate(act, pixel(y, p), size_t(y.c));
}

// ---- products with weights ----
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
// k inputs, a multiple of 8, n outputs. In 8 bits: scales for rpy_quantize, then the groups of dot_groups; in fp16 per group of 16
// outputs (8 when that covers the rest) [biases] [k] [outputs]. The first product of a Feed in 8 bits knows the scales of the second one.
struct Product {
    int k, n;
    bool dot;
    const f16* w;
    bool straight() const { return dot && n % 16 == 0; }    // only groups of 16 outputs in 8 bits
    const char* group(int o) const { return reinterpret_cast<const char*>(w + 2 * k) + size_t(o) * size_t(12 + k); }
    size_t size() const { return dot ? 2 * size_t(k) + size_t(round_up(n, 8)) * size_t(12 + k) / 2 : size_t(k + 1) * size_t(round_up(n, 8)); }
};
extern "C" void rpy_dot_t4x16_l(const int8_t* const* runs, const DotShape* shape, const void* w, void* out, size_t blocks, size_t next);
extern "C" void rpy_dot_finish16_gelu_8_low(const f16* halves, const f16* scales, void* out, size_t step_bytes, size_t blocks, f16 floor);
// A group of 16 outputs of k inputs for tokens that are k bytes apart. to: the outputs as finish leaves them, size bytes per token, step bytes apart.
inline void dot_tokens(int k, const int8_t* q, const char* w, int tokens, DotFinish finish, char* to, size_t step, size_t size, f16* halves) {
    const DotShape s{1, size_t(k / 8), size_t(k), 64, 0};
    const f16* const scales = reinterpret_cast<const f16*>(w + 64);
    const size_t blocks = size_t(tokens / 4), rest = size_t(tokens % 4);
    if (blocks) rpy_dot_t4x16_l(&q, &s, w, halves, blocks, dot_group(k, 16)), finish(halves, scales, to, step, blocks, 0);
    if (!rest) return;
    q += blocks * 4 * size_t(k), to += blocks * 4 * step;
    rpy_dot_table[2 * (HALVES + 1)][rest - 1](&q, &s, w, halves, 1, nullptr);
    alignas(16) char last[4 * 32];
    finish(halves, scales, last, size, 1, 0);
    for (size_t t = 0; t < rest; t++) memcpy(to + t * step, last + t * size, size);
}
inline size_t product_scratch(int) { return size_t(kTokens) * 16 * 4 + 256; }
// in: the inputs of the tokens (at most kTokens), step elements apart, quantized with the scales at the beginning of the weights if the
// product is one of 8 bits. Calls done(o, m, part) for each group of m outputs from o on; part has them for all tokens, m per token.
template <class F> inline void multiply(const Product& p, const void* in, size_t step, int tokens, f16* buf, F&& done) {
    const int O = round_up(p.n, 8);
    f16* const part = buf + size_t(kTokens) * 32 + 128;
    if (p.dot) {
        const DotShape s{1, size_t(p.k / 8), step, 0, 0};
        const int8_t* const q = static_cast<const int8_t*>(in);
        dot_groups(p.k, O, reinterpret_cast<const char*>(p.w + 2 * p.k), [&](int o, bool eight, const char* w) {
            const int m = eight ? 8 : 16;
            if (eight) dot_outputs(HALVES, eight, s, &q, w, Map{part, m, tokens, 1, m}, false, true, 0, 0, tokens, buf);
            else dot_tokens(p.k, q, w, tokens, rpy_dot_finish_table[0][0], reinterpret_cast<char*>(part), 32, 32, buf);
            done(o, m, part);
        });
        return;
    }
    const f16 *w = p.w, *rows[kTokens];
    for (int t = 0; t < tokens; t++) rows[t] = static_cast<const f16*>(in) + size_t(t) * step;
    for (int o = 0, m; o < O; o += m, w += size_t(p.k + 1) * m) {
        m = O - o <= 8 ? 8 : 16;
        for (int t = 0; t < tokens; t += kRun) gemm_fn(0, m == 8, std::min(kRun, tokens - t))(rows + t, 1, size_t(p.k / 8), w, part + t * m, size_t(m) * kSize, 0);
        done(o, m, part);
    }
}
// The inputs of some tokens in 8 bits. Steps from one token to the next in elements.
inline void quantize(const f16* x, size_t step, int8_t* q, size_t to_step, int tokens, size_t k, const f16* scales) { rpy_quantize(x, q, size_t(tokens), k / 8, (step - k) * 2, scales, to_step - k); }
#elif defined __aarch64__
// Without fp16: in 8 bits scales for rpy_to_bytes, then groups as conv_bytes has them; in floats as above.
struct Product {
    int k, n;
    bool dot;
    const f16* w;
    size_t size() const { return dot ? 2 * size_t(k) + bytes_size(k, round_up(n, 8)) : size_t(k + 1) * size_t(round_up(n, 8)); }
};
inline size_t product_scratch(int) { return size_t(kTokens) * 16; }
template <class F> inline void multiply(const Product& p, const void* in, size_t step, int tokens, f16* part, F&& done) {
    const int O = round_up(p.n, 8);
    const f16* w = p.w + (p.dot ? 2 * p.k : 0);
    const void* rows[kTokens];
    for (int t = 0; t < tokens; t++) rows[t] = p.dot ? static_cast<const void*>(static_cast<const int8_t*>(in) + size_t(t) * step) : static_cast<const f16*>(in) + size_t(t) * step;
    const int8_t* const* const bytes = reinterpret_cast<const int8_t* const*>(rows);
    const f16* const* const floats = reinterpret_cast<const f16* const*>(rows);
    for (int o = 0, m; o < O; o += m, w += p.dot ? bytes_size(p.k, m) : size_t(p.k + 1) * size_t(m)) {
        m = O - o <= 8 ? 8 : 16;
        for (int t = 0, T; t < tokens; t += T) {
            T = std::min(p.dot ? kBytesRun : kRun, tokens - t);
            if (p.dot) rpy_bytes_table[NONE][m == 8][T - 1](bytes + t, 1, size_t(p.k), w, part + t * m, size_t(m) * kSize, 0, nullptr);
            else gemm_fn(0, m == 8, T)(floats + t, 1, size_t(p.k / 8), w, part + t * m, size_t(m) * kSize, 0);
        }
        done(o, m, part);
    }
}
inline void quantize(const f16* x, size_t step, int8_t* q, size_t to_step, int tokens, size_t k, const f16* scales) {
    if (to_step == k) return rpy_to_bytes(x, q, size_t(tokens), k / 8, step, scales);
    for (int t = 0; t < tokens; t++) rpy_to_bytes(x + size_t(t) * step, q + size_t(t) * to_step, 1, k / 8, 0, scales);
}
#else
// x86: products of 16-bit integers as in conv_pairs, also for files with 8-bit weights. Every few tokens have a scale of their own.
struct Product {
    int k, n;
    bool dot;               // never
    const f16* w;
    size_t size() const { return pairs_size(k, round_up(n, 8)); }
};
inline size_t product_scratch(int k) { return size_t(kTokens) * size_t(16 + k / 2) + 64; }
template <class F> inline void multiply(const Product& p, const void* in, size_t step, int tokens, f16* part, F&& done) {
    int16_t* const q = reinterpret_cast<int16_t*>(part + size_t(kTokens) * 16);
    const int16_t* rows[kTokens];
    float unit[kTokens];
    for (int t = 0, T; t < tokens; t += T) {
        T = std::min(kPairRun, tokens - t);
        const f16* const from = static_cast<const f16*>(in) + size_t(t) * step;
        const float top = std::max(rpy_largest(from, size_t(T), size_t(p.k / 8), step), 1e-20f);
        rpy_to_pairs(from, q + size_t(t) * size_t(p.k), size_t(T), size_t(p.k / 8), step, kInput / top), unit[t] = top / kInput;
        for (int i = t; i < t + T; i++) rows[i] = q + size_t(i) * size_t(p.k);
    }
    const f16* w = p.w;
    for (int o = 0, m, O = round_up(p.n, 8); o < O; o += m, w += pairs_size(p.k, m)) {
        m = O - o <= 8 ? 8 : 16;
        for (int t = 0, T; t < tokens; t += T) T = std::min(kPairRun, tokens - t), rpy_pairs_table[NONE * 2 + (m == 8)][T - 1](rows + t, 1, size_t(p.k / 8), w, part + t * m, size_t(m) * kSize, 0, unit[t]);
        done(o, m, part);
    }
}
inline void quantize(const f16*, size_t, int8_t*, size_t, int, size_t, const f16*) {}
#endif
// Stores a part of the outputs of a product: y = part, or y = x + part * scale.
inline void put(const f16* part, int tokens, int o, int m, const Map& y, int p, const Map* x, const f16* scale) {
    for (int t = 0; t < tokens; t++)
        for (int j = 0; j < m; j += 8) {
            const V v = vld1q_f16(part + t * m + j);
            vst1q_f16(pixel(y, p + t) + o + j, x ? vfmaq_f16(vld1q_f16(pixel(*x, p + t) + o + j), v, vld1q_f16(scale + o + j)) : v);
        }
}
// The inputs of a product: norm(x + plus), in 8 bits if the product wants them so. Sets step.
inline const void* inputs(const Product& a, const Map& x, const Map* plus, const f16* norm, int p, int tokens, f16* buf, size_t& step) {
    const f16* in = pixel(x, p);
    const size_t K = size_t(a.k);
    int8_t* const q = reinterpret_cast<int8_t*>(buf + (a.dot && (plus || norm) ? 1 : size_t(kTokens)) * K);
    step = size_t(x.cs);
    if (plus || norm) {
        for (int t = 0; t < tokens; t++) {
            const f16* from = in + size_t(t) * step;
            f16* const to = buf + (a.dot ? 0 : size_t(t) * K);  // 8 bits: the next step follows at once, only its results fill the cache
            if (plus) {
                const f16* const add = pixel(*plus, p + t);
                for (size_t c = 0; c < K; c += 8) vst1q_f16(to + c, vaddq_f16(vld1q_f16(from + c), vld1q_f16(add + c)));
                from = to;
            }
            if (norm) normalize(from, to, a.k, norm);
            if (a.dot) quantize(to, K, q + size_t(t) * K, K, 1, K, a.w);
        }
        in = buf, step = K;
        if (a.dot) return q;
    }
    if (!a.dot) return in;
    quantize(in, step, q, K, tokens, K, a.w);
    step = K;
    return q;
}
inline size_t inputs_scratch(int k) { return size_t(kTokens) * size_t(k) * 3 / 2 + 64; }

// y = act(W norm(x + plus) + b), or y = residual + scale * that. norm, plus and residual may be null.
struct Linear { Product a; const f16 *norm, *scale; int act; };
inline size_t linear_scratch(const Linear& l) { return product_scratch(l.a.k) + inputs_scratch(l.a.k); }
inline void linear(const Map& x, const Map* plus, const Map* residual, const Map& y, const Linear& l, int p0, int p1, f16* buf) {
    for (int p = p0, n; p < p1; p += n) {
        n = std::min(kTokens, p1 - p);
        size_t step;
        const void* const in = inputs(l.a, x, plus, l.norm, p, n, buf + product_scratch(l.a.k), step);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        if (l.a.straight() && l.act != GELU && !residual) {
            for (int o = 0; o < l.a.n; o += 16)
                dot_tokens(l.a.k, static_cast<const int8_t*>(in), l.a.group(o), n, rpy_dot_finish_table[finish_kind(l.act, false, true)][0], reinterpret_cast<char*>(pixel(y, p) + o), size_t(y.cs) * 2, 32, buf);
            continue;
        }
#endif
        multiply(l.a, in, step, n, buf, [&](int o, int m, f16* part) { activate(l.act, part, size_t(n) * m), put(part, n, o, m, y, p, residual, l.scale); });
    }
}

// y = x + scale * (B act(A norm(x) + a) + b): the map in the middle, 4 times as wide as the others, never leaves the cache of its core.
struct Feed { Product a, b; const f16 *norm, *scale; int act; };
inline size_t feed_scratch(const Feed& f) { return product_scratch(std::max(f.a.k, f.b.k)) + inputs_scratch(f.a.k) + size_t(kTokens) * size_t(f.b.k) + 64; }
inline void feed(const Map& x, const Map& y, const Feed& f, int p0, int p1, f16* buf) {
    f16 *const first = buf + product_scratch(std::max(f.a.k, f.b.k)), *const mid = first + inputs_scratch(f.a.k);
    const size_t M = size_t(f.b.k);
    for (int p = p0, n; p < p1; p += n) {
        n = std::min(kTokens, p1 - p);
        size_t step;
        const void* const in = inputs(f.a, x, nullptr, f.norm, p, n, first, step);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        if (f.a.straight() && f.b.dot && f.act != NONE)     // the groups know the scales of the next product
            for (int o = 0; o < f.a.n; o += 16)
                dot_tokens(f.a.k, static_cast<const int8_t*>(in), f.a.group(o), n, f.act == GELU ? rpy_dot_finish16_gelu_8_low : rpy_dot_finish_table[finish_kind(f.act, true, true)][0], reinterpret_cast<char*>(mid) + o, M, 16, buf);
        else
#endif
        multiply(f.a, in, step, n, buf, [&](int o, int m, f16* part) {
            activate(f.act, part, size_t(n) * m);
            if (f.b.dot) return quantize(part, size_t(m), reinterpret_cast<int8_t*>(mid) + o, M, n, size_t(m), f.b.w + 2 * o);
            for (int t = 0; t < n; t++) memcpy(mid + size_t(t) * M + o, part + t * m, size_t(m) * kSize);
        });
        multiply(f.b, mid, M, n, buf, [&](int o, int m, f16* part) { put(part, n, o, m, y, p, &x, f.scale); });
    }
}

// ---- attention in fp16, without it in fp32 ----
// y(i) = sum over j of softmax_j(q(i) . k(j) * scale) v(j), i and j in the same window of n tokens, for every head with its share of the
// channels. Keys and values are packed as weights of products once for all stripes of queries: tokens are the outputs of the first
// product and the inputs of the second one. One row per window and head.
inline int packed_size(int n, int kd, int dv) { return round_up(n, 16) * kd + round_up(n, 8) * dv; }

inline void transpose8(const f16* p, size_t step, f16* d, size_t to) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    using W = float32x4_t; using D = float64x2_t;
    V r[8], a[8]; D b[8];
    for (size_t i = 0; i < 8; i++) r[i] = vld1q_f16(p + i * step);
    for (int i = 0; i < 8; i += 2) a[i] = vtrn1q_f16(r[i], r[i + 1]), a[i + 1] = vtrn2q_f16(r[i], r[i + 1]);
    for (int i = 0; i < 8; i += 4)
        for (int j = 0; j < 2; j++) {
            const W u = vreinterpretq_f32_f16(a[i + j]), v = vreinterpretq_f32_f16(a[i + 2 + j]);
            b[i + j] = vreinterpretq_f64_f32(vtrn1q_f32(u, v)), b[i + 2 + j] = vreinterpretq_f64_f32(vtrn2q_f32(u, v));
        }
    for (size_t i = 0; i < 4; i++) {
        vst1q_f16(d + i * to, vreinterpretq_f16_f64(vtrn1q_f64(b[i], b[i + 4])));
        vst1q_f16(d + (i + 4) * to, vreinterpretq_f16_f64(vtrn2q_f64(b[i], b[i + 4])));
    }
#elif !defined __aarch64__
    for (size_t i = 0; i < 8; i += 4) for (size_t j = 0; j < 8; j += 4) {       // 4 x 4 at a time
        Four r[4];
        for (size_t t = 0; t < 4; t++) r[t] = load4(p + (i + t) * step + j);
        turn(r);
        for (size_t t = 0; t < 4; t++) store4(d + (j + t) * to + i, r[t]);
    }
#else
    for (size_t i = 0; i < 8; i += 4) for (size_t j = 0; j < 8; j += 4) {
        float32x4_t r[4], a[4];
        for (size_t t = 0; t < 4; t++) r[t] = vld1q_f32(p + (i + t) * step + j);
        for (int t = 0; t < 4; t += 2) a[t] = vtrn1q_f32(r[t], r[t + 1]), a[t + 1] = vtrn2q_f32(r[t], r[t + 1]);
        for (size_t t = 0; t < 2; t++) {
            const float64x2_t u = vreinterpretq_f64_f32(a[t]), v = vreinterpretq_f64_f32(a[t + 2]);
            vst1q_f32(d + (j + t) * to + i, vreinterpretq_f32_f64(vtrn1q_f64(u, v))), vst1q_f32(d + (j + t + 2) * to + i, vreinterpretq_f32_f64(vtrn2q_f64(u, v)));
        }
    }
#endif
}

// kd a multiple of 8, dv of 16.
inline void pack_head(const Map& k, const Map& v, f16* to, int first, int n, int kd, int dv, int h, float scale) {
    const int N = round_up(n, 16), M = round_up(n, 8);
    for (int g = 0; g < N; g += 16)
        for (int half = 0; half < 16; half += 8)
            for (int c = 0; c < kd; c += 8) {
                f16 last[64] = {};
                const f16* p = pixel(k, first + g + half) + h * kd + c;
                size_t step = size_t(k.cs);
                if (g + half + 8 > n) {                                     // tokens behind the last one are zeros
                    for (int j = g + half; j < n; j++) memcpy(last + (j - g - half) * 8, pixel(k, first + j) + h * kd + c, 8 * kSize);
                    p = last, step = 8;
                }
                f16* const d = to + g * kd + c * 16 + half;
                transpose8(p, step, d, 16);
                for (int i = 0; i < 8; i++) vst1q_f16(d + i * 16, vmulq_n_f16(vld1q_f16(d + i * 16), f16(scale)));
            }
    f16* d = to + N * kd;
    for (int o = 0; o < dv; o += 16)
        for (int j = 0; j < M; j++, d += 16) if (j < n) memcpy(d, pixel(v, first + j) + h * dv + o, 16 * kSize); else memset(d, 0, 16 * kSize);
}

// s = exp(s - largest) of n numbers in a row of N, a multiple of 16; the others become 0. Returns the sum. In fp16 below e^-9 it gives 0.
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
inline float softmax(f16* s, int n, int N) {
    for (int j = n; j < N; j++) s[j] = -30000;
    V top = vld1q_f16(s);
    for (int j = 8; j < N; j += 8) top = vmaxq_f16(top, vld1q_f16(s + j));
    top = vdupq_n_f16(vmaxvq_f16(top));
    const V whole = vdupq_n_f16(1536);              // numbers near it are 1 apart: adding it rounds
    float32x4_t sum = vdupq_n_f32(0);
    for (int j = 0; j < N; j += 8) {
        const V x = vsubq_f16(vld1q_f16(s + j), top), z = vmulq_n_f16(x, f16(1.442695)), k = vaddq_f16(z, whole), f = vsubq_f16(z, vsubq_f16(k, whole));
        const V p = vfmaq_f16(vdupq_n_f16(1), vfmaq_f16(vdupq_n_f16(f16(0.693147)), vfmaq_n_f16(vdupq_n_f16(f16(0.2402265)), f, f16(0.0555)), f), f);
        const uint16x8_t e = vaddq_u16(vreinterpretq_u16_f16(p), vshlq_n_u16(vreinterpretq_u16_f16(k), 10));
        const V y = vreinterpretq_f16_u16(vandq_u16(e, vcgtq_f16(x, vdupq_n_f16(-9))));
        vst1q_f16(s + j, y);
        sum = vaddq_f32(sum, vaddq_f32(vcvt_f32_f16(vget_low_f16(y)), vcvt_high_f32_f16(y)));
    }
    return vaddvq_f32(sum);
}

#elif !defined __aarch64__
inline float softmax(f16* s, int n, int N) {
    for (int j = n; j < N; j++) s[j] = -1e30f;              // e^-87, less than nothing next to the largest one
    V top = vld1q_f16(s), sum = vdupq_n_f16(0);
    for (int j = 8; j < N; j += 8) top = vmaxq_f16(top, vld1q_f16(s + j));
    top = vdupq_n_f16(vmaxvq_f16(top));
    for (int j = 0; j < N; j += 8) { const Exp e = short_exp(vsubq_f16(top, vld1q_f16(s + j))); const V y = vmulq_f16(e.power, e.rest); vst1q_f16(s + j, y), sum = vaddq_f16(sum, y); }
    return vaddvq_f16(sum);
}
#else
inline float softmax(f16* s, int n, int N) {
    for (int j = n; j < N; j++) s[j] = -1e30f;              // e^-87, less than nothing next to the largest one
    float32x4_t top = vld1q_f32(s), sum = vdupq_n_f32(0);
    for (int j = 4; j < N; j += 4) top = vmaxq_f32(top, vld1q_f32(s + j));
    top = vdupq_n_f32(vmaxvq_f32(top));
    for (int j = 0; j < N; j += 4) {
        const Power e = short_exp(vsubq_f32(top, vld1q_f32(s + j)));
        const float32x4_t y = vmulq_f32(e.two, e.rest);
        vst1q_f32(s + j, y), sum = vaddq_f32(sum, y);
    }
    return vaddvq_f32(sum);
}
#endif

inline size_t attend_scratch(int n) { return size_t(8 * round_up(n, 16) + 64); }
inline void attend(const Map& q, const Map& packed, const Map& y, int heads, int n, int p0, int p1, f16* s) {
    const int kd = q.c / heads, dv = y.c / heads, N = round_up(n, 16), M = round_up(n, 8);
    for (int h = 0; h < heads; h++)
        for (int p = p0, T; p < p1; p += T) {
            T = std::min({kRun, p1 - p, n - p % n});
            const f16* const keys = packed.row(p / n * heads + h);
            const f16* rows[8];
            for (int t = 0; t < T; t++) rows[t] = pixel(q, p + t) + h * kd;
            for (int g = 0; g < N; g += 16) gemm_fn(2, false, T)(rows, 1, size_t(kd / 8), keys + g * kd, s + g, size_t(N) * kSize, 0);
            float share[8];
            for (int t = 0; t < T; t++) share[t] = 1 / softmax(s + t * N, n, N), rows[t] = s + t * N;
            f16* const out = pixel(y, p) + h * dv;
            for (int o = 0; o < dv; o += 16) gemm_fn(2, false, T)(rows, 1, size_t(M / 8), keys + N * kd + o * M, out + o, size_t(y.cs) * kSize, 0);
            for (int t = 0; t < T; t++) each(out + size_t(t) * y.cs, size_t(dv), [by = vdupq_n_f16(f16(share[t]))](V x) { return vmulq_f16(x, by); });
        }
}

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
// ---- attention in 8 bits ----
// The same with the products of attention() in layers.h: keys and values are quantized with scales from their largest values, every query with
// one of its own. Shares of a softmax that are rounded to 0 count together as the mean of all values: over hundreds of tokens they add up, and
// leaving them out was the largest error of these layers. pack_head_dot() puts the means, quantized like the values, behind what prepare_keys() leaves.
inline int packed_dot_size(int n, int kd, int dv) { return Keys::size(n, kd, dv) + 2 * dv; }
inline const float* means(const Keys& k, int dv) { return reinterpret_cast<const float*>(k.v + size_t(dv) * size_t(12 + k.tokens)); }
inline void pack_head_dot(const f16* k, size_t ks, const f16* v, size_t vs, int n, f16* to, int kd, int dv) {
    prepare_keys(k, ks, v, vs, n, to, kd, dv, true);
    const Keys keys(to, n, kd, dv);
    float* const mean = const_cast<float*>(means(keys, dv));
    for (int c = 0; c < dv; c += 16) {
        const uint8_t* d = reinterpret_cast<const uint8_t*>(keys.v) + size_t(c) * size_t(12 + keys.tokens) + 12 * 16;
        uint32x4_t sum[4] = {};
        for (int j = 0; j < keys.tokens; j += 4, d += 64) for (int i = 0; i < 4; i++) sum[i] = vdotq_u32(sum[i], vld1q_u8(d + 16 * i), vdupq_n_u8(1));
        for (int i = 0; i < 4; i++) vst1q_f32(mean + c + 4 * i, vmulq_n_f32(vcvtq_f32_u32(vsubq_u32(sum[i], vdupq_n_u32(uint32_t(128 * (keys.tokens - n))))), 1 / float(n)));   // rows behind the last are 128
    }
}
constexpr int kQueries = 16;                // at once: their sums fit into the L1 cache, the keys are read from L2 once for all of them
inline size_t attend_dot_scratch(int n, int kd) { return size_t(kQueries * (5 * round_up(n, 16) / 2 + 32 + kd / 2) + 2 * kd + 64); }
inline void attend_dot(const Map& q, const Map& packed, const Map& y, int heads, int n, float scale, int p0, int p1, f16* buf) {
    constexpr int M = kQueries;
    const int kd = q.c / heads, dv = y.c / heads, N = round_up(n, 16);
    int32_t *const s = reinterpret_cast<int32_t*>(buf), *const sums = s + M * N;
    uint8_t* const share = reinterpret_cast<uint8_t*>(sums + M * 16);
    int8_t* const bytes = reinterpret_cast<int8_t*>(share + M * N);
    f16* const scales = reinterpret_cast<f16*>(bytes + M * kd);
    const float sixteenths = scale * 16 * 1.442695f;
    for (int c = 0; c < kd; c += 8) vst1q_f16(scales + 2 * c, vdupq_n_f16(1536));
    for (int h = 0; h < heads; h++)
        for (int p = p0, T; p < p1; p += T) {
            T = std::min({M, p1 - p, n - p % n});
            const Keys keys(packed.row(p / n * heads + h), n, kd, dv);
            int shift[M];
            for (int t = 0; t < T; t++) {
                const f16* const from = pixel(q, p + t) + h * kd;
                V top = vabsq_f16(vld1q_f16(from));
                for (int c = 8; c < kd; c += 8) top = vmaxq_f16(top, vabsq_f16(vld1q_f16(from + c)));
                // the largest scale up to 127 / top that makes a step of the softmax a power of two
                const float most = 127 * keys.scale / (std::max(float(vmaxvq_f16(top)), 0.004f) * sixteenths);
                uint32_t bits;
                memcpy(&bits, &most, 4);
                shift[t] = std::clamp(int(bits >> 23) - 127, 0, 20);
                const V inv = vdupq_n_f16(f16(float(1 << shift[t]) * sixteenths / keys.scale));
                for (int c = 0; c < kd; c += 8) vst1q_f16(scales + 2 * c + 8, inv);
                rpy_quantize(from, bytes + t * kd, 1, size_t(kd / 8), 0, scales);
            }
            const int8_t* in = bytes;
            for (int g = 0; g < N; g += 16) dot_pixels(SUMS, false, {1, size_t(kd / 8), size_t(kd), size_t(N) * 4, 0}, &in, keys.k + size_t(g) * size_t(12 + kd), s + g, T);
            const float* const mean = means(keys, dv);
            float by[M], rest[M];
            for (int t = 0; t < T; t++) {
                for (int j = n; j < N; j++) s[t * N + j] = -(1 << 30);
                uint32_t small;
                const uint32_t sum = softmax(s + t * N, share + t * N, N, shift[t], &small);
                rest[t] = float(small) / 512, by[t] = 1 / (float(sum) + rest[t]);
            }
            in = reinterpret_cast<const int8_t*>(share);
            for (int c = 0; c < dv; c += 16) {
                dot_pixels(UNSIGNED_SUMS, false, {1, size_t(N / 8), size_t(N), 64, 0}, &in, keys.v + size_t(c) * size_t(12 + N), sums, T);
                for (int t = 0; t < T; t++)
                    for (int k = 0; k < 16; k += 8) {
                        auto four = [&](int f) { 
                            const float32x4_t v = vfmaq_n_f32(vcvtq_f32_u32(vreinterpretq_u32_s32(vld1q_s32(sums + t * 16 + f))), vld1q_f32(mean + c + f), rest[t]);
                            return vfmaq_f32(vld1q_f32(keys.low + c + f), v, vmulq_n_f32(vld1q_f32(keys.unit + c + f), by[t]));
                        };
                        vst1q_f16(pixel(y, p + t) + h * dv + c + k, vcvt_high_f16_f32(vcvt_f16_f32(four(k)), four(k + 4)));
                    }
            }
        }
}
#else       // in floats, also in networks with 8-bit products
inline int packed_dot_size(int n, int kd, int dv) { return packed_size(n, kd, dv); }
#endif

// ---- the way in and out of the windows ----
// The picture is a grid of patches, cut into side x side windows. A window begins with a token of its own, the class token.
struct Windows {
    int side, grid;                                         // windows and patches along one side of the picture
    int span() const { return grid / side; }
    int tokens() const { return span() * span() + 1; }      // per window
    // The first token of row y of the grid in the window column wx.
    int token(int y, int wx) const { return (y / span() * side + wx) * tokens() + 1 + y % span() * span(); }
};
// y = x + table, tokens in the order of their windows; class tokens are the table alone. x: the grid.
inline void windows(const Map& x, const Map& y, const f16* table, const Windows& g, int p0, int p1) {
    const int n = g.tokens(), s = g.span();
    for (int p = p0; p < p1; p++) {
        const f16* const t = table + size_t(p) * y.c;
        if (p % n == 0) { memcpy(pixel(y, p), t, size_t(y.c) * kSize); continue; }
        const int w = p / n, i = p % n - 1;
        const f16* const from = at(x, w / g.side * s + i / s, w % g.side * s + i % s);
        for (int c = 0; c < y.c; c += 8) vst1q_f16(pixel(y, p) + c, vaddq_f16(vld1q_f16(from + c), vld1q_f16(t + c)));
    }
}
// Rows [r0, r1) of the grid from the tokens, normalized.
inline void unwindow(const Map& x, const Map& y, const f16* norm, const Windows& g, int r0, int r1) {
    for (int r = r0; r < r1; r++) for (int i = 0; i < g.grid; i++) normalize(pixel(x, g.token(r, i / g.span()) + i % g.span()), at(y, r, i), y.c, norm);
}

// ---- queries ----
// Boxes are 4 floats, centre and size as fractions of the picture, in the place of 8 channels.
inline float* box(const Map& m, int p) { return reinterpret_cast<float*>(pixel(m, p)); }

// The y.h pixels of n maps with the largest class logit, the best first: their features and, in the channels behind, their boxes from a table for
// all maps, one after the other. Pixels with boxes of no width are never better than others.
inline void topk(const Map* classes, const Map* features, int n, const Map& y, const float* boxes) {
    struct Best { float logit; int number, map, pixel; };   // the largest logit, its sign changed; the number counts all pixels
    thread_local std::vector<Best> best;
    best.clear();
    for (int m = 0, number = 0; m < n; m++) {
        const Map& x = classes[m];
        const int whole = x.c / 8 * 8;
        for (int p = 0; p < x.w * x.h; p++, number++) {
            const f16* const v = pixel(x, p);
            V top = vdupq_n_f16(-65504);
            for (int c = 0; c < whole; c += 8) top = vmaxq_f16(top, vld1q_f16(v + c));
            float t = float(vmaxvq_f16(top));
            for (int c = whole; c < x.c; c++) t = std::max(t, float(v[c]));
            best.push_back({boxes[4 * number + 2] > 0 ? -t : 1e9f, number, m, p});
        }
    }
    std::partial_sort(best.begin(), best.begin() + y.h, best.end(), [](const Best& a, const Best& b) { return a.logit != b.logit ? a.logit < b.logit : a.number < b.number; });
    for (int i = 0; i < y.h; i++) {
        const Best& q = best[size_t(i)];
        memcpy(pixel(y, i), pixel(features[q.map], q.pixel), size_t(features[q.map].c) * kSize);
        memcpy(pixel(y, i) + features[q.map].c, boxes + 4 * q.number, 16);
    }
}

// Moves boxes x by d: the centre by a share of the size, the size by a factor e^d; then the same with a table, if there is one.
inline void move_boxes(const Map& d, const Map& x, const Map& y, const float* table, int p0, int p1) {
    auto move = [](const float* b, const float* by, float* to) { for (int i = 0; i < 2; i++) to[i] = by[i] * b[2 + i] + b[i], to[2 + i] = std::exp(by[2 + i]) * b[2 + i]; };
    for (int p = p0; p < p1; p++) {
        const f16* const v = pixel(d, p);
        const float by[4] = {v[0], v[1], v[2], v[3]};
        float b[4];
        move(box(x, p), by, b);
        if (table) { float c[4]; move(b, table + 4 * p, c), memcpy(b, c, 16); }
        memcpy(box(y, p), b, 16);
    }
}

// The same for each number b of the boxes: 1 / (1 + e^-(d + log(b / (1 - b)))).
inline void shift_boxes(const Map& d, const Map& x, const Map& y, int p0, int p1) {
    for (int p = p0; p < p1; p++)
        for (int i = 0; i < 4; i++) {
            const float b = std::clamp(box(x, p)[i], 1e-5f, 1 - 1e-5f), e = b * std::exp(float(pixel(d, p)[i]));
            box(y, p)[i] = e < 1e30f ? e / (1 - b + e) : 1;
        }
}
// The boxes in fp16, for a product; zeros behind.
inline void numbers(const Map& boxes, const Map& y, int p0, int p1) {
    for (int p = p0; p < p1; p++) vst1q_f16(pixel(y, p), both(narrow(vld1q_f32(box(boxes, p))), narrow(vdupq_n_f32(0))));
}

inline float32x4_t sin4(float32x4_t x) {                    // at most 1e-5 off for the angles in use
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 0.318309886f)), r = vfmsq_n_f32(vfmsq_n_f32(x, n, 3.140625f), n, 9.67653590e-4f), s = vmulq_f32(r, r);
    float32x4_t p = vdupq_n_f32(2.6083159e-6f);
    for (float c : {-1.9810690e-4f, 8.3330256e-3f, -0.16666657f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, s);
    return vreinterpretq_f32_s32(veorq_s32(vreinterpretq_s32_f32(vmulq_f32(p, r)), vshlq_n_s32(vcvtq_s32_f32(n), 31)));
}
// Sines and cosines, taking turns, of y, x, width and height of each box times the c / 4 factors of a table.
inline void position(const Map& boxes, const Map& y, const float* table, int p0, int p1) {
    const int n = y.c / 4;
    const float quarter[4] = {0, 1.57079633f, 0, 1.57079633f};
    for (int p = p0; p < p1; p++)
        for (int j = 0; j < 4; j++) {
            const float v = box(boxes, p)[j < 2 ? 1 - j : j];
            for (int i = 0; i < n; i += 4) store4(pixel(y, p) + j * n + i, narrow(sin4(vfmaq_n_f32(vld1q_f32(quarter), vld1q_f32(table + i), v))));
        }
}

inline float32x4_t exp4(float32x4_t x) {                    // relative error below 3e-7; 0 below -87
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(vminq_f32(x, vdupq_n_f32(88)), 1.44269504f)), r = vfmsq_n_f32(vfmsq_n_f32(vminq_f32(x, vdupq_n_f32(88)), n, 0.693145752f), n, 1.42860677e-6f);
    float32x4_t p = vdupq_n_f32(1.3981999e-3f);
    for (float c : {8.3943509e-3f, 4.1666470e-2f, 0.16666577f, 0.5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    const uint32x4_t e = vaddq_u32(vreinterpretq_u32_f32(p), vreinterpretq_u32_s32(vshlq_n_s32(vcvtq_s32_f32(n), 23)));     // wraps below -87
    return vreinterpretq_f32_u32(vandq_u32(e, vcgtq_f32(x, vdupq_n_f32(-87))));
}

// Deformable attention: every head reads the maps of values at a few points around the centre of the box and adds them with weights from a
// softmax. how: per head and point the offset x, y in halves of the box divided by the number of points, then per head the weights.
struct Levels { Map map[4]; int points[4], n; };            // a head looks at so many points on each map
inline float shares(const f16* x, int n, float* s);
inline void sample(const Map& how, const Levels& values, const Map& boxes, const Map& y, int heads, int points, int p0, int p1) {
    using F = float32x4_t;
    const int D = y.c / heads;
    const float half = 0.5f / float(points);
    float share[68];
    f16 moves[136], by[272];                                // of 4 pixels around each point: how much they count
    int32_t from[272];                                      // and where they lie in the map
    // Pixels a and a + 1 around a position on an axis of n pixels. Those outside the map are zero.
    auto axis = [](F at, int n, int32x4_t* place, F* weight) {
        const int32x4_t a = vcvtmq_s32_f32(at), last = vdupq_n_s32(n - 1), zero = vdupq_n_s32(0);
        const F f = vsubq_f32(at, vcvtq_f32_s32(a)), w[2] = {vsubq_f32(vdupq_n_f32(1), f), f};
        for (int i = 0; i < 2; i++) {
            const int32x4_t x = vaddq_s32(a, vdupq_n_s32(i));
            place[i] = vminq_s32(vmaxq_s32(x, zero), last);
            weight[i] = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(w[i]), vceqq_s32(place[i], x)));
        }
    };
    for (int p = p0; p < p1; p++) {
        const f16* const v = pixel(how, p);
        const float* const b = box(boxes, p);
        for (int h = 0; h < heads; h++) {
            memcpy(moves, v + 2 * h * points, size_t(points) * 2 * kSize);
            const float unit = 1 / shares(v + (2 * heads + h) * points, points, share);
            for (int level = 0, first = 0; level < values.n; first += values.points[level++]) {
                const Map& m = values.map[level];
                for (int i = first; i < first + values.points[level]; i += 4) {
                    const auto d = load_pairs(moves + 2 * i);
                    auto position = [&](int k, int n) {
                        const F at = vfmaq_n_f32(vdupq_n_f32(b[k]), wide(d.val[k]), half * b[2 + k]);
                        return vminq_f32(vmaxq_f32(vfmaq_n_f32(vdupq_n_f32(-0.5f), at, float(n)), vdupq_n_f32(-2)), vdupq_n_f32(float(n) + 1));
                    };
                    int32x4_t px[2], py[2];
                    F wx[2], wy[2];
                    axis(position(0, m.w), m.w, px, wx), axis(position(1, m.h), m.h, py, wy);
                    int32x4x4_t place;
                    Four weight[4];
                    for (int j = 0; j < 4; j++) {
                        place.val[j] = vmlaq_n_s32(vmulq_n_s32(py[j / 2], m.w * m.cs), px[j % 2], m.cs);
                        weight[j] = narrow(vmulq_f32(vmulq_n_f32(vld1q_f32(share + i), unit), vmulq_f32(wx[j % 2], wy[j / 2])));
                    }
                    vst4q_s32(from + 4 * i, place), store_quads(by + 4 * i, weight[0], weight[1], weight[2], weight[3]);
                }
            }
            for (int c = 0; c < D; c += 8) {
                V all[4] = {vdupq_n_f16(0), vdupq_n_f16(0), vdupq_n_f16(0), vdupq_n_f16(0)};
                for (int level = 0, i = 0, end = 0; level < values.n; level++) {
                    const f16* const map = values.map[level].p + h * D + c;
                    for (end += values.points[level]; i < end; i++) {
                        const Four w = load4(by + 4 * i);
                        all[0] = add_lane<0>(all[0], vld1q_f16(map + from[4 * i]), w), all[1] = add_lane<1>(all[1], vld1q_f16(map + from[4 * i + 1]), w);
                        all[2] = add_lane<2>(all[2], vld1q_f16(map + from[4 * i + 2]), w), all[3] = add_lane<3>(all[3], vld1q_f16(map + from[4 * i + 3]), w);
                    }
                }
                vst1q_f16(pixel(y, p) + h * D + c, vaddq_f16(vaddq_f16(all[0], all[1]), vaddq_f16(all[2], all[3])));
            }
        }
    }
}

// x: two maps side by side, a and b. y = norm(g a + h b), [g h] = 1 / (1 + e^-(W x + b)).
inline V sigmoid(V x) {
    auto half = [](float32x4_t v) { const float32x4_t e = exp4(vnegq_f32(vabsq_f32(v))), one = vdupq_n_f32(1), s = vdivq_f32(one, vaddq_f32(one, e)); return vbslq_f32(vcgtzq_f32(v), s, vmulq_f32(e, s)); };
    return both(narrow(half(wide(low4(x)))), narrow(half(wide(high4(x)))));
}
inline size_t gate_scratch(const Product& a) { return product_scratch(a.k) + inputs_scratch(a.k) + size_t(kTokens) * size_t(a.k) + 64; }
inline void gate(const Map& x, const Map& y, const Product& a, const f16* norm, int p0, int p1, f16* buf) {
    const int C = y.c;
    f16 *const first = buf + product_scratch(a.k), *const sum = first + inputs_scratch(a.k);
    for (int p = p0, n; p < p1; p += n) {
        n = std::min(kTokens, p1 - p);
        size_t step;
        const void* const in = inputs(a, x, nullptr, nullptr, p, n, first, step);
        std::fill_n(sum, size_t(n) * size_t(C), f16(0));
        multiply(a, in, step, n, buf, [&](int o, int m, const f16* part) {
            for (int t = 0; t < n; t++)
                for (int j = 0; j < m; j += 8) {
                    f16* const to = sum + size_t(t) * size_t(C) + (o + j) % C;
                    vst1q_f16(to, vfmaq_f16(vld1q_f16(to), sigmoid(vld1q_f16(part + t * m + j)), vld1q_f16(pixel(x, p + t) + o + j)));
                }
        });
        for (int t = 0; t < n; t++) normalize(sum + size_t(t) * size_t(C), pixel(y, p + t), C, norm);
    }
}

// s = exp(x - the largest one) of n logits, up to a multiple of 4. Returns the sum.
inline float shares(const f16* x, int n, float* s) {
    float top = float(x[0]);
    for (int i = 1; i < n; i++) top = std::max(top, float(x[i]));
    float32x4_t sum = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 4) {
        f16 four[4] = {-65504, -65504, -65504, -65504};     // behind the end: a share of 0
        if (n - i < 4) std::copy(x + i, x + n, four);
        const float32x4_t v = vsubq_f32(wide(load4(n - i < 4 ? four : x + i)), vdupq_n_f32(top)), e = exp4(v);
        vst1q_f32(s + i, e), sum = vaddq_f32(sum, e);
    }
    return vaddvq_f32(sum);
}
// d: for the left, top, right and lower side of a box the logits of its ways outwards, table: these ways in widths or heights of the box.
// Every side moves by the mean of the distribution.
inline void sides(const Map& d, const Map& x, const Map& y, const float* table, int p0, int p1) {
    const int n = d.c / 4;
    float s[1028];
    for (int p = p0; p < p1; p++) {
        float by[4];
        for (int j = 0; j < 4; j++) {
            const float sum = shares(pixel(d, p) + j * n, n, s);
            float mean = 0;
            for (int i = 0; i < n; i++) mean += s[i] * table[i];
            by[j] = mean / sum;
        }
        const float b[4] = {box(x, p)[0], box(x, p)[1], box(x, p)[2], box(x, p)[3]};
        for (int i = 0; i < 2; i++) box(y, p)[i] = b[i] + b[2 + i] * (by[2 + i] - by[i]) / 2, box(y, p)[2 + i] = b[2 + i] * (1 + by[i] + by[2 + i]);
    }
}
// Of 4 distributions: the k largest shares of each, the largest first, and their mean; zeros behind.
inline void quality(const Map& d, const Map& y, int k, int p0, int p1) {
    const int n = d.c / 4;
    float s[1028];
    for (int p = p0; p < p1; p++) {
        f16* to = pixel(y, p);
        std::fill_n(to, y.c, f16(0));
        for (int j = 0; j < 4; j++) {
            const float sum = shares(pixel(d, p) + j * n, n, s);
            float best[16] = {}, all = 0;
            for (int i = 0; i < n; i++) {
                if (!(s[i] > best[k - 1])) continue;
                int at = k - 1;
                for (; at > 0 && best[at - 1] < s[i]; at--) best[at] = best[at - 1];
                best[at] = s[i];
            }
            for (int i = 0; i < k; i++) all += best[i], *to++ = f16(best[i] / sum);
            *to++ = f16(all / sum / float(k));
        }
    }
}
}  // namespace rpy
