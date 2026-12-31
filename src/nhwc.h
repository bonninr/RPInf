// Convolutions on feature maps stored pixel by pixel: element (y, x, channel) is p[(y * w + x) * cs + channel].
// Micro-kernels: kernels/neon.py.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>

#include "model.h"
#include "neon.h"

namespace rpy {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
constexpr int kRun = 8, kTiles = 10;                     // pixels of a product, tiles in a batch
#else
constexpr int kRun = 6, kTiles = 12;
#endif
constexpr size_t kSize = sizeof(f16);
#ifndef RPY_DOT_TILES
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#define RPY_DOT_TILES 5
#else
#define RPY_DOT_TILES 12
#endif
#endif
struct Map {
    f16* p;
    int c, h, w, cs;
    int ring = 0;  // if set, only this many rows are kept: row y is at y % ring
    bool bytes = false;  // 8-bit values as rpy_quantize makes them, two in the place of one element; cs and p still count in elements
    f16* row(int y) const { return p + size_t(ring ? y % ring : y) * size_t(w) * size_t(cs); }
};  // cs >= c rounded up to 8; the padding channels hold finite junk

// What follows a convolution. RELU: max(x, floor); the FLOOR of a model comes here as RELU with its limit.
struct Act {
    int kind;
    f16 floor;
    Act(int k, f16 f = 0) : kind(k), floor(f) {}
    operator int() const { return kind; }
};
using GemmFn = void (*)(const f16* const* rows, size_t ks, size_t k8, const f16* w, f16* out, size_t os_bytes, f16 floor);
extern "C" const GemmFn rpy_gemm_table[14][8];  // [bias, bias + SiLU, plain, add, add + SiLU, bias + ReLU, add + ReLU] x [16 outputs, 8 outputs], [pixels - 1]
inline int gemm_kind(int act, bool add = false) { return act == RELU ? 5 + add : 3 * add + act; }
inline GemmFn gemm_fn(int kind, bool eight, int pixels) { return rpy_gemm_table[kind * 2 + eight][pixels - 1]; }

// Winograd transforms of the tiles of a row, see kernels/neon.py. Steps are in bytes.
struct WinoIn {
    const f16* rows[6];       // the third column of the first tile; the first two are in carry
    size_t column, vectors, step, tiles, tile_step;
    f16* carry;
    ptrdiff_t other;          // from the half of carry that is read first to the other one
};
struct WinoOut { size_t step; f16* y; size_t row, column; const f16* plus; size_t plus_row, plus_column, vectors, tiles; };
extern "C" void rpy_wino_start(const f16* const* pixels, f16* carry, size_t vectors);
extern "C" void rpy_wino_in(const WinoIn* s, f16* out);
using WinoOutFn = void(const f16* in, const WinoOut* s, const f16* bias, f16 floor);
extern "C" WinoOutFn rpy_wino_out, rpy_wino_out_silu, rpy_wino_out_relu, rpy_wino_out_plus, rpy_wino_out_silu_plus, rpy_wino_out_relu_plus;
using WinoMul = void(const f16* x, const f16* w, f16* y, size_t k_bytes, size_t step_bytes, size_t n);
extern "C" WinoMul* const rpy_wino_mul_table[2][kTiles];  // [16 outputs, 8 outputs][tiles - 1]

extern "C" void rpy_wino_quantize(const f16* x, int8_t* q, size_t vectors, size_t frequencies, f16* scales);
using WinoDot = void(const int8_t* x, const void* w, f16* y, size_t k_bytes, size_t step_bytes, size_t n, const f16* scales, size_t y_step_bytes);
extern "C" WinoDot* const rpy_wino_dot_table[2][RPY_DOT_TILES];  // [16 outputs, 8 outputs][tiles - 1]

alignas(64) inline const f16 kZeros[8 * 1024] = {};
inline int round_up(int a, int b) { return (a + b - 1) / b * b; }

// Pointers to the k x k pixels whose first corner is (y, x), step pointers apart; pixels outside the map read as zero.
inline void neighbours(const Map& m, int k, int y, int x, const f16** p, int step, const f16* beyond = kZeros) {
    if (y >= 0 && x >= 0 && y + k <= m.h && x + k <= m.w && (!m.ring || y % m.ring + k <= m.ring)) {
        const f16* a = m.row(y) + size_t(x) * m.cs;
        for (int r = 0; r < k; r++, a += size_t(m.w) * m.cs)
            for (int c = 0; c < k; c++, p += step) *p = a + size_t(c) * m.cs;
        return;
    }
    for (int r = y; r < y + k; r++)
        for (int c = x; c < x + k; c++, p += step) *p = r >= 0 && r < m.h && c >= 0 && c < m.w ? m.row(r) + size_t(c) * m.cs : beyond;
}

// Output pixels [n0, n1), counted in raster order, of a k x k convolution.
// Weights: per group of 16 outputs (8 when that covers the rest) [biases][k * k][c][outputs].
inline void conv_direct(const Map& x, const Map& y, int k, int s, int pad, const f16* w, Act act, int n0, int n1) {
    const int ks = k * k, K = round_up(x.c, 8), O = round_up(y.c, 8);
    const int fresh = k == 1 ? K * int(kSize) : s * s * K * int(kSize);               // input bytes first touched by one output pixel
    const int NB = std::max(kRun, std::min(128, 24576 / fresh) / kRun * kRun);  // block of pixels that stays in L1
    const f16* rows[128 * 9];
    for (int b = n0; b < n1; b += NB) {
        const int e = std::min(n1, b + NB);
        const f16** r = rows;
        for (int g = b; g < e; g += kRun) {
            const int T = std::min(kRun, e - g);
            if (k == 1 && s == 1) for (int t = 0; t < T; t++) *r++ = x.p + size_t(g + t) * x.cs;
            else {
                int oy = g / y.w, ox = g % y.w;
                for (int t = 0; t < T; t++) {
                    if (k == 3) neighbours(x, 3, oy * s - pad, ox * s - pad, r + t, T);
                    else neighbours(x, k, oy * s - pad, ox * s - pad, r + t, T);
                    if (++ox == y.w) ox = 0, oy++;
                }
                r += ks * T;
            }
        }
        const f16* wg = w;
        for (int o = 0; o < O;) {
            const bool eight = O - o <= 8;
            const int n = eight ? 8 : 16;
            r = rows;
            for (int g = b; g < e; g += kRun) {
                const int T = std::min(kRun, e - g);
                gemm_fn(gemm_kind(act), eight, T)(r, size_t(ks), size_t(K / 8), wg, y.p + size_t(g) * y.cs + o, size_t(y.cs) * kSize, act.floor);
                r += ks * T;
            }
            wg += size_t(ks * K + 1) * n;
            o += n;
        }
    }
}

// Rows [r0, r1), both even, of a 1 x 1 convolution of the concatenation of x and u upsampled by 2. The products with u are
// the same for 4 output pixels, so they are computed once: P = U u + bias, y = act(W x + P). Weights: U as above, then W without biases.
inline size_t upsample_scratch(int w, int o) { return size_t(w / 2) * round_up(o, 8) + 64; }
inline void conv_upsample(const Map& x, const Map& u, const Map& y, const f16* w, Act act, int r0, int r1, f16* buf) {
    const int K = round_up(x.c, 8), O = round_up(y.c, 8);
    const f16* wx = w + size_t(round_up(u.c, 8) + 1) * O;
    for (int r = r0; r < r1; r += 2) {
        const Map row{u.p + size_t(r / 2) * u.w * u.cs, u.c, 1, u.w, u.cs}, P{buf, y.c, 1, u.w, O};
        conv_direct(row, P, 1, 1, 0, w, NONE, 0, u.w);
        const f16* wg = wx;
        for (int o = 0, n; o < O; o += n) {
            n = O - o <= 8 ? 8 : 16;
            for (int j = r; j < r + 2; j++)
                for (int i = 0; i < y.w; i += kRun) {
                    const int T = std::min(kRun, y.w - i);
                    const f16* rows[16];
                    for (int t = 0; t < T; t++) {
                        rows[t] = x.p + (size_t(j) * x.w + i + t) * x.cs;
                        rows[T + t] = buf + size_t((i + t) / 2) * O + o;
                    }
                    gemm_fn(gemm_kind(act, true), n == 8, T)(rows, 1, size_t(K / 8), wg, y.p + (size_t(j) * y.w + i) * y.cs + o, size_t(y.cs) * kSize, act.floor);
                }
            wg += size_t(K) * n;
        }
    }
}

// Input transform of the tiles [t0, t0 + T) of tile row r: X[36][T][K], frequencies step apart. carry: 24 x K, kept from one call to the next in a
// row unless start is set, and behind it 24 x K for a tile that reaches beyond the right edge.
inline void wino_inputs(const Map& x, int r, int t0, int T, bool start, f16* X, size_t step, f16* carry) {
    const size_t K = size_t(round_up(x.c, 8)), cs = size_t(x.cs);
    const f16* row[6];
    bool outside = false;                                    // pixels outside the map read as zero
    for (int i = 0; i < 6; i++) {
        const int j = 4 * r - 1 + i;
        const bool in = j >= 0 && j < x.h;
        row[i] = in ? x.row(j) : nullptr, outside |= !in;
    }
    if (start) {
        const f16* p[12];
        for (int i = 0; i < 12; i++) p[i] = row[i % 6] && 4 * t0 - 1 + i / 6 >= 0 ? row[i % 6] + size_t(4 * t0 - 1 + i / 6) * cs : kZeros;
        rpy_wino_start(p, carry + t0 % 2 * 96, K / 8);
    }
    for (int t = t0, n; t < t0 + T; t += n) {
        const int first = 4 * t + 1;                         // of the new columns
        WinoIn s{{}, cs * kSize, K / 8, step * kSize, 1, K * kSize, carry + t % 2 * 96, ptrdiff_t(kSize) * (t % 2 ? -96 : 96)};
        n = 1;
        if (first + 4 <= x.w) {
            n = std::min(t0 + T - t, (x.w - first) / 4);
            if (outside) n = std::min(n, int((std::size(kZeros) - K + cs) / (4 * cs)));
            for (int i = 0; i < 6; i++) s.rows[i] = row[i] ? row[i] + size_t(first) * cs : kZeros;
        } else {
            f16* const edge = carry + 24 * K;
            std::fill_n(edge, 24 * K, f16(0));
            for (int i = 0; i < 6; i++) {
                s.rows[i] = edge + size_t(i) * 4 * K;
                if (row[i]) for (int c = first; c < x.w; c++) memcpy(edge + size_t(i * 4 + c - first) * K, row[i] + size_t(c) * cs, K * kSize);
            }
            s.column = K * kSize;
        }
        s.tiles = size_t(n);
        rpy_wino_in(&s, X + size_t(t - t0) * K);
    }
}

// Output transform of the same tiles, Y[36][T][n], frequencies step apart: channels [g, g + n) of y = act(bias + transformed Y) + plus. edge: 32 x n.
inline void wino_outputs(const Map& y, const Map* plus, int r, int t0, int T, const f16* Y, size_t step, const f16* bias, Act act, int g, int n, f16* edge) {
    static constexpr WinoOutFn* kernel[2][3] = {{rpy_wino_out, rpy_wino_out_silu, rpy_wino_out_relu}, {rpy_wino_out_plus, rpy_wino_out_silu_plus, rpy_wino_out_relu_plus}};
    WinoOutFn* const f = kernel[plus != nullptr][act];
    const int inside = 4 * r + 4 <= y.h ? std::min(T, y.w / 4 - t0) : 0;
    auto at = [&](const Map& m, int i, int j) { return m.row(i) + size_t(j) * size_t(m.cs) + g; };
    WinoOut s{step * kSize, at(y, 4 * r, 4 * t0), size_t(y.w) * size_t(y.cs) * kSize, size_t(y.cs) * kSize, nullptr, 0, 0, size_t(n / 8), size_t(inside)};
    if (plus) s.plus = at(*plus, 4 * r, 4 * t0), s.plus_row = size_t(plus->w) * size_t(plus->cs) * kSize, s.plus_column = size_t(plus->cs) * kSize;
    if (inside > 0) f(Y, &s, bias + g, act.floor);
    for (int t = std::max(inside, 0); t < T; t++) {          // pixels beyond the edge of the map go to the buffer
        auto pixels = [&](auto&& each) { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) if (4 * r + i < y.h && 4 * (t0 + t) + j < y.w) each(4 * r + i, 4 * (t0 + t) + j, size_t((i * 4 + j) * n)); };
        f16* const add = edge + 16 * n;
        if (plus) std::fill_n(add, 16 * n, f16(0)), pixels([&](int i, int j, size_t e) { memcpy(add + e, at(*plus, i, j), size_t(n) * kSize); });
        s.y = edge, s.plus = add, s.row = s.plus_row = size_t(n) * 4 * kSize, s.column = s.plus_column = size_t(n) * kSize, s.tiles = 1;
        f(Y + t * n, &s, bias + g, act.floor);
        pixels([&](int i, int j, size_t e) { memcpy(at(y, i, j), edge + e, size_t(n) * kSize); });
    }
}

// Winograd F(4x4, 3x3): tile rows [r0, r1), plus an optional map added after the activation.
// Every group of 16 outputs (8 when that covers the rest) is finished before the next: its products and the inputs stay in the near caches,
// only weights are streamed. Weights per group: [36][c][outputs]; biases separate.
// dot: products of 8-bit integers, for at least 32 input channels: the transformed inputs are quantized with one scale per frequency and batch of
// tiles, chosen from their largest value: no calibration and nothing out of range. Weights per group: [36] of [scales] [c / 4] [outputs] [4 inputs].
// Batches of 5 tiles instead of 10 stream the weights twice as often, but leave more of them in L2: 3 % of a network faster with 4 threads.
// at: only these tiles, count of them, numbered row by row from tile row r0 on, ascending.
constexpr int kDotTiles = RPY_DOT_TILES;                    // tiles in a batch, by the kind of products
inline size_t wino_scratch(int c, bool dot) {
    const size_t K = size_t(round_up(c, 8)), most = dot ? kDotTiles : kTiles;
    return 36 * most * (K + 16) + 48 * K + 32 * 16 + (dot ? 40 + 18 * most * K : 0);
}
inline void conv_wino(const Map& x, const Map& y, const f16* w, const f16* bias, const Map* plus, Act act, int r0, int r1, f16* buf, bool dot = false, const int* at = nullptr, int count = 0) {
    const int K = round_up(x.c, 8), O = round_up(y.c, 8), tw = (y.w + 3) / 4, most = dot ? kDotTiles : kTiles;
    // The multiplication loads the start of what follows X, but does not use it.
    f16 *const Y = buf, *const X = Y + size_t(36) * most * 16, *const carry = X + size_t(36) * most * K, *const edge = carry + size_t(48) * K, *const scales = edge + 32 * 16;
    int8_t* const Q = reinterpret_cast<int8_t*>(scales + 40);
    struct Run { int r, t0, n; };                            // neighbours in a row
    auto batch = [&](const Run* runs, int T, bool start) {
        for (int i = 0, t = 0; t < T; t += runs[i++].n) wino_inputs(x, runs[i].r, runs[i].t0, runs[i].n, start, X + size_t(t) * K, size_t(T) * K, carry);
        if (dot) rpy_wino_quantize(X, Q, size_t(T * K / 8), 36, scales);
        for (int g = 0, n; g < O; g += n) {
            n = O - g <= 8 ? 8 : 16;
            if (dot) rpy_wino_dot_table[n == 8][T - 1](Q, w + size_t(36) * (K / 2 + 1) * g, Y, size_t(K), size_t(T) * K, 36, scales, size_t(T * n) * kSize);
            else rpy_wino_mul_table[n == 8][T - 1](X, w + size_t(36) * K * g, Y, size_t(K) * kSize, size_t(T) * K * kSize, 36);
            for (int i = 0, t = 0; t < T; t += runs[i++].n) wino_outputs(y, plus, runs[i].r, runs[i].t0, runs[i].n, Y + t * n, size_t(T * n), bias, act, g, n, edge);
        }
    };
    if (!at) {
        for (int r = r0, batches = (tw + most - 1) / most; r < r1; r++)
            for (int b = 0; b < batches; b++) { const Run run{r, tw * b / batches, tw * (b + 1) / batches - tw * b / batches}; batch(&run, run.n, !b); }
        return;
    }
    for (int b = 0, batches = (count + most - 1) / most; b < batches; b++) {
        Run runs[kTiles];
        int n = 0;
        const int first = count * b / batches, T = count * (b + 1) / batches - first;
        for (int i = first; i < first + T; i++)
            if (n && at[i] == at[i - 1] + 1 && at[i] % tw) runs[n - 1].n++;
            else runs[n++] = {r0 + at[i] / tw, at[i] % tw, 1};
        batch(runs, T, true);
        }
}
inline const int8_t* bytes(const f16* p) { return reinterpret_cast<const int8_t*>(p); }
struct RgbRows {    // of an image of interleaved bytes
    const uint8_t* image;
    int w;
    void operator()(int r, int8_t* to) const {
        const uint8_t* p = image + size_t(r) * w * 3;
        const int n = 3 * w;    // not in the loop: a byte written there might be a part of w for the compiler, which then takes one at a time
        for (int i = 0; i < n; i++) to[i] = int8_t(p[i] ^ 128);
    }
};
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
// One frequency of a group of n outputs with k inputs, w(output, input). Sums beyond +-2^17 come out wrong by up to a half, because their high part
// gets another exponent. Inputs that all have the largest value and the sign of their weight would reach 2^18, but the largest sum of two networks on
// pictures and noise is 0.75 * 2^17, and the weights gain a bit.
template <class W> void pack_wino_dot(f16* d, int n, int k, W&& w) {
    int8_t* const q = reinterpret_cast<int8_t*>(d + n);
    for (int o = 0; o < n; o++) {
        double sum = 0, most = 0;
        for (int i = 0; i < k; i++) sum += std::fabs(w(o, i)), most = std::max(most, std::fabs(w(o, i)));
        const double unit = std::max({most / 127, 0.5 * sum / (1032 - k / 2), 2.5e-7});  // rounding adds up to k / 2; the scale has to be a normal number
        d[o] = f16(unit * 256);
        for (int i = 0; i < k; i++) q[(i / 4 * n + o) * 4 + i % 4] = int8_t(std::lrint(w(o, i) / unit));
    }
}

// ---- 8-bit integer convolutions: an fp16 input is quantized per channel right before use ----
// Maps that only such convolutions read, and only convolutions write, are kept in 8 bits.
struct DotShape {
    size_t runs, units;       // rows of the filter; 8-channel units in each
    size_t step, out_step;    // bytes from one output pixel to the next, in the quantized input and in the output
    size_t sums_step;
};
using DotFn = void (*)(const int8_t* const* runs, const DotShape* shape, const void* w, void* out, size_t blocks, const int32_t* sums);
extern "C" const DotFn rpy_dot_table[20][4];  // [DotKind][8 outputs][pixels - 1]
using DotFinish = void (*)(const f16* halves, const f16* scales, void* out, size_t step_bytes, size_t blocks, f16 floor);
extern "C" const DotFinish rpy_dot_finish_table[7][2];  // [plain, SiLU, SiLU to 8 bits, the same without low halves, ReLU, ReLU to 8 bits, ...][8 outputs]
inline int finish_kind(int act, bool to8, bool low) { return (act == RELU ? 3 : 0) + (to8 ? 3 - low : act ? 1 : 0); }
extern "C" void rpy_quantize(const f16* x, int8_t* q, size_t pixels, size_t vectors, size_t skip_bytes, const f16* scales, size_t skip_out = 0);
extern "C" void rpy_quantize_pooled(const f16* x, int8_t* q, size_t pixels, size_t vectors, size_t skip_bytes, const f16* scales, const f16* below);
// Whether the low halves of the sums over k inputs are used: not for 8-bit outputs if k is large. The error of the 8-bit weights
// grows with k and is larger than theirs then.
inline bool dot_low(int k, bool bytes) { return !bytes || k < 64; }
inline bool dot_rgb_low(bool bytes) { return !bytes; }  // few inputs, but large outputs: the 8-bit ones are coarser than the high halves
enum DotKind { SUMS, HALVES, FROM_SUMS = HALVES + 2, RGB = FROM_SUMS + 2, UNSIGNED_SUMS = RGB + 2, RGB6 };  // + 1: with the low halves

// n output pixels, one group of outputs.
inline void dot_pixels(int kind, bool eight, const DotShape& s, const int8_t* const* runs, const void* w, void* out, int n, const int32_t* sums = nullptr) {
    const DotFn* f = rpy_dot_table[kind * 2 + eight];
    if (n / 4) f[3](runs, &s, w, out, size_t(n / 4), sums);
    if (!(n % 4)) return;
    const int8_t* tail[6];
    for (size_t r = 0; r < s.runs; r++) tail[r] = runs[r] + size_t(n / 4 * 4) * s.step;
    const size_t pairs = size_t(n / 4 * 2) * s.sums_step;
    f[n % 4 - 1](tail, &s, w, static_cast<char*>(out) + size_t(n / 4 * 4) * s.out_step, 1, sums ? sums + pairs / 4 : nullptr);
}

constexpr int kDotPixels = 640;  // of a call of dot_outputs
constexpr size_t kDotHalves = size_t(kDotPixels) * 32;
// n outputs from pixel p of y on, channels from o on: first the halves of their sums, then the outputs from these.
inline void dot_outputs(int kind, bool eight, DotShape s, const int8_t* const* runs, const char* w, const Map& y, Act act, bool low, size_t p, int o, int n, f16* halves, const int32_t* sums = nullptr) {
    const size_t O = eight ? 8 : 16, size = y.bytes ? 1 : 2, step = size_t(y.cs) * 2;
    s.out_step = O * (low ? 4 : 2);
    dot_pixels(kind + low, eight, s, runs, w, halves, n, sums);
    const DotFinish f = rpy_dot_finish_table[finish_kind(act, y.bytes, low)][eight];
    const f16* const scales = reinterpret_cast<const f16*>(w + O * 4);
    char* const out = reinterpret_cast<char*>(y.p + p * size_t(y.cs)) + size_t(o) * size;
    if (n / 4) f(halves, scales, out, step, size_t(n / 4), act.floor);
    if (!(n % 4)) return;
    alignas(16) f16 last[4 * 16];
    f(halves + size_t(n / 4) * s.out_step * 2, scales, last, O * size, 1, act.floor);
    for (int i = 0; i < n % 4; i++) memcpy(out + size_t(n / 4 * 4 + i) * step, reinterpret_cast<char*>(last) + size_t(i) * O * size, O * size);
}

// Bytes of the packed weights of a group of n outputs with k inputs.
inline size_t dot_group(int k, int n) { return size_t(n) * (12 + k); }
// Calls f(first output, whether there are only 8, weights) for every group.
template <class F> void dot_groups(int k, int o, const char* w, F&& f) {
    for (int g = 0; g < o; g += 16) f(g, o - g <= 8, w), w += dot_group(k, o - g <= 8 ? 8 : 16);
}

// The same rows of tiles as conv_wino, for an output map in 8 bits: a few at a time are computed in fp16. scales: for rpy_quantize
inline int wino_rows(const Map& y) { return std::max(1, 10240 / (4 * y.w * round_up(y.c, 8))); }
inline size_t wino_bytes_scratch(int cx, const Map& y, bool dot) { return size_t(4 * wino_rows(y)) * y.w * round_up(y.c, 8) + wino_scratch(cx, dot); }
inline void conv_wino_bytes(const Map& x, const Map& y, const f16* w, const f16* bias, const Map* plus, Act act, int r0, int r1, const f16* scales, f16* buf, bool dot = false) {
    const int O = round_up(y.c, 8), rows = wino_rows(y);
    Map part = y;
    part.cs = O, part.bytes = false;
    for (int r = r0, n; r < r1; r += n) {
        n = std::min(rows, r1 - r);
        part.p = buf - ptrdiff_t(4 * r) * y.w * O;
        conv_wino(x, part, w, bias, plus, act, r, r + n, buf + size_t(4 * rows) * y.w * O, dot);
        rpy_quantize(buf, reinterpret_cast<int8_t*>(y.row(4 * r)), size_t(std::min(4 * n, y.h - 4 * r)) * y.w, size_t(O / 8), 0, scales, size_t(2 * y.cs - O));
    }
}

// Output pixels [n0, n1), counted in raster order, of a 1 x 1 convolution. Weights: scales for rpy_quantize, then the groups.
constexpr int kDotBytes = 20480;  // quantized input kept in L1
inline size_t dot1_scratch() { return kDotHalves + kDotBytes / 2 + 2048; }
inline void conv_dot1(const Map& x, const Map& y, const f16* w, Act act, int n0, int n1, f16* halves) {
    const int K = round_up(x.c, 8), O = round_up(y.c, 8), NB = std::clamp(kDotBytes / K / 4 * 4, 4, kDotPixels);
    const bool low = dot_low(K, y.bytes);
    f16* const buf = halves + kDotHalves;
    const DotShape s{1, size_t(K / 8), size_t(x.bytes ? 2 * x.cs : K), 0, 0};
    for (int b = n0; b < n1; b += NB) {
        const int n = std::min(NB, n1 - b);
        const f16* const in = x.p + size_t(b) * x.cs;
        const int8_t* const q = bytes(x.bytes ? in : buf);
        if (!x.bytes) rpy_quantize(in, reinterpret_cast<int8_t*>(buf), size_t(n), size_t(K / 8), size_t(x.cs - K) * 2, w);
        dot_groups(K, O, reinterpret_cast<const char*>(w + 2 * K), [&](int o, bool eight, const char* wg) {
            dot_outputs(HALVES, eight, s, &q, wg, y, act, low, size_t(b), o, n, halves);
        });
    }
}

// Rows [r0, r1) of a 3 x 3 convolution with padding 1. The three input rows are kept quantized, with a border of zeros.
// Those of an 8-bit map are read in place, except by the first and the last outputs, which see the border.
// pooled: the input is not x, an fp16 map, but the mean of its 2 x 2 neighbours, one row and one column less.
inline size_t dot3_scratch(int c, int w) { return kDotHalves + size_t(round_up(c, 8)) * (3 * std::max(w + 2, 14) + 1) / 2 + 64; }
inline void conv_dot3(const Map& x, const Map& y, int stride, const f16* w, Act act, int r0, int r1, f16* halves, bool pooled = false, int b0 = 0, int b1 = 1 << 30) {
    const int K = round_up(x.c, 8), O = round_up(y.c, 8), NB = std::clamp(kDotBytes / (3 * stride * K) / 4 * 4, 4, kDotPixels), W = x.w - pooled, H = x.h - pooled;
    const bool low = dot_low(9 * K, y.bytes);
    b1 = std::min(b1, y.w);
    const DotShape s{3, size_t(3 * K / 8), size_t(stride * K), 0, 0};
    f16* const buf = halves + kDotHalves;
    const size_t row = size_t(W + 2) * K;
    int8_t *const q = reinterpret_cast<int8_t*>(buf), *const zero = q + 3 * size_t(std::max(W + 2, 14)) * K;    // behind the copies of 8-bit maps too
    rpy_quantize(kZeros, zero, 1, size_t(K / 8), 0, w);
    auto outputs = [&](const int8_t* const* rows, int r, int b, int n) {  // rows: the inputs of output b
        dot_groups(9 * K, O, reinterpret_cast<const char*>(w + 2 * K), [&](int o, bool eight, const char* wg) {
            dot_outputs(HALVES, eight, s, rows, wg, y, act, low, size_t(r) * y.w + size_t(b), o, n, halves);
        });
    };
    if (x.bytes) {
        const size_t step = size_t(x.cs) * 2;
        const bool whole = step == size_t(K);                               // else other channels are in between
        const int right = (y.w - 1) * stride + 1 >= x.w ? (y.w - 1) / 4 * 4 : y.w;
        bool blank = false;
        for (int r = r0; r < r1; r++)
            for (int b = b0, n; b < b1; b += n) {
                const bool copy = !whole || b == 0 || b >= right;
                n = copy ? std::min(4, b1 - b) : std::min(NB, std::min(right, b1) - b);
                const int8_t* rows[3];
                for (int j = 0; j < 3; j++) {
                    const int in = r * stride - 1 + j, left = b * stride - 1;
                    const bool inside = in >= 0 && in < x.h;
                    if (!inside && !blank) for (int i = 0; i < x.w + 2; i++) memcpy(q + size_t(i) * K, zero, size_t(K));
                    blank |= !inside;
                    const int8_t* from = inside ? bytes(x.row(in)) : nullptr;
                    rows[j] = inside ? from + ptrdiff_t(left) * K : q;
                    if (!inside || !copy) continue;
                    int8_t* d = q + row + size_t(j) * (3 * stride + 3) * K;
                    rows[j] = d;
                    for (int i = left; i < left + (n - 1) * stride + 3; i++, d += K) memcpy(d, i >= 0 && i < x.w ? from + size_t(i) * step : zero, size_t(K));
                }
                outputs(rows, r, b, n);
            }
        return;
    }
    int held[3] = {-9, -9, -9};
    const int from = std::max(0, b0 * stride - 1), n = std::min(W, (b1 - 1) * stride + 2) - from;  // columns of the input
    for (int r = r0; r < r1; r++) {
        const int8_t* rows[3];
        for (int j = 0; j < 3; j++) {
            const int in = r * stride - 1 + j, slot = (in + 3) % 3;
            int8_t* d = q + slot * row;
            rows[j] = d;
            if (held[slot] == in) continue;
            held[slot] = in;
            const bool inside = in >= 0 && in < H;
            if (inside && pooled) rpy_quantize_pooled(x.row(in) + from * x.cs, d + (1 + from) * K, size_t(n), size_t(K / 8), size_t(x.cs - K) * 2, w, x.row(in + 1) + from * x.cs);
            else if (inside) rpy_quantize(x.row(in) + from * x.cs, d + (1 + from) * K, size_t(n), size_t(K / 8), size_t(x.cs - K) * 2, w);
            for (int i = 0; i < W + 2; i += inside ? W + 1 : 1) memcpy(d + size_t(i) * K, zero, size_t(K));
        }
        for (int b = b0; b < b1; b += NB) {
            const int8_t* runs[3];
            for (int j = 0; j < 3; j++) runs[j] = rows[j] + size_t(b) * s.step;
            outputs(runs, r, b, std::min(NB, b1 - b));
        }
    }
}

// Rows [r0, r1), both even, of a 1 x 1 convolution of the concatenation of x and u upsampled by 2: the sums over u are computed
// once for 4 output pixels. Weights: scales of x, scales of u, groups for u, groups for x.
inline size_t dot_upsample_scratch(int cx, int cu, int w) { return kDotHalves + size_t(w) * round_up(cx, 8) + size_t(w / 2) * (round_up(cu, 8) / 2 + 32) + 64; }
inline void conv_dot_upsample(const Map& x, const Map& u, const Map& y, const f16* w, Act act, int r0, int r1, f16* halves) {
    const int K = round_up(x.c, 8), U = round_up(u.c, 8), O = round_up(y.c, 8);
    const bool low = dot_low(K + U, y.bytes);
    int32_t* const sums = reinterpret_cast<int32_t*>(halves + kDotHalves);
    int8_t *const bu = reinterpret_cast<int8_t*>(sums + size_t(u.w) * 16), *const bx = bu + size_t(u.w) * U;
    const DotShape su{1, size_t(U / 8), size_t(u.bytes ? 2 * u.cs : U), 64, 0}, sx{1, size_t(K / 8), size_t(x.bytes ? 2 * x.cs : K), 0, 64};
    const char *const wu = reinterpret_cast<const char*>(w + 2 * (K + U)), *const wx = wu + size_t(O) * (12 + U);
    for (int r = r0; r < r1; r += 2) {
        const f16 *const pu = u.p + size_t(r / 2) * u.w * u.cs, *const px = x.p + size_t(r) * x.w * x.cs;
        const int8_t *const qu = u.bytes ? bytes(pu) : bu, *const qx = x.bytes ? bytes(px) : bx;
        if (!u.bytes) rpy_quantize(pu, bu, size_t(u.w), size_t(U / 8), size_t(u.cs - U) * 2, w + 2 * K);
        if (!x.bytes) rpy_quantize(px, bx, size_t(2 * x.w), size_t(K / 8), size_t(x.cs - K) * 2, w);
        dot_groups(U, O, wu, [&](int o, bool eight, const char* wg) {
            dot_pixels(SUMS, eight, su, &qu, wg, sums, u.w);
            for (int j = 0; j < 2; j++)
                for (int b = 0; b < y.w; b += kDotPixels) {
                    const int8_t* in = qx + (size_t(j) * x.w + size_t(b)) * sx.step;
                    dot_outputs(FROM_SUMS, eight, sx, &in, wx + size_t(o) * (12 + K), y, act, low, size_t(r + j) * y.w + size_t(b), o, std::min(kDotPixels, y.w - b), halves, sums + size_t(b / 2) * 16);
                }
        });
    }
}

// Rows [r0, r1) of a 3 x 3 convolution, or of a 6 x 6 one with padding 2, of an 8-bit RGB image. Weights: groups with k runs of so many inputs,
// of which 3 k are used.
inline constexpr int rgb_run(int k) { return k == 3 ? 12 : 20; }
inline size_t dot_rgb_scratch(int w, int k) { return kDotHalves + size_t((k + 1) * (3 * w + 32)) / 2 + 64; }
// fill(row, to) writes one row of the image, 3 * iw bytes of RGB - 128. border: colour around the image, red | green << 8 | blue << 16.
template <class F> inline void conv_dot_rgb(F&& fill, int h, int iw, const Map& y, int k, int stride, const f16* w, Act act, int r0, int r1, f16* halves, uint32_t border = 0, int b0 = 0, int b1 = 1 << 30) {
    const DotShape s{size_t(k), 0, size_t(3 * stride), 0, 0};
    const int pad = (k - 1) / 2;
    const size_t row = size_t(3 * iw + 32);
    int8_t *const q = reinterpret_cast<int8_t*>(halves + kDotHalves), *const outside = q + size_t(k) * row;    // the last k rows by number modulo k; a row of the border
    auto colour = [&](int shift) { return vdupq_n_s8(int8_t(border >> shift ^ 128)); };
    for (size_t i = 0; i < row; i += 48) vst3q_s8(outside + i, (int8x16x3_t{{colour(0), colour(8), colour(16)}}));
    for (int j = 0; j < k; j++) memcpy(q + size_t(j) * row, outside, row);
    int held[6] = {-9, -9, -9, -9, -9, -9};
    for (int r = r0; r < r1; r++) {
        const int8_t* rows[6];
        for (int j = 0; j < k; j++) {
            const int in = r * stride - pad + j, slot = (in + k) % k;
            const bool inside = in >= 0 && in < h;
            int8_t* const d = q + size_t(slot) * row;
            rows[j] = inside ? d : outside;
            if (inside && held[slot] != in) fill(in, d + 3 * pad), held[slot] = in;
        }
        dot_groups(k * rgb_run(k), round_up(y.c, 8), reinterpret_cast<const char*>(w), [&](int o, bool eight, const char* wg) {
            for (int b = b0; b < std::min(b1, y.w); b += kDotPixels) {
                const int8_t* runs[6];
                for (int j = 0; j < k; j++) runs[j] = rows[j] + size_t(b) * s.step;
                dot_outputs(k == 3 ? RGB : RGB6, eight, s, runs, wg, y, act, dot_rgb_low(y.bytes), size_t(r) * y.w + size_t(b), o, std::min(kDotPixels, std::min(b1, y.w) - b), halves);
            }
        });
    }
}

// ---- packing for the 8-bit convolutions ----
// Input channel i is quantized as q = round(x inv) + zero, with inv exact in fp16.
inline void pack_scales(const float* inv, const float* zero, int c, f16* d) {
    for (int i = 0; i < round_up(c, 8); i++) d[i / 8 * 16 + i % 8] = f16(i < c ? 1536 + zero[i] : 1536), d[i / 8 * 16 + 8 + i % 8] = f16(i < c ? inv[i] : 0);
}
// output = unit * sum of w (q - zero) + bias; start is what the sum begins with. The defaults are for padding channels: they give 0,
// and nothing on the way leaves the range of fp16.
// Outputs for 8-bit maps are stored as round(output inv) + zero.
struct DotOutput { double unit = 1 / 256., start = 1 << 17, bias = 0; float inv = 0, zero = 0; };
// A group of n outputs with k inputs; weight(o, i) is an 8-bit integer. next: the group that continues the sums of this one, if
// any; its share of the first sums belongs here. low: see dot_low; k counts the inputs of both groups there.
template <class W> void pack_group(char* d, int n, int k, bool low, const DotOutput* out, const int* zero, W&& weight, const char* next = nullptr) {
    int32_t* first = reinterpret_cast<int32_t*>(d);
    f16* scale = reinterpret_cast<f16*>(first + n);
    int8_t* w = reinterpret_cast<int8_t*>(scale + 4 * n);
    for (int o = 0; o < n; o++) {
        const f16 scale256 = f16(out[o].unit * 256);  // of both halves: that of the low one is 4 + (sum % 256) / 256
        const double exact = out[o].bias - double(scale256) * (1024 + (low ? 4 : -0.5)) - out[o].unit * out[o].start;  // half a step instead of the low half
        f16* const v = scale + o / 8 * 32 + o % 8;
        // The first sum makes up for the rounding of the offset, as far as an integer can: take the neighbour that leaves least.
        auto rest = [&](f16 offset) { const double units = (exact - double(offset)) / out[o].unit; return std::fabs(units) > 1024 ? 1 : std::fabs(units - std::nearbyint(units)); };
        v[0] = f16(exact);
        for (int i = -8; i <= 8; i++)
            if (const f16 near = f16(exact + i * std::fabs(exact) / 1024); rest(near) < rest(v[0])) v[0] = near;
        v[8] = scale256, v[16] = f16(1536 + out[o].zero), v[24] = f16(out[o].inv);
        // Modulo 2^32, without a sign: the values of a damaged file may be anything.
        uint64_t sum = next ? uint64_t(reinterpret_cast<const int32_t*>(next)[o]) : 0x44640000 + uint64_t(std::llround(out[o].start + (exact - double(v[0])) / out[o].unit));
        for (int i = 0; i < k; i++) {
            const int q = weight(o, i);
            w[(i / 4 * n + o) * 4 + i % 4] = int8_t(q);
            sum -= uint64_t(int64_t(q) * zero[i]);
        }
        first[o] = int32_t(uint32_t(sum));
    }
}
#else
// ---- products of 16-bit integers ----
// Inputs are scaled to +-kInput by the largest one around, weights as finely as the sums of 32 bits allow whatever the inputs are: 11 to 15 bits
// each. That needs no sample pictures, and pmaddwd does twice as many products as floats. scale: of the sums, for inputs of +-1.
constexpr int kInput = 8191;
#ifdef __aarch64__
constexpr bool kPairs = false;                          // but the Cortex-A72 does as many products of floats: only the first layer of precise files, which has bytes, comes here
#else
constexpr bool kPairs = true;
#endif
// The scale follows from the values that are computed together. Tests that compare runs bit by bit want a fixed one instead.
#ifdef RPY_FIXED_SCALE
inline float scale_top(float, float fixed) { return fixed; }
#else
inline float scale_top(float top, float) { return std::max(top, 1e-20f); }
#endif
template <class W> float pair_unit(int k, W&& w) {      // of one output with k inputs
    double sum = 0, most = 0;
    for (int i = 0; i < k; i++) sum += std::fabs(double(w(i))), most = std::max(most, std::fabs(double(w(i))));
    return float(std::max({most / 32767, sum / (2147483647. / kInput - k), 1e-30}));     // rounding adds up to k / 2
}
// One frequency of a group of n outputs with k inputs, w(output, input): [scales][k / 2][outputs][2 inputs]
template <class W> void pack_wino_dot(f16* d, int n, int k, W&& w) {
    int16_t* const q = reinterpret_cast<int16_t*>(d + n);
    for (int o = 0; o < n; o++) {
        d[o] = pair_unit(k, [&](int i) { return w(o, i); });
        for (int i = 0; i < k; i++) q[(i / 2 * n + o) * 2 + i % 2] = int16_t(std::lrint(double(w(o, i)) / double(d[o])));
    }
}
// A group of n outputs, weight(output, input) for k inputs: [biases][scales][k / 2][outputs][2 inputs]
inline size_t pairs_size(int k, int n) { return size_t(n) * size_t(2 + k / 2); }
template <class W, class B> void pack_pairs(f16* d, int n, int k, W&& weight, B&& bias) {
    for (int o = 0; o < n; o++) d[o] = f16(bias(o));
    pack_wino_dot(d + n, n, k, weight);
}
using PairFn = void (*)(const int16_t* const* rows, size_t ks, size_t k8, const f16* w, f16* out, size_t os_bytes, f16 floor, f16 unit);
// Pixels at once: as many as leave their sums of 16 outputs in registers.
#if defined __AVX2__
constexpr int kPairRun = 6;
#elif defined __aarch64__
constexpr int kPairRun = kRun;
#else
constexpr int kPairRun = 3;
#endif
extern "C" const PairFn rpy_pairs_table[6][kRun];      // [none, SiLU, ReLU] x [16 outputs, 8 outputs], [pixels - 1]
extern "C" f16 rpy_largest(const f16* x, size_t pixels, size_t vectors, size_t step);       // absolute value
extern "C" void rpy_to_pairs(const f16* x, int16_t* q, size_t pixels, size_t vectors, size_t step, f16 scale);

// Output pixels [n0, n1) as in conv_direct; with c0 and c1, n0 and n1 at the begin of rows, only the columns [c0, c1). buf: 1 x 1 convolutions take the
// pixels of a block, others all rows they read.
inline size_t pairs_scratch(int c, int w, int k, int rows) { return size_t(round_up(c, 8)) * (k == 1 ? 128 : size_t(rows + 1) * size_t(w) + 1) / 2 + 64; }
inline void conv_pairs(const Map& x, const Map& y, int k, int s, int pad, const f16* w, Act act, int n0, int n1, f16* buf, int c0 = 0, int c1 = 1 << 30) {
    const int ks = k * k, K = round_up(x.c, 8), O = round_up(y.c, 8), fresh = (k == 1 ? 1 : s * s) * K * 2;
    const int NB = std::max(kPairRun, std::min(126, 16384 / fresh) / kPairRun * kPairRun);
    int16_t* const q = reinterpret_cast<int16_t*>(buf);
    const int16_t* rows[128 * 9];
    const size_t row = size_t(x.w) * size_t(K);
    int first = 0, end = 0;
    float unit = 0;
    const int16_t* zero = nullptr;
    auto scale = [&](float top) {
        top = scale_top(top, 64), unit = top / kInput;
        return kInput / top;
    };
    c0 = std::max(c0, 0), c1 = std::min(c1, y.w);
    if (k > 1) {
        const int left = std::max(0, c0 * s - pad), wide = std::min(x.w, (c1 - 1) * s - pad + k) - left;
        first = std::max(0, n0 / y.w * s - pad), end = std::min(x.h, (n1 - 1) / y.w * s - pad + k);
        float top = 0;
        for (int r = first; r < end; r++) top = std::max(top, rpy_largest(x.row(r) + ptrdiff_t(left) * x.cs, size_t(wide), size_t(K / 8), size_t(x.cs)));
        const float f = scale(top);
        for (int r = first; r < end; r++) rpy_to_pairs(x.row(r) + ptrdiff_t(left) * x.cs, q + size_t(r - first) * row + size_t(left) * size_t(K), size_t(wide), size_t(K / 8), size_t(x.cs), f);
        int16_t* const z = q + size_t(end - first) * row;
        memset(z, 0, size_t(K) * 2), zero = z;
    }
    auto pixels = [&](int from, int to) {
    for (int b = from; b < to; b += NB) {
        const int e = std::min(to, b + NB);
        if (k == 1) {
            const f16* const p = x.p + size_t(b) * x.cs;
            rpy_to_pairs(p, q, size_t(e - b), size_t(K / 8), size_t(x.cs), scale(rpy_largest(p, size_t(e - b), size_t(K / 8), size_t(x.cs))));
        }
        const int16_t** r = rows;
        for (int g = b; g < e; g += kPairRun)
            for (int t = 0, T = std::min(kPairRun, e - g); t < T; t++) {
                if (k == 1) { *r++ = q + size_t(g + t - b) * K; if (t + 1 == T) break; continue; }
                const int oy = (g + t) / y.w * s - pad, ox = (g + t) % y.w * s - pad;
                for (int i = 0; i < ks; i++) {
                    const int iy = oy + i / k, ix = ox + i % k;
                    r[i * T + t] = iy >= 0 && iy < x.h && ix >= 0 && ix < x.w ? q + size_t(iy - first) * row + size_t(ix) * K : zero;
                }
                if (t + 1 == T) r += ks * T;
            }
        const f16* wg = w;
        for (int o = 0, n; o < O; o += n) {
            n = O - o <= 8 ? 8 : 16, r = rows;
            for (int g = b; g < e; g += kPairRun) {
                const int T = std::min(kPairRun, e - g);
                rpy_pairs_table[act * 2 + (n == 8)][T - 1](r, size_t(ks), size_t(K / 8), wg, y.p + size_t(g) * y.cs + o, size_t(y.cs) * kSize, act.floor, unit);
                r += ks * T;
            }
            wg += pairs_size(ks * K, n);
        }
    }
    };
    if (c0 == 0 && c1 == y.w) return pixels(n0, n1);
    for (int r = n0 / y.w; r < n1 / y.w; r++) pixels(r * y.w + c0, r * y.w + c1);
}

// Rows [r0, r1), both even, of a 1 x 1 convolution of the concatenation of x and u upsampled by 2, see conv_upsample. Weights: the groups for u with the
// biases, then those for x without.
inline size_t pairs_upsample_scratch(int cx, int cu, int w, int o) { return upsample_scratch(w, o) + std::max(pairs_scratch(cx, w, 1, 1), pairs_scratch(cu, w, 1, 1)); }
inline void conv_pairs_upsample(const Map& x, const Map& u, const Map& y, const f16* w, Act act, int r0, int r1, f16* buf) {
    const int O = round_up(y.c, 8);
    const f16* const wx = w + size_t(O) * size_t(2 + round_up(u.c, 8) / 2);
    f16* const more = buf + upsample_scratch(y.w, y.c);
    const Silu silu;
    const V floor = vdupq_n_f16(act.floor);
    for (int r = r0; r < r1; r += 2) {
        const Map row{u.p + size_t(r / 2) * u.w * u.cs, u.c, 1, u.w, u.cs}, P{buf, y.c, 1, u.w, O};
        conv_pairs(row, P, 1, 1, 0, w, NONE, 0, u.w, more);
        for (int j = r; j < r + 2; j++) {
            conv_pairs(x, y, 1, 1, 0, wx, NONE, j * y.w, (j + 1) * y.w, more);
            auto finish = [&](auto&& f) {
                for (int i = 0; i < y.w; i++) {
                    f16* const d = y.p + (size_t(j) * size_t(y.w) + size_t(i)) * size_t(y.cs);
                    const f16* const p = buf + size_t(i / 2) * size_t(O);
                    for (int c = 0; c < O; c += 8) vst1q_f16(d + c, f(vaddq_f16(vld1q_f16(d + c), vld1q_f16(p + c))));
                }
            };
            if (act == SILU) finish(silu); else if (act == RELU) finish([&](V v) { return vmaxq_f16(v, floor); }); else finish([](V v) { return v; });
        }
    }
}

// Rows [r0, r1) of a 3 x 3 convolution, or of a 6 x 6 one with padding 2, of an RGB image, whose bytes are exact here. Weights: groups with k runs of so many
// inputs, of which 3 k are used. fill, border: as in the form for Arm above.
constexpr int pairs_rgb_run(int k) { return k == 3 ? 16 : 24; }
constexpr int kByte = 32;                               // what stands for a step of a byte
inline size_t pairs_rgb_scratch(int w, int k) { return size_t((k + 2) * (3 * w + 64)) / 2 + 64; }
template <class F> inline void conv_pairs_rgb(F&& fill, int h, int iw, const Map& y, int k, int stride, const f16* w, Act act, int r0, int r1, f16* buf, uint32_t border = 0, int b0 = 0, int b1 = 1 << 30) {
    const int pad = (k - 1) / 2, O = round_up(y.c, 8), n = 3 * iw;
    const size_t row = size_t(n + 64);
    int16_t *const q = reinterpret_cast<int16_t*>(buf), *const outside = q + size_t(k) * row;      // the last k rows by number modulo k; a row of the border
    int8_t* const fresh = reinterpret_cast<int8_t*>(outside + row);
    for (size_t i = 0; i < row; i++) outside[i] = int16_t((border >> i % 3 * 8 & 255) * kByte);
    for (int j = 0; j < k; j++) memcpy(q + size_t(j) * row, outside, row * 2);
    int held[6] = {-9, -9, -9, -9, -9, -9};
    for (int r = r0; r < r1; r++) {
        const int16_t* rows[6];
        for (int j = 0; j < k; j++) {
            const int in = r * stride - pad + j, slot = (in + k) % k;
            const bool inside = in >= 0 && in < h;
            int16_t* const d = q + size_t(slot) * row;
            rows[j] = inside ? d : outside;
            if (!inside || held[slot] == in) continue;
            fill(in, fresh), held[slot] = in;
            for (int i = 0; i < n; i++) d[3 * pad + i] = int16_t((fresh[i] + 128) * kByte);
        }
        const f16* wg = w;
        for (int o = 0, m; o < O; o += m) {
            m = O - o <= 8 ? 8 : 16;
            for (int b = b0; b < std::min(b1, y.w); b += kRun) {
                const int T = std::min(kRun, std::min(b1, y.w) - b);
                const int16_t* at[6 * kRun];
                for (int j = 0; j < k; j++) for (int t = 0; t < T; t++) at[j * T + t] = rows[j] + size_t(b + t) * size_t(3 * stride);
                rpy_pairs_table[act * 2 + (m == 8)][T - 1](at, size_t(k), size_t(pairs_rgb_run(k) / 8), wg, y.row(r) + size_t(b) * y.cs + o, size_t(y.cs) * kSize, act.floor, 1.f / (255 * kByte));
            }
            wg += pairs_size(k * pairs_rgb_run(k), m);
        }
    }
}
#ifdef __aarch64__
// ---- products of 8-bit integers without sdot: twice as many as with floats on a Cortex-A72 ----
// Weights and scales are those of the model file, as on processors with fp16: input channel i is q = round(x inv + zero), and an output is unit * sum of
// w (q - zero) + bias. Maps stay in floats. Weights of a group of n outputs with k inputs: [biases][units][k / 4][8 outputs][2 x 8 x 2 inputs]
constexpr int kBytesRun = 4;                            // pixels of a product
enum BytesKind { BYTE_SUMS = 3 };                       // instead of an activation: stores the sums
using BytesFn = void (*)(const int8_t* const* rows, size_t ks, size_t k, const f16* w, void* out, size_t os_bytes, f16 floor, const int32_t* const* start);
extern "C" const BytesFn rpy_bytes_table[4][2][kBytesRun];      // [none, SiLU, ReLU, sums] x [16 outputs, 8 outputs] x [pixels - 1]; start: what the sums begin with, or null
extern "C" void rpy_to_bytes(const f16* x, int8_t* q, size_t pixels, size_t vectors, size_t step, const f16* scales);      // scales: 8 x zero, 8 x inv
inline size_t bytes_size(int k, int n) { return size_t(n) * size_t(2 + k / 4); }
inline void pack_byte_scales(const float* inv, const float* zero, int c, f16* d) {
    for (int i = 0; i < round_up(c, 8); i++) d[i / 8 * 16 + i % 8] = i < c ? zero[i] : 0, d[i / 8 * 16 + 8 + i % 8] = i < c ? inv[i] : 0;
}
template <class W, class B, class U> void pack_bytes(f16* d, int n, int k, W&& weight, B&& bias, U&& unit) {
    int8_t* const q = reinterpret_cast<int8_t*>(d + 2 * n);
    for (int o = 0; o < n; o++) {
        d[o] = f16(bias(o)), d[n + o] = f16(unit(o));
        for (int i = 0; i < k; i++) q[i / 4 * 4 * n + o / 8 * 32 + i % 4 / 2 * 16 + o % 8 * 2 + i % 2] = int8_t(weight(o, i));
    }
}

// Output pixels [n0, n1) of a 1 x 1 or 3 x 3 convolution. Weights: scales, then the groups. buf: as in conv_pairs.
// c0, c1: only these columns of whole rows.
inline size_t bytes_scratch(int c, int w, int k, int rows) { return size_t(round_up(c, 8)) * (k == 1 ? 128 : size_t(rows) * size_t(w) + 1) / 4 + 64; }
inline void conv_bytes(const Map& x, const Map& y, int k, int s, int pad, const f16* w, Act act, int n0, int n1, f16* buf, int c0 = 0, int c1 = 1 << 30) {
    const int ks = k * k, K = round_up(x.c, 8), O = round_up(y.c, 8), fresh = (k == 1 ? 1 : s * s) * K;
    const int NB = std::clamp(16384 / fresh / kBytesRun * kBytesRun, kBytesRun, 128);
    int8_t* const q = reinterpret_cast<int8_t*>(buf);
    const int8_t *rows[128 * 9], *zero = nullptr;
    const size_t row = size_t(x.w) * size_t(K);
    int first = 0;
    if (k > 1) {
        first = std::max(0, n0 / y.w * s - pad);
        const int end = std::min(x.h, (n1 - 1) / y.w * s - pad + k);
        const int left = std::max(0, c0 * s - pad), right = std::min(x.w, (std::min(c1, y.w) - 1) * s - pad + k);
        for (int r = first; r < end; r++) rpy_to_bytes(x.row(r) + size_t(left) * x.cs, q + size_t(r - first) * row + size_t(left) * K, size_t(right - left), size_t(K / 8), size_t(x.cs), w);
        int8_t* const z = q + size_t(std::max(0, end - first)) * row;
        rpy_to_bytes(kZeros, z, 1, size_t(K / 8), 0, w), zero = z;
    }
    auto pixels = [&](int p0, int p1) {
        for (int b = p0; b < p1; b += NB) {
            const int e = std::min(p1, b + NB);
            if (k == 1) rpy_to_bytes(x.p + size_t(b) * x.cs, q, size_t(e - b), size_t(K / 8), size_t(x.cs), w);
            const int8_t** r = rows;
            for (int g = b, T; g < e; g += T, r += ks * T) {
                T = std::min(kBytesRun, e - g);
                for (int t = 0; t < T; t++) {
                    if (k == 1) { r[t] = q + size_t(g + t - b) * size_t(K); continue; }
                    const int oy = (g + t) / y.w * s - pad, ox = (g + t) % y.w * s - pad;
                    for (int i = 0; i < ks; i++) {
                        const int iy = oy + i / k, ix = ox + i % k;
                        r[i * T + t] = iy >= 0 && iy < x.h && ix >= 0 && ix < x.w ? q + size_t(iy - first) * row + size_t(ix) * size_t(K) : zero;
                    }
                }
            }
            const f16* wg = w + 2 * K;
            for (int o = 0, n; o < O; o += n) {
                n = O - o <= 8 ? 8 : 16, r = rows;
                for (int g = b, T; g < e; g += T, r += ks * T) {
                    T = std::min(kBytesRun, e - g);
                    rpy_bytes_table[act][n == 8][T - 1](r, size_t(ks), size_t(K), wg, y.p + size_t(g) * y.cs + o, size_t(y.cs) * kSize, act.floor, nullptr);
                }
                wg += bytes_size(ks * K, n);
            }
        }
    };
    if (c0 <= 0 && c1 >= y.w) return pixels(n0, n1);
    for (int r = n0 / y.w; r < n1 / y.w; r++) pixels(r * y.w + c0, r * y.w + std::min(c1, y.w));
}

// Rows [r0, r1), both even, of a 1 x 1 convolution of the concatenation of x and u upsampled by 2, see conv_upsample. Weights: scales of x, scales of u,
// groups for u, whose biases do not count, groups for x.
inline size_t bytes_upsample_scratch(int cx, int cu, int w) { return size_t(w / 2 + 1) * 16 + (size_t(w / 2 + 1) * size_t(round_up(cu, 8)) + size_t(2 * w) * size_t(round_up(cx, 8))) / 4 + 64; }
inline void conv_bytes_upsample(const Map& x, const Map& u, const Map& y, const f16* w, Act act, int r0, int r1, f16* buf) {
    const int K = round_up(x.c, 8), U = round_up(u.c, 8), O = round_up(y.c, 8);
    int32_t* const sums = reinterpret_cast<int32_t*>(buf);
    int8_t *const qu = reinterpret_cast<int8_t*>(sums + size_t(u.w) * 16), *const qx = qu + size_t(u.w) * size_t(U);
    const f16 *const first = w + 2 * (K + U);
    for (int r = r0; r < r1; r += 2) {
        rpy_to_bytes(u.p + size_t(r / 2) * u.w * u.cs, qu, size_t(u.w), size_t(U / 8), size_t(u.cs), w + 2 * K);
        rpy_to_bytes(x.p + size_t(r) * x.w * x.cs, qx, size_t(2 * x.w), size_t(K / 8), size_t(x.cs), w);
        const f16 *wu = first, *wx = first + size_t(O) * size_t(2 + U / 4);
        for (int o = 0, n; o < O; o += n) {
            n = O - o <= 8 ? 8 : 16;
            const int8_t* in[kBytesRun];
            for (int i = 0, T; i < u.w; i += T) {
                T = std::min(kBytesRun, u.w - i);
                for (int t = 0; t < T; t++) in[t] = qu + size_t(i + t) * size_t(U);
                rpy_bytes_table[BYTE_SUMS][n == 8][T - 1](in, 1, size_t(U), wu, sums + i * n, size_t(n) * 4, 0, nullptr);
            }
            for (int j = 0; j < 2; j++) for (int i = 0, T; i < y.w; i += T) {
                T = std::min(kBytesRun, y.w - i);
                const int32_t* start[kBytesRun];
                for (int t = 0; t < T; t++) in[t] = qx + (size_t(j) * x.w + size_t(i + t)) * size_t(K), start[t] = sums + (i + t) / 2 * n;
                rpy_bytes_table[act][n == 8][T - 1](in, 1, size_t(K), wx, y.p + (size_t(r + j) * y.w + size_t(i)) * y.cs + o, size_t(y.cs) * kSize, act.floor, start);
            }
            wu += bytes_size(U, n), wx += bytes_size(K, n);
        }
    }
}

// The same of an RGB image. Weights: groups with k runs of so many inputs, of which 3 k are used. fill, border: as in the form for fp16 above.
constexpr int rgb_run(int k) { return k == 3 ? 12 : 20; }
inline size_t dot_rgb_scratch(int w, int k) { return size_t((k + 1) * (3 * w + 64)) / 4 + 64; }
template <class F> inline void conv_dot_rgb(F&& fill, int h, int iw, const Map& y, int k, int stride, const f16* w, Act act, int r0, int r1, f16* buf, uint32_t border = 0, int b0 = 0, int b1 = 1 << 30) {
    const int pad = (k - 1) / 2, O = round_up(y.c, 8);
    const size_t row = size_t(3 * iw + 64);
    int8_t *const q = reinterpret_cast<int8_t*>(buf), *const outside = q + size_t(k) * row;        // the last k rows by number modulo k; a row of the border
    for (size_t i = 0; i < row; i++) outside[i] = int8_t((border >> i % 3 * 8 & 255) ^ 128);
    for (int j = 0; j < k; j++) memcpy(q + size_t(j) * row, outside, row);
    int held[6] = {-9, -9, -9, -9, -9, -9};
    for (int r = r0; r < r1; r++) {
        const int8_t* rows[6];
        for (int j = 0; j < k; j++) {
            const int in = r * stride - pad + j, slot = (in + k) % k;
            const bool inside = in >= 0 && in < h;
            int8_t* const d = q + size_t(slot) * row;
            rows[j] = inside ? d : outside;
            if (inside && held[slot] != in) fill(in, d + 3 * pad), held[slot] = in;
        }
        const f16* wg = w;
        for (int o = 0, m; o < O; o += m) {
            m = O - o <= 8 ? 8 : 16;
            for (int b = b0; b < std::min(b1, y.w); b += kBytesRun) {
                const int T = std::min(kBytesRun, std::min(b1, y.w) - b);
                const int8_t* at[6 * kBytesRun];
                for (int j = 0; j < k; j++) for (int t = 0; t < T; t++) at[j * T + t] = rows[j] + size_t(b + t) * size_t(3 * stride);
                rpy_bytes_table[act][m == 8][T - 1](at, size_t(k), size_t(rgb_run(k)), wg, y.row(r) + size_t(b) * y.cs + o, size_t(y.cs) * kSize, act.floor, nullptr);
            }
            wg += bytes_size(k * rgb_run(k), m);
        }
    }
}
#endif
#endif
}  // namespace rpy
