// The kernels of kernels/neon.py for processors without arithmetic on 16-bit floats, behind the same interface: see src/nhwc.h and src/layers.h. Built from the
// same formulas. 6 pixels or tiles of 16 outputs with AVX2 or NEON, 3 with SSE, are 12 sums: x86 has 16 registers instead of 32.
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#include <utility>

#include "layers.h"

namespace rpy {
#ifdef __aarch64__
using SumsFn = void (*)(const void* const* rows, size_t rows_step, size_t ks, size_t k, const void* w, void* sums);
extern "C" const SumsFn rpy_floats_sums[2][8], rpy_bytes_sums[2][4];       // [16 outputs, 8 outputs][pixels - 1], see kernels/a72.py
#endif
namespace {
#define RPY_IN inline __attribute__((always_inline))
#define RPY_IN_LAMBDA __attribute__((always_inline))
RPY_IN V load(const f16* p) { return vld1q_f16(p); }
RPY_IN V fma(V a, V b, V c) { return vfmaq_f16(c, a, b); }        // a b + c
RPY_IN V fnma(V a, V b, V c) { return vfmsq_f16(c, a, b); }      // c - a b
RPY_IN V all(float v) { return vdupq_n_f16(v); }
#if defined __AVX2__ || defined __aarch64__
constexpr int kSums = 12, kPixels = 8;          // vectors of 8 sums in a block of products; pixels at once of a depthwise layer
#else
constexpr int kSums = 6, kPixels = 4;
#endif
template <int A> RPY_IN V activate(V v, V floor) {
    if constexpr (A == SILU) return Silu()(v);
    else if constexpr (A == RELU) return vmaxq_f16(v, floor);
    else return v;
}
template <int N, class F> RPY_IN void times(F&& f) {        // f(0) ... f(N - 1), each with a constant
    [&]<int... I>(std::integer_sequence<int, I...>) RPY_IN_LAMBDA { (f(std::integral_constant<int, I>()), ...); }(std::make_integer_sequence<int, N>());
}

// ---- products ----
enum Begin { BIAS, PLAIN, PLUS };
template <int T, int N, Begin B, int A> void gemm_block(const f16* const* rows, size_t all_rows, size_t ks, size_t k8, const f16* w, f16* out, size_t step, V floor) {
    V sum[T][N];
    times<T>([&](auto t) RPY_IN_LAMBDA { times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = all(0); }); });
    const f16* const bias = w;
    if (B == BIAS) w += 8 * N;
#ifdef __aarch64__
    alignas(16) f16 sums[T * N * 8];
    rpy_floats_sums[N == 1][T - 1](reinterpret_cast<const void* const*>(rows), all_rows * 8, ks, 8 * k8, w, sums), rows += ks * all_rows;
    times<T>([&](auto t) RPY_IN_LAMBDA { times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = load(sums + (t * N + j) * 8); }); });
#else
    for (size_t s = 0; s < ks; s++, rows += all_rows) {
        const f16* p[T];
        times<T>([&](auto t) RPY_IN_LAMBDA { p[t] = rows[t]; });
        for (size_t c = 0; c < 8 * k8; c++, w += 8 * N) {
            V v[N];                     // SSE has no registers left to keep them in
            if (kSums == 12) times<N>([&](auto j) RPY_IN_LAMBDA { v[j] = load(w + 8 * j); });
            times<T>([&](auto t) RPY_IN_LAMBDA { const V x = all(*(p[t] + c)); times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = fma(x, kSums == 12 ? v[j] : load(w + 8 * j), sum[t][j]); }); });
        }
    }
#endif
    times<T>([&](auto t) RPY_IN_LAMBDA {
        times<N>([&](auto j) RPY_IN_LAMBDA {
            V v = sum[t][j];
            if (B == BIAS) v = vaddq_f16(v, load(bias + 8 * j));
            if (B == PLUS) v = vaddq_f16(v, load(rows[t] + 8 * j));
            vst1q_f16(reinterpret_cast<f16*>(reinterpret_cast<char*>(out) + t * step) + 8 * j, activate<A>(v, floor));
        });
    });
}
template <int T, int N, Begin B, int A, int F = 0, int M = T> void gemm(const f16* const* rows, size_t ks, size_t k8, const f16* w, f16* out, size_t step, f16 floor) {
    if constexpr (M * N > kSums) {      // pixels F to F + M of T, in two parts
        gemm<T, N, B, A, F, (M + 1) / 2>(rows, ks, k8, w, out, step, floor);
        gemm<T, N, B, A, F + (M + 1) / 2, M / 2>(rows, ks, k8, w, out, step, floor);
    } else gemm_block<M, N, B, A>(rows + F, T, ks, k8, w, reinterpret_cast<f16*>(reinterpret_cast<char*>(out) + F * step), step, all(floor));
}

template <int T, int N> void wino_block(const f16* x, const f16* w, f16* y, size_t k, size_t tile) {
#ifdef __aarch64__
    const void* rows[T];
    for (size_t t = 0; t < T; t++) rows[t] = x + t * tile;
    rpy_floats_sums[N == 1][T - 1](rows, 0, 1, k, w, y);
#else
    V sum[T][N];
    times<T>([&](auto t) RPY_IN_LAMBDA { times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = all(0); }); });
    for (size_t c = 0; c < k; c++, w += 8 * N) {
        V v[N];
        if (kSums == 12) times<N>([&](auto j) RPY_IN_LAMBDA { v[j] = load(w + 8 * j); });
        times<T>([&](auto t) RPY_IN_LAMBDA { const V a = all(*(x + t * tile + c)); times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = fma(a, kSums == 12 ? v[j] : load(w + 8 * j), sum[t][j]); }); });
    }
    times<T>([&](auto t) RPY_IN_LAMBDA { times<N>([&](auto j) RPY_IN_LAMBDA { vst1q_f16(y + (t * N + j) * 8, sum[t][j]); }); });
#endif
}
template <int T, int N> void wino_tiles(const f16* x, const f16* w, f16* y, size_t k) {
    if constexpr (T * N > kSums || T > 8) wino_tiles<(T + 1) / 2, N>(x, w, y, k), wino_tiles<T / 2, N>(x + (T + 1) / 2 * k, w, y + (T + 1) / 2 * N * 8, k);
    else wino_block<T, N>(x, w, y, k, k);
}
template <int T, int N> void wino_mul(const f16* x, const f16* w, f16* y, size_t k_bytes, size_t step_bytes, size_t n) {
    const size_t k = k_bytes / sizeof(f16);
    for (; n--; x += step_bytes / sizeof(f16), w += k * 8 * N, y += T * N * 8) wino_tiles<T, N>(x, w, y, k);
}

// ---- products of 16-bit integers, see src/nhwc.h ----
// Pixels F to F + M of T: y = act(sums of products scale unit + bias).
template <int T, int N, int A, bool B, int F, int M> __attribute__((noinline)) void pairs_block(const int16_t* const* rows, size_t ks, size_t k, const int16_t* q, const f16* scale, const f16* bias, f16* out, size_t step, f16 floor, f16 unit) {
    Sums sum[M][N];
    times<M>([&](auto t) RPY_IN_LAMBDA { times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = no_sums(); }); });
    for (size_t s = 0; s < ks; s++) {
        const int16_t* p[M];
        times<M>([&](auto t) RPY_IN_LAMBDA { p[t] = rows[s * T + F + t]; });
        for (size_t c = 0; c < k; c += 2, q += 16 * N)
            times<M>([&](auto t) RPY_IN_LAMBDA { const Two x = two_values(p[t] + c); times<N>([&](auto j) RPY_IN_LAMBDA { sum[t][j] = add_products(sum[t][j], x, q + 16 * j); }); });
    }
    times<M>([&](auto t) RPY_IN_LAMBDA { times<N>([&](auto j) RPY_IN_LAMBDA {
        in_register(sum[t][j]);         // else GCC 13 and 14 store every sum in every step where no activation follows
        const V s = vmulq_f16(load(scale + 8 * j), all(unit)), v = as_floats(sum[t][j]);
        vst1q_f16(reinterpret_cast<f16*>(reinterpret_cast<char*>(out) + (F + t) * step) + 8 * j, B ? activate<A>(fma(v, s, load(bias + 8 * j)), all(floor)) : vmulq_f16(v, s));
    }); });
}
template <int T, int N, int A, bool B, int F = 0, int M = T> RPY_IN void pairs_parts(const int16_t* const* rows, size_t ks, size_t k, const int16_t* q, const f16* scale, const f16* bias, f16* out, size_t step, f16 floor, f16 unit) {
    if constexpr (M * N > kSums) {
        pairs_parts<T, N, A, B, F, (M + 1) / 2>(rows, ks, k, q, scale, bias, out, step, floor, unit);
        pairs_parts<T, N, A, B, F + (M + 1) / 2, M / 2>(rows, ks, k, q, scale, bias, out, step, floor, unit);
    } else pairs_block<T, N, A, B, F, M>(rows, ks, k, q, scale, bias, out, step, floor, unit);
}
template <int T, int N, int A> void pairs(const int16_t* const* rows, size_t ks, size_t k8, const f16* w, f16* out, size_t step, f16 floor, f16 unit) {
    pairs_parts<T, N, A, true>(rows, ks, 8 * k8, reinterpret_cast<const int16_t*>(w + 16 * N), w + 8 * N, w, out, step, floor, unit);
}
// Sizes count 16-bit inputs, except the step of y, which is not needed: the outputs lie one after the other.
template <int T, int N> void wino_pairs(const int8_t* x, const void* weights, f16* y, size_t k, size_t step, size_t n, const f16* scales, size_t) {
    const int16_t* q = reinterpret_cast<const int16_t*>(x);
    const f16* w = static_cast<const f16*>(weights);
    for (size_t f = 0; f < n; f++, q += step, w += (k / 2 + 1) * 8 * N, y += T * N * 8) {
        const int16_t* rows[T];
        for (size_t t = 0; t < T; t++) rows[t] = q + t * k;
        pairs_parts<T, N, NONE, false>(rows, 1, k, reinterpret_cast<const int16_t*>(w + 8 * N), w, nullptr, y, 8 * N * sizeof(f16), 0, scales[f]);
    }
}

#ifdef __aarch64__
// ---- products of 8-bit integers, see src/nhwc.h ----
// Two products fit into 16 bits as long as no weight is -128; then pairs of them are added to the sums.
template <int T, int N, int A> void bytes_block(const int8_t* const* rows, size_t ks, size_t k, const f16* w, void* out, size_t step, f16 floor, const int32_t* const* start) {
    constexpr size_t n = 8 * N;
    alignas(16) int32_t sums[T * n] = {};
    if (start) for (size_t t = 0; t < T; t++) memcpy(sums + t * n, start[t], n * 4);
    rpy_bytes_sums[N == 1][T - 1](reinterpret_cast<const void* const*>(rows), T * 8, ks, k, w + 2 * n, sums);
    for (size_t t = 0; t < T; t++) {
        char* const to = static_cast<char*>(out) + t * step;
        if constexpr (A == BYTE_SUMS) memcpy(to, sums + t * n, n * 4);
        else for (size_t j = 0; j < n; j += 8) {
            const int32_t* const s = sums + t * n + j;
            vst1q_f16(reinterpret_cast<f16*>(to) + j, activate<A>(fma({vcvtq_f32_s32(vld1q_s32(s)), vcvtq_f32_s32(vld1q_s32(s + 4))}, load(w + n + j), load(w + j)), all(floor)));
        }
    }
}
#endif

// ---- transforms, see wino_six and wino_out in kernels/neon.py ----
constexpr float a1 = 0.75f, b1 = 1.5f, a2 = a1 * a1, b2 = b1 * b1;
template <class X, class Y> RPY_IN void six(X&& x, Y&& y) {     // x(0..5) -> y(i, result)
    const V x0 = x(0), x1 = x(1), x2 = x(2), x3 = x(3), x4 = x(4), x5 = x(5);
    const V sum = all(a2 + b2), product = all(a2 * b2);
    y(0, fma(x0, product, fnma(x2, sum, x4)));
    const V e = fnma(x2, all(b2), x4), o = vmulq_f16(fnma(x1, all(b2), x3), all(a1));
    y(1, vaddq_f16(e, o)), y(2, vsubq_f16(e, o));
    const V g = fnma(x2, all(a2), x4), u = vmulq_f16(fnma(x1, all(a2), x3), all(b1));
    y(3, vaddq_f16(g, u)), y(4, vsubq_f16(g, u));
    y(5, fma(x1, product, fnma(x3, sum, x5)));
}
template <class M, class Y> RPY_IN void four(M&& m, Y&& y) {    // without the powers of a
    const V m1 = m(1), m2 = m(2), m3 = m(3), m4 = m(4);
    const V s = vaddq_f16(m1, m2), d = vsubq_f16(m1, m2), t = vaddq_f16(m3, m4), e = vsubq_f16(m3, m4);
    y(0, vaddq_f16(vaddq_f16(m(0), s), t));
    y(1, fma(e, all(2), d)), y(2, fma(t, all(4), s)), y(3, fma(e, all(8), vaddq_f16(m(5), d)));
}
constexpr float power(int n) { return n ? a1 * power(n - 1) : 1; }

template <int A, bool P> void wino_out(const f16* in, const WinoOut* s, const f16* bias, f16 least) {
    const V floor = all(least);
    const size_t step = s->step / sizeof(f16), row = s->row / sizeof(f16), column = s->column / sizeof(f16), plus_row = s->plus_row / sizeof(f16), plus_column = s->plus_column / sizeof(f16);
    f16* y = s->y;
    const f16* plus = s->plus;
    for (size_t t = 0; t < s->tiles; t++, y += 4 * column, plus += P ? 4 * plus_column : 0)
        for (size_t v = 0; v < 8 * s->vectors; v += 8, in += 8) {
            V half[6][4];
            times<6>([&](auto r) RPY_IN_LAMBDA { four([&](int c) RPY_IN_LAMBDA { return load(in + size_t(6 * r + c) * step); }, [&](int c, V x) RPY_IN_LAMBDA { half[r][c] = x; }); });
            const V b = load(bias + v);
            times<4>([&](auto c) RPY_IN_LAMBDA {
                four([&](int r) RPY_IN_LAMBDA { return half[r][c]; }, [&](int r, V x) RPY_IN_LAMBDA {
                    x = activate<A>(fma(x, all(power(r + c)), b), floor);
                    if (P) x = vaddq_f16(x, load(plus + size_t(r) * plus_row + size_t(c) * plus_column + v));
                    vst1q_f16(y + size_t(r) * row + size_t(c) * column + v, x);
                });
            });
        }
}

// ---- depthwise ----
template <int K, int S, int P, int A> RPY_IN void depthwise_block(const f16* const* p, const size_t* steps, const f16* w, f16* out, size_t out_step, V floor) {
    V sum[P];
    times<P>([&](auto i) RPY_IN_LAMBDA { sum[i] = load(w + K * K * 8); });
    times<K>([&](auto r) RPY_IN_LAMBDA {              // every input is loaded once, for all pixels that need it
        const size_t s = steps[r];
        const f16* q = p[r];
        V v[K];
        times<K>([&](auto c) RPY_IN_LAMBDA { v[c] = load(w + (r * K + c) * 8); });
        times<(P - 1) * S + K>([&](auto column) RPY_IN_LAMBDA {
            const V x = load(q);
            q += s;
            times<K>([&](auto c) RPY_IN_LAMBDA {
                constexpr int from = decltype(column)::value - decltype(c)::value;
                if constexpr (from >= 0 && from % S == 0 && from / S < P) sum[from / S] = fma(x, v[c], sum[from / S]);
            });
        });
    });
    times<P>([&](auto i) RPY_IN_LAMBDA { vst1q_f16(out + i * out_step, activate<A>(sum[i], floor)); });
}
template <int K, int S, int A> void depthwise_row(const f16* const* rows, const f16* w, f16* out, size_t, size_t out_step, size_t n, const size_t* row_step, f16 least) {
    const f16* p[K];
    size_t steps[K];
    for (int r = 0; r < K; r++) p[r] = rows[r], steps[r] = row_step[r] / sizeof(f16);
    out_step /= sizeof(f16);
    const V floor = all(least);
    auto next = [&](size_t pixels) { for (int r = 0; r < K; r++) p[r] += pixels * S * steps[r]; out += pixels * out_step, n -= pixels; };
    while (n >= kPixels) depthwise_block<K, S, kPixels, A>(p, steps, w, out, out_step, floor), next(kPixels);
    if (n >= 4) depthwise_block<K, S, 4, A>(p, steps, w, out, out_step, floor), next(4);
    while (n) depthwise_block<K, S, 1, A>(p, steps, w, out, out_step, floor), next(1);
}
}  // namespace

extern "C" {
#define ROW(N, B, A) {gemm<1, N, B, A>, gemm<2, N, B, A>, gemm<3, N, B, A>, gemm<4, N, B, A>, gemm<5, N, B, A>, gemm<6, N, B, A>, gemm<7, N, B, A>, gemm<8, N, B, A>}
#define BOTH(B, A) ROW(2, B, A), ROW(1, B, A)
const GemmFn rpy_gemm_table[14][8] = {BOTH(BIAS, NONE), BOTH(BIAS, SILU), BOTH(PLAIN, NONE), BOTH(PLUS, NONE), BOTH(PLUS, SILU), BOTH(BIAS, RELU), BOTH(PLUS, RELU)};
#define MUL(N) {wino_mul<1, N>, wino_mul<2, N>, wino_mul<3, N>, wino_mul<4, N>, wino_mul<5, N>, wino_mul<6, N>, wino_mul<7, N>, wino_mul<8, N>, wino_mul<9, N>, wino_mul<10, N>, wino_mul<11, N>, wino_mul<12, N>}
WinoMul* const rpy_wino_mul_table[2][kTiles] = {MUL(2), MUL(1)};

#define PAIRS(N, A) {pairs<1, N, A>, pairs<2, N, A>, pairs<3, N, A>, pairs<4, N, A>, pairs<5, N, A>, pairs<6, N, A>}
const PairFn rpy_pairs_table[6][kRun] = {PAIRS(2, NONE), PAIRS(1, NONE), PAIRS(2, SILU), PAIRS(1, SILU), PAIRS(2, RELU), PAIRS(1, RELU)};
#define DOT(N) {wino_pairs<1, N>, wino_pairs<2, N>, wino_pairs<3, N>, wino_pairs<4, N>, wino_pairs<5, N>, wino_pairs<6, N>, wino_pairs<7, N>, wino_pairs<8, N>, wino_pairs<9, N>, wino_pairs<10, N>, wino_pairs<11, N>, wino_pairs<12, N>}
WinoDot* const rpy_wino_dot_table[2][RPY_DOT_TILES] = {DOT(2), DOT(1)};
#ifdef __aarch64__
#define BYTES(N, A) {bytes_block<1, N, A>, bytes_block<2, N, A>, bytes_block<3, N, A>, bytes_block<4, N, A>}
const BytesFn rpy_bytes_table[4][2][kBytesRun] = {{BYTES(2, NONE), BYTES(1, NONE)}, {BYTES(2, SILU), BYTES(1, SILU)}, {BYTES(2, RELU), BYTES(1, RELU)}, {BYTES(2, BYTE_SUMS), BYTES(1, BYTE_SUMS)}};
void rpy_to_bytes(const f16* x, int8_t* q, size_t pixels, size_t vectors, size_t step, const f16* scales) {
    for (; pixels--; x += step) for (size_t v = 0; v < vectors; v++, q += 8) {
        const V a = fma(load(x + 8 * v), load(scales + 16 * v + 8), load(scales + 16 * v));
        vst1_s8(q, vqmovn_s16(vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(a.l)), vcvtnq_s32_f32(a.h))));
    }
}
#endif
f16 rpy_largest(const f16* x, size_t pixels, size_t vectors, size_t step) {
    V top = all(0);
    for (; pixels--; x += step) for (size_t v = 0; v < 8 * vectors; v += 8) top = vmaxq_f16(top, vabsq_f16(load(x + v)));
    return vmaxvq_f16(top);
}
void rpy_to_pairs(const f16* x, int16_t* q, size_t pixels, size_t vectors, size_t step, f16 scale) {
    const V s = all(scale);
    for (; pixels--; x += step) for (size_t v = 0; v < 8 * vectors; v += 8, q += 8) store_rounded(q, vmulq_f16(load(x + v), s));
}
// Every frequency has a scale of its own: scales get what a unit is worth.
void rpy_wino_quantize(const f16* x, int8_t* to, size_t vectors, size_t frequencies, f16* scales) {
    int16_t* q = reinterpret_cast<int16_t*>(to);
    for (size_t f = 0; f < frequencies; f++, x += 8 * vectors, q += 8 * vectors) {
        const f16 top = std::max(rpy_largest(x, 1, vectors, 0), 1e-20f);
        scales[f] = top / kInput;
        rpy_to_pairs(x, q, 1, vectors, 0, kInput / top);
    }
}

// carry: per vector of channels 4 columns with 6 vertical transforms each; two of them belong to a tile, the other two to the next one.
void rpy_wino_start(const f16* const* pixels, f16* carry, size_t vectors) {
    for (size_t v = 0; v < 8 * vectors; v += 8, carry += 24 * 8)
        for (int c = 0; c < 2; c++)
            six([&](int r) RPY_IN_LAMBDA { return load(pixels[6 * c + r] + v); }, [&](int f, V x) RPY_IN_LAMBDA { vst1q_f16(carry + (6 * c + f) * 8, x); });
}
void rpy_wino_in(const WinoIn* s, f16* out) {
    const size_t column = s->column / sizeof(f16), step = s->step / sizeof(f16), tile = s->tile_step / sizeof(f16);
    ptrdiff_t other = s->other / ptrdiff_t(sizeof(f16));
    f16* carry = s->carry;
    for (size_t t = 0; t < s->tiles; t++, carry += other, other = -other)
        for (size_t v = 0; v < s->vectors; v++) {
            f16 *const old = carry + v * 24 * 8, *const kept = old + other, *const to = out + t * tile + v * 8;
            const size_t from = 4 * t * column + 8 * v;
            V x[4][6];
            times<4>([&](auto c) RPY_IN_LAMBDA {
                six([&](int r) RPY_IN_LAMBDA { return load(s->rows[r] + from + c * column); }, [&](int f, V y) RPY_IN_LAMBDA {
                    x[c][f] = y;
                    if (c >= 2) vst1q_f16(kept + ((c - 2) * 6 + f) * 8, y);
                });
            });
            times<6>([&](auto r) RPY_IN_LAMBDA {
                six([&](int c) RPY_IN_LAMBDA { return c < 2 ? load(old + (6 * c + r) * 8) : x[c - 2][r]; }, [&](int f, V y) RPY_IN_LAMBDA { vst1q_f16(to + size_t(6 * r + f) * step, y); });
            });
        }
}
#define OUT(name, A, P) void name(const f16* in, const WinoOut* s, const f16* bias, f16 floor) { wino_out<A, P>(in, s, bias, floor); }
OUT(rpy_wino_out, NONE, false) OUT(rpy_wino_out_silu, SILU, false) OUT(rpy_wino_out_relu, RELU, false)
OUT(rpy_wino_out_plus, NONE, true) OUT(rpy_wino_out_silu_plus, SILU, true) OUT(rpy_wino_out_relu_plus, RELU, true)
#define DW(name, K, S, A) void name(const f16* const* rows, const f16* w, f16* out, size_t step, size_t out_step, size_t n, const size_t* row_step, f16 floor) { depthwise_row<K, S, A>(rows, w, out, step, out_step, n, row_step, floor); }
#define DW3(K, S) DW(rpy_dw##K##s##S, K, S, NONE) DW(rpy_dw##K##s##S##_silu, K, S, SILU) DW(rpy_dw##K##s##S##_relu, K, S, RELU)
DW3(3, 1) DW3(3, 2) DW3(5, 1) DW3(5, 2)
}
}  // namespace rpy
#endif
