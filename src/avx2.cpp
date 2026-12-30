// The kernels of kernels/neon.py for x86 with AVX2 and FMA, behind the same interface: see src/nhwc.h and src/layers.h. Built from the same formulas;
// 16 registers instead of 32 make the blocks smaller: 6 pixels or tiles of 16 outputs, 12 sums, 2 weights and one input.
#ifdef __AVX2__
#include <utility>

#include "layers.h"

namespace rpy {
namespace {
#define RPY_IN inline __attribute__((always_inline))
#define RPY_IN_LAMBDA __attribute__((always_inline))
RPY_IN V load(const f16* p) { return _mm256_loadu_ps(p); }
RPY_IN V fma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }        // a b + c
RPY_IN V fnma(V a, V b, V c) { return _mm256_fnmadd_ps(a, b, c); }      // c - a b
RPY_IN V all(float v) { return _mm256_set1_ps(v); }
template <int A> RPY_IN V activate(V v, V floor) {
    if constexpr (A == SILU) return Silu()(v);
    else if constexpr (A == RELU) return _mm256_max_ps(v, floor);
    else return v;
}
template <int N, class F> RPY_IN void times(F&& f) {        // f(0) ... f(N - 1), each with a constant
    [&]<int... I>(std::integer_sequence<int, I...>) RPY_IN_LAMBDA { (f(std::integral_constant<int, I>()), ...); }(std::make_integer_sequence<int, N>());
}

// ---- products ----
enum Begin { BIAS, PLAIN, PLUS };
template <int T, int N, Begin B, int A> void gemm_block(const f16* const* rows, size_t all_rows, size_t ks, size_t k8, const f16* w, f16* out, size_t step, V floor) {
    V sum[T][N];
    times<T>([&](auto t) { times<N>([&](auto j) { sum[t][j] = _mm256_setzero_ps(); }); });
    const f16* const bias = w;
    if (B == BIAS) w += 8 * N;
    for (size_t s = 0; s < ks; s++, rows += all_rows) {
        const f16* p[T];
        times<T>([&](auto t) { p[t] = rows[t]; });
        for (size_t c = 0; c < 8 * k8; c++, w += 8 * N) {
            V v[N];
            times<N>([&](auto j) { v[j] = load(w + 8 * j); });
            times<T>([&](auto t) { const V x = _mm256_broadcast_ss(p[t] + c); times<N>([&](auto j) { sum[t][j] = fma(x, v[j], sum[t][j]); }); });
        }
    }
    times<T>([&](auto t) {
        times<N>([&](auto j) {
            V v = sum[t][j];
            if (B == BIAS) v = _mm256_add_ps(v, load(bias + 8 * j));
            if (B == PLUS) v = _mm256_add_ps(v, load(rows[t] + 8 * j));
            _mm256_storeu_ps(reinterpret_cast<f16*>(reinterpret_cast<char*>(out) + t * step) + 8 * j, activate<A>(v, floor));
        });
    });
}
template <int T, int N, Begin B, int A> void gemm(const f16* const* rows, size_t ks, size_t k8, const f16* w, f16* out, size_t step, f16 floor) {
    constexpr int F = N == 2 && T > kRun ? 4 : T;           // 7 and 8 pixels in two parts
    gemm_block<F, N, B, A>(rows, T, ks, k8, w, out, step, all(floor));
    if constexpr (F < T) gemm_block<T - F, N, B, A>(rows + F, T, ks, k8, w, reinterpret_cast<f16*>(reinterpret_cast<char*>(out) + F * step), step, all(floor));
}

template <int T, int N> void wino_block(const f16* x, const f16* w, f16* y, size_t k, size_t tile) {
    V sum[T][N];
    times<T>([&](auto t) { times<N>([&](auto j) { sum[t][j] = _mm256_setzero_ps(); }); });
    for (size_t c = 0; c < k; c++, w += 8 * N) {
        V v[N];
        times<N>([&](auto j) { v[j] = load(w + 8 * j); });
        times<T>([&](auto t) { const V a = _mm256_broadcast_ss(x + t * tile + c); times<N>([&](auto j) { sum[t][j] = fma(a, v[j], sum[t][j]); }); });
    }
    times<T>([&](auto t) { times<N>([&](auto j) { _mm256_storeu_ps(y + (t * N + j) * 8, sum[t][j]); }); });
}
template <int T, int N> void wino_mul(const f16* x, const f16* w, f16* y, size_t k_bytes, size_t step_bytes, size_t n) {
    constexpr int F = T <= 6 ? T : (T + 1) / 2;
    const size_t k = k_bytes / sizeof(f16);
    for (; n--; x += step_bytes / sizeof(f16), w += k * 8 * N, y += T * N * 8) {
        wino_block<F, N>(x, w, y, k, k);
        if constexpr (F < T) wino_block<T - F, N>(x + F * k, w, y + F * N * 8, k, k);
    }
}

// ---- transforms, see wino_six and wino_out in kernels/neon.py ----
constexpr float a1 = 0.75f, b1 = 1.5f, a2 = a1 * a1, b2 = b1 * b1;
template <class X, class Y> RPY_IN void six(X&& x, Y&& y) {     // x(0..5) -> y(i, result)
    const V x0 = x(0), x1 = x(1), x2 = x(2), x3 = x(3), x4 = x(4), x5 = x(5);
    const V sum = all(a2 + b2), product = all(a2 * b2);
    y(0, fma(x0, product, fnma(x2, sum, x4)));
    const V e = fnma(x2, all(b2), x4), o = _mm256_mul_ps(fnma(x1, all(b2), x3), all(a1));
    y(1, _mm256_add_ps(e, o)), y(2, _mm256_sub_ps(e, o));
    const V g = fnma(x2, all(a2), x4), u = _mm256_mul_ps(fnma(x1, all(a2), x3), all(b1));
    y(3, _mm256_add_ps(g, u)), y(4, _mm256_sub_ps(g, u));
    y(5, fma(x1, product, fnma(x3, sum, x5)));
}
template <class M, class Y> RPY_IN void four(M&& m, Y&& y) {    // without the powers of a
    const V m1 = m(1), m2 = m(2), m3 = m(3), m4 = m(4);
    const V s = _mm256_add_ps(m1, m2), d = _mm256_sub_ps(m1, m2), t = _mm256_add_ps(m3, m4), e = _mm256_sub_ps(m3, m4);
    y(0, _mm256_add_ps(_mm256_add_ps(m(0), s), t));
    y(1, fma(e, all(2), d)), y(2, fma(t, all(4), s)), y(3, fma(e, all(8), _mm256_add_ps(m(5), d)));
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
            times<6>([&](auto r) { four([&](int c) RPY_IN_LAMBDA { return load(in + size_t(6 * r + c) * step); }, [&](int c, V x) RPY_IN_LAMBDA { half[r][c] = x; }); });
            const V b = load(bias + v);
            times<4>([&](auto c) {
                four([&](int r) RPY_IN_LAMBDA { return half[r][c]; }, [&](int r, V x) RPY_IN_LAMBDA {
                    x = activate<A>(fma(x, all(power(r + c)), b), floor);
                    if (P) x = _mm256_add_ps(x, load(plus + size_t(r) * plus_row + size_t(c) * plus_column + v));
                    _mm256_storeu_ps(y + size_t(r) * row + size_t(c) * column + v, x);
                });
            });
        }
}

// ---- depthwise ----
template <int K, int P, int A> RPY_IN void depthwise_block(const f16* const* p, const size_t* steps, int stride, const f16* w, f16* out, size_t out_step, V floor) {
    V sum[P];
    times<P>([&](auto i) { sum[i] = load(w + K * K * 8); });
    times<K>([&](auto r) {
        const size_t s = steps[r];
        times<K>([&](auto c) {
            const V v = load(w + (r * K + c) * 8);
            times<P>([&](auto i) { sum[i] = fma(v, load(p[r] + size_t(i * stride + c) * s), sum[i]); });
        });
    });
    times<P>([&](auto i) { _mm256_storeu_ps(out + i * out_step, activate<A>(sum[i], floor)); });
}
template <int K, int S, int A> void depthwise_row(const f16* const* rows, const f16* w, f16* out, size_t, size_t out_step, size_t n, const size_t* row_step, f16 least) {
    const f16* p[K];
    size_t steps[K];
    for (int r = 0; r < K; r++) p[r] = rows[r], steps[r] = row_step[r] / sizeof(f16);
    out_step /= sizeof(f16);
    const V floor = all(least);
    auto next = [&](size_t pixels) { for (int r = 0; r < K; r++) p[r] += pixels * S * steps[r]; out += pixels * out_step, n -= pixels; };
    while (n >= 8) depthwise_block<K, 8, A>(p, steps, S, w, out, out_step, floor), next(8);
    if (n >= 4) depthwise_block<K, 4, A>(p, steps, S, w, out, out_step, floor), next(4);
    while (n) depthwise_block<K, 1, A>(p, steps, S, w, out, out_step, floor), next(1);
}
}  // namespace

extern "C" {
#define ROW(N, B, A) {gemm<1, N, B, A>, gemm<2, N, B, A>, gemm<3, N, B, A>, gemm<4, N, B, A>, gemm<5, N, B, A>, gemm<6, N, B, A>, gemm<7, N, B, A>, gemm<8, N, B, A>}
#define BOTH(B, A) ROW(2, B, A), ROW(1, B, A)
const GemmFn rpy_gemm_table[14][8] = {BOTH(BIAS, NONE), BOTH(BIAS, SILU), BOTH(PLAIN, NONE), BOTH(PLUS, NONE), BOTH(PLUS, SILU), BOTH(BIAS, RELU), BOTH(PLUS, RELU)};
#define MUL(N) {wino_mul<1, N>, wino_mul<2, N>, wino_mul<3, N>, wino_mul<4, N>, wino_mul<5, N>, wino_mul<6, N>, wino_mul<7, N>, wino_mul<8, N>, wino_mul<9, N>, wino_mul<10, N>, wino_mul<11, N>, wino_mul<12, N>}
WinoMul* const rpy_wino_mul_table[2][kTiles] = {MUL(2), MUL(1)};

// carry: per vector of channels 4 columns with 6 vertical transforms each; two of them belong to a tile, the other two to the next one.
void rpy_wino_start(const f16* const* pixels, f16* carry, size_t vectors) {
    for (size_t v = 0; v < 8 * vectors; v += 8, carry += 24 * 8)
        for (int c = 0; c < 2; c++)
            six([&](int r) RPY_IN_LAMBDA { return load(pixels[6 * c + r] + v); }, [&](int f, V x) RPY_IN_LAMBDA { _mm256_storeu_ps(carry + (6 * c + f) * 8, x); });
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
            times<4>([&](auto c) {
                six([&](int r) RPY_IN_LAMBDA { return load(s->rows[r] + from + c * column); }, [&](int f, V y) RPY_IN_LAMBDA {
                    x[c][f] = y;
                    if (c >= 2) _mm256_storeu_ps(kept + ((c - 2) * 6 + f) * 8, y);
                });
            });
            times<6>([&](auto r) {
                six([&](int c) RPY_IN_LAMBDA { return c < 2 ? load(old + (6 * c + r) * 8) : x[c - 2][r]; }, [&](int f, V y) RPY_IN_LAMBDA { _mm256_storeu_ps(to + size_t(6 * r + f) * step, y); });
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
