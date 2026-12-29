// The 8-bit convolutions against the same integer arithmetic in scalar code: odd sizes, padding channels, split ranges,
// inputs beyond the calibrated range. Then with 8-bit maps: inputs in 8 bits have to give the same outputs bit by bit, outputs in
// 8 bits are compared with the rounded exact ones.
#include <cstdio>
#include <random>

#include "layers.h"
using namespace rpy;

enum Kind { ONE, THREE, UPSAMPLE, IMAGE, POOL_THREE };
struct Case { Kind kind; int c, o, h, w, s, cu, act; int side = 3; uint32_t border = 0; };     // side of the filter on the image, colour around it

template <class T> T* aligned(std::vector<T>& v, size_t n) {
    v.assign(n + 128, 0);
    return reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
}

// Winograd with 8-bit products: the two kernels against scalar code, then whole layers against the plain convolution.
static Act limited(int act) { return act == FLOOR ? Act(RELU, f16(-0.4)) : Act(act); }
static double activated(int act, double v) { return act == RELU ? std::max(v, 0.) : act == FLOOR ? std::max(v, double(f16(-0.4))) : act ? v / (1 + std::exp(-v)) : v; }
static int test_wino() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1, 1);
    int bad = 0;
    for (auto [T, K, n] : {std::tuple{1, 32, 36}, {5, 32, 36}, {10, 40, 7}, {7, 80, 36}, {3, 128, 36}, {9, 48, 1}}) {
        const int N = T * K;
        std::vector<f16> xv(size_t(n * N)), scales(40);
        std::vector<int8_t> q(size_t(n * N) + 1, 55);
        for (int f = 0; f < n; f++) for (int i = 0; i < N; i++) xv[size_t(f * N + i)] = f16(f == 3 ? 0 : std::ldexp(d(rng), f % 12 - 6));
        rpy_wino_quantize(xv.data(), q.data(), size_t(N / 8), size_t(n), scales.data());
        double worst = 0;
        for (int f = 0; f < n; f++) {
            double most = 1 / 128.;
            for (int i = 0; i < N; i++) most = std::max(most, std::fabs(double(xv[size_t(f * N + i)])));
            worst = std::max(worst, std::fabs(double(scales[size_t(f)]) * 127 / most - 1) * 100);
            for (int i = 0; i < N; i++) worst = std::max(worst, std::fabs(double(xv[size_t(f * N + i)]) * 127 / most - q[size_t(f * N + i)]));
        }
        const bool ok = worst < 0.57 && q.back() == 55;        // half a step and the rounding of the inverse scale
        bad += !ok;
        printf("%s winograd quantize %2d tiles, %3d channels, %2d frequencies: max error %.3f steps\n", ok ? "PASS" : "FAIL", T, K, n, worst);
    }
    for (int O : {8, 16})
        for (int T = 1; T <= kDotTiles; T++)
            for (int K : {8, 32, 40, 128}) {
                const int n = 5, xt = T * K + 24, yt = T * O + 8;
                std::vector<int8_t> x(size_t(n * xt));
                std::vector<double> W(size_t(n * O * K));
                std::vector<f16> w(size_t(n * (K / 2 + 1) * O)), y(size_t(n * yt), f16(77)), scales(n);
                for (auto& v : x) v = int8_t(int(rng() % 255) - 127);
                for (int f = 0; f < n; f++) {
                    scales[size_t(f)] = f16(0.01 * (f + 1));
                    for (int o = 0; o < O; o++) for (int k = 0; k < K; k++) W[size_t((f * O + o) * K + k)] = std::ldexp(d(rng), -(o % 5));
                    pack_wino_dot(&w[size_t(f * (K / 2 + 1) * O)], O, K, [&](int o, int k) { return W[size_t((f * O + o) * K + k)]; });
                }
                rpy_wino_dot_table[O == 8][T - 1](x.data(), w.data(), y.data(), size_t(K), size_t(xt), size_t(n), scales.data(), size_t(yt) * 2);
                double worst = 0;
                for (int f = 0; f < n; f++)
                    for (int i = 0; i < yt; i++) {
                        const f16* g = &w[size_t(f * (K / 2 + 1) * O)];
                        const int8_t* packed = reinterpret_cast<const int8_t*>(g + O);
                        const int t = i / O, o = i % O;
                        double v = 0;
                        if (i < T * O) for (int k = 0; k < K; k++) v += x[size_t(f * xt + t * K + k)] * packed[(k / 4 * O + o) * 4 + k % 4];
                        const double unit = double(scales[size_t(f)]) * double(g[o]) / 256, e = i < T * O ? std::fabs(v * unit - double(y[size_t(f * yt + i)])) / std::max(256 * unit, std::fabs(v * unit)) : std::fabs(double(y[size_t(f * yt + i)]) - 77);
                        worst = std::max(worst, std::isnan(e) ? 1e9 : e);
                    }
                const bool ok = worst < 0.0025;
                bad += !ok;
                if (!ok || K == 40) printf("%s winograd products %d tiles, %3d -> %2d: max error %.5f (relative above 1)\n", ok ? "PASS" : "FAIL", T, K, O, worst);
            }
    for (auto [c, o, h, w, act, plus] : {std::tuple{32, 32, 20, 20, SILU, true}, {64, 80, 8, 80, SILU, false}, {45, 21, 13, 13, NONE, true}, {80, 24, 7, 34, SILU, true}, {128, 64, 4, 90, NONE, false}, {64, 48, 13, 13, RELU, false}, {48, 48, 13, 13, FLOOR, true}, {40, 40, 16, 11, RELU, true}}) {
        const int K = round_up(c, 8), O = round_up(o, 8), size = h * w;
        std::vector<f16> xv, yv, zv, pv, wv, dv, bv, sv;
        const Map x{aligned(xv, size_t(size * K)), c, h, w, K}, y{aligned(yv, size_t(size * O)), o, h, w, O}, z{aligned(zv, size_t(size * O)), o, h, w, O}, p{aligned(pv, size_t(size * O)), o, h, w, O};
        for (auto* v : {&xv, &pv}) for (auto& e : *v) e = f16(d(rng));
        std::vector<double> W(size_t(O * K * 9));
        for (int q = 0; q < o; q++) for (int k = 0; k < c; k++) for (int t = 0; t < 9; t++) W[size_t((q * K + k) * 9 + t)] = double(d(rng)) / std::sqrt(9. * c);
        const double A = 0.5625, B = 2.25, na = 1 / (2 * A * (A - B)), nb = 1 / (2 * B * (B - A));
        const double G[6][3] = {{1 / (A * B), 0, 0}, {na, 0.75 * na, A * na}, {na, -0.75 * na, A * na}, {nb, 1.5 * nb, B * nb}, {nb, -1.5 * nb, B * nb}, {0, 0, 64 / 27.}};
        f16 *f = aligned(wv, size_t(36 * (K / 2 + 1) * O)), *e = aligned(dv, size_t((9 * K + 1) * O)), *b = aligned(bv, size_t(O)), *const w0 = f, *const d0 = e;
        for (int q = 0; q < o; q++) b[q] = f16(d(rng));
        for (int g = 0, n; g < O; g += n) {
            n = O - g <= 8 ? 8 : 16;
            for (int t = 0; t < 36; t++, f += (K / 2 + 1) * n) pack_wino_dot(f, n, K, [&](int q, int k) { double v = 0; for (int a = 0; a < 9; a++) v += G[t / 6][a / 3] * G[t % 6][a % 3] * W[size_t(((g + q) * K + k) * 9 + a)]; return v; });
            for (int q = 0; q < n; q++) *e++ = b[g + q];
            for (int t = 0; t < 9; t++) for (int k = 0; k < K; k++) for (int q = 0; q < n; q++) *e++ = f16(W[size_t(((g + q) * K + k) * 9 + t)]);
        }
        conv_direct(x, z, 3, 1, 1, d0, limited(act), 0, size);
        const int rows = (h + 3) / 4;
        for (auto [r0, r1] : {std::pair{0, rows / 2}, {rows / 2, rows}}) conv_wino(x, y, w0, b, plus ? &p : nullptr, limited(act), r0, r1, aligned(sv, wino_scratch(c, true)), true);
        double se = 0, ss = 0;
        for (int i = 0; i < size; i++) for (int q = 0; q < o; q++) {
            const double v = double(z.p[i * O + q]) + (plus ? double(p.p[i * O + q]) : 0), r = v - double(y.p[i * O + q]);
            se += r * r, ss += v * v;
        }
        // For noise with standard deviation 1 in each frequency: the steps are the largest value / 127 (about 4.5 for the many inputs, 3.3 for the weights)
        // or what pack_wino_dot derives from the mean 0.8; an error is a step / sqrt(12), and the output transform makes it at most 2.5 times as large.
        const double step = std::max(3.3 / 127, 0.5 * 0.8 * K / (1032 - K / 2)), limit = 2.5 * std::hypot(4.5 / 127, step) / std::sqrt(12.), error = std::sqrt(se / ss);
        const bool ok = error < limit;
        bad += !ok;
        printf("%s winograd in 8 bits %3d -> %2d %dx%d act %d residual %d: relative rms error %.4f, limit %.4f\n", ok ? "PASS" : "FAIL", c, o, w, h, act, plus, error, limit);
    }
    return bad;
}

int main() {
    const FlushSubnormals zero;
    const char* names[] = {"1x1", "3x3", "1x1 + upsampled", "image", "mean + 3x3"};
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> d(-1, 1);
    std::vector<Case> cases;
    for (int act : {NONE, SILU, RELU, FLOOR}) {
        for (auto [c, o, h, w] : {std::tuple{16, 32, 7, 9}, {21, 80, 5, 5}, {48, 24, 10, 13}, {8, 16, 3, 3}, {40, 8, 4, 10}, {256, 40, 6, 21}}) cases.push_back({ONE, c, o, h, w, 1, 0, act});
        for (auto [c, o, h, w, s] : {std::tuple{40, 32, 9, 15, 2}, {8, 8, 16, 16, 2}, {64, 48, 16, 12, 2}, {128, 24, 8, 40, 2}, {16, 16, 8, 9, 1}, {21, 37, 7, 7, 1}}) cases.push_back({THREE, c, o, h, w, s, 0, act});
        for (auto [c, o, h, w, s] : {std::tuple{40, 32, 9, 15, 2}, {8, 8, 15, 15, 2}, {64, 48, 15, 11, 2}, {21, 16, 7, 6, 1}}) cases.push_back({POOL_THREE, c, o, h, w, s, 0, act});
        for (auto [c, cu, o, h, w] : {std::tuple{16, 32, 32, 8, 12}, {24, 8, 40, 6, 10}, {40, 21, 13, 4, 4}}) cases.push_back({UPSAMPLE, c, o, h, w, 1, cu, act});
        for (auto [o, h, w, s] : {std::tuple{16, 12, 18, 2}, {24, 9, 11, 2}, {8, 16, 16, 2}, {16, 7, 6, 1}}) cases.push_back({IMAGE, 3, o, h, w, s, 0, act});
        for (int side : {3, 6}) for (int i = 0; i < 12; i++) cases.push_back({IMAGE, 3, 1 + int(rng() % 40), 4 + int(rng() % 30), 4 + int(rng() % 90), 2, 0, act, side, uint32_t(rng() % (1 << 24))});
    }
    int bad = test_wino();
    for (const Case& q : cases) {
        const bool pooled = q.kind == POOL_THREE;
        const int k = q.kind == IMAGE ? q.side : q.kind == THREE || pooled ? 3 : 1, pad = (k - 1) / 2, K = round_up(q.c, 8), U = round_up(q.cu, 8), O = round_up(q.o, 8), all = q.c + q.cu;
        const int oh = (q.h + 2 * pad - k) / q.s + 1, ow = (q.w + 2 * pad - k) / q.s + 1, kk = k * k;
        std::vector<f16> xv, uv, yv, wv, sv, xb, ub, yb;
        std::vector<uint8_t> image(size_t(q.h) * q.w * 3);
        for (auto& v : image) v = uint8_t(rng());
        const Map x{aligned(xv, size_t(q.h + pooled) * (q.w + pooled) * (K + 8)), q.c, q.h + pooled, q.w + pooled, K + 8}, u{aligned(uv, size_t(q.h) * q.w * (U + 8)), q.cu, q.h / 2, q.w / 2, U + 8}, y{aligned(yv, size_t(oh) * ow * (O + 16)), q.o, oh, ow, O + 16};
        std::vector<float> inv(static_cast<size_t>(all)), z0(inv);
        for (size_t c = 0; c < inv.size(); c++) inv[c] = float(f16(q.kind == IMAGE ? 255 : 100 + 90 * d(rng))), z0[c] = q.kind == IMAGE ? -128 : std::round(60 * d(rng));  // often too narrow
        for (auto* v : {&xv, &uv}) for (auto& e : *v) e = f16(d(rng));
        for (auto& e : yv) e = f16(77);
        std::vector<double> W(size_t(q.o) * all * kk);
        std::vector<int> W8(W.size());
        std::vector<DotOutput> out(static_cast<size_t>(O));
        for (auto& v : W) v = d(rng);
        for (int o = 0; o < q.o; o++) {
            const double size = std::ldexp(1, -(o % 6));  // small outputs too: their scale must not become subnormal
            for (int c = 0; c < all * kk; c++) W[size_t(o) * all * kk + c] *= size;
            double top = 0;
            for (int c = 0; c < all; c++) for (int t = 0; t < kk; t++) top = std::max(top, std::fabs(W[(size_t(o) * all + c) * kk + t] / inv[size_t(c)]));
            auto& u = out[size_t(o)];
            u = {double(f16(std::max(top / 127, size * 12.0 * std::sqrt(double(all * kk)) / (1 << 18)) * 256.5)) / 256, std::round((1 << 17) + 9000 * d(rng)), 3 * d(rng)};
            for (int c = 0; c < all; c++) for (int t = 0; t < kk; t++) W8[(size_t(o) * all + c) * kk + t] = int(std::lround(W[(size_t(o) * all + c) * kk + t] / inv[size_t(c)] / u.unit));
        }
        auto weight = [&](int o, int c, int t) { return o < q.o && c < all ? W8[(size_t(o) * all + c) * kk + t] : 0; };
        f16 *const w = aligned(wv, size_t(2) * (K + U) + size_t(O) * (24 + (k > 1 ? kk * std::max(K, 4) : K + U)) / 2 + 64);
        auto zeros = [&](int from, int n, int repeat) { std::vector<int> z; for (int i = 0; i < repeat * round_up(n, 8); i++) z.push_back(i % round_up(n, 8) < n ? int(z0[size_t(from + i % round_up(n, 8))]) : 0); return z; };
        f16* buf = aligned(sv, 200000);
        const int half = oh / 2, m = oh * ow * 2 / 5;
        auto compute = [&](const Map& x, const Map& u, const Map& y) {
        if (q.kind == ONE || q.kind == THREE || pooled) {
            pack_scales(inv.data(), z0.data(), q.c, w);
            const auto z = zeros(0, q.c, kk);
            dot_groups(kk * K, O, reinterpret_cast<const char*>(w + 2 * K), [&](int g, bool eight, const char* p) {
                pack_group(const_cast<char*>(p), eight ? 8 : 16, kk * K, dot_low(kk * K, y.bytes), &out[size_t(g)], z.data(), [&](int o, int i) { return i % K < q.c ? weight(g + o, i % K, i / K) : 0; }); });
            if (k == 1) for (auto [a, b] : {std::pair{0, m}, {m, oh * ow}}) conv_dot1(x, y, w, limited(q.act), a, b, buf);
            else for (auto [a, b] : {std::pair{0, half}, {half, oh}}) conv_dot3(x, y, q.s, w, limited(q.act), a, b, buf, pooled);
        } else if (q.kind == UPSAMPLE) {
            pack_scales(inv.data(), z0.data(), q.c, w);
            pack_scales(inv.data() + q.c, z0.data() + q.c, q.cu, w + 2 * K);
            const auto z = zeros(0, q.c, 1), zu = zeros(q.c, q.cu, 1);
            char *const wu = reinterpret_cast<char*>(w + 2 * (K + U)), *const wx = wu + size_t(O) * (12 + U);
            dot_groups(K, O, wx, [&](int g, bool eight, const char* p) {
                pack_group(const_cast<char*>(p), eight ? 8 : 16, K, dot_low(K + U, y.bytes), &out[size_t(g)], z.data(), [&](int o, int i) { return i < q.c ? weight(g + o, i, 0) : 0; });
                pack_group(wu + size_t(g) * (12 + U), eight ? 8 : 16, U, dot_low(K + U, y.bytes), &out[size_t(g)], zu.data(), [&](int o, int i) { return i < q.cu ? weight(g + o, q.c + i, 0) : 0; }, p); });
            conv_dot_upsample(x, u, y, w, limited(q.act), 0, 2, buf);
            conv_dot_upsample(x, u, y, w, limited(q.act), 2, oh, buf);
        } else {
            const int run = rgb_run(k);
            const std::vector<int> z(size_t(k * run), -128);
            dot_groups(k * run, O, reinterpret_cast<const char*>(w), [&](int g, bool eight, const char* p) {
                pack_group(const_cast<char*>(p), eight ? 8 : 16, k * run, dot_rgb_low(y.bytes), &out[size_t(g)], z.data(), [&](int o, int i) { return i % run < 3 * k ? weight(g + o, i % run % 3, i / run * k + i % run / 3) : 0; }); });
            for (auto [a, b] : {std::pair{0, half}, {half, oh}}) conv_dot_rgb(RgbRows{image.data(), q.w}, q.h, q.w, y, k, q.s, w, limited(q.act), a, b, buf, q.border);
        }
        };
        compute(x, u, y);
        // q - z of an input element, in the arithmetic of rpy_quantize
        auto input = [&](const Map& a, int yy, int xx, int c, int i) {
            const f16 *p = at(a, yy, xx) + c, *r = pooled ? at(a, yy + 1, xx) + c : p;
            const double v = pooled ? double(f16((f16(p[0] + r[0]) + f16(p[a.cs] + r[a.cs])) / 4)) : double(*p);
            return std::max(-128.0, std::min(127.0, std::nearbyint(v * inv[size_t(i)] + z0[size_t(i)]))) - z0[size_t(i)];
        };
        // The maps in 8 bits, with other channels behind those that are read, and without.
        double worst = 0, spill = 0, worst8 = 0, room8 = 0;
        int differ = 0;
        auto narrow = [&](const Map& a, int from, int cs, std::vector<f16>& store) {
            Map b = a;
            b.p = aligned(store, size_t(a.h) * a.w * cs + 64), b.cs = cs, b.bytes = true;
            for (int i = 0; i < a.h * a.w; i++)
                for (int c = 0; c < cs * 2; c++) reinterpret_cast<int8_t*>(b.p + size_t(i) * cs)[c] = int8_t(c < a.c ? input(a, i / a.w, i % a.w, c, from + c) + z0[size_t(from + c)] : c < round_up(a.c, 8) ? 0 : 99);
            return b;
        };
        const Map full = y;
        if (q.kind != IMAGE && !pooled)
            for (int more : {0, 8}) {
                Map z = y;
                std::vector<f16> zv;
                z.p = aligned(zv, size_t(oh) * ow * y.cs);
                for (auto& e : zv) e = f16(77);
                compute(narrow(x, 0, K / 2 + more, xb), q.cu ? narrow(u, q.c, U / 2 + more, ub) : u, z);
                differ += memcmp(z.p, y.p, size_t(oh) * ow * y.cs * 2) != 0;
            }
        // What an output should be: the sum over the quantized inputs, exactly.
        auto exact = [&](int r, int i, int o) {
            double sum = 0;
            for (int t = 0; t < kk; t++) {
                const int iy = r * q.s - pad + t / k, ix = i * q.s - pad + t % k;
                if (iy < 0 || iy >= q.h || ix < 0 || ix >= q.w) {
                    for (int c = 0; c < q.c && q.kind == IMAGE; c++) sum += W8[(size_t(o) * all + c) * kk + t] * int(q.border >> 8 * c & 255);
                    continue;
                }
                for (int c = 0; c < q.c; c++) sum += W8[(size_t(o) * all + c) * kk + t] * (q.kind == IMAGE ? image[(size_t(iy) * q.w + ix) * 3 + c] : input(x, iy, ix, c, c));
                for (int c = 0; c < q.cu; c++) sum += W8[size_t(o) * all + q.c + c] * input(u, iy / 2, ix / 2, c, q.c + c);
            }
            const double v = sum * out[size_t(o)].unit + out[size_t(o)].bias;
            return activated(q.act, v);
        };
        for (int r = 0; r < oh; r++)
            for (int i = 0; i < ow; i++) {
                const f16* got = at(y, r, i);
                for (int o = 0; o < q.o; o++) {
                    const double v = exact(r, i, o);
                    const double e = std::fabs(v - double(got[o])) / std::max(1.0, std::fabs(v));
                    worst = std::max(worst, std::isnan(e) ? 1e9 : e);
                }
                for (int o = q.o; o < O; o++) if (!std::isfinite(double(got[o]))) worst = 1e9;  // times zero it would be NaN in the next layer
                for (int o = O; o < y.cs; o++) spill = std::max(spill, std::fabs(double(got[o]) - 77));
            }
        if (q.act) {  // to 8 bits: at most half a step off, and what the arithmetic allows: 0.0062 for SiLU on 32 lines, half a step of the sums without their low halves
            for (int o = 0; o < q.o; o++) {
                double lo = 0, hi = 0.01;
                for (int i = 0; i < oh * ow; i++) { const double v = exact(i / ow, i % ow, o); lo = std::min(lo, v), hi = std::max(hi, v); }
                hi *= 1 - 0.1 * (o % 3);  // some do not fit
                auto& v = out[size_t(o)];
                v.inv = float(f16(255 / (hi - lo))), v.zero = float(std::clamp(std::round(-128 - lo * double(v.inv)) - o % 5 * 4, -128., 127.));
            }
            const bool low = q.kind == IMAGE ? dot_rgb_low(true) : dot_low(kk * (K + U), true);
            for (int more : {0, 8}) {
                Map z = full;
                z.cs = O / 2 + more, z.bytes = true, z.p = aligned(yb, size_t(oh) * ow * z.cs);
                memset(z.p, 99, size_t(oh) * ow * z.cs * 2);
                compute(x, u, z);
                for (int i = 0; i < oh * ow; i++) {
                    const int8_t* got = reinterpret_cast<const int8_t*>(z.p + size_t(i) * z.cs);
                    for (int o = 0; o < q.o; o++) {
                        const auto& v = out[size_t(o)];
                        const double y1 = exact(i / ow, i % ow, o), want = std::clamp(y1 * double(v.inv) + double(v.zero), -128., 127.);
                        const double off = std::fabs(want - got[o]), room = 0.5 + 0.02 + double(v.inv) * (0.0062 + (low ? 0 : 130 * v.unit) + 0.001 * std::max(1.0, std::fabs(y1)));
                        worst8 = std::max(worst8, off / room), room8 = std::max(room8, off);
                    }
                    for (int o = O; o < z.cs * 2; o++) spill += got[o] != 99;
                }
            }
        }
        const double limit = q.act == SILU ? 0.0024 + 0.0005 : 0.0025;    // the lines for SiLU and half a step of fp16
        const bool ok = worst < limit && spill == 0 && !differ && worst8 <= 1;
        bad += !ok;
        printf("%s %-16s %3d -> %3d %dx%d k%d s%d act %d: max error %.5f (relative above 1)%s%s; to 8 bits: %.2f steps, %.2f of what is allowed\n", ok ? "PASS" : "FAIL", names[q.kind], all, q.o, q.w, q.h, k, q.s, q.act, worst, spill ? "  writes outside its channels" : "", differ ? "  8-bit inputs differ" : "", room8, worst8);
    }
    return bad != 0;
}
