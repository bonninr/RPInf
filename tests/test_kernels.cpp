// Every convolution kernel against scalar double precision, with odd sizes, padding channels, rolling row buffers, split ranges and lists of tiles.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "half.h"
#include "layers.h"
using namespace rpy;

enum Kind { DIRECT, WINO, WINO_PLUS, UPSAMPLE, DEPTHWISE };  // the 8-bit products are in test_dot
struct Case { Kind kind; int c, o, h, w, k, s, act; int cu = 0; };

static Act limited(int act) { return act == FLOOR ? Act(RELU, f16(-0.4)) : Act(act); }
static double activated(int act, double v) { return act == RELU ? std::max(v, 0.) : act == FLOOR ? std::max(v, double(f16(-0.4))) : act ? v / (1 + std::exp(-v)) : v; }

static f16* aligned(std::vector<f16>& v, size_t n) {
    v.assign(n + 64, 0);
    return reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
}

// Every number of 16 bits comes back, and what lies between two of them goes to the nearer one, from the middle to the even one.
static int halves() {
    int wrong = 0;
    for (uint32_t h = 0; h < 0x7c00; h++) for (uint32_t sign : {0u, 0x8000u}) {
        const float a = from_half(uint16_t(sign | h)), b = h == 0x7bff ? (sign ? -65536.f : 65536.f) : from_half(uint16_t(sign | (h + 1))), mid = (a + b) / 2;
        const uint32_t even = sign | (h + (h & 1));
        wrong += std::fabs(double(a)) != std::ldexp(h >> 10 ? 1024 + (h & 1023) : h & 1023, std::max(int(h >> 10), 1) - 25) || std::signbit(a) != (sign != 0);
        wrong += to_half(a) != (sign | h) || to_half(mid) != even || to_half(std::nextafter(mid, a)) != (sign | h) || to_half(std::nextafter(mid, b)) != (sign | (h + 1));
    }
    wrong += !std::isinf(from_half(0x7c00)) || !std::isnan(from_half(0x7e01)) || to_half(1e9f) != 0x7c00 || to_half(-INFINITY) != 0xfc00 || (to_half(NAN) & 0x7fff) <= 0x7c00;
    printf("%s numbers of 16 bits: %d wrong\n", wrong ? "FAIL" : "PASS", wrong);
    return wrong != 0;
}

int main() {
    const int off = halves();
    const FlushSubnormals zero;
    const char* names[] = {"direct", "winograd", "winograd + residual", "1x1 + upsampled", "depthwise"};
    const double A = 0.5625, B = 2.25, na = 1 / (2 * A * (A - B)), nb = 1 / (2 * B * (B - A));
    const double G[6][3] = {{1 / (A * B), 0, 0}, {na, 0.75 * na, A * na}, {na, -0.75 * na, A * na}, {nb, 1.5 * nb, B * nb}, {nb, -1.5 * nb, B * nb}, {0, 0, 64 / 27.}};
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> d(-1, 1);
    int bad = off;
    std::vector<Case> cases;
    for (int act : {NONE, SILU, RELU, FLOOR}) {
        for (auto [c, o, h, w, k, s] : {std::tuple{16, 32, 7, 9, 1, 1}, {21, 80, 5, 5, 1, 1}, {48, 24, 10, 13, 1, 1}, {40, 32, 9, 15, 3, 2}, {8, 8, 16, 16, 3, 2}, {16, 24, 9, 9, 3, 1}})
            cases.push_back({DIRECT, c, o, h, w, k, s, act});
        for (Kind k : {WINO, WINO_PLUS})
            for (auto [c, o, h, w] : {std::tuple{16, 16, 20, 20}, {24, 24, 13, 13}, {64, 40, 8, 40}, {32, 8, 6, 5}, {8, 21, 3, 34}}) cases.push_back({k, c, o, h, w, 3, 1, act});
        for (int tiles : {1, 3, 4, 5, 6}) cases.push_back({WINO, 16, 24, 4, tiles * 4, 3, 1, act});
        for (auto [c, cu, o, h, w] : {std::tuple{16, 32, 32, 8, 12}, {24, 8, 40, 6, 10}}) cases.push_back({UPSAMPLE, c, o, h, w, 1, 1, act, cu});
        for (auto [c, h, w] : {std::tuple{16, 9, 10}, {24, 7, 13}, {8, 5, 2}, {8, 4, 3}, {16, 7, 7}, {13, 11, 37}, {8, 1, 1}, {8, 6, 80}}) for (int k : {3, 5}) for (int s : {1, 2}) cases.push_back({DEPTHWISE, c, c, h, w, k, s, act});
    }
    for (const Case& q : cases) {
        const int K = round_up(q.c, 8), O = round_up(q.o, 8), k2 = q.k * q.k, pad = q.k / 2;
        const int oh = (q.h + 2 * pad - q.k) / q.s + 1, ow = (q.w + 2 * pad - q.k) / q.s + 1, xs = K + 8, all = q.c + q.cu;
        const bool wino = q.kind == WINO || q.kind == WINO_PLUS, dw = q.kind == DEPTHWISE;
        std::vector<f16> xv, yv, wv, bv, uv, pv, sv;
        Map x{aligned(xv, size_t(q.h) * q.w * xs), q.c, q.h, q.w, xs}, y{aligned(yv, size_t(oh) * ow * (O + 16)), q.o, oh, ow, O + 16};
        Map u{aligned(uv, size_t(q.h) * q.w * (q.cu + 8)), q.cu, q.h / 2, q.w / 2, round_up(q.cu, 8)}, p{aligned(pv, size_t(oh) * ow * O), q.o, oh, ow, O};
        for (auto* v : {&xv, &uv, &pv}) for (auto& e : *v) e = f16(d(rng));
        for (auto& e : yv) e = f16(77);
        std::vector<double> W(size_t(q.o) * all * k2), bias(O, 0.0);
        for (auto& v : W) v = double(f16(d(rng) / std::sqrt(float((dw ? 1 : all) * k2))));
        for (int i = 0; i < q.o; i++) bias[i] = double(f16(d(rng)));
        auto weight = [&](int o, int c, int t) { return o < q.o && c >= 0 && c < all ? W[(size_t(o) * all + c) * k2 + t] : 0.0; };
        f16 *w0 = aligned(wv, size_t(wino ? 36 : k2) * (K + q.cu + 16) * (O + 16) + 4 * O), *b0 = aligned(bv, O), *out = w0, *buf = aligned(sv, wino_scratch(q.c, false) + upsample_scratch(q.w, q.o));
        for (int i = 0; i < O; i++) b0[i] = f16(bias[i]);
        auto groups = [&](int channels, bool with_bias, int taps, auto&& f) {
            for (int g = 0, n; g < O; g += n) {
                n = O - g <= 8 ? 8 : 16;
                if (with_bias) for (int i = 0; i < n; i++) *out++ = b0[g + i];
                for (int t = 0; t < taps; t++) for (int c = 0; c < channels; c++) for (int i = 0; i < n; i++) *out++ = f16(f(g + i, c, t));
            }
        };
        const int half = oh / 2;
        if (wino) {
            groups(K, false, 36, [&](int o, int c, int f) { double v = 0; for (int t = 0; t < 9; t++) v += G[f / 6][t / 3] * G[f % 6][t % 3] * weight(o, c, t); return v; });
            const int rows = (oh + 3) / 4;
            for (auto [a, b] : {std::pair{0, rows / 2}, {rows / 2, rows}}) conv_wino(x, y, w0, b0, q.kind == WINO_PLUS ? &p : nullptr, limited(q.act), a, b, buf);
        } else if (dw) {
            for (int c = 0; c < O; c += 8) for (int t = 0; t <= k2; t++) for (int i = 0; i < 8; i++) *out++ = t < k2 ? f16(weight(c + i, c + i, t)) : b0[c + i];
            for (auto [a, b] : {std::pair{0, half}, {half, oh}}) if (a < b) depthwise(x, y, q.k, q.s, w0, limited(q.act), a, b);
        } else if (q.kind == UPSAMPLE) {
            groups(round_up(q.cu, 8), true, 1, [&](int o, int c, int) { return c < q.cu ? weight(o, q.c + c, 0) : 0.0; });
            groups(K, false, 1, [&](int o, int c, int) { return c < q.c ? weight(o, c, 0) : 0.0; });
            conv_upsample(x, u, y, w0, limited(q.act), 0, 2, buf);
            conv_upsample(x, u, y, w0, limited(q.act), 2, oh, buf);
        } else {
            groups(K, true, k2, [&](int o, int c, int t) { return c < q.c ? weight(o, c, t) : 0.0; });
            const int n = oh * ow, m = n * 2 / 5;
            for (auto [a, b] : {std::pair{0, m}, {m, n}}) conv_direct(x, y, q.k, q.s, pad, w0, limited(q.act), a, b);
        }
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        double apart = 0;           // the same layer with products of 16-bit integers
        if (wino || q.kind == DIRECT) {
            std::vector<f16> v2, y2, s2;
            Map z{aligned(y2, size_t(oh) * ow * y.cs), q.o, oh, ow, y.cs};
            f16 *const w2 = aligned(v2, size_t(wino ? 36 : k2) * (K / 2 + 2) * (O + 16)), *d2 = w2;
            f16* const b2 = aligned(s2, wino ? wino_scratch(q.c, true) : pairs_scratch(q.c, q.w, q.k, q.h + 1));
            for (int g = 0, n; g < O; g += n) {
                n = O - g <= 8 ? 8 : 16;
                if (!wino) pack_pairs(d2, n, k2 * K, [&](int o, int i) { return weight(g + o, i % K < q.c ? i % K : -1, i / K); }, [&](int o) { return bias[g + o]; }), d2 += pairs_size(k2 * K, n);
                else for (int f = 0; f < 36; f++, d2 += (K / 2 + 1) * n)
                    pack_wino_dot(d2, n, K, [&](int o, int c) { double v = 0; for (int t = 0; t < 9; t++) v += G[f / 6][t / 3] * G[f % 6][t % 3] * weight(g + o, c < q.c ? c : -1, t); return v; });
            }
            const int rows = (oh + 3) / 4, m = oh * ow * 2 / 5;
            if (wino) conv_wino(x, z, w2, b0, q.kind == WINO_PLUS ? &p : nullptr, limited(q.act), 0, rows / 2, b2, true), conv_wino(x, z, w2, b0, q.kind == WINO_PLUS ? &p : nullptr, limited(q.act), rows / 2, rows, b2, true);
            else conv_pairs(x, z, q.k, q.s, pad, w2, limited(q.act), 0, m, b2), conv_pairs(x, z, q.k, q.s, pad, w2, limited(q.act), m, oh * ow, b2);
            for (int n = 0; n < oh * ow; n++) for (int o = 0; o < q.o; o++) { const double e = std::fabs(double(pixel(z, n)[o]) - double(pixel(y, n)[o])); apart = std::max(apart, std::isnan(e) ? 1e9 : e); }
            const bool fine = apart < 0.002;
            bad += !fine;
            printf("%s 16-bit products %-20s %3d -> %3d %dx%d k%d s%d act %d: at most %.6f from floats\n", fine ? "PASS" : "FAIL", names[q.kind], q.c, q.o, q.w, q.h, q.k, q.s, q.act, apart);
        }
#endif
        double worst = 0, spill = 0, top = 1;
        for (int r = 0; r < oh; r++)
            for (int i = 0; i < ow; i++) {
                const f16* got = pixel(y, r * ow + i);
                for (int o = 0; o < q.o; o++) {
                    double v = bias[o];
                    for (int t = 0; t < k2; t++) {
                        const int iy = r * q.s - pad + t / q.k, ix = i * q.s - pad + t % q.k;
                        if (iy < 0 || iy >= q.h || ix < 0 || ix >= q.w) continue;
                        for (int c = dw ? o : 0; c < (dw ? o + 1 : q.c); c++) v += weight(o, c, t) * double(at(x, iy, ix)[c]);
                        for (int c = 0; c < q.cu; c++) v += weight(o, q.c + c, t) * double(at(u, iy / 2, ix / 2)[c]);
                    }
                    top = std::max(top, std::fabs(v));
                    v = activated(q.act, v);
                    if (q.kind == WINO_PLUS) v += double(pixel(p, r * ow + i)[o]);
                    const double e = std::fabs(v - double(got[o]));
                    worst = std::max(worst, std::isnan(e) ? 1e9 : e);
                }
                for (int o = O; o < y.cs; o++) spill = std::max(spill, std::fabs(double(got[o]) - 77));
            }
        // The same input in a buffer of 8 rows: all the rows a stripe of 4 output rows needs, at wrapped places.
        bool same = true;
        if (wino && oh >= 8) {
            const int R = 8, a = 1;
            std::vector<f16> rv, zv;
            Map ring{aligned(rv, size_t(R) * q.w * xs), q.c, q.h, q.w, xs, R}, z{aligned(zv, size_t(oh) * ow * y.cs), q.o, oh, ow, y.cs};
            for (int r = std::max(0, 4 * a - 1); r < std::min(q.h, 4 * a + 5); r++) memcpy(ring.row(r), x.row(r), size_t(q.w) * xs * kSize);
            conv_wino(ring, z, w0, b0, q.kind == WINO_PLUS ? &p : nullptr, limited(q.act), a, a + 1, buf);
            for (int n = 4 * a * ow; n < 4 * (a + 1) * ow; n++) same &= !memcmp(pixel(z, n), pixel(y, n), size_t(q.o) * kSize);
        }
        if (dw)                     // for a depthwise layer one output row at a time
            for (int a = 0; a < oh && q.h > 8; a++) {
                std::vector<f16> rv, zv;
                Map ring{aligned(rv, size_t(8) * q.w * xs), q.c, q.h, q.w, xs, 8}, z{aligned(zv, size_t(oh) * ow * y.cs), q.o, oh, ow, y.cs};
                for (int r = std::max(0, a * q.s - pad); r < std::min(q.h, a * q.s - pad + q.k); r++) memcpy(ring.row(r), x.row(r), size_t(q.w) * xs * kSize);
                depthwise(ring, z, q.k, q.s, w0, limited(q.act), a, a + 1);
                for (int n = a * ow; n < (a + 1) * ow; n++) same &= !memcmp(pixel(z, n), pixel(y, n), size_t(q.o) * kSize);
            }
        // Random tiles or columns alone: the same values there, nothing elsewhere.
        bool parts = true;
        if (wino || dw) {
            std::vector<f16> zv;
            Map z{aligned(zv, size_t(oh) * ow * y.cs), q.o, oh, ow, y.cs};
            for (auto& e : zv) e = f16(77);
            std::vector<bool> on(size_t(oh) * ow);
            const int row = oh >= 8 ? 1 : 0, tw = (ow + 3) / 4;
            if (wino) {
                std::vector<int> list;
                for (int t = 0; t < ((oh + 3) / 4 - row) * tw; t++) if (rng() % 3 == 0) list.push_back(t);
                for (int t : list) for (int n = 0; n < 16; n++) {
                    const int r = 4 * (row + t / tw) + n / 4, i = 4 * (t % tw) + n % 4;
                    if (r < oh && i < ow) on[size_t(r) * ow + i] = true;
                }
                conv_wino(x, z, w0, b0, q.kind == WINO_PLUS ? &p : nullptr, limited(q.act), row, 0, buf, false, list.data(), int(list.size()));
            } else
                for (int r = 0; r < oh; r++) {
                    const int a = int(rng() % unsigned(ow)), b = a + 1 + int(rng() % unsigned(ow - a));
                    for (int i = a; i < b; i++) on[size_t(r) * ow + i] = true;
                    depthwise(x, z, q.k, q.s, w0, limited(q.act), r, r + 1, a, b);
                }
            for (int n = 0; n < oh * ow; n++)
                for (int o = 0; o < y.cs; o++) parts &= on[size_t(n)] && o < q.o ? pixel(z, n)[o] == pixel(y, n)[o] : on[size_t(n)] && o < O ? true : pixel(z, n)[o] == f16(77);
        }
        const double limit = (wino ? 6 : 3) * std::sqrt(double((dw ? 1 : all) * k2)) * top / 4096 + 0.002;
        const bool ok = worst < limit && spill == 0 && same && parts;
        bad += !ok;
        printf("%s %-20s %3d -> %3d %dx%d k%d s%d act %d: max error %.5f, limit %.5f%s%s%s\n", ok ? "PASS" : "FAIL", names[q.kind], all, q.o, q.w, q.h, q.k, q.s, q.act, worst,
               limit, spill ? "  writes outside its channels" : "", same ? "" : "  rolling buffer differs", parts ? "" : "  parts differ");
    }
    for (auto [c, h, w] : {std::tuple{16, 12, 20}, {24, 13, 6}, {8, 3, 3}, {32, 11, 9}}) {   // tiles of 4 x 4 pixels: mean and maximum
        const int th = (h + 3) / 4, tw = (w + 3) / 4;
        std::vector<f16> xv, yv;
        const Map x{aligned(xv, size_t(h) * w * (c + 8)), c, h, w, c + 8}, y{aligned(yv, size_t(th) * tw * c * 2), 2 * c, th, tw, 2 * c};
        for (auto& e : xv) e = f16(d(rng));
        tilepool4(x, y, 0, th / 2), tilepool4(x, y, th / 2, th);
        double worst = 0;
        for (int t = 0; t < th * tw; t++)
            for (int k = 0; k < c; k++) {
                double sum = 0, top = -1e9;
                int n = 0;
                for (int r = t / tw * 4; r < std::min(h, t / tw * 4 + 4); r++) for (int i = t % tw * 4; i < std::min(w, t % tw * 4 + 4); i++, n++) sum += double(at(x, r, i)[k]), top = std::max(top, double(at(x, r, i)[k]));
                worst = std::max({worst, std::fabs(double(pixel(y, t)[k]) - sum / n), std::fabs(double(pixel(y, t)[c + k]) - top)});
            }
        bad += worst > 0.002;
        printf("%s pool of 4 x 4 tiles, %d channels %dx%d: max error %.5f\n", worst > 0.002 ? "FAIL" : "PASS", c, w, h, worst);
    }
    // SiLU over every finite fp16 value: absolute error, relative above 1
    double worst = 0;
    const Silu silu;
    for (int i = 0; i < 65536; i++) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        const V v = vreinterpretq_f16_u16(vdupq_n_u16(uint16_t(i)));
#else
        const int e = i >> 10 & 31, m = i & 1023;
        const V v = vdupq_n_f16((i >> 15 ? -1.f : 1.f) * (e == 31 ? INFINITY : std::ldexp(float(e ? 1024 + m : m), std::max(e, 1) - 25)));
#endif
        f16 from[8], to[8];
        vst1q_f16(from, v), vst1q_f16(to, silu(v));
        const double a = double(from[0]);
        if (std::isfinite(a)) worst = std::max(worst, std::fabs(double(to[0]) - (a > 700 ? a : a < -700 ? 0 : a / (1 + std::exp(-a)))) / std::max(1.0, a));
    }
    const bool ok = worst < 0.001;
    printf("%s SiLU, all fp16 values: max error %.5f (relative above 1)\n", ok ? "PASS" : "FAIL", worst);
    bad += !ok;
    // 3 x 3 maximum with stride 2: odd and even sizes, maps of one row or column, input in a buffer of 8 rows
    for (auto [c, h, w] : {std::tuple{8, 9, 10}, {20, 8, 13}, {160, 24, 40}, {16, 1, 7}, {8, 7, 1}, {8, 2, 2}}) {
        const int K = round_up(c, 8) + 8, oh = (h + 1) / 2, ow = (w + 1) / 2;
        std::vector<f16> xv, yv, rv;
        Map x{aligned(xv, size_t(h) * w * K), c, h, w, K}, y{aligned(yv, size_t(oh) * ow * K), c, oh, ow, K}, ring{aligned(rv, size_t(8) * w * K), c, h, w, K, h > 8 ? 8 : 0};
        for (int i = 0; i < h * w * K; i++) x.p[i] = f16(d(rng));
        for (int i = 0; i < oh * ow * K; i++) y.p[i] = 77;
        for (int r = 0; r < oh; r++) {
            for (int j = std::max(0, 2 * r - 1); j < std::min(h, 2 * r + 2); j++) memcpy(ring.row(j), x.row(j), size_t(w) * K * kSize);
            maxpool3(ring, y, r, r + 1);
        }
        int wrong = 0;
        for (int r = 0; r < oh; r++)
            for (int i = 0; i < ow; i++)
                for (int q = 0; q < K; q++) {
                    f16 m = -9;
                    for (int j = std::max(0, 2 * r - 1); j < std::min(h, 2 * r + 2); j++)
                        for (int k = std::max(0, 2 * i - 1); k < std::min(w, 2 * i + 2); k++) m = std::max(m, at(x, j, k)[q]);
                    if (q < c || q >= K - 8) wrong += std::fabs(double(at(y, r, i)[q]) - (q < c ? double(m) : 77)) > 6.2e-5;  // subnormal numbers count as 0
                }
        bad += wrong != 0;
        printf("%s 3x3 maximum, stride 2 %3d channels %dx%d: %d wrong values\n", wrong ? "FAIL" : "PASS", c, w, h, wrong);
    }
    return bad != 0;
}
