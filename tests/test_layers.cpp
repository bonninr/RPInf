// The layers around the convolutions against scalar code.
#include <sys/mman.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "layers.h"
using namespace rpy;

struct Store {
    std::vector<f16> v;
    Map m;
    Store(int c, int h, int w, int cs) : v(size_t(h) * w * cs + 64, f16(77)) { m = {reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63)), c, h, w, cs}; }
};
static std::mt19937 rng(7);
static int bad = 0;

static void fill(const Map& m, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (int i = 0; i < m.h * m.w * m.cs; i++) m.p[i] = f16(d(rng));
}
// Compares the channels of y with what want(y, x, channel) says; the channels behind them have to keep their 77.
template <class F> void check(const char* name, const Map& y, double limit, F&& want) {
    double worst = 0, spill = 0;
    for (int r = 0; r < y.h; r++)
        for (int x = 0; x < y.w; x++) {
            for (int c = 0; c < y.c; c++) { const double e = std::fabs(double(at(y, r, x)[c]) - want(r, x, c)); worst = std::max(worst, std::isnan(e) ? 1e9 : e); }
            for (int c = round_up(y.c, 8); c < y.cs; c++) spill = std::max(spill, std::fabs(double(at(y, r, x)[c]) - 77));
        }
    const bool ok = worst <= limit && spill == 0;
    bad += !ok;
    printf("%s %-24s %3d channels %dx%d: max error %.5f, limit %.5f%s\n", ok ? "PASS" : "FAIL", name, y.c, y.w, y.h, worst, limit, spill ? "  writes outside its channels" : "");
}

// Memory that ends right before a page nobody may touch.
struct Guarded {
    char* base;
    size_t size;
    f16* p;
    explicit Guarded(size_t n, float fill = 77) : size((n * sizeof(f16) + 16383) / 16384 * 16384 + 16384) {
        base = static_cast<char*>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        mprotect(base + size - 16384, 16384, PROT_NONE);
        p = reinterpret_cast<f16*>(base + size - 16384) - n;
        for (size_t i = 0; i < n; i++) p[i] = f16(fill);
    }
    ~Guarded() { munmap(base, size); }
    Guarded(const Guarded&) = delete;
};

// Depthwise convolutions of any size, a few rows at a time, now and then only some columns, input in a buffer of a few rows. Then the mean of the map.
static void random_shapes(int runs) {
    auto pick = [&](int a, int b) { return a + int(rng() % unsigned(b - a + 1)); };
    std::uniform_real_distribution<float> d(-1, 1);
    int wrong = 0;
    double most = 0, most_mean = 0;
    for (int run = 0; run < runs; run++) {
        const int k = pick(1, 2) * 2 + 1, s = pick(1, 2), act = pick(NONE, RELU), c = pick(1, 40), h = pick(1, 40), w = pick(1, rng() % 4 ? 40 : 100), C = round_up(c, 8), kk = k * k, pad = k / 2;
        const f16 limit = f16(run % 2 ? -0.4 : 0);
        const int oh = (h - 1) / s + 1, ow = (w - 1) / s + 1, most_rows = pick(1, 4), R = std::min(h, round_up((most_rows - 1) * s + k, 8)), xp = 8 * pick(0, 2), yp = 8 * pick(0, 2);
        const Guarded xs(size_t(h) * w * (C + xp) - size_t(xp)), rs(size_t(R) * w * (C + xp) - size_t(xp)), ys(size_t(oh) * ow * (C + yp) - size_t(yp)), ws(size_t(C) * (kk + 1), 0), ms{size_t(C)};
        const Map x{xs.p, c, h, w, C + xp}, ring{rs.p, c, h, w, C + xp, R < h ? R : 0}, y{ys.p, c, oh, ow, C + yp}, m{ms.p, c, 1, 1, C};
        for (int p = 0; p < h * w; p++) for (int i = 0; i < C; i++) pixel(x, p)[i] = f16(d(rng));
        for (int i = 0; i < c; i++) for (int t = 0; t <= kk; t++) ws.p[(i / 8 * (kk + 1) + t) * 8 + i % 8] = f16(d(rng));
        const int x0 = rng() % 3 ? 0 : pick(0, ow - 1), x1 = x0 ? pick(x0 + 1, ow) : ow;
        for (int r = 0, n; r < oh; r += n) {
            n = std::min(oh - r, pick(1, most_rows));
            for (int j = std::max(0, r * s - pad); j < std::min(h, (r + n - 1) * s - pad + k); j++) memcpy(ring.row(j), x.row(j), (size_t(w) * x.cs - size_t(xp)) * sizeof(f16));
            depthwise(ring, y, k, s, ws.p, {act, limit}, r, r + n, x0, x1);
        }
        double worst = 0, off = 0;
        bool spill = false;
        for (int r = 0; r < oh; r++)
            for (int i = 0; i < ow; i++)
                for (int q = 0; q < y.cs; q++) {
                    if (r == oh - 1 && i == ow - 1 && q >= C) continue;
                    const double got = double(at(y, r, i)[q]);
                    if (i < x0 || i >= x1 || q >= C) { spill |= got != 77; continue; }
                    if (q >= c) continue;
                    const f16* const v = ws.p + q / 8 * 8 * (kk + 1) + q % 8;
                    double sum = double(v[kk * 8]);
                    for (int t = 0; t < kk; t++) { const int a = r * s - pad + t / k, b = i * s - pad + t % k; if (a >= 0 && a < h && b >= 0 && b < w) sum += double(v[t * 8]) * double(at(x, a, b)[q]); }
                    const double e = std::fabs((act == RELU ? std::max(sum, double(limit)) : act ? sum / (1 + std::exp(-sum)) : sum) - got);
                    worst = std::max(worst, std::isnan(e) ? 1e9 : e);
                }
        mean(x, m);
        for (int q = 0; q < c; q++) { double sum = 0; for (int p = 0; p < h * w; p++) sum += double(pixel(x, p)[q]); off = std::max(off, std::fabs(sum / (h * w) - double(m.p[q]))); }
        most = std::max(most, worst), most_mean = std::max(most_mean, off);
        if (worst > 0.02 || spill || off > 0.0003) wrong++, printf("FAIL depthwise k%d s%d act %d, %d channels %dx%d, columns %d to %d: %.5f%s, mean %.5f\n", k, s, act, c, w, h, x0, x1, worst, spill ? "  writes outside" : "", off);
    }
    bad += wrong != 0;
    printf("%s depthwise and mean, %d of %d random shapes bad, largest difference %.5f and %.5f\n", wrong ? "FAIL" : "PASS", wrong, runs, most, most_mean);
}

int main(int argc, char** argv) {
    const FlushSubnormals zero;
    random_shapes(argc > 1 ? atoi(argv[1]) : 1000);
    for (auto [c, h, w] : {std::tuple{64, 20, 20}, {21, 7, 5}, {8, 2, 1}, {40, 3, 9}}) {
        Store a(c, h, w, round_up(c, 8) + 8), b(c, h, w, round_up(c, 8)), y(c, h, w, round_up(c, 8) + 16);
        fill(a.m, -3, 3), fill(b.m, -3, 3);
        const int half = h / 2;
        for (auto [p, q] : {std::pair{0, half}, {half, h}}) maxpool5(a.m, y.m, p, q);
        check("maximum of 5 x 5", y.m, 0, [&, h = h, w = w](int r, int x, int k) {
            double v = -1e9;
            for (int j = std::max(0, r - 2); j <= std::min(h - 1, r + 2); j++) for (int i = std::max(0, x - 2); i <= std::min(w - 1, x + 2); i++) v = std::max(v, double(at(a.m, j, i)[k]));
            return v; });
        for (auto [p, q] : {std::pair{0, half}, {half, h}}) add(a.m, b.m, y.m, p, q);
        check("sum", y.m, 0, [&](int r, int x, int k) { return double(f16(float(at(a.m, r, x)[k]) + float(at(b.m, r, x)[k]))); });
        for (auto [p, q] : {std::pair{0, half}, {half, h}}) copy(a.m, y.m, p, q);
        check("copy", y.m, 0, [&](int r, int x, int k) { return double(at(a.m, r, x)[k]); });
    }
    // Attention: 8-bit products and a softmax with steps of 1/16 octave. Queries and keys as strong as those of trained networks and
    // weaker and stronger ones.
    for (auto [heads, kd, dv, h, w, strength] : {std::tuple{2, 32, 64, 20, 20, 1.f}, {2, 32, 64, 20, 20, 0.1f}, {2, 32, 64, 20, 20, 3.f}, {1, 8, 24, 5, 7, 2.f}, {3, 24, 8, 3, 3, 1.f}}) {
        const int n = h * w, c = heads * (2 * kd + dv);
        const float scale = 1 / std::sqrt(float(kd));
        Store x(c, h, w, c + 8), y(heads * dv, h, w, heads * dv + 8), keys(Keys::size(n, kd, dv), heads, 1, Keys::size(n, kd, dv));
        std::normal_distribution<float> d;
        for (int i = 0; i < n * x.m.cs; i++) x.m.p[i] = f16(d(rng) * (i % x.m.cs % (2 * kd + dv) < 2 * kd ? strength : 1));
        for (int i = 0; i < heads; i++) prepare_keys(x.m, keys.m.row(i), kd, dv, i);
        for (auto [p, q] : {std::pair{0, h / 3}, {h / 3, h}}) attention(x.m, keys.m, y.m, heads, kd, scale, p, q);
        std::vector<double> want(size_t(n) * heads * dv);
        for (int g = 0; g < heads; g++)
            for (int i = 0; i < n; i++) {
                std::vector<double> s(static_cast<size_t>(n));
                double top = -1e9, sum = 0;
                for (int j = 0; j < n; j++) { for (int k = 0; k < kd; k++) s[size_t(j)] += double(pixel(x.m, i)[g * (2 * kd + dv) + k]) * double(pixel(x.m, j)[g * (2 * kd + dv) + kd + k]) * scale; top = std::max(top, s[size_t(j)]); }
                for (auto& v : s) sum += v = std::exp(v - top);
                for (int j = 0; j < n; j++) for (int k = 0; k < dv; k++) want[size_t(i) * heads * dv + g * dv + k] += s[size_t(j)] / sum * double(pixel(x.m, j)[g * (2 * kd + dv) + 2 * kd + k]);
            }
        double se = 0, ss = 0;
        for (int i = 0; i < n; i++) for (int k = 0; k < heads * dv; k++) { const double v = want[size_t(i) * heads * dv + k], e = v - double(pixel(y.m, i)[k]); se += e * e, ss += v * v; }
        const double error = std::sqrt(se / ss);
        check("attention", y.m, 1, [&, w = w, heads = heads, dv = dv](int r, int q, int k) { return want[(size_t(r) * w + q) * heads * dv + k]; });
        bad += error > 0.05;
        printf("%s   its relative rms error %.4f, limit 0.05\n", error > 0.05 ? "FAIL" : "PASS", error);
    }
    return bad != 0;
}
