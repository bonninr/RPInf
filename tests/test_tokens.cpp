// The layers of transformer networks against scalar code in double precision.
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>

#include "picture.h"
#include "tokens.h"
using namespace rpy;

struct Store {
    std::vector<f16> v;
    Map m;
    Store(int c, int h, int w = 1, int more = 8) : v(size_t(h) * w * (c + more) + 64, f16(77)) { m = {reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63)), c, h, w, c + more}; }
};
static std::mt19937 rng(7);
static int bad = 0;
static double random(double spread) { return std::normal_distribution<double>(0, spread)(rng); }
static Map& fill(Store& s, double spread) {
    for (int p = 0; p < s.m.h * s.m.w; p++) for (int c = 0; c < s.m.c; c++) pixel(s.m, p)[c] = f16(random(spread));
    return s.m;
}
using Values = std::function<double(int, int)>;       // of pixel p, channel c
static void check(const char* name, const Map& y, double limit, const Values& want) {
    double worst = 0;
    bool spill = false;
    for (int p = 0; p < y.h * y.w; p++) {
        for (int c = 0; c < y.c; c++) { const double e = std::fabs(double(pixel(y, p)[c]) - want(p, c)); worst = std::max(worst, std::isnan(e) ? 1e9 : e); }
        for (int c = y.c; c < y.cs; c++) spill |= pixel(y, p)[c] != 77;
    }
    const bool ok = worst <= limit && !spill;
    bad += !ok;
    printf("%s %-34s %4d channels, %3d pixels: max error %.5f, limit %.5f%s\n", ok ? "PASS" : "FAIL", name, y.c, y.h * y.w, worst, limit, spill ? "  writes outside its channels" : "");
}
static double gelu(double x) { return x * 0.5 * std::erfc(-x * std::sqrt(0.5)); }

struct Norm {
    std::vector<f16> w;
    int c;
    explicit Norm(int c_) : w(norm_size(c_)), c(c_) {
        for (int i = 0; i < c; i++) w[size_t(i)] = f16(1 + random(0.1)), w[size_t(c + i)] = f16(random(0.1));
        const float epsilon = 1e-6f;
        memcpy(&w[size_t(2 * c)], &epsilon, 4);
    }
    std::vector<double> operator()(std::vector<double> x) const {
        double mean = 0, var = 0;
        for (double v : x) mean += v / c;
        for (double v : x) var += (v - mean) * (v - mean) / c;
        for (size_t i = 0; i < x.size(); i++) x[i] = (x[i] - mean) / std::sqrt(var + 1e-6) * double(w[i]) + double(w[size_t(c) + i]);
        return x;
    }
};
// A product with weights of 1 / sqrt(k) in fp16 or 8 bits. The 8-bit one takes inputs from -3.9 to 3.9.
struct Weights {
    std::vector<f16> w;
    std::vector<double> a, b;
    Product p;
    Weights(int k, int n, bool dot) : a(size_t(k) * n), b(size_t(round_up(n, 8))), p{k, n, dot, nullptr} {
        w.resize(p.size() + 64);
        f16* d = reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(w.data()) + 63) & ~uintptr_t(63));
        p.w = d;
        const double unit = 4 / std::sqrt(k) / 127;         // of a weight
        for (auto& v : a) { v = std::clamp(random(1 / std::sqrt(k)), -127 * unit, 127 * unit); v = dot ? std::nearbyint(v / unit) * unit : double(f16(v)); }
        for (int o = 0; o < n; o++) b[size_t(o)] = double(f16(random(1)));
        auto weight = [&](int o, int i) { return o < n ? a[size_t(o) * k + size_t(i)] : 0.; };
#ifndef __aarch64__
        p.dot = false;                                      // weights of 8 bits, inputs of 16
        for (int g = 0, m; g < round_up(n, 8); g += m) {
            m = round_up(n, 8) - g <= 8 ? 8 : 16;
            pack_pairs(d, m, k, [&](int o, int i) { return weight(g + o, i); }, [&](int o) { return b[size_t(g + o)]; });
            d += pairs_size(k, m);
        }
#else
        if (dot) {
            std::vector<float> inv(size_t(k), 32.f), zero(size_t(k), 3.f);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            std::vector<int> z(size_t(k), 3);
            pack_scales(inv.data(), zero.data(), k, d);
            dot_groups(k, round_up(n, 8), reinterpret_cast<const char*>(d + 2 * k), [&](int g, bool eight, const char* to) {
                DotOutput out[16] = {};
                for (int i = 0; i < 16 && g + i < n; i++) out[i] = {unit / 32, 1 << 17, b[size_t(g + i)], 32, 3};         // the next product quantizes like this one
                pack_group(const_cast<char*>(to), eight ? 8 : 16, k, true, out, z.data(), [&](int o, int i) { return int(std::lround(weight(g + o, i) / unit)); }); });
#else
            pack_byte_scales(inv.data(), zero.data(), k, d), d += 2 * k;
            for (int g = 0, m; g < round_up(n, 8); g += m) {
                m = round_up(n, 8) - g <= 8 ? 8 : 16;
                auto whole = [&](int o, int i) { return int(std::lround(weight(g + o, i) / unit)); };
                pack_bytes(d, m, k, whole, [&](int o) { double sum = 0; for (int i = 0; i < k; i++) sum += whole(o, i) * 3; return g + o < n ? b[size_t(g + o)] - unit / 32 * sum : 0; }, [&](int) { return unit / 32; });
                d += bytes_size(k, m);
            }
#endif
        } else
            for (int g = 0, m; g < round_up(n, 8); g += m) {
                m = round_up(n, 8) - g <= 8 ? 8 : 16;
                for (int o = 0; o < m; o++) *d++ = f16(b[size_t(g + o)]);
                for (int i = 0; i < k; i++) for (int o = 0; o < m; o++) *d++ = f16(weight(g + o, i));
            }
#endif
    }
    std::vector<double> operator()(std::vector<double> x, bool bytes) const {
        std::vector<double> y(size_t(p.n));
        if (p.dot && bytes) for (double& v : x) v = (std::clamp(std::nearbyint(v * 32) + 3, -128., 127.) - 3) / 32;
        for (size_t o = 0; o < y.size(); o++) { y[o] = b[o]; for (size_t i = 0; i < x.size(); i++) y[o] += a[o * x.size() + i] * x[i]; }
        return y;
    }
};
static std::vector<double> values(const Map& m, int p) { return {pixel(m, p), pixel(m, p) + m.c}; }

static void products() {
    for (bool dot : {false, true})
        for (auto [k, n, tokens] : {std::tuple{384, 384, 145}, {256, 91, 100}, {64, 16, 7}, {96, 4, 70}}) {
            Store x(k, tokens), plus(k, tokens), y(round_up(n, 8), tokens), z(round_up(n, 8), tokens);
            fill(x, 1), fill(plus, 0.3), fill(z, 1);
            const Norm norm(k);
            const Weights w(k, n, dot);
            std::vector<f16> scale(size_t(round_up(n, 8)), f16(0.5));
            const Linear full{w.p, norm.w.data(), scale.data(), GELU}, bare{w.p, nullptr, nullptr, RELU};
            std::vector<std::vector<double>> a, b;
            for (int p = 0; p < tokens; p++) {
                std::vector<double> v = values(x.m, p);
                b.push_back(w(v, true));
                for (int c = 0; c < k; c++) v[size_t(c)] += double(pixel(plus.m, p)[c]);
                a.push_back(w(norm(v), true));
            }
            // In fp16 every one of the k additions rounds; in 8 bits an input on the border between two steps may fall on either side.
            const double limit = dot ? 0.03 : 0.002 * std::sqrt(k);
            for (auto [p, q] : {std::pair{0, tokens / 3}, {tokens / 3, tokens}}) linear(x.m, &plus.m, &z.m, y.m, full, p, q, scratch(linear_scratch(full)));
            check(dot ? "8 bits: norm, product, GELU, sum" : "fp16: norm, product, GELU, sum", y.m, limit, [&, n = n](int p, int c) { return double(pixel(z.m, p)[c]) + (c < n ? 0.5 * gelu(a[size_t(p)][size_t(c)]) : 0); });
            linear(x.m, nullptr, nullptr, y.m, bare, 0, tokens, scratch(linear_scratch(bare)));
            check(dot ? "8 bits: product, ReLU" : "fp16: product, ReLU", y.m, limit, [&, n = n](int p, int c) { return c < n ? std::max(0., b[size_t(p)][size_t(c)]) : 0; });
        }
    for (bool dot : {false, true}) {
        const int k = 128, tokens = 73;
        Store x(k, tokens), y(k, tokens);
        fill(x, 1);
        const Norm norm(k);
        const Weights a(k, 4 * k, dot), b(4 * k, k, dot);
        const std::vector<f16> scale(size_t(k), f16(0.5));
        const Feed f{a.p, b.p, norm.w.data(), scale.data(), GELU};
        for (auto [p, q] : {std::pair{0, 20}, {20, tokens}}) feed(x.m, y.m, f, p, q, scratch(feed_scratch(f)));
        std::vector<std::vector<double>> want;
        for (int p = 0; p < tokens; p++) {
            auto v = a(norm(values(x.m, p)), true);
            for (double& u : v) u = gelu(u);
            want.push_back(b(v, true));
        }
        check(dot ? "8 bits: feed-forward layer" : "fp16: feed-forward layer", y.m, dot ? 0.03 : 0.015, [&](int p, int c) { return double(pixel(x.m, p)[c]) + 0.5 * want[size_t(p)][size_t(c)]; });
    }
}

static void attention() {
    for (auto [heads, d, n, windows] : {std::tuple{6, 64, 145, 4}, {8, 32, 100, 1}, {2, 16, 5, 3}}) {
        const int c = heads * d, all = n * windows;
        Store q(c, all), k(c, all), v(c, all), y(c, all), packed(packed_size(n, d, d), heads * windows, 1, 0);
        fill(q, 1), fill(k, 1.5), fill(v, 1);
        for (int p = 0; p < all; p++) pixel(k.m, p)[1] += 9;      // the same for all keys: this must not cost precision
        const double scale = 1 / std::sqrt(d);
        for (int r = 0; r < packed.m.h; r++) pack_head(k.m, v.m, packed.m.row(r), r / heads * n, n, d, d, r % heads, float(scale));
        for (auto [p, e] : {std::pair{0, 3}, {3, n}, {n, all}}) if (p < e) attend(q.m, packed.m, y.m, heads, n, p, e, scratch(attend_scratch(n)));
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        Store y8(c, all), packed8(packed_dot_size(n, d, d), heads * windows, 1, 0);
        for (int r = 0; r < packed8.m.h; r++) pack_head_dot(pixel(k.m, r / heads * n) + r % heads * d, size_t(k.m.cs), pixel(v.m, r / heads * n) + r % heads * d, size_t(v.m.cs), n, packed8.m.row(r), d, d);
        for (auto [p, e] : {std::pair{0, 3}, {3, n}, {n, all}}) if (p < e) attend_dot(q.m, packed8.m, y8.m, heads, n, float(scale), p, e, scratch(attend_dot_scratch(n, d)));
#endif
        std::vector<double> want(size_t(all) * c);
        for (int p = 0; p < all; p++)
            for (int h = 0; h < heads; h++) {
                std::vector<double> s(size_t(n), 0.);
                double sum = 0;
                const int first = p / n * n;
                for (int j = 0; j < n; j++) { for (int i = 0; i < d; i++) s[size_t(j)] += double(pixel(q.m, p)[h * d + i]) * double(pixel(k.m, first + j)[h * d + i]) * scale; sum += s[size_t(j)] = std::exp(s[size_t(j)]); }
                for (int j = 0; j < n; j++) for (int i = 0; i < d; i++) want[size_t(p) * c + h * d + i] += s[size_t(j)] / sum * double(pixel(v.m, first + j)[h * d + i]);
            }
        check("attention within windows", y.m, 0.03, [&, c = c](int p, int i) { return want[size_t(p) * c + i]; });
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        check("8 bits: attention within windows", y8.m, 0.1, [&, c = c](int p, int i) { return want[size_t(p) * c + i]; });
#endif
    }
}

static void windows() {
    const Windows g{2, 8};
    Store x(16, 8, 8), tokens(16, 4 * g.tokens()), y(16, 8, 8);
    fill(x, 1);
    const std::vector<f16> table(size_t(tokens.m.h) * 16, f16(0.5));
    for (auto [p, q] : {std::pair{0, 21}, {21, tokens.m.h}}) rpy::windows(x.m, tokens.m, table.data(), g, p, q);
    const Norm norm(16);
    unwindow(tokens.m, y.m, norm.w.data(), g, 0, 3), unwindow(tokens.m, y.m, norm.w.data(), g, 3, 8);
    check("into windows and back", y.m, 0.02, [&](int p, int c) { auto v = values(x.m, p); for (double& u : v) u += 0.5; return norm(v)[size_t(c)]; });
}

static void queries() {
    const int n = 40, grid = 24;
    Store boxes(8, n), y(256, n), v(256, grid, grid);
    std::uniform_real_distribution<float> u(0, 1);
    for (int p = 0; p < n; p++) for (int i = 0; i < 4; i++) box(boxes.m, p)[i] = u(rng);
    std::vector<float> table(64);
    for (int i = 0; i < 64; i++) table[size_t(i)] = float(6.283185307 / std::pow(10000., 2 * (i / 2) / 64.));
    position(boxes.m, y.m, table.data(), 0, n);
    check("position of a box", y.m, 0.0006, [&](int p, int c) {
        const int j = c / 64, i = c % 64;
        const double t = double(box(boxes.m, p)[j < 2 ? 1 - j : j]) * double(table[size_t(i)]);
        return i % 2 ? std::cos(t) : std::sin(t); });
    // a head reads 2 points of one map, or 3, 6 and 3 of maps of other sizes
    for (const bool several : {false, true}) {
        Store large(256, 48, 48), small(256, 12, 12);
        const Levels maps = several ? Levels{{large.m, v.m, small.m}, {3, 6, 3}, 3} : Levels{{v.m}, {2}, 1};
        const int points = several ? 12 : 2, heads = several ? 8 : 16, D = 256 / heads;
        Store how(3 * heads * points, n), out(256, n);
        fill(how, several ? 4 : 2), fill(v, 1), fill(large, 1), fill(small, 1);
        for (auto [p, q] : {std::pair{0, 13}, {13, n}}) sample(how.m, maps, boxes.m, out.m, heads, points, p, q);
        check(several ? "samples of three maps" : "samples around a box", out.m, 0.005, [&](int p, int c) {
            const int h = c / D;
            const f16 *const w = pixel(how.m, p) + (2 * heads + h) * points, *const off = pixel(how.m, p) + 2 * h * points;
            const float* const b = box(boxes.m, p);
            double sum = 0, sw = 0;
            for (int i = 0, level = 0, end = maps.points[0]; i < points; i++) {
                if (i == end) end += maps.points[++level];
                const Map& m = maps.map[level];
                const double x = (double(b[0]) + double(off[2 * i]) / (2 * points) * double(b[2])) * m.w - 0.5, yy = (double(b[1]) + double(off[2 * i + 1]) / (2 * points) * double(b[3])) * m.h - 0.5, s = std::exp(double(w[i]));
                for (int r = 0; r < m.h; r++) for (int q = 0; q < m.w; q++) {
                    const double by = std::max(0., 1 - std::fabs(x - q)) * std::max(0., 1 - std::fabs(yy - r));
                    if (by > 0) sum += s * by * double(at(m, r, q)[c]);
                }
                sw += s;
            }
            return sum / sw; });
    }
    // The best of two maps; places without a width do not count.
    Store classes(80, 6, 6), features(16, 6, 6), more_classes(80, 3, 4), more_features(16, 3, 4), best(24, 5);
    fill(classes, 1), fill(features, 1), fill(more_classes, 1), fill(more_features, 1);
    std::vector<float> places(48 * 4);
    for (size_t i = 0; i < places.size(); i++) places[i] = i % 4 == 2 && i / 4 % 3 == 1 ? 0 : float(i / 4 + 1);
    const Map logits[] = {classes.m, more_classes.m}, from[] = {features.m, more_features.m};
    topk(logits, from, 2, best.m, places.data());
    double last = 1e9;
    int wrong = 0;
    auto largest = [&](int p) { double t = -1e9; for (double a : values(logits[p / 36], p % 36)) t = std::max(t, a); return t; };
    for (int i = 0; i < 5; i++) {
        float place;
        memcpy(&place, pixel(best.m, i) + 16, 4);
        const int q = int(place) - 1;
        const double t = largest(q);
        int above = 0;
        for (int p = 0; p < 48; p++) above += p % 3 != 1 && largest(p) > t;
        wrong += t > last || above > i || q % 3 == 1 || memcmp(pixel(best.m, i), pixel(from[q / 36], q % 36), 16 * kSize);
        last = t;
    }
    bad += wrong != 0;
    printf("%s best positions: %d of 5 wrong\n", wrong ? "FAIL" : "PASS", wrong);
}

// What only D-FINE has: two maps mixed, sides of boxes that move by the mean of a distribution, its largest shares.
static void distributions() {
    const int n = 70;
    for (bool dot : {false, true}) {
        const int c = 128;
        Store x(2 * c, n), y(c, n);
        fill(x, 1);
        const Norm norm(c);
        const Weights w(2 * c, 2 * c, dot);
        for (auto [p, q] : {std::pair{0, 20}, {20, n}}) gate(x.m, y.m, w.p, norm.w.data(), p, q, scratch(gate_scratch(w.p)));
        std::vector<std::vector<double>> want;
        for (int p = 0; p < n; p++) {
            const auto v = values(x.m, p), g = w(v, true);
            std::vector<double> sum(static_cast<size_t>(c));
            for (size_t i = 0; i < v.size(); i++) sum[i % size_t(c)] += v[i] / (1 + std::exp(-g[i]));
            want.push_back(norm(sum));
        }
        check(dot ? "8 bits: gate" : "fp16: gate", y.m, dot ? 0.04 : 0.02, [&](int p, int i) { return want[size_t(p)][size_t(i)]; });
    }
    std::uniform_real_distribution<float> u(0, 1);
    for (const int ways : {33, 16}) {
        Store d(4 * ways, n), boxes(8, n), moved(8, n), best(24, n), shifted(8, n), plain(8, n), by(4, n);
        fill(d, 3), fill(by, 2);
        for (int p = 0; p < n; p++) for (int i = 0; i < 4; i++) box(boxes.m, p)[i] = p ? u(rng) : float(i % 2);
        std::vector<float> table;
        for (int i = 0; i < ways; i++) table.push_back(float(i - ways / 2) / float(ways));
        sides(d.m, boxes.m, moved.m, table.data(), 0, 11), sides(d.m, boxes.m, moved.m, table.data(), 11, n);
        quality(d.m, best.m, 4, 0, n);
        shift_boxes(by.m, boxes.m, shifted.m, 0, n);
        numbers(boxes.m, plain.m, 0, n);
        double worst = 0, off = 0;
        std::vector<std::vector<double>> top;
        for (int p = 0; p < n; p++) {
            double mean[4] = {};
            top.emplace_back();
            for (int j = 0; j < 4; j++) {
                std::vector<double> s;
                double sum = 0, four = 0;
                for (int i = 0; i < ways; i++) s.push_back(std::exp(double(pixel(d.m, p)[j * ways + i]))), sum += s.back(), mean[j] += s.back() * double(table[size_t(i)]);
                mean[j] /= sum;
                std::sort(s.rbegin(), s.rend());
                for (size_t i = 0; i < 4; i++) top.back().push_back(s[i] / sum), four += s[i] / sum / 4;
                top.back().push_back(four);
            }
            top.back().resize(24);
            const float *const b = box(boxes.m, p), *const got = box(moved.m, p);
            for (int i = 0; i < 2; i++) {
                const double lo = double(b[i]) - double(b[2 + i]) * (0.5 + mean[i]), hi = double(b[i]) + double(b[2 + i]) * (0.5 + mean[2 + i]);
                worst = std::max({worst, std::fabs(double(got[i]) - (lo + hi) / 2), std::fabs(double(got[2 + i]) - (hi - lo))});
            }
            for (int i = 0; i < 4; i++) {
                const double v = std::clamp(double(b[i]), 1e-5, 1 - 1e-5), want = 1 / (1 + std::exp(-double(pixel(by.m, p)[i]) - std::log(v / (1 - v))));
                off = std::max(off, std::fabs(double(box(shifted.m, p)[i]) - want));
            }
        }
        const bool ok = worst < 2e-5 && off < 1e-6;
        bad += !ok;
        printf("%s sides of boxes with %d ways: error %.7f; boxes moved in front of a sigmoid: %.8f\n", ok ? "PASS" : "FAIL", ways, worst, off);
        check("largest shares", best.m, 0.0006, [&](int p, int c) { return top[size_t(p)][size_t(c)]; });
        check("boxes in fp16", plain.m, 0.0003, [&](int p, int c) { return c < 4 ? double(box(boxes.m, p)[c]) : 0.; });
    }
    double most = 0;
    for (float x = -80; x < 80; x += 0.0137f) most = std::max(most, std::fabs(double(vgetq_lane_f32(exp4(vdupq_n_f32(x)), 1)) / std::exp(double(x)) - 1));
    const bool ok = most < 5e-7 && vgetq_lane_f32(exp4(vdupq_n_f32(-1e9f)), 0) == 0;
    bad += !ok;
    printf("%s e^x: relative error %.1e\n", ok ? "PASS" : "FAIL", most);
}

// A picture stretched over the whole input, here noise from 100 x 40 to 64 x 64: linear interpolation in both directions.
static void stretched() {
    std::vector<uint8_t> rgb(100 * 40 * 3);
    for (auto& v : rgb) v = uint8_t(rng());
    Picture p;
    p.y = rgb.data(), p.w = 100, p.h = 40, p.line = 300, p.kind = Picture::RGB;
    Input in(64, 64, true);
    in.set(p);
    Input::Scratch s;
    in.start(s);
    Store y(16, 64 * 64);
    for (int r = 0; r < 64; r++) {
        int8_t row[64 * 3 + 64];
        in.row(r, row, s);
        for (int x = 0; x < 64; x++) for (int c = 0; c < 16; c++) pixel(y.m, r * 64 + x)[c] = f16(c < 3 ? row[3 * x + c] + 128 : 0);
    }
    check("stretched picture", y.m, 3, [&](int q, int c) {
        const double x = std::clamp((q % 64 + 0.5) * 100 / 64 - 0.5, 0., 99.), v = std::clamp((q / 64 + 0.5) * 40 / 64 - 0.5, 0., 39.);
        double sum = 0;
        for (int j = 0; c < 3 && j < 4; j++) {
            const int i = std::min(int(x) + j % 2, 99), r = std::min(int(v) + j / 2, 39);
            sum += rgb[size_t(r * 100 + i) * 3 + size_t(c)] * (j % 2 ? x - int(x) : 1 - (x - int(x))) * (j / 2 ? v - int(v) : 1 - (v - int(v)));
        }
        return sum;
    });
    const Letterbox& b = in.box();
    const bool ok = !b.x && !b.y && b.w == 64 && b.h == 64 && b.sx == 0.64f && b.sy == 1.6f;
    bad += !ok;
    printf("%s place of a stretched picture\n", ok ? "PASS" : "FAIL");
}

int main() {
    const FlushSubnormals zero;
    Store x(8, 4000);
    for (int i = 0; i < 32000; i++) pixel(x.m, i / 8)[i % 8] = f16((i - 16000) / 1600.);
    Store y(8, 4000);
    for (int p = 0; p < 4000; p++) memcpy(pixel(y.m, p), pixel(x.m, p), 8 * kSize), activate(GELU, pixel(y.m, p), 8);
    check("GELU", y.m, 0.005, [&](int p, int c) { return gelu(double(pixel(x.m, p)[c])); });
    products(), attention(), windows(), queries(), distributions(), stretched();
    return bad != 0;
}
