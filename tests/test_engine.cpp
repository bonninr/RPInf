// Random small networks of all kinds of layers: odd sizes, strides, maps of one pixel, parts of maps. Every layer against scalar code, then
// stripes and rolling buffers on 1 to 4 threads, and the picture path, bit by bit against the plain serial run. Then networks with boxes, points,
// masks and classes: what they find on 1 to 4 threads. Then damaged files: they are refused or run, by the engine and in fp32 (exact.h), but
// never touch other memory (build with -fsanitize=address to see that). Usage: test_engine [networks] [damaged files] [seed] [first]
// or, to damage a real model: test_engine -d model.rpy [damaged files] [seed] [first]
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>

#include "engine.h"
#include "exact.h"
using namespace rpy;

static std::mt19937 rng;
static int pick(int a, int b) { return a + int(rng() % unsigned(b - a + 1)); }
static float real(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
constexpr uint32_t kNone = ~0u;
constexpr float kInv = 32, kZero = -32;     // of all 8-bit inputs, so that maps can stay in 8 bits: -3 .. 4.97

struct Net {
    uint32_t w, h;
    std::vector<Buffer> bufs;
    std::vector<Tensor> t;
    std::vector<Op> ops;
    std::vector<Output> outs;
    std::vector<float> v;

    uint32_t map(int c, int h, int w) { bufs.push_back({uint32_t(c), uint32_t(h), uint32_t(w)}); t.push_back({uint32_t(bufs.size() - 1), 0, uint32_t(c)}); return uint32_t(t.size() - 1); }
    const Buffer& size(uint32_t x) const { return bufs[t[x].buf]; }

    // Weights of n outputs with c inputs and kk taps, then the biases; the 8-bit form if wanted. The sums of that one always stay in range.
    void weights(Op& o, int n, int c, int kk, bool dot) {
        o.weights = uint32_t(v.size()), o.quant = kNone;
        std::vector<float> w(size_t(n) * c * kk);
        for (auto& e : w) e = real(-1, 1) * std::sqrt(3.f / float(c * kk));
        v.insert(v.end(), w.begin(), w.end());
        std::vector<float> bias;
        for (int i = 0; i < n; i++) bias.push_back(real(-0.5f, 0.5f));
        v.insert(v.end(), bias.begin(), bias.end());
        if (o.act == FLOOR) v.push_back(real(-1.5f, 0.3f));
        if (!dot) return;
        const bool image = !o.in0;
        const float inv = image ? 255 : kInv, zero = image ? -128 : kZero;
        const double least = -128 - zero, most = 127 - zero;
        o.quant = uint32_t(v.size());
        v.insert(v.end(), size_t(c), inv), v.insert(v.end(), size_t(c), zero);
        std::vector<float> unit, start;
        std::vector<int8_t> w8(w.size());
        const size_t m = size_t(c) * kk;
        for (int i = 0; i < n; i++) {
            double top = 0, lo = 0, hi = 0;
            for (size_t j = 0; j < m; j++) { const double a = double(w[size_t(i) * m + j]) / double(inv); top = std::max(top, std::fabs(a)), lo += std::min(a * least, a * most), hi += std::max(a * least, a * most); }
            double u = std::max({top / 127, 1.1 * (hi - lo) / (1 << 18), 0x1p-22});
            for (;; u *= 1.2) {
                lo = hi = 0;
                for (size_t j = 0; j < m; j++) { const int q = int(std::lround(double(w[size_t(i) * m + j]) / double(inv) / u)); w8[size_t(i) * m + j] = int8_t(q), lo += std::min(q * least, q * most), hi += std::max(q * least, q * most); }
                if (hi - lo < (1 << 18) - 4000) break;
            }
            unit.push_back(float(u)), start.push_back(float(std::floor(2000 - lo)));
        }
        v.insert(v.end(), unit.begin(), unit.end()), v.insert(v.end(), start.begin(), start.end()), v.insert(v.end(), bias.begin(), bias.end());
        const size_t at = v.size();
        v.resize(at + (w8.size() + 3) / 4);
        memcpy(&v[at], w8.data(), w8.size());
    }
    void convolution(uint32_t x, uint32_t y, int k, int s, int act, bool dot, uint32_t extra = 0, uint32_t other = kNone) {
        Op o{CONV, x, other, y, uint32_t(k), uint32_t(s), uint32_t((k - 1) / 2), uint32_t(act), 0, extra, kNone, 0};
        weights(o, int(t[y].c), int(t[x].c + (extra == UPSAMPLED ? t[other].c : 0)), k * k, dot);
        if (!x) o.border = rng() % 3 ? rng() % (1 << 24) : 0;
        if (k == 3 && s == 1 && !dot && !extra && rng() % 4 == 0)       // a 2 x 2 convolution
            for (size_t i = 0; i < size_t(t[x].c) * t[y].c * 9; i++) if (i % 9 < 3 || i % 3 == 0) v[o.weights + i] = 0;
        ops.push_back(o);
    }
    void other(OpType type, uint32_t x, uint32_t y, uint32_t z = kNone) { ops.push_back({type, x, z, y, 0, 0, 0, 0, 0, 0, kNone, 0}); }

    Net() {
        w = uint32_t(pick(6, 100)), h = uint32_t(pick(6, 100));
        map(3, int(h), int(w));
        const int k = pick(1, 2) * 3, s = k == 6 ? 2 : pick(1, 2), n = pick(3, 40);
        uint32_t x = map(n, (int(h) - (k == 6 ? 2 : 1)) / s + 1, (int(w) - (k == 6 ? 2 : 1)) / s + 1);
        convolution(0, x, k, s, pick(0, 2), true);
        std::vector<uint32_t> maps{x};
        const bool dots = rng() % 3;        // some networks have no other 8-bit layers
        for (int left = pick(4, 16); left > 0;) {
            if (rng() % 3) x = maps[size_t(pick(int(maps.size()) * 2 / 3, int(maps.size()) - 1))]; else x = maps[size_t(pick(0, int(maps.size()) - 1))];
            const Buffer b = size(x);
            const int c = int(t[x].c), bh = int(b.h), bw = int(b.w), out = (bh * bw == 1 && rng() % 2 ? 260 : 0) + pick(1, 6) * 8 + (rng() % 2 ? -pick(0, 7) : 16 * pick(0, 3)), kind = pick(0, 3), act = kind == 3 ? int(FLOOR) : kind;
            const bool dot = dots && rng() % 2;
            std::vector<uint32_t> same, half;       // of the same size; of half the size
            for (uint32_t m : maps) {
                if (size(m).h == b.h && size(m).w == b.w) same.push_back(m);
                if (size(m).h * 2 == b.h && size(m).w * 2 == b.w) half.push_back(m);
            }
            uint32_t y = kNone;
            auto strided = [&](int s) { return map(out, (bh - 1) / s + 1, (bw - 1) / s + 1); };
            switch (pick(0, 14)) {
            case 0: case 1: convolution(x, y = strided(1), 1, 1, act, dot); break;
            case 2: convolution(x, y = strided(1), 3, 1, act, dot && rng() % 3 == 0); break;
            case 3: convolution(x, y = strided(2), 3, 2, act, dot); break;
            case 4: { const uint32_t p = same[rng() % same.size()]; y = map(int(t[p].c), bh, bw), convolution(x, y, 3, 1, act, false, RESIDUAL, p); break; }
            case 5: if (!half.empty()) convolution(x, y = strided(1), 1, 1, act, dot, UPSAMPLED, half[rng() % half.size()]); break;
            case 6: case 7: case 8: {
                const int k = pick(1, 2) * 2 + 1, s = pick(1, 2);
                y = map(c, (bh - 1) / s + 1, (bw - 1) / s + 1);
                Op o{DWCONV, x, kNone, y, uint32_t(k), uint32_t(s), uint32_t(k / 2), uint32_t(act), 0, 0, kNone, 0};
                weights(o, c, 1, k * k, false);
                ops.push_back(o);
                break;
            }
            case 9: for (uint32_t p : same) if (y == kNone && t[p].c == t[x].c && p != x) other(ADD, x, y = map(c, bh, bw), p); break;
            case 10: if (bh > 1 && bw > 1) other(AVGPOOL2, x, y = map(c, bh - 1, bw - 1)); break;
            case 11: if (rng() % 3) rng() % 2 ? other(MAXPOOL5, x, y = map(c, bh, bw)) : other(MAXPOOL2, x, y = map(c, bh, bw)); else other(MAXPOOL3, x, y = map(c, (bh + 1) / 2, (bw + 1) / 2)); break;
            case 12: if (bh * 2 <= int(h) && bw * 2 <= int(w)) other(UP2, x, y = map(c, bh * 2, bw * 2)); break;
            case 13: if (rng() % 2) other(MEAN, x, y = map(c, 1, 1)); break;
            case 14: {              // two maps side by side in one buffer
                const uint32_t p = same[rng() % same.size()], c0 = uint32_t(round_up(c, 8)), all = c0 + t[p].c;
                y = map(int(all), bh, bw);
                const uint32_t buf = t[y].buf;
                t.push_back({buf, 0, uint32_t(c)});
                if (rng() % 2) other(COPY, x, uint32_t(t.size() - 1)); else convolution(x, uint32_t(t.size() - 1), pick(0, 1) * 2 + 1, 1, act, false);
                t.push_back({buf, c0, t[p].c});
                if (rng() % 2) other(rng() % 2 ? COPY : MAXPOOL2, p, uint32_t(t.size() - 1)); else convolution(p, uint32_t(t.size() - 1), 1, 1, act, dot);
                for (int i = c; i < int(c0); i++) unused.push_back({buf, uint32_t(i)});
                break;
            }
            }
            if (y != kNone) maps.push_back(y), left--;
        }
        std::vector<bool> read(bufs.size());
        for (auto& o : ops) { read[t[o.in0].buf] = true; if (o.in1 != kNone) read[t[o.in1].buf] = true; }
        for (uint32_t m : maps) if (!read[t[m].buf]) outs.push_back({m, RAW, 1});
    }
    uint32_t flags = 0;

    // Gives the network something to detect: one or two maps get outputs with roles, each behind one or two small layers.
    void heads() {
        const size_t layers = ops.size();
        auto any = [&] { return ops[rng() % layers].out; };
        auto head = [&](uint32_t x, int c, Role role, uint32_t stride) {
            const Buffer b = size(x);
            if (rng() % 2) { const uint32_t y = map(pick(1, 3) * 8, int(b.h), int(b.w)); convolution(x, y, pick(0, 1) * 2 + 1, 1, SILU, false), x = y; }
            const uint32_t y = map(c, int(b.h), int(b.w));
            convolution(x, y, 1, 1, 0, rng() % 4 == 0), outs.push_back({y, role, stride});
        };
        if (rng() % 8 == 0) {
            const uint32_t x = any(), y = map(int(t[x].c), 1, 1);
            return other(MEAN, x, y), head(y, pick(1, 40), SCORES, 1);
        }
        const int classes = pick(1, 20), points = pick(0, 1) * pick(1, 5), masks = pick(0, 1) * pick(1, 20), form = pick(0, 2);
        const bool object = rng() % 2, turned = rng() % 2;
        flags = uint32_t(pick(0, 7));
        for (uint32_t stride = 1; stride <= uint32_t(pick(1, 2)); stride++) {
            const uint32_t x = any();
            head(x, classes, CLASSES, stride);
            head(x, form ? 4 : pick(1, 4) * 16, form ? form == 1 ? BOX : CENTRES : BOX_DISTRIBUTIONS, stride);
            if (object) head(x, 1, OBJECTNESS, stride);
            if (turned) head(x, 1, ANGLES, stride);
            if (points) head(x, 3 * points, KEYPOINTS, stride);
            if (masks) head(x, masks, COEFFICIENTS, stride);
        }
        if (masks) head(any(), masks, PROTOTYPES, 1);
    }
    struct Channel { uint32_t buf, c; };
    std::vector<Channel> unused;            // between two parts of a buffer: whatever lies there

    std::vector<uint32_t> words() const {   // everything in front of the values
        std::vector<uint32_t> d{0x36595052, w, uint32_t(bufs.size()), uint32_t(t.size()), uint32_t(ops.size()), uint32_t(outs.size()), uint32_t(v.size()), flags, h};
        auto put = [&](const auto& a) { const uint32_t* p = reinterpret_cast<const uint32_t*>(a.data()); d.insert(d.end(), p, p + a.size() * sizeof(a[0]) / 4); };
        put(bufs), put(t), put(ops), put(outs);
        return d;
    }
};

static void save(const std::string& path, const std::vector<uint32_t>& words, const std::vector<float>& v) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f || fwrite(words.data(), 4, words.size(), f) != words.size() || fwrite(v.data(), 4, v.size(), f) != v.size()) printf("FAIL cannot write %s\n", path.c_str()), exit(1);
    fclose(f);
}

// The largest and the relative rms difference of a layer from scalar code, both by what is allowed.
static double layer_error(const Engine& e, const Net& net, size_t i, const uint8_t* image) {
    const Op& o = net.ops[i];
    const Map x = e.map(o.in0), y = e.map(o.out), z = o.in1 == kNone ? Map{} : e.map(o.in1);
    auto value = [&](uint32_t tensor, const Map& m, int r, int q, int c) -> double {
        if (!tensor) return image[(size_t(r) * net.w + size_t(q)) * 3 + size_t(c)] / 255.;
        const f16* p = m.row(r) + size_t(q) * size_t(m.cs);
        return m.bytes ? (double(bytes(p)[c]) - double(kZero)) / double(kInv) : double(p[c]);
    };
    const bool conv = o.type == CONV || o.type == DWCONV, dot = conv && o.quant != kNone;
    const int k = int(o.k), s = int(o.s), pad = int(o.pad), kk = k * k, n = int(net.t[o.out].c), c0 = int(net.t[o.in0].c), all = c0 + (o.type == CONV && o.extra == UPSAMPLED ? int(net.t[o.in1].c) : 0);
    const float inv = o.in0 ? kInv : 255, zero = o.in0 ? kZero : -128;
    const float *w = net.v.data() + o.weights, *b = w + size_t(n) * size_t(o.type == DWCONV ? 1 : all) * kk, *unit = net.v.data() + (dot ? o.quant + 2 * uint32_t(all) : 0);
    const int8_t* w8 = reinterpret_cast<const int8_t*>(unit + 3 * n);
    auto dropped = [&](uint32_t tensor, int c) { for (auto& u : net.unused) if (u.buf == net.t[tensor].buf && u.c == net.t[tensor].c0 + uint32_t(c)) return true; return false; };
    std::vector<char> skip(static_cast<size_t>(all));
    for (int c = 0; c < all; c++) skip[size_t(c)] = c < c0 ? dropped(o.in0, c) : dropped(o.in1, c - c0);
    const bool coarse = o.type == CONV && k == 3 && s == 1 && !dot && c0 > 24 && std::any_of(net.ops.begin(), net.ops.end(), [](const Op& q) { return q.type == CONV && q.quant != kNone && q.in0; });
    double worst = 0, se = 0, ss = 0;
    for (int trial = 0, trials = std::min(400, 3 * y.h * y.w); trial < trials; trial++) {
        const int r = trial < 4 ? trial / 2 * (y.h - 1) : pick(0, y.h - 1), q = trial < 4 ? trial % 2 * (y.w - 1) : pick(0, y.w - 1), c = pick(0, n - 1);
        if (dropped(o.out, c) || (!conv && dropped(o.in0, c))) continue;
        double v = 0, size = 1, room = 0;
        switch (o.type) {
        case CONV: case DWCONV:
            for (int t = 0; t < kk; t++) {
                const int a = r * s - pad + t / k, d = q * s - pad + t % k;
                const bool in = a >= 0 && a < x.h && d >= 0 && d < x.w;
                if (!in && o.in0) continue;
                for (int j = o.type == DWCONV ? c : 0; j < (o.type == DWCONV ? c + 1 : all); j++) {
                    if (skip[size_t(j)]) { room += 0.2; continue; }     // the values there are not known
                    double u = !in ? double(o.border >> 8 * j & 255) / 255 : j < c0 ? value(o.in0, x, a, d, j) : value(o.in1, z, a / 2, d / 2, j - c0);
                    if (dot) u = (std::clamp(std::nearbyint(u * double(inv)) + double(zero), -128., 127.) - double(zero)) * double(unit[c]) * w8[(size_t(c) * size_t(all) + size_t(j)) * size_t(kk) + size_t(t)];
                    else u *= double(o.type == DWCONV ? w[size_t(c) * size_t(kk) + size_t(t)] : w[(size_t(c) * size_t(all) + size_t(j)) * size_t(kk) + size_t(t)]);
                    v += u, size += std::fabs(u);
                }
            }
            v += double(b[c]);
            v = o.act == RELU ? std::max(v, 0.) : o.act == FLOOR ? std::max(v, double(b[n])) : o.act == SILU ? v / (1 + std::exp(-v)) : v;
            if (o.type == CONV && o.extra == RESIDUAL) v += dropped(o.in1, c) ? 1e9 : value(o.in1, z, r, q, c);
            break;
        case ADD: v = value(o.in0, x, r, q, c) + value(o.in1, z, r, q, c); if (dropped(o.in1, c)) continue; break;
        case AVGPOOL2: for (int j = 0; j < 4; j++) v += value(o.in0, x, r + j / 2, q + j % 2, c) / 4; break;
        case MAXPOOL5: case MAXPOOL3: {
            const int by = o.type == MAXPOOL5 ? 2 : 1, step = 3 - by;
            v = -1e9;
            for (int a = std::max(0, r * step - by); a <= std::min(x.h - 1, r * step + by); a++) for (int d = std::max(0, q * step - by); d <= std::min(x.w - 1, q * step + by); d++) v = std::max(v, value(o.in0, x, a, d, c));
            break;
        }
        case MAXPOOL2: v = -1e9; for (int j = 0; j < 4; j++) v = std::max(v, r + j / 2 < x.h && q + j % 2 < x.w ? value(o.in0, x, r + j / 2, q + j % 2, c) : 0.); break;
        case UP2: v = value(o.in0, x, r / 2, q / 2, c); break;
        case MEAN: for (int j = 0; j < x.h * x.w; j++) v += value(o.in0, x, j / x.w, j % x.w, c) / (x.h * x.w); break;
        default: v = value(o.in0, x, r, q, c);
        }
        if (v > 1e8) continue;
        double got = value(o.out, y, r, q, c);
        if (y.bytes) v = std::clamp(v, (-128. - double(kZero)) / double(kInv), (127. - double(kZero)) / double(kInv));
        const double off = std::fabs(got - v), allowed = room + 0.004 + size * 0.002 + (y.bytes ? 0.55 / double(kInv) + 0.02 : 0) + (o.act == SILU ? 0.003 : 0)
                                                                    + (dot ? 130 * double(unit[c]) * (1 + y.bytes) : 0);    // sums up to 2^18 times a scale in fp16; those for 8 bits lose their low halves too
        se += off * off, ss += v * v + 0.1;
        worst = std::max(worst, std::isnan(off) ? 1e9 : coarse ? 0 : off / allowed);
    }
    return std::max(worst, coarse && ss > 0 ? std::sqrt(se / ss) / 0.2 : 0);     // 8-bit Winograd products choose their scales at run time: the sum counts
}

static std::vector<f16> outputs(const Engine& e) {
    std::vector<f16> v;
    for (size_t i = 0; i < e.outputs(); i++) { const Map y = e.output(i); for (int p = 0; p < y.h * y.w; p++) v.insert(v.end(), y.p + size_t(p) * size_t(y.cs), y.p + size_t(p) * size_t(y.cs) + y.c); }
    return v;
}

// Relative error of a layer against exact.h, which gets the inputs that the engine had. 8-bit weights are not compared: here they are coarse.
static double against_exact(Exact& x, const Engine& e, size_t i) {
    const Op& o = e.ops()[i];
    auto channel = [](const Engine& e, uint32_t t, const Map& m, int p, int c) {
        const std::vector<float>& s = e.scales(t);
        const f16* const v = m.p + size_t(p) * size_t(m.cs);
        return m.bytes ? (float(reinterpret_cast<const int8_t*>(v)[c]) - s[s.size() / 2 + e.first(t) + size_t(c)]) / s[e.first(t) + size_t(c)] : float(v[c]);
    };
    for (uint32_t t : {o.in0, o.in1}) {
        if (!t || t == kNone) continue;
        const Map from = e.map(t);
        const Exact::View to = x.map(t);
        for (int p = 0; p < to.h * to.w; p++) for (int c = 0; c < to.c; c++) to.at(p)[c] = channel(e, t, from, p, c);
    }
    x.layer(i);
    const Map a = e.map(o.out);
    if (a.bytes || strcmp(e.arithmetic(i), "fp16")) return 0;
    const Exact::View b = x.map(o.out);
    double off = 0, all = 0;
    for (int p = 0; p < b.h * b.w; p++) for (int c = 0; c < b.c; c++) { const double u = double(channel(e, o.out, a, p, c)), v = double(b.at(p)[c]); off += (u - v) * (u - v), all += v * v + 0.01; }
    return std::sqrt(off / all);
}

// Changes up to three of the first n words behind the name of the format.
static void harm(std::vector<uint32_t>& words, size_t n) {
    for (int i = pick(1, 3); i > 0; i--) {
        uint32_t& u = words[size_t(pick(1, int(n) - 1))];
        switch (pick(0, 5)) {
        case 0: u++; break;
        case 1: u--; break;
        case 2: u ^= 1u << pick(0, 31); break;
        case 3: u = uint32_t(pick(0, 12)); break;
        case 4: u = words[size_t(pick(1, int(n) - 1))]; break;
        case 5: u = uint32_t(rng()); break;
        }
    }
}
// The values of all maps that a file asks for: large ones are allowed, but too much for a test.
static uint64_t asked(const std::vector<uint32_t>& words, size_t maps) {
    uint64_t size = 0;
    for (size_t i = 0; i < maps; i++) size += uint64_t(words[9 + 3 * i]) * words[10 + 3 * i] % (1ull << 32) * words[11 + 3 * i];
    return size;
}
// All that detect() and classify() find, one number after the other.
static std::vector<float> found(Engine& e) {
    std::vector<float> v;
    try {
        const auto& all = e.detect(0.4f, 0.6f, 40);
        for (size_t i = 0; i < all.size(); i++) {
            const Detection& d = all[i];
            v.insert(v.end(), {d.x0, d.y0, d.x1, d.y1, d.score, float(d.cls), d.angle});
            for (int k = 0; k < e.points(); k++) v.insert(v.end(), {e.keypoints(i)[k].x, e.keypoints(i)[k].y, e.keypoints(i)[k].score});
            const Mask m = e.mask(i);
            v.insert(v.end(), m.v.begin(), m.v.end());
        }
    } catch (const std::runtime_error&) {}      // a network without boxes
    try { for (auto& c : e.classify()) v.insert(v.end(), {float(c.cls), c.score}); } catch (const std::runtime_error&) {}
    return v;
}
static bool runs(const std::string& path) {
    try {
        Engine e(path, 2, rng() % 4 != 0, rng() % 2);
        for (size_t i = 0; i < size_t(e.width()) * size_t(e.height()) * 3; i++) e.input()[i] = uint8_t(rng());
        e.run(), found(e);
        Exact x(path, 2);
        memcpy(x.input(), e.input(), size_t(x.width()) * size_t(x.height()) * 3);
        x.run();
        std::vector<uint8_t> image(48 * 32 * 3, 90);
        Picture p;
        p.y = image.data(), p.w = 48, p.h = 32, p.line = 48 * 3, p.kind = Picture::RGB;
        e.picture(p), e.run();
        return true;
    } catch (const std::runtime_error&) { return false; }
}
static int damage(const char* model, int files, int seed, int first, const std::string& path) {
    std::vector<uint32_t> all;
    FILE* f = fopen(model, "rb");
    if (!f) return fprintf(stderr, "cannot read %s\n", model), 2;
    for (uint32_t block[4096]; const size_t n = fread(block, 4, 4096, f);) all.insert(all.end(), block, block + n);
    fclose(f);
    const size_t maps = all[2], words = 9 + 3 * maps + 3 * size_t(all[3]) + 12 * size_t(all[4]) + 3 * size_t(all[5]);
    const uint64_t most = std::max<uint64_t>(1 << 24, 2 * asked(all, maps));
    int ran = 0;
    for (int run = first; run < first + files; run++) {
        rng.seed(unsigned(seed * 100000 + run));
        std::vector<uint32_t> w = all;
        harm(w, words);
        if (asked(w, maps) > most || w[1] > 2048 || w[8] > 2048) continue;
        f = fopen(path.c_str(), "wb");
        const bool written = f && fwrite(w.data(), 4, w.size(), f) == w.size();
        if (f) fclose(f);
        if (!written) return fprintf(stderr, "cannot write %s\n", path.c_str()), 2;
        ran += runs(path);
    }
    unlink(path.c_str());
    return printf("PASS %d damaged files refused, %d harmless ones ran\n", files - ran, ran), 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);    // a crash must not lose the lines before it
    if (argc > 2 && !strcmp(argv[1], "-d"))
        return damage(argv[2], argc > 3 ? atoi(argv[3]) : 100, argc > 4 ? atoi(argv[4]) : 1, argc > 5 ? atoi(argv[5]) : 0, "/dev/shm/test_engine-" + std::to_string(getpid()) + ".rpy");
    const int networks = argc > 1 ? atoi(argv[1]) : 200, damaged = argc > 2 ? atoi(argv[2]) : 2000, seed = argc > 3 ? atoi(argv[3]) : 1, first = argc > 4 ? atoi(argv[4]) : 0;
    const std::string path = "/dev/shm/test_engine-" + std::to_string(getpid()) + ".rpy";
    const char* names[] = {"conv", "add", "avgpool", "maxpool", "up", "copy", "depthwise", "attention", "shuffle", "halving", "mean", "tilepool", "maxpool2"};
    int bad = 0, in_bytes = 0;
    size_t layers = 0;
    double most = 0, farthest = 0;
    for (int run = first; run < first + networks; run++) {
        rng.seed(unsigned(seed * 100000 + run));
        const Net net;
        save(path, net.words(), net.v);
        std::vector<uint8_t> image(size_t(net.w) * net.h * 3);
        for (auto& p : image) p = uint8_t(rng());
        std::string wrong;
        try {
            Engine plain(path, 1, false);
            memcpy(plain.input(), image.data(), image.size());
            Exact exact(path, 1);
            memcpy(exact.input(), image.data(), image.size());
            exact.start();
            plain.run_serial([&](size_t i) {
                const double far = against_exact(exact, plain, i);
                farthest = std::max(farthest, far);
                if (far > 0.01) wrong += "  layer " + std::to_string(i) + " " + names[net.ops[i].type] + ": relative error against fp32 " + std::to_string(far) + ";";
                const double error = layer_error(plain, net, i, image.data());
                const Op& o = net.ops[i];
                most = std::max(most, error), layers++, in_bytes += plain.map(o.out).bytes;
                if (error > 1) wrong += "  layer " + std::to_string(i) + " " + names[o.type] + " k" + std::to_string(o.k) + " s" + std::to_string(o.s) + " act" + std::to_string(o.act) + (o.quant != kNone ? " 8 bits" : "") + " extra" + std::to_string(o.extra) + " " +
                                       std::to_string(net.t[o.in0].c) + ">" + std::to_string(net.t[o.out].c) + ": error " + std::to_string(error) + " of what is allowed;";
            });
            const auto want = outputs(plain);
            for (int threads = 1; threads <= 4; threads++) {
                Engine e(path, threads);
                memcpy(e.input(), image.data(), image.size());
                for (int i = 0; i < 4; i++) {
                    if (i == 3) { Picture p; p.y = image.data(), p.w = int(net.w), p.h = int(net.h), p.line = size_t(net.w) * 3, p.kind = Picture::RGB; if (net.w % 2 || net.h % 2) break; e.picture(p); }
                    e.run();
                    const auto got = outputs(e);
                    if (got.size() != want.size() || memcmp(got.data(), want.data(), want.size() * 2)) wrong += "  " + std::to_string(threads) + (i == 3 ? " threads from a picture" : " threads") + " differ;";
                }
            }
        } catch (const std::exception& x) { wrong += x.what(); }
        if (!wrong.empty()) bad++, printf("FAIL network %d, %ux%u, %zu layers:%s\n", run, net.w, net.h, net.ops.size(), wrong.c_str());
    }
    printf("%s %d of %d random networks wrong, %zu layers, %d of them write 8-bit maps, largest error %.2f of what is allowed\n", bad ? "FAIL" : "PASS", bad, networks, layers, in_bytes, most);
    printf("largest relative error of a layer in fp16 against fp32: %.5f\n", farthest);
    int differ = 0;
    size_t numbers = 0;
    for (int run = first; run < first + networks; run++) {
        rng.seed(unsigned(seed * 100000 + 25000 + run));
        Net net;
        net.heads();
        save(path, net.words(), net.v);
        std::vector<uint8_t> image(size_t(net.w) * net.h * 3);
        for (auto& p : image) p = uint8_t(rng());
        try {
            std::vector<float> want;
            for (int threads = 1; threads <= 4; threads++) {
                Engine e(path, threads, threads != 1, run % 2);
                memcpy(e.input(), image.data(), image.size());
                const auto got = found(e);
                if (threads == 1) want = got, numbers += got.size();
                if (got.size() != want.size() || (got.size() && memcmp(got.data(), want.data(), got.size() * 4))) differ++, printf("FAIL network %d with outputs: %d threads differ\n", run, threads);
            }
        } catch (const std::exception& x) { differ++, printf("FAIL network %d with outputs: %s\n", run, x.what()); }
    }
    printf("%s %d differences in what %d networks find, %zu numbers\n", differ ? "FAIL" : "PASS", differ, networks, numbers);
    int refused = 0, ran = 0;
    for (int run = first; run < first + damaged; run++) {
        rng.seed(unsigned(seed * 100000 + 50000 + run));
        Net net;
        if (run % 2) net.heads();
        auto words = net.words();
        harm(words, words.size());
        auto v = net.v;
        if (words[6] != v.size() && words[6] < v.size() + 100) v.resize(words[6]);   // the count alone would only be a truncated file
        save(path, words, v);
        const bool much = asked(words, net.bufs.size()) > 1 << 24 || words[1] > 2048 || words[8] > 2048;
        !much && runs(path) ? ran++ : refused++;
    }
    printf("PASS %d damaged files refused, %d harmless ones ran\n", refused, ran);
    unlink(path.c_str());
    return bad || differ;
}
