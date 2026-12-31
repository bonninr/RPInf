// Runs that compute only what changed against full runs on the same mixed picture, map by map.
// Usage: test_lazy MODEL FRAMES.rgb [EPSILON]: frames of the size of the network. Parts of one frame move over another one.
// With 8-bit products in Winograd layers the rounding depends on which tiles are computed together: only built with -DRPY_DOT_TILES=1 the
// results are equal bit by bit, and so on x86 with -DRPY_FIXED_SCALE; without that x86 may differ by the rounding of 16-bit products.
// The largest difference is printed in steps of 8 bits.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine.h"
#include "layers.h"
using namespace rpy;
#if defined __aarch64__ || defined RPY_FIXED_SCALE
constexpr bool kRounded = false;
#else
constexpr bool kRounded = true;
#endif
// Whether two results are the same, but for rounding where that is allowed.
static bool same(const std::vector<Detection>& a, const std::vector<Detection>& b) {
    if (!kRounded) return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof a[0]);
    auto within = [](const std::vector<Detection>& a, const std::vector<Detection>& b) {     // the order may change, and what lies at the threshold of 0.1 come and go
        bool all = true;
        for (auto& u : a) {
            float best = 1e9f;          // pixels, or hundredths of the score
            for (auto& v : b) if (u.cls == v.cls) best = std::min(best, std::max({std::fabs(u.x0 - v.x0), std::fabs(u.y0 - v.y0), std::fabs(u.x1 - v.x1), std::fabs(u.y1 - v.y1), 100 * std::fabs(u.score - v.score)}));
            if (best < 2 || u.score < 0.12f) continue;
            printf("   class %d with %.3f: the nearest one is %.2f away\n", u.cls, double(u.score), double(best)), all = false;
        }
        return all;
    };
    return within(a, b) && within(b, a);
}

// Pictures that change completely give what a usual engine finds, in the pauses between two looks too; then a quiet scene is computed by tiles again.
static size_t restless(const char* model, std::vector<uint8_t>& frames) {
    Engine a(model, 4, true, true, true), b(model, 4, true, true);
    a.lazy(0);
    const size_t size = frames.size() / 2;
    size_t wrong = 0, whole = 0, tiles = 0;
    for (int n = 0; n < 64; n++) {
        uint8_t* p = &frames[n < 40 && n % 2 ? size : 0];
        Picture q;
        q.y = p, q.w = a.width(), q.h = a.height(), q.line = size_t(a.width()) * 3, q.kind = Picture::RGB;
        if (n == 50) memcpy(a.input(), p, size), a.run_serial();
        if (n % 4 < 2) a.picture(q);
        else memcpy(a.input(), p, size);
        const auto found = a.detect(0.1f);
        tiles += !a.full();
        if (a.share() < 1) continue;                // a mixture of pictures
        memcpy(b.input(), p, size);
        const auto& all = b.detect(0.1f);
        whole++, wrong += !same(found, all);
    }
    const bool ok = !wrong && whole >= 24 && tiles >= 8;
    printf("%s restless pictures: %zu of %zu whole runs differ, %zu runs by tiles afterwards\n", ok ? "PASS" : "FAIL", wrong, whole, tiles);
    return !ok;
}

int main(int argc, char** argv) {
    if (argc < 3) return puts("usage: test_lazy MODEL FRAMES.rgb [EPSILON]"), 2;
    const float epsilon = argc > 3 ? float(atof(argv[3])) : 0;
    Engine a(argv[1], 4, true, true, true), b(argv[1], 4, true, true, true);
    a.lazy(epsilon), a.adapt = false, a.limit_share(1);
    const int W = a.width(), H = a.height();
    std::vector<uint8_t> frames(size_t(W) * H * 3 * 2);
    FILE* f = fopen(argv[2], "rb");
    if (!f || fread(frames.data(), 1, frames.size(), f) != frames.size()) return puts("no frames"), 2;
    fclose(f);
    size_t wrong = restless(argv[1], frames), all = 0;
    for (int n = 0; n < 12; n++) {
        std::vector<uint8_t> p(frames.begin(), frames.begin() + ptrdiff_t(frames.size() / 2));
        const int x0 = 37 * n % (W - 120), y0 = 23 * n % (H - 90);
        for (int y = 0; y < 90; y++) memcpy(&p[size_t((y0 + y) * W + x0) * 3], &frames[frames.size() / 2 + size_t(y * W) * 3], 360);
        for (size_t i = 0; i < p.size() / 4; i++) p[i] = uint8_t(std::min(255, p[i] + n % 4));    // a slow change
        if (n % 2) {                                    // through the scaler
            Picture q;
            q.y = p.data(), q.w = W, q.h = H, q.line = size_t(W) * 3, q.kind = Picture::RGB;
            a.picture(q);
        } else memcpy(a.input(), p.data(), p.size());
        if (n % 3 == 2) {                               // leaves tiles for later
            const auto found = a.detect(0.1f);
            memcpy(b.input(), a.seen(), p.size());
            const auto& all = b.detect(0.1f);
            const bool same = ::same(found, all);
            printf("run %2d: %zu objects, %zu in a full run, %s\n", n, found.size(), all.size(), same ? "the same" : "not the same");
            if (!same) wrong++;
            continue;
        }
        a.run();
        memcpy(b.input(), a.seen(), p.size());
        b.run();
        size_t bad = 0, values = 0;
        int first = -1;
        float most = 0;
        double sum = 0;
        for (size_t i = 0; i < a.ops().size(); i++) {
            const uint32_t t = a.ops()[i].out;
            if (a.deferred(i)) continue;
            const Map u = a.map(t), v = b.map(t);
            size_t here = 0;
            float range = 0, diff = 0;
            double total = 0;
            for (int q = 0; q < u.h * u.w; q++) for (int c = 0; c < u.c; c++) {
                const float d = u.bytes ? float(reinterpret_cast<int8_t*>(pixel(u, q))[c]) : float(pixel(u, q)[c]), e = v.bytes ? float(reinterpret_cast<int8_t*>(pixel(v, q))[c]) : float(pixel(v, q)[c]);
                here += d != e, diff = std::max(diff, std::fabs(d - e)), total += std::fabs(d - e), range = std::max(range, std::fabs(e));
            }
            if (here && first < 0) first = int(i);
            if (range > 0) most = std::max(most, diff / (u.bytes ? 255 : 2 * range) * 255), sum += total / (u.bytes ? 1. : 2. * range / 255);
            bad += here, values += size_t(u.h) * size_t(u.w) * size_t(u.c);
        }
        printf("run %2d: %4.1f %% of the picture changed, %4.1f %% of the work; %zu of %zu values differ, first in layer %d, by %.3f on average and at most %.2f of 255 steps of the range\n",
               n, 100 * a.share(), 100 * a.left(), bad, values, first, sum / double(values), most);
        wrong += kRounded ? sum / double(values) > 0.05 || most > 5 : bad, all += values;
    }
    puts(wrong ? "DIFFERENT" : "PASS");
    return wrong != 0;
}
