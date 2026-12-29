// Winograd against the direct convolution on random shapes. Every buffer lies next to an unmapped page: an access outside
// of it stops the test. Usage: test_wino [shapes] [seed]
#include <sys/mman.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "layers.h"
using namespace rpy;
static std::vector<std::pair<void*, size_t>> held;
static f16* guarded(size_t n, bool end, float fill) {
    const size_t page = 16384, body = (n * 2 + page - 1) / page * page;
    char* p = static_cast<char*>(mmap(nullptr, body + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    mprotect(p, page, PROT_NONE), mprotect(p + page + body, page, PROT_NONE);
    held.push_back({p, body + 2 * page});
    f16* a = reinterpret_cast<f16*>(end ? p + page + body - n * 2 : p + page);
    for (size_t i = 0; i < n; i++) a[i] = f16(fill);
    return a;
}
int main(int argc, char** argv) {
    const FlushSubnormals zero;
    const double A = 0.5625, B = 2.25, na = 1 / (2 * A * (A - B)), nb = 1 / (2 * B * (B - A));
    const double G[6][3] = {{1 / (A * B), 0, 0}, {na, 0.75 * na, A * na}, {na, -0.75 * na, A * na}, {nb, 1.5 * nb, B * nb}, {nb, -1.5 * nb, B * nb}, {0, 0, 64 / 27.}};
    std::mt19937 rng(argc > 2 ? atoi(argv[2]) : 1);
    auto pick = [&](int a, int b) { return a + int(rng() % unsigned(b - a + 1)); };
    std::uniform_real_distribution<float> d(-1, 1);
    int bad = 0; double most = 0;
    const int runs = argc > 1 ? atoi(argv[1]) : 300;
    for (int run = 0; run < runs; run++) {
        const bool end = rng() & 1, res = rng() & 1, ring = rng() & 1;
        const int kind = pick(NONE, RELU);
        const Act act(kind, kind == RELU && rng() % 2 ? f16(-0.4) : f16(0));
        const int c = pick(1, 48), o = pick(1, 48), h = pick(1, 26), w = pick(1, 90), K = round_up(c, 8), O = round_up(o, 8);
        const int xp = 8 * pick(0, 2), yp = 8 * pick(0, 2), pp = 8 * pick(0, 2), xs = K + xp, ys = O + yp, ps = O + pp, R = 16;
        const bool wrap = ring && h > R;
        // the padding after the last pixel is not mapped when the buffer ends at the page
        auto map = [&](int ch, int rows, int cs, int pad, float f) { return Map{guarded(size_t(rows) * w * cs - pad, end, f), ch, h, w, cs, rows < h ? rows : 0}; };
        Map x = map(c, h, xs, xp, 0), p = map(o, h, ps, pp, 0), y = map(o, h, ys, yp, 77), z = map(o, h, ys, yp, 77), xr = wrap ? map(c, R, xs, xp, 0) : x;
        for (int r = 0; r < h; r++) for (int i = 0; i < w; i++) {
            for (int k = 0; k < K; k++) x.row(r)[i * xs + k] = f16(d(rng));
            for (int k = 0; k < O; k++) p.row(r)[i * ps + k] = f16(d(rng));
        }
        f16 *wd = guarded(size_t(9 * K + 1) * O, end, 0), *ww = guarded(size_t(36) * K * O, end, 0), *b = guarded(size_t(O), end, 0), *buf = guarded(wino_scratch(c, false), end, NAN);
        std::vector<double> W(size_t(O) * K * 9);
        for (int q = 0; q < O; q++) for (int k = 0; k < K; k++) for (int t = 0; t < 9; t++) W[(size_t(q) * K + k) * 9 + t] = q < o && k < c ? double(f16(d(rng) / std::sqrt(9.f * float(c)))) : 0;
        for (int q = 0; q < o; q++) b[q] = f16(d(rng));
        f16 *e = wd, *f = ww;
        for (int g = 0, n; g < O; g += n) {
            n = O - g <= 8 ? 8 : 16;
            for (int q = 0; q < n; q++) *e++ = b[g + q];
            for (int t = 0; t < 9; t++) for (int k = 0; k < K; k++) for (int q = 0; q < n; q++) *e++ = f16(W[(size_t(g + q) * K + k) * 9 + t]);
            for (int t = 0; t < 36; t++) for (int k = 0; k < K; k++) for (int q = 0; q < n; q++) { double v = 0; for (int a = 0; a < 9; a++) v += G[t / 6][a / 3] * G[t % 6][a % 3] * W[(size_t(g + q) * K + k) * 9 + a]; *f++ = f16(v); }
        }
        conv_direct(x, z, 3, 1, 1, wd, act, 0, h * w);
        const int tr = (h + 3) / 4;
        for (int a = 0; a < tr;) {
            const int n = std::min(tr - a, pick(1, wrap ? 2 : 3));
            if (wrap) for (int r = std::max(0, 4 * a - 1); r < std::min(h, 4 * (a + n) + 1); r++) memcpy(xr.row(r), x.row(r), (size_t(w) * xs - size_t(xp)) * 2);
            std::vector<int> some[2];                       // now and then two lists of tiles instead of whole rows
            for (int t = 0; t < n * ((w + 3) / 4); t++) some[rng() % 3 == 0].push_back(t);
            if (rng() % 3) conv_wino(xr, y, ww, b, res ? &p : nullptr, act, a, a + n, buf);
            else for (auto& list : some) conv_wino(xr, y, ww, b, res ? &p : nullptr, act, a, a + n, buf, false, list.data(), int(list.size()));
            a += n;
        }
        // To an 8-bit map: exactly the rounded values of the fp16 one.
        const int bs = (O + yp) / 2;
        Map q8{guarded(size_t(h) * w * bs, end, 77), o, h, w, bs, 0, true};
        std::vector<float> inv(static_cast<size_t>(O)), z8(inv);
        for (int q = 0; q < o; q++) inv[size_t(q)] = float(f16(60 + 50 * d(rng))), z8[size_t(q)] = std::round(90 * d(rng));
        f16 *scales = guarded(size_t(2) * O, end, 0), *more = guarded(wino_bytes_scratch(c, q8, false), end, NAN), spare;
        memcpy(&spare, q8.p + size_t(h) * w * bs - 1, 2);
        pack_scales(inv.data(), z8.data(), o, scales);
        const int cut = pick(0, tr);
        for (auto [a, n] : {std::pair{0, cut}, {cut, tr}}) if (a < n && !wrap) conv_wino_bytes(x, q8, ww, b, res ? &p : nullptr, act, a, n, scales, more);
        int differ = 0;
        for (int i = 0; i < h * w && !wrap; i++) {
            const int8_t* got = reinterpret_cast<const int8_t*>(q8.p + size_t(i) * bs);
            for (int q = 0; q < 2 * bs; q++) {
                const double v = q < o ? std::clamp(std::nearbyint(double(y.p[size_t(i) * ys + q]) * double(inv[size_t(q)]) + double(z8[size_t(q)])), -128., 127.) : 0;
                differ += q < o ? got[q] != v : q >= O && got[q] != reinterpret_cast<const int8_t*>(&spare)[q & 1];
            }
        }
        double worst = 0; bool spill = false;
        for (int r = 0; r < h; r++) for (int i = 0; i < w; i++) {
            const f16* got = y.row(r) + i * ys;
            for (int q = 0; q < O; q++) {
                const double v = double(z.row(r)[i * ys + q]) + (res ? double(p.row(r)[i * ps + q]) : 0), er = std::fabs(v - double(got[q]));
                worst = std::max(worst, std::isnan(er) ? 1e9 : er);
            }
            if (r * w + i + 1 < h * w) for (int q = O; q < ys; q++) spill |= double(got[q]) != 77;
        }
        most = std::max(most, worst);
        if (worst > 0.03 || spill || differ) bad++, printf("FAIL c %d o %d %dx%d act %d res %d ring %d: %.4f %d, %d wrong in 8 bits\n", c, o, w, h, kind, res, wrap, worst, spill, differ);
        for (auto [q, n] : held) munmap(q, n);
        held.clear();
    }
    printf("%d of %d shapes bad, largest difference %.4f\n", bad, runs, most);
    return bad != 0;
}
