// One core, one stripe of a layer at a time: time against the ideal of two vector instructions per cycle,
// with the maps cached (the same stripe again and again) and at full size.
#include <cstdio>
#include <vector>
#include "layers.h"
using namespace rpy;
static uint64_t ticks() { uint64_t t; asm volatile("isb\n mrs %0, cntvct_el0" : "=r"(t)); return t; }
static f16* mem(std::vector<f16>& v, size_t n) { v.assign(n + 64, f16(0.01)); return reinterpret_cast<f16*>((uintptr_t(v.data()) + 63) & ~uintptr_t(63)); }
int main() {
    for (const uint64_t t = ticks(); ticks() - t < 54000000 / 2;) {}  // let the clock reach its maximum
    struct L { const char* n; int c, o, w, k, s; } ls[] = {{"s2", 16, 32, 160, 3, 2}, {"s2", 64, 64, 80, 3, 2}, {"1x1", 32, 32, 160, 1, 1}, {"1x1", 48, 64, 160, 1, 1},
        {"1x1", 96, 128, 80, 1, 1}, {"1x1", 256, 128, 40, 1, 1}, {"wino", 16, 16, 160, 3, 1}, {"wino", 16, 16, 80, 3, 1}, {"wino", 24, 24, 40, 3, 1}, {"wino", 32, 32, 80, 3, 1}, {"wino", 80, 80, 80, 3, 1}, {"dw", 64, 64, 80, 3, 1}};
    for (auto& l : ls) {
        std::vector<f16> a, b, c, d;
        const int in = l.w * l.s, rows = l.w > 200 ? 16 : 8, pad = l.k / 2;
        const Map x{mem(a, size_t(in) * in * round_up(l.c, 8)), l.c, in, in, l.c}, y{mem(b, size_t(l.w) * l.w * l.o), l.o, l.w, l.w, l.o};
        const f16* w = mem(c, size_t(l.c) * l.o * 40 + 4096);
        const bool wino = l.n[0] == 'w', dw = l.n[0] == 'd';
        const double px = double(l.w) * rows, mul = dw ? 9 * l.c / 8 : wino ? 36.0 / 16 * l.c * l.o / 8 : double(l.k * l.k) * l.c * l.o / 8, act = 11.0 * l.o / 8;
        double t[2] = {1e18, 1e18};
        for (int full = 0; full < 2; full++)
            for (int r = 0; r < 5; r++) {
                const uint64_t s = ticks();
                int n = 0;
                for (int r0 = 0; r0 < l.w; r0 += rows, n++) {
                    const int q = full ? r0 : rows, e = q + rows;
                    if (dw) depthwise(x, y, 3, 1, w, SILU, q, e);
                    else if (wino) conv_wino(x, y, w, w, nullptr, true, q / 4, e / 4, scratch(wino_scratch(l.c, false)));
                    else conv_direct(x, y, l.k, l.s, pad, w, true, q * l.w, e * l.w);
                }
                t[full] = std::min(t[full], double(ticks() - s) / 54e6 * 2.4e9 / n / px);
            }
        printf("%-5s %3d>%3d @%3d  cycles per pixel: multiply %6.1f + SiLU %5.1f = %6.1f   cached %6.1f   full size %6.1f\n", l.n, l.c, l.o, l.w, mul / 2, act / 2, (mul + act) / 2, t[0], t[1]);
    }
}
