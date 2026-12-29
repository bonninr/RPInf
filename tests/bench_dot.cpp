// The 8-bit convolutions on one core: cycles per output pixel against the ideal of two vector instructions per cycle.
#include <cstdio>
#include <vector>
#include "layers.h"
using namespace rpy;
static uint64_t ticks() { uint64_t t; asm volatile("isb\n mrs %0, cntvct_el0" : "=r"(t)); return t; }
static f16* mem(std::vector<f16>& v, size_t n) { v.assign(n + 64, f16(0.01)); return reinterpret_cast<f16*>((uintptr_t(v.data()) + 63) & ~uintptr_t(63)); }
int main() {
    for (const uint64_t t = ticks(); ticks() - t < 54000000 / 2;) {}  // let the clock reach its maximum
    std::vector<f16> a, b, c, d;
    struct L { char kind; int c, o, w, u; } ls[] = {{'i', 3, 16, 320, 0}, {'s', 16, 32, 160, 0}, {'s', 32, 32, 80, 0}, {'s', 64, 64, 40, 0}, {'s', 128, 128, 20, 0}, {'1', 16, 16, 160, 0}, {'1', 32, 32, 160, 0}, {'1', 48, 64, 80, 0},
        {'1', 64, 64, 80, 0}, {'1', 128, 64, 80, 0}, {'1', 192, 96, 40, 0}, {'1', 256, 128, 40, 0}, {'1', 384, 256, 20, 0}, {'u', 128, 128, 40, 256}, {'u', 128, 64, 80, 128}, {'3', 16, 16, 80, 0}, {'3', 24, 24, 40, 0}};
    for (auto& l : ls) {
        const int s = l.kind == 'i' || l.kind == 's' ? 2 : 1, in = l.w * s, rows = l.w > 200 ? 8 : l.w > 25 ? 4 : 2, kk = l.kind == '1' || l.kind == 'u' ? 1 : 9;
        const Map x{mem(a, size_t(in) * in * l.c), l.c, in, in, l.c}, u{mem(b, size_t(in) * in * l.u / 4), l.u, in / 2, in / 2, l.u}, y{mem(c, size_t(l.w) * l.w * l.o), l.o, l.w, l.w, l.o};
        const f16* w = mem(d, size_t(l.c + l.u + 16) * (l.o + 4) * kk + 4096);
        f16* buf = scratch(400000);
        const double px = double(l.w) * rows, mul = l.kind == 'i' ? 36.0 / 4 * l.o / 4 : double(kk) * l.c * l.o / 16 + l.u * l.o / 64.0, act = 17.0 * l.o / 8, qu = l.kind == 'i' ? 0 : 3.0 * (l.c * s * s + l.u / 4.0) / 8;
        double t[2] = {1e18, 1e18};
        for (int full = 0; full < 2; full++)
            for (int r = 0; r < 5; r++) {
                const uint64_t s0 = ticks();
                int n = 0;
                for (int r0 = 0; r0 + rows <= l.w; r0 += rows, n++) {
                    const int q = full ? r0 : rows, e = q + rows;
                    if (l.kind == 'i') conv_dot_rgb(RgbRows{reinterpret_cast<const uint8_t*>(x.p), in}, in, in, y, 3, 2, w, SILU, q, e, buf);
                    else if (l.kind == '1') conv_dot1(x, y, w, true, q * l.w, e * l.w, buf);
                    else if (l.kind == 'u') conv_dot_upsample(x, u, y, w, true, q, e, buf);
                    else conv_dot3(x, y, s, w, true, q, e, buf);
                }
                t[full] = std::min(t[full], double(ticks() - s0) / 54e6 * 2.4e9 / n / px);
            }
        printf("%c %3d>%3d @%3d  cycles per pixel: multiply %6.1f + output %5.1f + quantize %4.1f = %6.1f   cached %6.1f   full size %6.1f\n", l.kind, l.c + l.u, l.o, l.w, mul / 2, act / 2, qu / 2, (mul + act + qu) / 2, t[0], t[1]);
    }
}
