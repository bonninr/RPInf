#include <cstdio>
#include "layers.h"
using namespace rpy;
static uint64_t ticks() { uint64_t t; asm volatile("isb\n mrs %0, cntvct_el0" : "=r"(t)); return t; }
template <class F> double cycles(int blocks, F&& f) {
    double best = 1e18;
    for (int r = 0; r < 7; r++) { const uint64_t t = ticks(); for (int i = 0; i < 4000; i++) f(); best = std::min(best, double(ticks() - t) / 54e6 * 2.4e9 / 4000 / blocks); }
    return best;
}
int main() {
    for (const uint64_t t = ticks(); ticks() - t < 54000000 / 2;) {}
    const FlushSubnormals zero;
    alignas(64) static int8_t q[1 << 15], w[1 << 15];
    alignas(64) static f16 out[1 << 15], x[1 << 14];
    alignas(64) static int32_t sums[1 << 12];
    for (auto& a : x) a = f16(0.3);
    const char* names[] = {"sums", "high", "high, low", "from sums, high", "from sums, high, low", "rgb, high", "rgb, high, low"};
    const int stores[] = {8, 8, 16, 8, 16, 8, 16};
    for (int kind = 0; kind < 7; kind++)
        for (int units : {0, 1, 2, 4, 8, 16}) {
            if (kind > 4 && units) continue;
            const DotShape s{kind > 4 ? 3u : 1u, size_t(units), size_t(units * 8), 64, 64};
            const int8_t* run[3] = {q, q + 1000, q + 2000};
            const double c = cycles(10, [&] { rpy_dot_table[kind * 2][3](run, &s, w, out, 10, sums); }), mul = kind > 4 ? 72 : units * 16;
            printf("%-20s K %3d: per block of 4 x 16 %6.1f cycles, ideal %5.1f + %d, over %5.1f\n", names[kind], units * 8, c, mul, stores[kind], c - mul - stores[kind]);
        }
    const char* to[] = {"fp16", "SiLU", "SiLU, 8 bits"};
    for (int k = 0; k < 3; k++)
        for (int low = 0; low < 2; low++)
            for (int eight = 0; eight < 2; eight++) {
                const f16* h = reinterpret_cast<const f16*>(out);
                printf("%-13s low %d: per block of 4 x %2d %6.1f cycles\n", to[k], low, eight ? 8 : 16, cycles(20, [&] { rpy_dot_finish_table[k == 2 ? 3 - low : k][eight](h, x, out + 8192, 64, 20, 0); }));
            }
    for (int v : {1, 2, 3, 4, 8, 16}) printf("quantize %3d channels: %.2f cycles per vector\n", v * 8, cycles(40 * v, [&] { rpy_quantize(x, q, 40, size_t(v), 0, x + 8192); }));
}
