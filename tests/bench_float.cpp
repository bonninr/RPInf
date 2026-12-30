// Time of single convolutions with floats on one core: bench_float; tests/bench_float.py measures the same layers in ONNX Runtime.
#include <chrono>
#include <cstdio>
#include <random>

#include "layers.h"
using namespace rpy;

static f16* aligned(std::vector<f16>& v, size_t n) {
    v.assign(n + 64, 0);
    return reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
}

int main() {
    const FlushSubnormals zero;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-1, 1);
    printf("%-32s %9s %9s\n", "layer, SiLU behind it", "ms", "GMAC/s");
    for (auto [c, o, h, k, s, dw] : {std::tuple{64, 64, 80, 1, 1, false}, {128, 128, 40, 1, 1, false}, {256, 256, 20, 1, 1, false}, {64, 128, 80, 3, 2, false}, {32, 32, 80, 3, 1, false},
                                     {64, 64, 80, 3, 1, false}, {128, 128, 40, 3, 1, false}, {128, 128, 40, 3, 1, true}, {128, 128, 40, 5, 1, true}}) {
        const int out = (h + s - 1) / s, k2 = k * k;
        const bool wino = k == 3 && s == 1 && !dw;
        std::vector<f16> xv, yv, wv, bv, sv;
        const Map x{aligned(xv, size_t(h) * h * c), c, h, h, c}, y{aligned(yv, size_t(out) * out * o), o, out, out, o};
        const size_t weights = dw ? size_t(c) * (k2 + 1) : size_t(wino ? 36 : k2) * (c + 1) * o;
        f16 *const w = aligned(wv, weights), *const b = aligned(bv, size_t(o)), *const buf = aligned(sv, wino_scratch(c, false));
        for (int i = 0; i < h * h * c; i++) x.p[i] = f16(d(rng));
        for (size_t i = 0; i < weights; i++) w[i] = f16(d(rng) / 16);
        double best = 1e9;
        for (int r = 0; r < 40; r++) {
            const auto t = std::chrono::steady_clock::now();
            if (dw) depthwise(x, y, k, s, w, SILU, 0, out);
            else if (wino) conv_wino(x, y, w, b, nullptr, SILU, 0, out / 4, buf);
            else conv_direct(x, y, k, s, k / 2, w, SILU, 0, out * out);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        }
        char name[64];
        snprintf(name, sizeof name, "%s%dx%d s%d %d->%d %dx%d", dw ? "depthwise " : "", k, k, s, c, o, h, h);
        printf("%-32s %9.3f %9.1f\n", name, best * 1e3, double(out) * out * o * (dw ? 1 : c) * k2 / best / 1e9);
    }
}
