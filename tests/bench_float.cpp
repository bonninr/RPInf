// Time of single convolutions with floats and with integers (16 bits; 8 on Arm without fp16, except Winograd) on one core: bench_float; tests/bench_float.py measures the same layers in ONNX Runtime.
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
    printf("%-32s %9s %9s %9s\n", "layer, SiLU behind it", "float ms", "integers", "faster");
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
        std::vector<f16> pv, qv;
        f16 *const pairs = aligned(pv, weights), *const store = aligned(qv, wino_scratch(c, true) + pairs_scratch(c, h, k, 12));
        for (int g = 0; g < o && !dw; g += 16) {
            auto weight = [](int q, int i) { return float((q * 31 + i * 17) % 64 - 32) / 512; };
            if (wino) for (int f = 0; f < 36; f++) pack_wino_dot(pairs + size_t(36) * (c / 2 + 1) * g + size_t(f) * (c / 2 + 1) * 16, 16, c, weight);
#ifdef __aarch64__
            else pack_bytes(pairs + 2 * c + size_t(g) * (2 + k2 * c / 4), 16, k2 * c, [&](int q, int i) { return weight(q, i) * 512; }, [](int) { return 0; }, [](int) { return 1e-4f; });
#else
            else pack_pairs(pairs + size_t(g) * (2 + k2 * c / 2), 16, k2 * c, weight, [](int) { return 0; });
#endif
        }
#ifdef __aarch64__
        const std::vector<float> inv(size_t(c), 100.f), offset(size_t(c), -3.f);
        if (!wino && !dw) pack_byte_scales(inv.data(), offset.data(), c, pairs);
#endif
#ifdef __aarch64__
        const auto integers = [](auto&&... a) { conv_bytes(a...); };
#else
        const auto integers = [](auto&&... a) { conv_pairs(a...); };
#endif
        double times[2] = {1e9, 1e9};
        for (int r = 0; r < 80; r++) {
            const bool two = r % 2;
            double& best = times[two];
            if (dw && two) continue;
            const auto t = std::chrono::steady_clock::now();
            if (dw) depthwise(x, y, k, s, w, SILU, 0, out);
            else if (wino) conv_wino(x, y, two ? pairs : w, b, nullptr, SILU, 0, out / 4, two ? store : buf, two);
            else for (int a = 0; a < out; a += 4) two ? integers(x, y, k, s, k / 2, pairs, SILU, a * out, (a + 4) * out, store) : conv_direct(x, y, k, s, k / 2, w, SILU, a * out, (a + 4) * out);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        }
        char name[64];
        snprintf(name, sizeof name, "%s%dx%d s%d %d->%d %dx%d", dw ? "depthwise " : "", k, k, s, c, o, h, h);
        printf("%-32s %9.3f", name, times[0] * 1e3);
        dw ? printf("\n") : printf(" %9.3f %8.2fx\n", times[1] * 1e3, times[0] / times[1]);
    }
}
