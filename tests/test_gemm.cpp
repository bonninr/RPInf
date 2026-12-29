// QPU gemm kernels against a scalar reference, in all three addressing modes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "gemm_gpu.h"
#include "kernels.h"
#include "neon.h"
#include "v3d.h"
using namespace rpy;

int main() {
    V3D g(64u << 20);
    int bad = 0;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-1, 1);
    struct Kernel { const char* name; Buf code; bool bias, silu; } ks[] = {
        {"gemm", g.program(qpu::gemm, std::size(qpu::gemm)), false, false},
        {"gemm_bias", g.program(qpu::gemm_bias, std::size(qpu::gemm_bias)), true, false},
        {"gemm_bias_silu", g.program(qpu::gemm_bias_silu, std::size(qpu::gemm_bias_silu)), true, true}};
    for (auto& k : ks)
        for (auto [K, panels, og, planar] : {std::tuple{2, 3, 1, true}, {64, 200, 4, true}, {64, 144, 4, false}, {288, 50, 4, false}}) {
            // planar: A[k][panel][32]; packed: A[panel][k][32]. Plain gemm uses separate weights per panel, as Winograd does.
            const int wsets = k.bias ? 1 : panels, per = K + (k.bias ? 1 : 0);
            Buf x = g.alloc(size_t(K) * panels * 64), w = g.alloc(size_t(wsets) * og * per * 32),
                y = g.alloc(size_t(og) * 16 * panels * 64), u = g.alloc(64);
            for (size_t i = 0; i < x.size / 2; i++) x.as<f16>()[i] = f16(d(rng));
            for (size_t i = 0; i < w.size / 2; i++) w.as<f16>()[i] = f16(d(rng));
            const uint32_t P = panels, UK = K;
            *u.as<GemmUniforms>() = {x.gpu, planar ? P * 64 : 64, planar ? 64 : UK * 64, w.gpu,
                                     k.bias ? 0u : uint32_t(og) * UK * 32, uint32_t(per) * 32, y.gpu, P * 64, 64, UK / 2};
            memset(y.cpu, 0xff, y.size);
            clean(x.cpu, x.size); clean(w.cpu, w.size); clean(u.cpu, 64); invalidate(y.cpu, y.size);
            double s = 1e9;
            for (int r = 0; r < 6; r++) {
                auto t = std::chrono::steady_clock::now();
                g.submit(k.code, u, P, og);
                g.wait();
                s = std::min(s, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
            }
            invalidate(y.cpu, y.size);
            double worst = 0;
            for (int o = 0; o < og * 16; o++)
                for (int p = 0; p < panels; p += panels > 8 ? 5 : 1)
                    for (int l = 0; l < 32; l++) {
                        const f16* wg = w.as<f16>() + (size_t(k.bias ? 0 : p) * og + o / 16) * per * 16 + o % 16;
                        float v = k.bias ? float(wg[size_t(K) * 16]) : 0;
                        for (int q = 0; q < K; q++)
                            v += float(wg[q * 16]) * float(x.as<f16>()[(planar ? size_t(q) * panels + p : size_t(p) * K + q) * 32 + l]);
                        if (k.silu) v = v / (1 + std::exp(-v));
                        const double e = std::fabs(v - float(y.as<f16>()[(size_t(o) * panels + p) * 32 + l]));
                        worst = std::max(worst, std::isnan(e) ? 1e9 : e);
                    }
            const bool ok = worst < 0.02;
            bad += !ok;
            printf("%s %-15s K %3d panels %3d groups %d %-6s %6.3f ms %6.2f GMAC/s  max err %.5f\n", ok ? "PASS" : "FAIL", k.name, K,
                   panels, og, planar ? "planar" : "packed", s * 1e3, double(K) * panels * 32 * og * 16 / s / 1e9, worst);
        }
    return bad != 0;
}
