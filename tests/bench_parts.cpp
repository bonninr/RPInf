// Cycles of each inner loop alone, everything in L1.
#include <cstdio>
#include <functional>
#include "layers.h"
using namespace rpy;
static uint64_t ticks() { uint64_t t; asm volatile("isb\n mrs %0, cntvct_el0" : "=r"(t)); return t; }
static void time(const char* n, const std::function<void()>& f, double parts = 1) {
    double best = 1e18;
    for (int r = 0; r < 7; r++) { const uint64_t t = ticks(); for (int i = 0; i < 20000; i++) f(); best = std::min(best, double(ticks() - t) / 54e6 * 2.4e9 / 20000); }
    printf("%-44s %7.1f cycles\n", n, best / parts);
}
int main() {
    for (const uint64_t t = ticks(); ticks() - t < 54000000 / 2;) {}  // let the clock reach its maximum
    alignas(64) static f16 A[1 << 14], X[1 << 14], w[1 << 12], Xm[37 * 10 * 80], wm[36 * 82 * 16], Ym[36 * 160];
    for (auto& a : A) a = f16(0.3);
    for (auto& a : w) a = f16(0.01);
    for (auto& a : Xm) a = f16(0.3);
    for (auto& a : wm) a = f16(0.01);
    static const f16 *P[81]; static const f16* R[72];
    for (int i = 0; i < 36; i++) P[i] = A + i * 16;
    for (int i = 0; i < 72; i++) R[i] = A + i * 16;
    const Map m{A, 16, 20, 20, 16};
    for (int v : {1, 2, 4})
        for (int t : {1, 8}) {
            const size_t K = size_t(v) * 8;
            WinoIn in{{}, K * 2, size_t(v), size_t(t) * K * 2, size_t(t), K * 2, X + 12288, 192};
            for (int i = 0; i < 6; i++) in.rows[i] = A + size_t(i) * 34 * K;
            printf("%d vectors, %d tiles, per vector and tile: ", v, t);
            time("winograd in (94)", [&] { rpy_wino_in(&in, X); }, t * v);
        }
    for (int v : {1, 2})
        for (auto [name, f] : {std::pair{"winograd out (74)", &rpy_wino_out}, {"winograd out + SiLU (141)", &rpy_wino_out_silu}}) {
            const size_t n = size_t(v) * 8;
            const WinoOut out{n * 8 * 2, X + 8192, n * 32 * 2, n * 2, nullptr, 0, 0, size_t(v), 8};
            printf("%d vectors, 8 tiles, per vector and tile: ", v);
            time(name, [&] { f(A, &out, w, 0); }, v * 8);
        }
    for (int T : {10, 7, 5}) {
        char n[64];
        snprintf(n, sizeof n, "winograd multiply %d x 16, K 16 (%d)", T, T * 16 * 36);
        time(n, [&] { rpy_wino_mul_table[0][T - 1](Xm, wm, Ym, 32, size_t(T) * 32, 36); });
    }
    alignas(64) static int8_t Q[36 * 10 * 80];
    static f16 sc[40];
    for (int K : {32, 80}) {
        char n[64];
        time("winograd quantize, 10 tiles, per vector and tile (81)", [&] { rpy_wino_quantize(Xm, Q, size_t(10 * K / 8), 5, sc); }, K * 10 / 8 * 5 / 36.);
        snprintf(n, sizeof n, "winograd 8-bit multiply 5 x 16, K %d (%d)", K, 36 * 5 * (K / 2 + 6));
        time(n, [&] { rpy_wino_dot_table[0][4](Q, wm, Ym, size_t(K), size_t(K) * 5, 36, sc, 160); });
    }
    time("36 pointers", [&] { neighbours(m, 6, 3, 3, P, 1); asm volatile("" ::: "memory"); });
    const Map wide{A, 8, 6, 40, 8};
    time("winograd in with pointers, 1 vector, 8 tiles, per tile", [&] { wino_inputs(wide, 0, 1, 8, true, X, 64, X + 12288); }, 8);
    for (int i = 0; i < 36; i++) P[i] = A + i * 16;
    time("1x1 kernel 8 x 16, K 32 + SiLU (256 + 88)", [&] { gemm_fn(1, false, 8)(R, 1, 4, w, X, 64, 0); });
    const size_t st[3] = {32, 32, 32};
    time("depthwise + SiLU, 80 pixels", [&] { rpy_dw3s1_silu(R, w, X, 32, 32, 80, st, 0); });
    time("depthwise, 80 pixels", [&] { rpy_dw3s1(R, w, X, 32, 32, 80, st, 0); });
}
