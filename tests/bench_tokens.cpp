// Time of one transformer block outside the engine, layer after layer, each in stripes on a thread pool: norm, queries, keys and values,
// attention within windows or over all tokens, output, and the feed-forward layer. Usage: bench_tokens [threads]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>

#include "engine.h"
#include "tokens.h"
using namespace rpy;

static std::mt19937 rng(1);
static f16* memory(size_t n) {
    auto* v = new std::vector<f16>(n + 64);         // kept until the end
    f16* p = reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v->data()) + 63) & ~uintptr_t(63));
    std::normal_distribution<float> d(0, 1);
    for (size_t i = 0; i < std::min<size_t>(n, 4096); i++) p[i] = f16(d(rng));
    for (size_t i = 4096; i < n; i++) p[i] = p[i % 4093];
    return p;
}
static Product product(int k, int n, bool dot) {
    Product p{k, n, dot, nullptr};
    f16* w = memory(p.size());
    p.w = w;
    if (!dot) { for (size_t i = 0; i < p.size(); i++) w[i] = f16(w[i] / 32); return p; }
    const std::vector<float> inv(size_t(k), 32.f), zero(size_t(k), 0.f);
    const std::vector<int> z(size_t(k), 0);
    pack_scales(inv.data(), zero.data(), k, w);
    const DotOutput out[16] = {};
    std::uniform_int_distribution<int> d(-20, 20);
    dot_groups(k, round_up(n, 8), reinterpret_cast<const char*>(w + 2 * k), [&](int, bool eight, const char* g) {
        pack_group(const_cast<char*>(g), eight ? 8 : 16, k, true, out, z.data(), [&](int, int) { return d(rng); }); });
    return p;
}

int main(int argc, char** argv) {
    constexpr int C = 384, H = 6, W = 145, N = 4 * W;
    Pool pool(argc > 1 ? atoi(argv[1]) : 4);
    auto map = [](int c, int h) { return Map{memory(size_t(c) * h), c, h, 1, c}; };
    const Map x = map(C, N), qkv = map(3 * C, N), y = map(C, N), z = map(C, N);
    auto part = [](Map m, int c) { m.p += c, m.c = C; return m; };
    const f16 *n1 = memory(norm_size(C)), *n2 = memory(norm_size(C)), *scale = memory(C);
    for (int dot = 0; dot < 2; dot++) {
        const Linear in{product(C, 3 * C, dot), n1, nullptr, NONE}, out{product(C, C, dot), nullptr, scale, NONE};
        const Feed ff{product(C, 4 * C, dot), product(4 * C, C, dot), n2, scale, GELU};
        for (int n : {W, N}) {
            const Map packed = map(packed_size(n, C / H, C / H), H * N / n);
            std::vector<std::pair<int, int>> stripes;           // of about 48 tokens, none across two windows
            for (int w = 0; w < N; w += W) for (int i = 0; i < 3; i++) stripes.push_back({w + 48 * i, i == 2 ? w + W : w + 48 * i + 48});
            auto rows = [&](auto&& f) { pool.run(int(stripes.size()), [&](int i) { const FlushSubnormals zero; f(stripes[size_t(i)].first, stripes[size_t(i)].second); }); };
            const char* names[] = {"qkv", "pack", "attention", "output", "feed-forward", "block"};
            std::vector<double> ms[6];
            for (int r = 0; r < 60; r++) {
                auto t = std::chrono::steady_clock::now();
                const auto start = t;
                int step = 0;
                auto lap = [&](auto from) { const auto now = std::chrono::steady_clock::now(); ms[step++].push_back(std::chrono::duration<double, std::milli>(now - from).count()); t = std::chrono::steady_clock::now(); };
                rows([&](int a, int b) { linear(x, nullptr, nullptr, qkv, in, a, b, scratch(linear_scratch(in))); });
                lap(t);
                pool.run(packed.h, [&](int i) { pack_head(part(qkv, C), part(qkv, 2 * C), packed.row(i), i / H * n, n, C / H, C / H, i % H, 0.125f); });
                lap(t);
                rows([&](int a, int b) { attend(part(qkv, 0), packed, y, H, n, a, b, scratch(attend_scratch(n))); });
                lap(t);
                rows([&](int a, int b) { linear(y, nullptr, &x, z, out, a, b, scratch(linear_scratch(out))); });
                lap(t);
                rows([&](int a, int b) { feed(z, y, ff, a, b, scratch(feed_scratch(ff))); });
                lap(t);
                lap(start);
            }
            printf("%s, %s:", dot ? "8 bits" : "fp16  ", n == W ? "4 windows " : "all tokens");
            for (int i = 0; i < 6; i++) std::sort(ms[i].begin(), ms[i].end()), printf("  %s %.2f", names[i], ms[i][ms[i].size() / 2]);
            printf(" ms, best %.2f\n", ms[5][0]);
        }
    }
}
