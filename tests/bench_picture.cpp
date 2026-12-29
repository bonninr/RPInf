// The way from a picture into the network on the board: bench_picture model.rpy [w h columns]. Checks that the merged path equals
// the same rows given through input(), then prints ms per frame: network alone, network with the picture, the rows alone on one core.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "engine.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const int w = argc > 2 ? atoi(argv[2]) : 1920, h = argc > 3 ? atoi(argv[3]) : 1080;
    const bool columns = argc > 4 ? atoi(argv[4]) : 1;
    Engine e(argv[1], 4, true, true);
    const size_t cols = size_t(w + 127) / 128, high = size_t(h + 15) / 16 * 16, line = columns ? 128 : size_t(w), column = columns ? 128 * high * 3 / 2 : 0;
    std::vector<std::vector<uint8_t>> frames(4);        // enough to leave the caches, as frames of a video do
    std::vector<Picture> p;
    for (auto& f : frames) {
        f.resize((columns ? cols * column : line * high * 3 / 2));
        for (size_t i = 0; i < f.size(); i++) f[i] = uint8_t(16 + (i * 7919 >> 7) % 220);
        p.push_back({f.data(), f.data() + line * high, w, h, line, column});
    }
    std::vector<int8_t> rgb(size_t(e.width()) * e.height() * 3);
    Input in(e.width(), e.height());
    Input::Scratch s;
    auto rows = [&](const Picture& q) { in.set(q), in.start(s); for (int r = 0; r < e.height(); r++) in.row(r, &rgb[size_t(r) * e.width() * 3], s); };
    auto median = [](auto&& f) {
        std::vector<double> t;
        for (int i = 0; i < 40; i++) { const auto a = Clock::now(); f(i); t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count()); }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    rows(p[0]);
    uint8_t* const to = e.input();
    for (size_t i = 0; i < rgb.size(); i++) to[i] = uint8_t(rgb[i] ^ -128);
    auto copy = [&] { std::vector<std::vector<f16>> v; for (size_t i = 0; i < e.outputs(); i++) { const Map m = e.output(i); if (m.p) v.emplace_back(m.p, m.p + size_t(m.h) * m.w * m.cs); } return v; };
    e.run();
    const auto a = copy();
    e.picture(p[0]), e.run();
    printf("merged path %s\n", a == copy() ? "PASS" : "FAIL");
    e.input();
    const double alone = median([&](int) { e.run(); }), merged = median([&](int i) { e.picture(p[size_t(i) % 4]), e.run(); }), one = median([&](int i) { rows(p[size_t(i) % 4]); });
    printf("network %.2f ms  with the picture %.2f ms  rows alone on one core %.2f ms\n", alone, merged, one);
}
