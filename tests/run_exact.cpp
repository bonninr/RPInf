// Runs a model in fp32 (src/exact.h) and writes its raw outputs, for comparisons with the original network. Builds on any computer:
//   c++ -std=c++20 -O3 -pthread -Isrc tests/run_exact.cpp src/exact.cpp src/model.cpp -o run_exact
// Usage: run_exact model.rpy frames.rgb out.f32 [threads]; the frames are 8-bit RGB in the size of the network. For each frame and output of the
// model, but not the scores of tiles, the file gets fp32 values [channels][height][width].
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "exact.h"
using namespace rpy;

int main(int argc, char** argv) {
    if (argc < 4) return fprintf(stderr, "usage: run_exact model.rpy frames.rgb out.f32 [threads]\n"), 2;
    Exact e(argv[1], argc > 4 ? atoi(argv[4]) : 4);
    FILE *f = fopen(argv[2], "rb"), *to = fopen(argv[3], "wb");
    if (!f || !to) return fprintf(stderr, "cannot open the files\n"), 2;
    const size_t bytes = size_t(e.width()) * size_t(e.height()) * 3;
    for (int frame = 0; fread(e.input(), 1, bytes, f) == bytes; frame++) {
        const auto t = std::chrono::steady_clock::now();
        e.run();
        printf("frame %d: %.0f ms\n", frame, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        for (size_t i = 0; i < e.outputs(); i++) {
            if (e.role(i) == TILES) continue;
            const Exact::View y = e.output(i);
            std::vector<float> v;
            for (int c = 0; c < y.c; c++) for (int p = 0; p < y.h * y.w; p++) v.push_back(y.at(p)[c]);
            if (fwrite(v.data(), 4, v.size(), to) != v.size()) return fprintf(stderr, "cannot write\n"), 2;
        }
    }
    fclose(f);
    return fclose(to) != 0;
}
