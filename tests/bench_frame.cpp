// Time from a BGR picture of any size to objects in its pixels, to compare with the Python package.
// Usage: bench_frame model.rpy picture.bgr WIDTH HEIGHT [rounds] [threshold]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "engine.h"
using namespace rpy;

int main(int argc, char** argv) {
    if (argc < 5) return fprintf(stderr, "usage: bench_frame model.rpy picture.bgr WIDTH HEIGHT [rounds] [threshold]\n"), 2;
    const int w = atoi(argv[3]), h = atoi(argv[4]), rounds = argc > 5 ? atoi(argv[5]) : 200;
    const float threshold = argc > 6 ? float(atof(argv[6])) : 0.25f;
    std::vector<uint8_t> bgr(size_t(w) * h * 3);
    FILE* f = fopen(argv[2], "rb");
    if (!f || fread(bgr.data(), 1, bgr.size(), f) != bgr.size()) return fprintf(stderr, "cannot read %s\n", argv[2]), 1;
    fclose(f);
    Engine e(argv[1], 4, true, true);
    std::vector<double> ms;
    std::vector<Detection> found;
    for (int i = 0; i < rounds; i++) {
        const auto t = std::chrono::steady_clock::now();
        const Letterbox at = e.picture({bgr.data(), nullptr, w, h, size_t(w) * 3, 0, false, true, Picture::BGR});
        found.clear();
        for (auto& d : e.detect(threshold)) found.push_back(at.back(d));
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    std::sort(ms.begin(), ms.end());
    printf("C++: %zu objects, median %.3f ms, min %.3f ms\n", found.size(), ms[ms.size() / 2], ms[0]);
}
