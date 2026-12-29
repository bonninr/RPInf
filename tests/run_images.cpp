// Detects objects in images: reads frames of the size of the network, letterboxed, 8-bit RGB, from standard input and prints
// a line per detection: frame class score x0 y0 x1 y1, then what the network knows: the angle, the area of the mask (with -m), x y score
// of every point of a body. Networks for whole pictures: frame class score, five lines. The median time per frame goes to standard error.
// Usage: run_images model.rpy [-t threads] [-c threshold] [-i iou] [-n most] [-a] [-d] [-m] [-x]
// -a: compute class logits everywhere, without the predictor of the model
// -d: compute boxes and all that belongs to them at every position, -m: compute masks too, area in cells of the prototype map
// -x: compute the network in fp32 (src/exact.h), many times slower: the reference for the accuracy of the others
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>

#include "engine.h"
#include "exact.h"
using namespace rpy;

int main(int argc, char** argv) {
    int threads = 4, most = 300;
    float threshold = 0.25f, iou = 0.7f;
    bool all = false, dense = false, masks = false, exact = false;
    if (argc < 2) return fprintf(stderr, "usage: run_images model.rpy [-t threads] [-c threshold] [-i iou] [-n most] [-a] [-d] [-m] [-x]\n"), 2;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-a") all = true;
        else if (a == "-d") dense = true;
        else if (a == "-m") masks = true;
        else if (a == "-x") exact = true;
        else if (i + 1 == argc) return 2;
        else if (a == "-t") threads = atoi(argv[++i]);
        else if (a == "-c") threshold = float(atof(argv[++i]));
        else if (a == "-i") iou = float(atof(argv[++i]));
        else if (a == "-n") most = atoi(argv[++i]);
        else return 2;
    }
    Engine e(argv[1], threads, true, !dense && !exact);
    const auto x = exact ? std::make_unique<Exact>(argv[1], threads) : nullptr;
    e.gate = !all;
    const bool whole = e.has(SCORES), angles = e.has(ANGLES);
    const size_t bytes = size_t(e.width()) * e.height() * 3;
    std::vector<double> ms;
    size_t total = 0;
    for (int frame = 0; fread(e.input(), 1, bytes, stdin) == bytes; frame++) {
        std::vector<Mask> m;
        const auto t = std::chrono::steady_clock::now();
        if (x) memcpy(x->input(), e.input(), bytes), x->run(), e.take(*x);
        const auto classes = whole ? e.classify() : std::vector<Class>{};
        const auto found = whole ? std::vector<Detection>{} : e.detect(threshold, iou, most);
        for (size_t i = 0; masks && i < found.size(); i++) m.push_back(e.mask(i));
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        total += found.size();
        for (auto& c : classes) printf("%d %d %.5f\n", frame, c.cls, c.score);
        for (size_t i = 0; i < found.size(); i++) {
            const Detection& d = found[i];
            printf("%d %d %.5f %.2f %.2f %.2f %.2f", frame, d.cls, d.score, d.x0, d.y0, d.x1, d.y1);
            if (angles) printf(" %.4f", d.angle);
            if (masks) printf(" %.0f", double(std::count_if(m[i].v.begin(), m[i].v.end(), [](f16 v) { return v > 0; })));
            for (int k = 0; k < e.points(); k++) printf(" %.2f %.2f %.4f", e.keypoints(i)[k].x, e.keypoints(i)[k].y, e.keypoints(i)[k].score);
            puts("");
        }
    }
    if (ms.size() > 1) ms.erase(ms.begin());  // the first frame finds cold caches
    if (ms.empty()) return fprintf(stderr, "no frame of %zu bytes\n", bytes), 1;
    std::sort(ms.begin(), ms.end());
    fprintf(stderr, "%.1f detections per frame, time per frame: min %.2f  median %.2f  max %.2f ms\n", double(total) / double(ms.size() + 1), ms[0], ms[ms.size() / 2], ms.back());
}
