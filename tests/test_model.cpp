// Runs a model on a reference input and compares its raw outputs. Usage: test_model model.rpy ref.bin [threads] [-p | -l | -x file]
// -p: time by kind of layer, -l: by layer, -x: dump every layer for tools/check_layers.py
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#include "engine.h"
using namespace rpy;

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const bool dump = argc > 5 && !strcmp(argv[4], "-x");
    Engine e(argv[1], argc > 3 ? atoi(argv[3]) : 4, !dump);
    FILE* f = fopen(argv[2], "rb");
    if (!f) return 2;
    const size_t n = size_t(e.width()) * e.height();
    std::vector<float> in(3 * n);
    if (fread(in.data(), 4, in.size(), f) != in.size()) return 2;
    for (size_t i = 0; i < n; i++) for (size_t c = 0; c < 3; c++) e.input()[i * 3 + c] = uint8_t(std::lround(in[c * n + i] * 255));
    if (dump) {
        FILE* d = fopen(argv[5], "wb");
        e.run_serial([&](size_t i) {
            const Map y = e.map(e.ops()[i].out);
            if (e.ops()[i].type == KEYS || e.ops()[i].type == PACK) return;    // not a layer of the model file
            const std::vector<float>& s = e.scales(e.ops()[i].out);  // of the whole buffer
            const size_t c0 = e.first(e.ops()[i].out);
            for (int c = 0; c < y.c; c++)
                for (int p = 0; p < y.h * y.w; p++) {
                    const f16* v = y.p + size_t(p) * y.cs;
                    const f16 u = y.bytes ? f16((float(bytes(v)[c]) - s[s.size() / 2 + c0 + c]) / s[c0 + c]) : v[c];
                    fwrite(&u, 2, 1, d);
                }
        });
        return fclose(d);
    }
    auto outputs = [](const Engine& e) {
        std::vector<f16> v;
        for (size_t i = 0; i < e.outputs(); i++) {
            const Map y = e.output(i);
            if (e.role(i) != TILES) for (int p = 0; p < y.h * y.w; p++) v.insert(v.end(), y.p + size_t(p) * y.cs, y.p + size_t(p) * y.cs + y.c);
        }
        return v;
    };
    Engine plain(argv[1], 1, false);  // layer by layer, every map kept whole
    memcpy(plain.input(), e.input(), 3 * n);
    plain.run_serial();
    const std::vector<f16> serial = outputs(plain);
    int bad = 0, differ = 0;
    std::vector<double> ms;
    const int runs = getenv("RUNS") ? atoi(getenv("RUNS")) : 60;
    for (int i = 0; i < runs; i++) {
        const auto t = std::chrono::steady_clock::now();
        e.run();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        const auto v = outputs(e);
        differ += memcmp(v.data(), serial.data(), v.size() * 2) != 0;
    }
    bad += differ != 0;
    printf("%s %d of %zu parallel runs differ from the serial one (%zu stripes)\n", differ ? "FAIL" : "PASS", differ, ms.size(), e.tasks());
    for (size_t i = 0; i < e.outputs(); i++) {
        if (e.role(i) == TILES) continue;      // not computed by run()
        if (e.role(e.outputs() - 1) == QUERY_BOXES) break;     // small errors change the order of queries: tools/check_detr.py compares layer by layer
        const Map t = e.output(i);
        std::vector<float> r(size_t(t.c) * t.h * t.w);
        if (fread(r.data(), 4, r.size(), f) != r.size()) return 2;
        double se = 0, ss = 0, worst = 0, prob = 0;
        for (int c = 0; c < t.c; c++)
            for (int p = 0; p < t.h * t.w; p++) {
                double a = t.p[size_t(p) * t.cs + c], b = r[size_t(c) * t.h * t.w + p];
                if (std::isnan(a)) a = 1e9;
                se += (a - b) * (a - b); ss += b * b;
                worst = std::max(worst, std::fabs(a - b));
                if (e.role(i) == CLASSES) prob = std::max(prob, std::fabs(1 / (1 + std::exp(-a)) - 1 / (1 + std::exp(-b))));
            }
        const double rel = std::sqrt(se / ss);
        // Bounds for fp16 inference: ncnn's fp16 path measures up to 0.024 and 0.11 on the same data.
        const bool ok = rel < 0.03 && prob < 0.06;
        bad += !ok;
        printf("%s output %zu %dx%dx%d  relative rms %.5f  worst logit %.3f  worst class probability %.4f\n",
               ok ? "PASS" : "FAIL", i, t.c, t.h, t.w, rel, worst, prob);
    }
    fclose(f);
    std::sort(ms.begin(), ms.end());
    printf("%d x %d px: min %.2f  median %.2f  max %.2f ms\n", e.width(), e.height(), ms[0], ms[ms.size() / 2], ms.back());
    if (argc > 4) {
        constexpr int R = 15;
        e.profile = true;
        std::vector<double> sum(e.ops().size());
        double idle = 0;
        for (int r = 0; r < R; r++) {
            e.run();
            for (size_t i = 0; i < sum.size(); i++) sum[i] += e.op_ms[i] / R / double(e.idle_ms.size());
            for (double d : e.idle_ms) idle += d / R / double(e.idle_ms.size());
        }
        std::map<std::string, std::pair<double, double>> by;
        for (size_t i = 0; i < sum.size(); i++) {
            const Op& o = e.ops()[i];
            const Map x = e.map(o.in0), y = e.map(o.out);
            const char* name[] = {"conv", "add", "avgpool", "maxpool", "up", "copy", "depthwise", "attention", "shuffle", "halving", "mean", "tilepool", "maxpool2", "keys"};
            const char* tokens[] = {"patch", "windows", "unwindow", "norm", "linear", "feed", "attend", "topk", "move", "position", "sample", "constant", "gate", "sides", "quality", "pack"};
            std::string k = o.type < PATCH ? name[o.type] : tokens[o.type - PATCH];
            if (!o.type) k += std::to_string(o.k) + (o.s == 2 ? "s2" : "");
            const double mm = o.type ? 0 : double(x.c) * y.c * o.k * o.k * y.h * y.w / 1e6;
            for (auto& q : {k, k + " @" + std::to_string(y.w)}) by[q].first += sum[i], by[q].second += mm;
            if (!strcmp(argv[4], "-l")) printf("OP %zu %s %d>%d @%d %.4f ms %.1f MMAC\n", i, k.c_str(), x.c, y.c, y.w, sum[i], mm);
        }
        printf("  %-18s %7.2f ms\n", "idle", idle);
        for (auto& [k, v] : by) printf("  %-18s %7.2f ms  %7.0f MMAC  %6.1f GMAC/s\n", k.c_str(), v.first, v.second, v.second / v.first);
    }
    return bad != 0;
}
