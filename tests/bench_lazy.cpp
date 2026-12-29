// Time and quality of runs that compute only what changed (Engine::lazy), against full runs of the same process, on clips with known boxes.
// Usage: bench_lazy MODEL [-s] [-k] [-a] [-p] [-f FIRST] [-n FRAMES] [-e EPSILON,...] [-l LIMIT] CLIP TRUTH ...
// -k: also full runs that keep all maps; -a: without full runs in between; -p: time by kind of layer; -l: full run above this share of the picture instead of a measured limit;
// -s: stretch the pictures, so that no part of a square input rests. All frames are decoded and scaled before the first run.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>

#include "engine.h"
#include "video.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;

struct True { int object, cls; float visible, x0, y0, x1, y1; };
struct Score {
    int found = 0, all = 0, shown = 0, wrong = 0;
    std::map<int, int> since, delay;        // per object: the frame in which half of it can be seen first, frames until it is found
    void frame(int f, bool first, const std::vector<True>& truth, const std::vector<Detection>& out, const Letterbox& box) {
        std::vector<bool> used(out.size());
        for (int pass = 0; pass < 2; pass++) for (auto& t : truth) {    // hidden ones are neither missed nor wrong
            if ((t.visible >= 0.5f) != (pass == 0)) continue;
            int best = -1;
            float most = pass ? 0.3f : 0.5f;
            for (size_t i = 0; i < out.size(); i++) {
                const Detection b = box.back(out[i]);
                const float w = std::min(b.x1, t.x1) - std::max(b.x0, t.x0), h = std::min(b.y1, t.y1) - std::max(b.y0, t.y0);
                const float both = std::max(w, 0.f) * std::max(h, 0.f), o = both / ((b.x1 - b.x0) * (b.y1 - b.y0) + (t.x1 - t.x0) * (t.y1 - t.y0) - both);
                if (!used[i] && o >= most) most = o, best = int(i);
            }
            if (best >= 0) used[size_t(best)] = true;
            if (pass) continue;
            all++, found += best >= 0;
            if (!since.count(t.object)) since[t.object] = first ? -1 : f;
            if (best >= 0 && since[t.object] >= 0 && !delay.count(t.object)) delay[t.object] = f - since[t.object];
        }
        for (size_t i = 0; i < out.size(); i++) shown++, wrong += !used[i];
    }
    void print() const {
        printf(" recall %5.1f precision %5.1f new", all ? 100. * found / all : 0, shown ? 100. * (shown - wrong) / shown : 0);
        for (auto [o, f] : since) if (f >= 0) delay.count(o) ? printf(" %d", delay.at(o)) : printf(" -");
    }
};

int main(int argc, char** argv) {
    bool stretch = false, profile = false, kept = false, alone = false;
    float limit = -1;
    int first = 0, most = 100;
    std::vector<float> epsilon;
    std::vector<std::string> names;
    if (argc < 4) return puts("usage: bench_lazy MODEL [-s] [-p] [-f FIRST] [-n FRAMES] [-e EPSILON,...] CLIP TRUTH ..."), 2;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-s") stretch = true;
        else if (a == "-p") profile = true;
        else if (a == "-k") kept = true;
        else if (a == "-a") alone = true;
        else if (a == "-l") limit = float(atof(argv[++i]));
        else if (a == "-f") first = atoi(argv[++i]);
        else if (a == "-n") most = atoi(argv[++i]);
        else if (a == "-e") { std::stringstream s(argv[++i]); for (std::string v; std::getline(s, v, ',');) epsilon.push_back(float(atof(v.c_str()))); }
        else names.push_back(a);
    }
    struct Config { std::string name; std::unique_ptr<Engine> engine; Score score; std::vector<double> ms; bool lazy = false; double share = 0, left[6] = {}, idle = 0; int full = 0; std::vector<double> op = {}; double compare = 0; std::vector<double> tiles = {}; };
    std::vector<Config> configs;
    configs.push_back({"full", std::make_unique<Engine>(argv[1], 4, true, true), {}, {}});
    if (kept) configs.push_back({"kept", std::make_unique<Engine>(argv[1], 4, true, true, true), {}, {}});
    for (float e : epsilon) {
        char name[32];
        snprintf(name, sizeof name, "e%g", double(e));
        configs.push_back({name, std::make_unique<Engine>(argv[1], 4, true, true, true), {}, {}, true});
        Engine& l = *configs.back().engine;
        l.lazy(e);
        if (limit >= 0) l.adapt = false, l.limit_share(limit);
    }
    const int W = configs[0].engine->width(), H = configs[0].engine->height();
    const size_t bytes = size_t(W) * H * 3;
    for (size_t c = 0; c + 1 < names.size(); c += 2) {
        std::vector<std::vector<True>> truth;
        std::ifstream in(names[c + 1]);
        for (std::string l; std::getline(in, l);) {
            size_t f;
            True t{};
            std::istringstream(l) >> f >> t.object >> t.cls >> t.visible >> t.x0 >> t.y0 >> t.x1 >> t.y1;
            if (truth.size() <= f) truth.resize(f + 1);
            truth[f].push_back(t);
        }
        std::vector<uint8_t> frames;
        Input scale(W, H, stretch);
        {
            Video video(names[c]);
            Frame frame;
            Input::Scratch s;
            std::vector<int8_t> row(size_t(W) * 3 + 64);
            for (int f = 0; f < first + most && video.next(frame); f++) {
                if (f < first) continue;
                scale.set(frame.picture), scale.start(s);
                for (int r = 0; r < H; r++) {
                    scale.row(r, row.data(), s);
                    for (size_t i = 0; i < size_t(W) * 3; i++) frames.push_back(uint8_t(row[i] ^ 128));
                }
            }
        }
        const int n = int(frames.size() / bytes);
        if (truth.size() < size_t(first + n)) truth.resize(size_t(first + n));
        for (auto& k : configs) { k.score = {}, k.ms.clear(), k.share = k.idle = k.compare = k.full = 0, k.op.clear(), k.tiles.clear(); std::fill_n(k.left, 6, 0.); if (k.lazy) k.engine->lazy(epsilon[size_t(&k - &configs[configs.size() - epsilon.size()])]); }
        for (int f = 0; f < n; f++)
            for (size_t i = 0; i < configs.size(); i++) {
                Config& k = configs[(i + size_t(f)) % configs.size()];
                if (alone && !k.lazy) continue;
                memcpy(k.engine->input(), &frames[size_t(f) * bytes], bytes);
                k.engine->profile = profile;
                const auto a = Clock::now();
                const auto& found = k.engine->detect();
                k.ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count());
                k.score.frame(first + f, f == 0, truth[size_t(first + f)], found, scale.box());
                if (f == 0) { k.ms.pop_back(); continue; }          // the first run computes everything
                if (k.lazy) { k.share += k.engine->share(), k.full += k.engine->full(); for (int s = 0; s < 6; s++) k.left[s] += k.engine->share() > 0 ? k.engine->left(s ? 1 << s : 0) : 0; }
                if (profile && !(k.lazy && k.engine->share() == 0)) {
                    k.op.resize(k.engine->op_ms.size());
                    for (size_t q = 0; q < k.op.size(); q++) k.op[q] += k.engine->op_ms[q];
                    k.tiles.resize(k.op.size());
                    for (size_t q = 0; k.lazy && q < k.op.size(); q++) k.tiles[q] += k.engine->left_of(q);
                    for (double v : k.engine->idle_ms) k.idle += v;
                    k.compare += double(k.engine->compare_ticks.exchange(0)) / 54e3;
                }
            }
        printf("== %s, %d frames, %d x %d\n", names[c].c_str(), n, W, H);
        for (auto& k : configs) {
            if (k.ms.empty()) continue;
            double sum = 0;
            for (double t : k.ms) sum += t;
            std::sort(k.ms.begin(), k.ms.end());
            printf("%-5s mean %6.2f median %6.2f p99 %6.2f ms |", k.name.c_str(), sum / double(k.ms.size()), k.ms[k.ms.size() / 2], k.ms[k.ms.size() * 99 / 100]);
            k.score.print();
            puts("");
            const double runs = double(k.ms.size());
            if (k.lazy) {
                printf("      picture changed %4.1f %%, %d full runs, left %4.1f %%, by stride 2 4 8 16 32:", 100 * k.share / runs, k.full, 100 * k.left[0] / runs);
                for (int s = 1; s < 6; s++) printf(" %4.1f", 100 * k.left[s] / runs);
                puts("");
            }
            if (profile) {
                double kind[4] = {};
                for (size_t q = 0; q < k.op.size(); q++) { const Op& o = k.engine->ops()[q]; kind[o.type != CONV ? 3 : o.k == 1 ? 1 : o.s == 1 ? 0 : 2] += k.op[q] / runs; }
                for (size_t q = 0; k.lazy && getenv("LAYERS") && q < k.op.size(); q++) {
                    const Op& o = k.engine->ops()[q];
                    const Map x = k.engine->map(o.in0), y = k.engine->map(o.out);
                    const double was = configs[0].op[q] / double(configs[0].ms.size()), is = k.op[q] / runs, left = k.tiles[q] / runs;
                    if (was > 0) printf("LAYER %3zu type %u k %u s %u %3d -> %3d at %3d, %-14s extra %u: full %.3f lazy %.3f left %.3f price %.2f\n", q, o.type, o.k, o.s, x.c, y.c, y.h, k.engine->arithmetic(q), o.extra, was, is, left, left > 0 ? is / was / left : 0.);
                }
                printf("      core ms: 3x3 %.2f, 1x1 %.2f, strided %.2f, others %.2f, idle and scheduler %.2f; comparing and copying %.2f of them\n", kind[0], kind[1], kind[2], kind[3], k.idle / runs, k.compare / runs);
            }
        }
    }
}
