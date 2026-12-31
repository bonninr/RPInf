// What the fp16 and 8-bit arithmetic of the engine costs: the same frames through the engine and in fp32 (src/exact.h).
// Usage: precision model.rpy frames.rgb [-n frames] [-l lines] [-c threshold] [-e] [-r reference.rpy]; frames: 8-bit RGB in the size of the network
// Prints the layers with the largest errors, relative to the values that fp32 gives:
//   own     of this layer alone: fp32 gets the same inputs
//   total   with what it inherits from the layers before it. Where RF-DETR puts its best positions in another order this says nothing
// and with -e, which takes about as many fp32 runs as there are layers, what the own error of a layer alone does to the results at the end:
//   score, box (1 - overlap) and points (distance, as a part of the root of the area of the box), means over the objects that fp32 finds,
//   for networks that classify whole pictures the relative error of the logits. The table is sorted by the sum of these, else by the own error.
// Then the relative error of every output, and how many objects of fp32 the engine finds too: same class, overlap above 0.9.
// -r: another file of the same network for fp32. Files of transformer networks do not have the weights in fp32: name one of detr.py --wide here.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "engine.h"
#include "exact.h"
using namespace rpy;

struct Error {                          // of many values together
    double off = 0, all = 0;
    void add(const float* got, const float* want, size_t n) { for (size_t i = 0; i < n; i++) off += (double(got[i]) - double(want[i])) * (double(got[i]) - double(want[i])), all += double(want[i]) * double(want[i]); }
    double relative() const { return off == 0 ? 0 : std::sqrt(off / std::max(all, 1e-12)); }
};
struct Results {
    std::vector<Detection> found;
    std::vector<Point> points;          // so many per object
    std::vector<float> logits;          // of the whole picture
};
struct Difference {
    int objects = 0, matched = 0, extra = 0;
    double score = 0, higher = 0, box = 0, points = 0, pixels = 0;      // sums over the matched objects
    Error logits;
    double loss() const { return matched ? (score + box + points) / matched : logits.relative(); }
};

// The channels of a tensor of the engine, pixel by pixel. boxes: the last 8 are 4 numbers in fp32.
static std::vector<float> values(const Engine& e, uint32_t tensor, bool boxes) {
    const Map m = e.map(tensor);
    const std::vector<float>& s = e.scales(tensor);        // of the whole buffer
    const size_t c0 = e.first(tensor), plain = size_t(m.c) - (boxes ? 8 : 0);
    std::vector<float> v(size_t(m.h) * size_t(m.w) * size_t(m.c));
    for (int p = 0; p < m.h * m.w; p++) {
        const f16* const from = m.p + size_t(p) * size_t(m.cs);
        float* const to = &v[size_t(p) * size_t(m.c)];
        for (size_t c = 0; c < plain; c++) to[c] = m.bytes ? (float(reinterpret_cast<const int8_t*>(from)[c]) - s[s.size() / 2 + c0 + c]) / s[c0 + c] : float(from[c]);
        if (boxes) memcpy(to + plain, from + plain, 16);
    }
    return v;
}
static std::vector<float> values(const Exact& e, uint32_t tensor) {
    const Exact::View m = e.map(tensor);
    std::vector<float> v;
    for (int p = 0; p < m.h * m.w; p++) v.insert(v.end(), m.at(p), m.at(p) + m.c);
    return v;
}
static void store(const Exact& e, uint32_t tensor, const std::vector<float>& v) {
    const Exact::View m = e.map(tensor);
    for (int p = 0; p < m.h * m.w; p++) std::copy_n(&v[size_t(p) * size_t(m.c)], m.c, m.at(p));
}

static Results results(Engine& e, float threshold) {
    Results r;
    if (e.has(SCORES)) {
        e.classify();
        for (size_t i = 0; i < e.outputs(); i++) if (e.role(i) == SCORES) { const Map m = e.output(i); r.logits.assign(m.p, m.p + m.c); }
    } else {
        r.found = e.detect(threshold);
        if (e.points() && !r.found.empty()) r.points.assign(e.keypoints(0), e.keypoints(0) + r.found.size() * size_t(e.points()));
    }
    return r;
}
static void compare(const Results& got, const Results& want, float least, Difference& d) {
    d.logits.add(got.logits.data(), want.logits.data(), want.logits.size());
    std::vector<bool> used(got.found.size());
    const size_t n = want.found.empty() ? 0 : want.points.size() / want.found.size();
    for (size_t i = 0; i < want.found.size(); i++) {
        const Detection& w = want.found[i];
        size_t best = used.size();
        float most = least;
        for (size_t j = 0; j < used.size(); j++) if (const float o = overlap(got.found[j], w); !used[j] && got.found[j].cls == w.cls && o > most) best = j, most = o;
        d.objects++;
        if (best == used.size()) continue;
        used[best] = true, d.matched++;
        d.score += std::fabs(double(got.found[best].score - w.score)), d.higher += double(got.found[best].score - w.score), d.box += 1 - double(most);
        double far = 0, seen = 0;
        for (size_t k = 0; k < n; k++) {
            const Point &a = got.points[best * n + k], &b = want.points[i * n + k];
            if (b.score > 0.5f) far += std::hypot(double(a.x - b.x), double(a.y - b.y)), seen++;
        }
        if (seen > 0) d.pixels += far / seen, d.points += far / seen / std::sqrt(std::max(1., double((w.x1 - w.x0) * (w.y1 - w.y0))));
    }
    d.extra += int(std::count(used.begin(), used.end(), false));
}

int main(int argc, char** argv) {
    int most = 1 << 30, lines = 20;
    float threshold = 0.25f;
    bool effects = false;
    const char* reference = argc > 1 ? argv[1] : nullptr;
    const char* usage = "usage: precision model.rpy frames.rgb [-n frames] [-l lines] [-c threshold] [-e] [-r reference.rpy]\n";
    if (argc < 3) return fputs(usage, stderr), 2;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-e") effects = true;
        else if (i + 1 == argc) return fputs(usage, stderr), 2;
        else if (a == "-n") most = atoi(argv[++i]);
        else if (a == "-l") lines = atoi(argv[++i]);
        else if (a == "-c") threshold = float(atof(argv[++i]));
        else if (a == "-r") reference = argv[++i];
        else return fputs(usage, stderr), 2;
    }
    // The engine as it is used, one whose maps can be read, and one that only finds the objects in the outputs of fp32.
    Engine fast(argv[1], 4, true, true), plain(argv[1], 1, false), decoder(argv[1], 1);
    Exact exact(reference), follow(reference);              // follow: gets every result of the engine as the input of the next layers
    std::vector<size_t> layers;                             // of the engine, without those that are not in the file
    for (size_t i = 0; i < plain.ops().size(); i++) if (plain.ops()[i].type != KEYS && plain.ops()[i].type != PACK) layers.push_back(i);
    if (layers.size() != exact.ops().size()) return fprintf(stderr, "%s is another network\n", reference), 2;
    FILE* f = fopen(argv[2], "rb");
    if (!f) return fprintf(stderr, "cannot open %s\n", argv[2]), 2;

    const size_t n = layers.size(), bytes = size_t(plain.width()) * size_t(plain.height()) * 3;
    std::vector<Error> own(n), total(n), output(plain.outputs());
    std::vector<Difference> effect(n);
    Difference all;
    int frames = 0, same = 0;
    double ms = 0;
    for (; frames < most && fread(plain.input(), 1, bytes, f) == bytes; frames++) {
        for (uint8_t* to : {fast.input(), exact.input(), follow.input()}) memcpy(to, plain.input(), bytes);
        const auto t = std::chrono::steady_clock::now();
        exact.run();
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        decoder.take(exact);
        const Results want = results(decoder, threshold), got = results(fast, threshold);
        compare(got, want, 0.9f, all);
        auto best = [](const std::vector<float>& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
        same += best(got.logits) == best(want.logits);
        std::vector<std::vector<float>> clean;              // the maps of fp32, one per buffer
        if (effects) for (uint32_t b = 0; b < exact.buffers(); b++) clean.push_back(exact.buffer(b));

        follow.start();
        size_t j = 0;
        plain.run_serial([&](size_t i) {
            if (j == n || layers[j] != i) return;
            const Op& o = exact.ops()[j];
            const bool boxes = o.type == TOPK || o.type == MOVE || o.type == SIDES;
            const std::vector<float> y = values(plain, o.out, boxes), want_y = values(exact, o.out);
            follow.layer(j);
            std::vector<float> alone = values(follow, o.out);
            own[j].add(y.data(), alone.data(), y.size()), total[j].add(y.data(), want_y.data(), y.size());
            store(follow, o.out, y);
            if (effects) {
                bool any = false;
                for (size_t k = 0; k < y.size(); k++) alone[k] = want_y[k] + (y[k] - alone[k]), any |= alone[k] != want_y[k];
                if (any) {              // only what depends on this layer is computed again
                    std::vector<bool> changed(exact.buffers());
                    changed[exact.buffer_of(o.out)] = true;
                    store(exact, o.out, alone);
                    for (size_t k = j + 1; k < n; k++) {
                        const Op& q = exact.ops()[k];
                        bool reads = false;
                        for (uint32_t in : Exact::inputs(q)) reads |= changed[exact.buffer_of(in)];
                        if (reads) exact.layer(k), changed[exact.buffer_of(q.out)] = true;
                    }
                    decoder.take(exact);
                    for (uint32_t b = 0; b < exact.buffers(); b++) if (changed[b]) exact.buffer(b) = clean[b];
                }
                compare(any ? results(decoder, threshold) : want, want, 0.5f, effect[j]);
            }
            j++;
        });
        for (size_t i = 0; i < plain.outputs(); i++) {
            if (plain.role(i) == TILES) continue;
            const std::vector<float> y = values(plain, plain.output_tensor(i), plain.role(i) == QUERY_BOXES), w = values(exact, plain.output_tensor(i));
            output[i].add(y.data(), w.data(), y.size());
        }
    }
    if (!frames) return fprintf(stderr, "no frame of %zu bytes\n", bytes), 1;

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return effects ? effect[a].loss() > effect[b].loss() : own[a].relative() > own[b].relative(); });
    const char* names[] = {"conv", "add", "avgpool", "maxpool", "up", "copy", "depthwise", "attention", "shuffle", "halving", "mean", "tilepool", "maxpool2"};
    const char* tokens[] = {"patch", "windows", "unwindow", "norm", "linear", "feed", "attend", "topk", "move", "position", "sample", "constant", "gate", "sides", "quality"};
    printf("layer                                                  own      total%s\n", effects ? fast.has(SCORES) ? "     logits" : "      score        box     points  lost" : "");
    for (size_t i = 0; i < n && i < size_t(std::max(0, lines)); i++) {
        const size_t j = order[i];
        const Op& o = exact.ops()[j];
        const Exact::View x = exact.map(o.in0), y = exact.map(o.out);
        std::string kind = o.type < PATCH ? names[o.type] : tokens[o.type - PATCH];
        if (o.type == CONV || o.type == DWCONV) kind += " " + std::to_string(o.k) + "x" + std::to_string(o.k) + (o.s == 2 ? "/2" : "") + (o.type == CONV && o.extra == UPSAMPLED ? "+up" : "");
        printf("%3zu %-14s %4d>%-4d @%3dx%-3d %-14s  %.5f    %.5f", j, kind.c_str(), x.c, y.c, y.w, y.h, plain.arithmetic(layers[j]), own[j].relative(), total[j].relative());
        const Difference& d = effect[j];
        const double m = std::max(1, d.matched);
        if (effects && fast.has(SCORES)) printf("    %.5f", d.logits.relative());
        else if (effects) printf("    %.5f    %.5f    %.5f  %4d", d.score / m, d.box / m, d.points / m, d.objects - d.matched);
        puts("");
    }
    const char* roles[] = {"raw map", "class logits", "box distributions", "box distances", "mask coefficients", "mask prototypes", "objectness logits", "box centres", "points", "angles", "scores", "tiles", "boxes of queries"};
    for (size_t i = 0; i < plain.outputs(); i++) {
        const Exact::View y = exact.output(i);
        if (plain.role(i) != TILES) printf("output %zu, %s %dx%dx%d: relative error %.5f\n", i, roles[plain.role(i)], y.c, y.h, y.w, output[i].relative());
    }
    if (fast.has(SCORES)) printf("%d of %d pictures get the same best class\n", same, frames);
    else {
        const double m = std::max(1, all.matched);
        printf("%d objects in fp32, %d of them also in the engine, %d others there; score %.5f off (mean %+.5f), box overlap %.5f", all.objects, all.matched, all.extra, all.score / m, all.higher / m, 1 - all.box / m);
        if (fast.points()) printf(", points %.3f pixels off", all.pixels / m);
        puts("");
    }
    printf("%d frames, fp32 takes %.0f ms per frame on 4 cores\n", frames, ms / frames);
}
