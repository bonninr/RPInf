// Time and quality of watch.h against a look at every whole picture, on clips with known boxes.
// Usage: bench_watch FULL.rpy SMALL.rpy|- CLIP TRUTH CONFIG,... [FRAMES]
// TRUTH has a line per object and frame: frame, object, class, visible part, x0 y0 x1 y1. CONFIG: "full", or a letter and the number of
// frames between looks at the whole picture: c changes tell where to look, and where they are too many
// the whole picture is examined; t parts take turns then; b the small network looks at everything then; s it always does; r only leaves out frames
// without changes, p only looks at parts, g predicts between looks without a small network. CONFIG "changes"
// measures the comparison of pictures alone.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "engine.h"
#include "video.h"
#include "watch.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;

struct True { int object; float visible; Box box; };
struct Score {
    int found[3] = {}, all[3] = {}, shown = 0, wrong = 0, switches = 0;
    struct Life { int hidden = 100, since = -1, id = 0; };
    std::map<int, Life> life;
    struct News { int object, frame, delay; bool found; };
    std::vector<News> news;         // frames from the moment at which half of an object can be seen until it is reported, or gone
    void frame(int f, const std::vector<True>& truth, const std::vector<Track>& out, float coarse, float w, float h) {
        std::vector<bool> used(out.size());
        std::map<int, bool> here;
        for (int pass = 0; pass < 2; pass++) for (auto& t : truth) {        // well visible ones first; hidden ones are neither missed nor wrong
            if ((t.visible >= 0.5f) != (pass == 0)) continue;
            int best = -1;
            float most = pass ? 0.3f : 0.5f;
            for (size_t i = 0; i < out.size(); i++) {
                Box b = out[i].box;
                b.x0 = std::clamp(b.x0, 0.f, w), b.x1 = std::clamp(b.x1, 0.f, w), b.y0 = std::clamp(b.y0, 0.f, h), b.y1 = std::clamp(b.y1, 0.f, h);
                if (const float o = overlap(b, t.box); !used[i] && o >= most) most = o, best = int(i);
            }
            if (best >= 0) used[size_t(best)] = true;
            if (pass) continue;
            const float size = std::sqrt((t.box.x1 - t.box.x0) * (t.box.y1 - t.box.y0)) / coarse;
            const int k = size < 32 ? 0 : size < 96 ? 1 : 2;
            all[k]++, found[k] += best >= 0;
            Life& l = life[t.object];
            here[t.object] = true;
            if (l.hidden >= 10 && f > 0) l.since = f;       // it comes in or appears again
            l.hidden = 0;
            if (best < 0) continue;
            if (l.since >= 0) news.push_back({t.object, l.since, f - l.since, true}), l.since = -1;
            if (l.id && l.id != out[size_t(best)].id) switches++;
            l.id = out[size_t(best)].id;
        }
        for (auto& [o, l] : life) if (!here.count(o) && ++l.hidden == 10 && l.since >= 0) news.push_back({o, l.since, f - 9 - l.since, false}), l.since = -1;
        for (size_t i = 0; i < out.size(); i++) shown++, wrong += !used[i];
    }
    void end(int f) { for (auto& [o, l] : life) if (l.since >= 0) news.push_back({o, l.since, f - std::min(l.hidden, 9) - l.since, false}); }
};

int main(int argc, char** argv) {
    if (argc < 6) return puts("usage: bench_watch FULL.rpy SMALL.rpy|- CLIP TRUTH CONFIG,... [FRAMES]"), 2;
    if (std::string(argv[5]) == "changes") {        // time of the comparison alone
        Video video(argv[3]);
        Changes c;
        Frame frame;
        double keep = 0, look = 0;
        int n = 0;
        for (; video.next(frame); n++) {
            const auto a = Clock::now();
            const auto r = c.look(frame.picture);
            const auto b = Clock::now();
            if (n % 5 == 0 || r == Changes::MOST) c.examined({0, 0, float(frame.picture.w), float(frame.picture.h), 0, 0}, {});
            const auto d = Clock::now();
            look += std::chrono::duration<double, std::milli>(b - a).count();
            c.keep(frame.picture);
            keep += std::chrono::duration<double, std::milli>(Clock::now() - d).count();
        }
        return printf("comparison %.3f ms, again only the means with the picture in the cache %.3f ms\n", look / n, keep / n), 0;
    }
    TrackerOptions to;
    Engine full(argv[1], 4, true, true);
    std::unique_ptr<Engine> small;
    if (std::string(argv[2]) != "-") small = std::make_unique<Engine>(argv[2], 4, true, true);
    struct Config { std::string name; std::unique_ptr<Watch> watch; std::unique_ptr<Tracker> tracker; Score score; std::vector<double> ms; int looks = 0; };
    std::vector<Config> configs;
    std::stringstream list(argv[5]);
    for (std::string n; std::getline(list, n, ',');) {
        Config c;
        c.name = n;
        if (n == "full") c.tracker = std::make_unique<Tracker>(to);
        else {
            WatchOptions o;
            o.every = std::stoi(n.substr(1)), o.track = to;
            o.by = n[0] == 's' ? WatchOptions::SMALL : WatchOptions::CHANGE;
            o.crowd = n[0] == 't' ? WatchOptions::TURNS : n[0] == 'b' ? WatchOptions::COARSE : WatchOptions::WHOLE;
            o.rest = n[0] != 'p', o.predict = n[0] == 'g';
            c.watch = std::make_unique<Watch>(finder(full, to.low), small && n[0] != 'r' && n[0] != 'g' ? finder(*small, to.low) : Finder{}, o);
        }
        configs.push_back(std::move(c));
    }
    std::vector<std::vector<True>> truth;
    std::ifstream in(argv[4]);
    for (std::string l; std::getline(in, l);) {
        size_t f;
        True t{};
        std::istringstream(l) >> f >> t.object >> t.box.cls >> t.visible >> t.box.x0 >> t.box.y0 >> t.box.x1 >> t.box.y1;
        if (truth.size() <= f) truth.resize(f + 1);
        truth[f].push_back(t);
    }
    Video video(argv[3]);
    const Finder look = finder(full, to.low);
    std::vector<Box> boxes;
    Frame frame;
    size_t f = 0;
    const size_t most = argc > 6 ? size_t(std::stoi(argv[6])) : 1u << 30;
    for (; f < most && video.next(frame); f++) {
        const Picture& p = frame.picture;
        const float coarse = std::max(float(p.w) / float(full.width()), float(p.h) / float(full.height()));
        if (truth.size() <= f) truth.resize(f + 1);
        for (size_t i = 0; i < configs.size(); i++) {       // each one is the first to touch the picture equally often
            Config& c = configs[(i + f) % configs.size()];
            const auto a = Clock::now();
            const std::vector<Track>* out;
            if (c.watch) out = &c.watch->next(p);
            else boxes.clear(), look.find(p, boxes), out = &c.tracker->update(boxes.data(), int(boxes.size()));
            c.ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count());
            if (c.watch) c.looks += c.watch->looks;
            c.score.frame(int(f), truth[f], *out, coarse, float(p.w), float(p.h));
        }
    }
    printf("%-6s %6s %6s %6s | %5s %5s %5s: %4s %4s %4s %4s %5s | %6s %6s %6s %6s %6s | %3s %5s %5s | new objects: object@frame=delay, - if never reported\n", "", "ms", "worst", "own", "none", "part", "full", "due", "lost", "move", "cost", "looks",
           "recall", "small", "medium", "large", "prec", "ids", "shown", "wrong");
    for (auto& c : configs) {
        double sum = 0;
        for (double t : c.ms) sum += t;
        std::sort(c.ms.begin(), c.ms.end());
        Score& s = c.score;
        s.end(int(f));
        auto rate = [](int a, int b) { return b ? 100. * a / b : 0.; };
        const int64_t none[3] = {0, 0, int64_t(f)}, nowhy[4] = {int64_t(f), 0, 0, 0};
        const int64_t *k = c.watch ? c.watch->count : none, *y = c.watch ? c.watch->why : nowhy;
        printf("%-6s %6.2f %6.2f %6.3f | %5d %5d %5d: %4d %4d %4d %4d %5d | %6.1f %6.1f %6.1f %6.1f %6.1f | %3d %5d %5d |", c.name.c_str(), sum / double(f), c.ms[c.ms.size() * 99 / 100], c.watch ? c.watch->own_ms / double(f) : 0.,
               int(k[0]), int(k[1]), int(k[2]), int(y[0]), int(y[1]), int(y[2]), int(y[3]), c.looks, rate(s.found[0] + s.found[1] + s.found[2], s.all[0] + s.all[1] + s.all[2]), rate(s.found[0], s.all[0]), rate(s.found[1], s.all[1]),
               rate(s.found[2], s.all[2]), rate(s.shown - s.wrong, s.shown), s.switches, s.shown, s.wrong);
        for (auto& n : s.news) printf(" %d@%d=%d%s", n.object, n.frame, n.delay, n.found ? "" : "-");
        printf(" # %d %d %d %d %d %d\n", s.found[0], s.all[0], s.found[1], s.all[1], s.found[2], s.all[2]);
    }
}
