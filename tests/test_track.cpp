// Assignment against all permutations; the tracker on made-up scenes with known truth. test_track [file]: also writes the
// scenes and our tracks, for the comparison with the reference implementation. test_track - part parts: a share of the work.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>

#include "track.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;

static double brute(const std::vector<float>& c, int n, int m, float limit, int row, std::vector<char>& used) {
    if (row == n) return 0;
    double best = brute(c, n, m, limit, row + 1, used);
    for (int j = 0; j < m; j++) if (!used[size_t(j)] && c[size_t(row * m + j)] < limit) {
        used[size_t(j)] = 1;
        best = std::min(best, c[size_t(row * m + j)] - limit + brute(c, n, m, limit, row + 1, used));
        used[size_t(j)] = 0;
    }
    return best;
}

struct Frame { std::vector<Box> truth, found; std::vector<int> ids; };
// Objects on smooth random paths; detections with noise, low scores where something else covers them, gaps, false alarms.
static std::vector<Frame> scene(int objects, int frames, unsigned seed, double miss, double false_alarms) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> z;
    struct Object { double x, y, vx, vy, w, h, s; };
    std::vector<Object> o;
    for (int i = 0; i < objects; i++) { const double h = 40 * std::pow(6, u(g)); o.push_back({u(g) * 1920, u(g) * 1080, z(g) * 4, z(g) * 2, h * (.35 + .3 * u(g)), h, .55 + .35 * u(g)}); }
    std::vector<Frame> f(static_cast<size_t>(frames));
    for (auto& r : f) {
        for (auto& a : o) {
            a.vx += z(g) * .25, a.vy += z(g) * .12, a.vx *= .995, a.vy *= .995, a.x += a.vx, a.y += a.vy;
            if (a.x < 0 || a.x > 1920) a.vx = -a.vx, a.x = std::clamp(a.x, 0., 1920.);
            if (a.y < 0 || a.y > 1080) a.vy = -a.vy, a.y = std::clamp(a.y, 0., 1080.);
        }
        for (size_t i = 0; i < o.size(); i++) {
            const auto& a = o[i];
            const Box t{float(a.x - a.w / 2), float(a.y - a.h / 2), float(a.x + a.w / 2), float(a.y + a.h / 2), 1, 0};
            r.truth.push_back(t), r.ids.push_back(int(i));
            double hidden = 0;      // by objects nearer to the camera: those whose lower edge is lower
            for (auto& b : o) if (&b != &a && b.y + b.h / 2 > a.y + a.h / 2) {
                const double w = std::min(a.x + a.w / 2, b.x + b.w / 2) - std::max(a.x - a.w / 2, b.x - b.w / 2), h = std::min(a.y + a.h / 2, b.y + b.h / 2) - std::max(a.y - a.h / 2, b.y - b.h / 2);
                if (w > 0 && h > 0) hidden = std::max(hidden, w * h / (a.w * a.h));
            }
            if (hidden > .7 || u(g) < miss) continue;
            const double n = .03 + .05 * hidden, s = std::clamp(a.s * (1 - .8 * hidden) + z(g) * .07, .02, .98);
            if (s < .1) continue;
            const double w = a.w * (1 + z(g) * n), h = a.h * (1 + z(g) * n), x = a.x + z(g) * n * a.w, y = a.y + z(g) * n * a.h;
            r.found.push_back({float(x - w / 2), float(y - h / 2), float(x + w / 2), float(y + h / 2), float(s), 0});
        }
        for (int k = std::poisson_distribution<int>(false_alarms)(g); k > 0; k--) { const double x = u(g) * 1920, y = u(g) * 1080, h = 40 + 150 * u(g); r.found.push_back({float(x), float(y), float(x + h / 2), float(y + h), float(.1 + .6 * u(g) * u(g)), 0}); }
        std::shuffle(r.found.begin(), r.found.end(), g);
    }
    return f;
}

struct Score { int truth = 0, missed = 0, wrong = 0, switches = 0; double idf1 = 0, us = 0, most = 0; size_t ids = 0; };
static Score run(const std::vector<Frame>& f, const TrackerOptions& o, int step = 1, FILE* file = nullptr) {
    Tracker t(o);
    Assignment a;
    Score r;
    std::map<int, int> last;
    std::map<std::pair<int, int>, int> both;
    std::map<int, int> total;
    int outputs = 0;
    std::vector<float> c;
    for (size_t k = 0; k < f.size(); k += size_t(step)) {
        const auto start = Clock::now();
        const auto& v = t.update(f[k].found.data(), int(f[k].found.size()), float(step));
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        r.us += us * step / double(f.size()), r.most = std::max(r.most, us);
        if (file) for (auto& q : v) fprintf(file, "o %zu %d %.2f %.2f %.2f %.2f\n", k, q.id, q.box.x0, q.box.y0, q.box.x1, q.box.y1);
        const int n = int(f[k].truth.size()), m = int(v.size());
        c.assign(size_t(n * m), 1);
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) {
            c[size_t(i * m + j)] = 1 - overlap(f[k].truth[size_t(i)], v[size_t(j)].box);
            if (last.count(i) && last[i] == v[size_t(j)].id && c[size_t(i * m + j)] < .5) c[size_t(i * m + j)] -= 1;   // an existing pair goes on if it can
        }
        const auto to = a.solve(c, n, m, .5f);
        r.truth += n, outputs += m;
        int hit = 0;
        for (int i = 0; i < n; i++) if (to[size_t(i)] >= 0) {
            const int id = v[size_t(to[size_t(i)])].id;
            hit++, both[{i, id}]++, r.switches += last.count(i) && last[i] != id, last[i] = id;
        }
        r.missed += n - hit, r.wrong += m - hit;
        for (auto& q : v) total[q.id]++;
    }
    std::vector<int> ids;
    for (auto& q : total) ids.push_back(q.first);
    const int n = int(f[0].truth.size());
    c.assign(size_t(n) * ids.size(), 0);
    for (int i = 0; i < n; i++) for (size_t j = 0; j < ids.size(); j++) if (auto q = both.find({i, ids[j]}); q != both.end()) c[size_t(i) * ids.size() + j] = float(-q->second);
    const auto to = a.solve(c, n, int(ids.size()), 0);
    double same = 0;
    for (int i = 0; i < n; i++) if (to[size_t(i)] >= 0) same -= c[size_t(i) * ids.size() + size_t(to[size_t(i)])];
    r.idf1 = 2 * same / (r.truth + outputs), r.ids = ids.size();
    return r;
}

int main(int argc, char** argv) {
    std::mt19937 g(1);
    std::uniform_real_distribution<float> u(0, 1);
    Assignment a;
    int bad = 0;
    const int part = argc > 3 ? atoi(argv[2]) : 0, parts = argc > 3 ? atoi(argv[3]) : 1;
    for (int k = 0; k < (part ? 0 : 20000); k++) {
        const int n = int(g() % 7) + 1, m = int(g() % 7) + 1;
        const float limit = .3f + .7f * u(g);
        std::vector<float> c(size_t(n * m));
        for (float& v : c) v = k % 3 ? u(g) : float(g() % 4) / 4;      // with ties
        std::vector<char> used(size_t(m), 0);
        const double best = brute(c, n, m, limit, 0, used);
        const auto to = a.solve(c, n, m, limit);
        double sum = 0;
        for (int i = 0; i < n; i++) if (to[size_t(i)] >= 0) { bad += used[size_t(to[size_t(i)])]++ != 0, bad += c[size_t(i * m + to[size_t(i)])] >= limit, sum += c[size_t(i * m + to[size_t(i)])] - limit; }
        bad += std::fabs(sum - best) > 1e-4;
    }
    if (!part) printf("assignment: 20000 random problems against all permutations: %d wrong\n", bad);
    struct { const char* name; int objects; double miss, wrong; } kinds[] = {{"easy", 10, .02, .5}, {"usual", 30, .05, 2}, {"crowded", 80, .08, 4}, {"extreme", 200, .08, 10}};
    TrackerOptions all, one = all, any = all;
    one.low = one.high;                 // without the round of weak detections
    any.match = .4f;                    // stricter pairs
    FILE* file = argc > 1 && strcmp(argv[1], "-") ? fopen(argv[1], "wb") : nullptr;
    printf("%-8s %-22s %6s %7s %7s %7s %8s %6s %6s %9s %8s\n", "scene", "tracker", "MOTA", "IDF1", "missed", "wrong", "switches", "ids", "truth", "us/frame", "most us");
    for (auto& k : kinds) for (int v = 0; v < 4; v++) if ((int(&k - kinds) + v) % parts == part) {
        Score s{};
        double truth = 0;
        for (unsigned seed = 1; seed <= 3; seed++) {
            const auto f = scene(k.objects, 900, seed, k.miss, k.wrong);
            const bool save = file && seed == 1 && v == 0;
            if (save) {
                fprintf(file, "s %s %zu %d\n", k.name, f.size(), k.objects);
                for (size_t i = 0; i < f.size(); i++) {
                    for (auto& b : f[i].truth) fprintf(file, "t %zu %d %.2f %.2f %.2f %.2f\n", i, int(&b - f[i].truth.data()), b.x0, b.y0, b.x1, b.y1);
                    for (auto& b : f[i].found) fprintf(file, "d %zu %.4f %.2f %.2f %.2f %.2f\n", i, b.score, b.x0, b.y0, b.x1, b.y1);
                }
            }
            const Score q = run(f, v == 1 ? one : v == 2 ? any : all, v == 3 ? 3 : 1, save ? file : nullptr);
            s.missed += q.missed, s.wrong += q.wrong, s.switches += q.switches, s.idf1 += q.idf1 / 3, s.us += q.us / 3, s.ids += q.ids, s.most = std::max(s.most, q.most), truth += q.truth;
        }
        printf("%-8s %-22s %6.2f %7.2f %7.2f %7.2f %8d %6zu %6d %9.1f %8.0f\n", k.name, v == 1 ? "sure detections only" : v == 2 ? "stricter pairs" : v == 3 ? "every third frame" : "two rounds",
               100 * (1 - (s.missed + s.wrong + s.switches) / truth), 100 * s.idf1, 100 * s.missed / truth, 100 * s.wrong / truth, s.switches, s.ids, 3 * k.objects, s.us, s.most);
    }
    if (file) fclose(file);
    puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
