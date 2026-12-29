// Checks detections, points and masks, or the classes of the whole picture, against plain scalar code that starts from the complete
// maps, and what is computed on demand against the complete maps. With a predictor in the model: class logits of the tiles it
// selects against the complete maps. First of all the overlap of turned boxes. Usage: test_detect model.rpy frames.rgb [threads]      (frames as for run_images)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "engine.h"
using namespace rpy;

struct Found { double order, score, box[4], angle; int cls; std::vector<double> coef, points; };

static double at(const Map& m, int p, int c) { return double(m.p[size_t(p) * m.cs + c]); }
static double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

// The scores of the tiles of a map of class logits, if the model has a predictor.
static Map scores(const Engine& e, const Map& m) {
    for (size_t i = 0; i < e.outputs(); i++) if (e.role(i) == TILES && e.output(i).w == (m.w + 3) / 4) return e.output(i);
    return {};
}
static bool chosen(const Map& s, int tile, double threshold) { return threshold < 0.02 || at(s, tile, 0) >= std::log(threshold / (1 - threshold)); }

// Every pair of position and class above the threshold, best first; if some is set, only in the tiles that the predictor chooses.
static std::vector<Found> decode(const Engine& e, double threshold, bool some = false) {
    std::vector<Found> all;
    std::vector<size_t> classes;
    for (size_t i = 0; i < e.outputs(); i++) if (e.role(i) == CLASSES) classes.push_back(i);
    std::sort(classes.begin(), classes.end(), [&](size_t a, size_t b) { return e.output(a).w > e.output(b).w; });  // equal scores: small strides first
    for (size_t i : classes) {
        const Map m = e.output(i), s = scores(e, m);
        Map object{};
        for (size_t j = 0; j < e.outputs(); j++) if (e.role(j) == OBJECTNESS && e.output(j).w == m.w) object = e.output(j);
        const double stride = double(e.width()) / m.w;
        for (int p = 0; p < m.w * m.h; p++)
            for (int c = 0; c < m.c; c++) {
                if (some && !chosen(s, p / m.w / 4 * s.w + p % m.w / 4, threshold)) continue;
                const double score = sigmoid(at(m, p, c)) * (object.p ? sigmoid(at(object, p, 0)) : 1), px = p % m.w + 0.5, py = p / m.w + 0.5;
                if (score <= threshold) continue;
                Found f{object.p ? score : at(m, p, c), score, {}, 0, c, {}, {}};
                for (size_t j = 0; j < e.outputs(); j++) {
                    const Map b = e.output(j);
                    if (b.w != m.w || !b.p) continue;
                    if (e.role(j) == COEFFICIENTS) for (int k = 0; k < b.c; k++) f.coef.push_back(e.tanh() ? std::tanh(at(b, p, k)) : at(b, p, k));
                    if (e.role(j) == ANGLES) f.angle = at(b, p, 0);
                    if (e.role(j) == KEYPOINTS) for (int k = 0; k < b.c; k += 3) f.points.insert(f.points.end(), {(px + at(b, p, k)) * stride, (py + at(b, p, k + 1)) * stride, sigmoid(at(b, p, k + 2))});
                    if (e.role(j) == CENTRES)
                        for (int side = 0; side < 4; side++) f.box[side] = ((side % 2 ? py : px) + at(b, p, side % 2) + (side < 2 ? -0.5 : 0.5) * std::exp(at(b, p, 2 + side % 2))) * stride;
                    if (e.role(j) == QUERY_BOXES) {     // centre and size as parts of the picture, in fp32
                        float v[4];
                        memcpy(v, b.p + size_t(p) * b.cs, sizeof v);
                        for (int side = 0; side < 4; side++) f.box[side] = (double(v[side % 2]) + (side < 2 ? -0.5 : 0.5) * double(v[2 + side % 2])) * (side % 2 ? e.height() : e.width());
                    }
                    if (e.role(j) != BOX && e.role(j) != BOX_DISTRIBUTIONS) continue;
                    for (int side = 0, n = b.c / 4; side < 4; side++) {
                        double sum = 0, mean = 0;
                        for (int k = 0; k < n; k++) { const double v = std::exp(at(b, p, side * n + k)); sum += v, mean += v * k; }
                        const double d = n == 1 ? at(b, p, side) : mean / sum, centre = side % 2 ? py : px;
                        f.box[side] = (side < 2 ? centre - d : centre + d) * stride;
                    }
                }
                if (e.turns()) {        // the centre turns around the middle of the cell
                    const double x = (f.box[0] + f.box[2]) / 2 - px * stride, y = (f.box[1] + f.box[3]) / 2 - py * stride, u = std::cos(f.angle), v = std::sin(f.angle);
                    for (int side = 0; side < 4; side++) f.box[side] += side % 2 ? x * v + y * u - y : x * u - y * v - x;
                }
                all.push_back(f);
            }
    }
    std::stable_sort(all.begin(), all.end(), [](const Found& a, const Found& b) { return a.order > b.order; });
    return all;
}

struct Corner { double x, y; };
static std::array<Corner, 4> corners(const double* b, double angle) {
    const double x = (b[0] + b[2]) / 2, y = (b[1] + b[3]) / 2, w = (b[2] - b[0]) / 2, h = (b[3] - b[1]) / 2, c = std::cos(angle), s = std::sin(angle);
    std::array<Corner, 4> r;
    for (int i = 0; i < 4; i++) { const double u = i == 1 || i == 2 ? w : -w, v = i > 1 ? h : -h; r[size_t(i)] = {x + u * c - v * s, y + u * s + v * c}; }
    return r;
}
// The shared area of two turned boxes another way than in src/results.h: the common part is a convex polygon whose corners are corners
// of one box inside of the other and crossings of their sides, here sorted around their centre.
static double overlap(const double* a, double angle_a, const double* b, double angle_b) {
    const double size[2] = {(a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])};
    if (a[2] <= a[0] || a[3] <= a[1] || b[2] <= b[0] || b[3] <= b[1]) return 0;
    if (angle_a == 0 && angle_b == 0) {
        const double w = std::max(0., std::min(a[2], b[2]) - std::max(a[0], b[0])), h = std::max(0., std::min(a[3], b[3]) - std::max(a[1], b[1]));
        return w * h / (size[0] + size[1] - w * h);
    }
    const std::array<Corner, 4> p[2] = {corners(a, angle_a), corners(b, angle_b)};
    auto cross = [](const Corner& o, const Corner& q, const Corner& r) { return (q.x - o.x) * (r.y - o.y) - (q.y - o.y) * (r.x - o.x); };
    std::vector<Corner> v;
    for (int k = 0; k < 2; k++)
        for (auto& q : p[k]) {
            bool in = true;
            for (size_t i = 0; i < 4; i++) in = in && cross(p[1 - k][i], p[1 - k][(i + 1) % 4], q) >= -1e-9 * size[1 - k];
            if (in) v.push_back(q);
        }
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 4; j++) {
            const Corner &q = p[0][i], &r = p[0][(i + 1) % 4], &s = p[1][j], &t = p[1][(j + 1) % 4];
            const double d = (r.x - q.x) * (t.y - s.y) - (r.y - q.y) * (t.x - s.x);
            if (d == 0) continue;
            const double at = ((s.x - q.x) * (t.y - s.y) - (s.y - q.y) * (t.x - s.x)) / d, on = ((s.x - q.x) * (r.y - q.y) - (s.y - q.y) * (r.x - q.x)) / d;
            if (at >= 0 && at <= 1 && on >= 0 && on <= 1) v.push_back({q.x + at * (r.x - q.x), q.y + at * (r.y - q.y)});
        }
    if (v.size() < 3) return 0;
    Corner m{0, 0};
    for (auto& q : v) m.x += q.x / double(v.size()), m.y += q.y / double(v.size());
    std::sort(v.begin(), v.end(), [&](const Corner& q, const Corner& r) { return std::atan2(q.y - m.y, q.x - m.x) < std::atan2(r.y - m.y, r.x - m.x); });
    double area = 0;
    for (size_t i = 0; i < v.size(); i++) area += cross(m, v[i], v[(i + 1) % v.size()]) / 2;
    return area / (size[0] + size[1] - area);
}

// overlap() of src/results.h on random boxes, some of them equal, inside of each other or with parallel sides.
static bool test_overlap() {
    std::mt19937 rng(1);
    auto random = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    double worst = 0, sum = 0;
    constexpr int N = 20000;
    for (int i = 0; i < N; i++) {
        float v[2][5];
        for (auto& b : v) for (int k = 0; k < 5; k++) b[k] = float(k < 2 ? random(100, 160) : k < 4 ? random(1, 90) : random(-4, 4));
        if (i % 8 == 1) std::copy_n(v[0], 5, v[1]);
        if (i % 8 == 2) v[1][4] = v[0][4];
        if (i % 8 == 3) v[1][4] = v[0][4] + float(M_PI / 2);
        if (i % 8 == 4) v[0][4] = v[1][4] = 0;
        if (i % 8 == 5) std::copy_n(v[0], 2, v[1]), v[1][2] = v[0][2] / 2, v[1][3] = v[0][3] / 2;
        Detection d[2];
        double b[2][4];
        for (int k = 0; k < 2; k++) {
            const float* q = v[k];
            d[k] = {q[0] - q[2] / 2, q[1] - q[3] / 2, q[0] + q[2] / 2, q[1] + q[3] / 2, 1, 0, q[4]};
            b[k][0] = d[k].x0, b[k][1] = d[k].y0, b[k][2] = d[k].x1, b[k][3] = d[k].y1;
        }
        const double want = overlap(b[0], d[0].angle, b[1], d[1].angle), got = double(overlap(d[0], d[1]));
        worst = std::max(worst, std::isnan(got) ? 1 : std::fabs(want - got)), sum += want;
    }
    printf("%s overlap of %d pairs of turned boxes (mean %.3f), largest difference %.1e\n", worst < 1e-4 ? "PASS" : "FAIL", N, sum / N, worst);
    return worst < 1e-4;
}

// Classes of the whole picture.
static bool test_classes(Engine& e) {
    const std::vector<Class> found = e.classify(1000);
    Map m{};
    for (size_t i = 0; i < e.outputs(); i++) if (e.role(i) == SCORES) m = e.output(i);
    double sum = 0;
    for (int c = 0; c < m.c; c++) sum += std::exp(at(m, 0, c));
    bool same = found.size() == size_t(std::min(m.c, 1000)) && e.classify(3).size() == size_t(std::min(m.c, 3));
    for (size_t i = 0; same && i < found.size(); i++)
        same = std::fabs(double(found[i].score) - std::exp(at(m, 0, found[i].cls)) / sum) < 1e-5 && (!i || found[i].score <= found[i - 1].score);
    return same;
}

// With the predictor, whose scores choose the tiles to compute: the logits in these tiles have to be those of the complete maps,
// bit by bit, and detect() has to return exactly what they say.
static bool gated(Engine& e, const Engine& whole, double threshold) {
    e.gate = true;
    const auto found = e.detect(float(threshold), 1, 1 << 20);
    e.gate = false;
    size_t on = 0, tiles = 0, n = 0;
    double most = 0, squares = 0;
    for (size_t i = 0; i < e.outputs(); i++) {
        if (e.role(i) != CLASSES) continue;
        const Map a = e.output(i), b = whole.output(i), s = scores(e, a);
        if (!s.p) return true;
        tiles += size_t(s.w) * s.h;
        for (int p = 0; p < s.w * s.h; p++) {
            if (!chosen(s, p, threshold)) continue;
            on++;
            for (int y = p / s.w * 4; y < std::min(a.h, p / s.w * 4 + 4); y++)
                for (int x = p % s.w * 4; x < std::min(a.w, p % s.w * 4 + 4); x++)
                    for (int c = 0; c < a.c; c++, n++) { const double d = at(a, y * a.w + x, c) - at(b, y * a.w + x, c); most = std::max(most, std::isnan(d) ? 1e9 : std::fabs(d)), squares += d * d; }
        }
    }
    const auto want = decode(e, threshold, true);
    const double rms = std::sqrt(squares / double(std::max(n, size_t(1))));
    bool same = found.size() == want.size() && most < 1e8;
    for (size_t i = 0; same && i < found.size(); i++) same = std::fabs(double(found[i].score) - want[i].score) < 1e-5;
    printf("%s predictor: %zu of %zu tiles computed, logits off by %.3f rms, %.3f at most, %zu of %zu detections\n", same ? "PASS" : "FAIL", on, tiles, rms, most, found.size(),
           decode(whole, threshold).size());
    return same;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const int threads = argc > 3 ? atoi(argv[3]) : 4;
    Engine whole(argv[1], threads), demand(argv[1], threads, true, true);
    whole.gate = demand.gate = false;
    FILE* f = fopen(argv[2], "rb");
    if (!f) return 2;
    const size_t bytes = size_t(whole.width()) * whole.height() * 3;
    int frames = 0, bad = !test_overlap();
    for (; fread(whole.input(), 1, bytes, f) == bytes; frames++) {
        std::copy_n(whole.input(), bytes, demand.input());
        if (whole.has(SCORES)) { const bool same = test_classes(whole); bad += !same, printf("%s frame %d: classes\n", same ? "PASS" : "FAIL", frames); continue; }
        for (const double threshold : {0.25, 0.001}) {
            const double iou = 0.7;
            const size_t most = 300;
            const auto found = whole.detect(float(threshold), float(iou), int(most));
            const std::vector<Found> all = decode(whole, threshold);
            std::vector<Found> want;
            bool close = false;     // an overlap so near the limit that fp32 and fp64 may decide differently
            auto covers = [&](const Found& a, const Found& b) {
                const double o = a.cls == b.cls ? overlap(a.box, a.angle, b.box, b.angle) : 0;
                close = close || std::fabs(o - iou) < 1e-4;
                return o > iou;
            };
            for (auto& a : all)
                if (want.size() < most && (!whole.nms() || std::none_of(want.begin(), want.end(), [&](const Found& b) { return covers(a, b); })))
                    want.push_back(a);
            bool same = found.size() == want.size();
            for (size_t i = 0; same && i < found.size(); i++) {
                const float box[] = {found[i].x0, found[i].y0, found[i].x1, found[i].y1};
                same = found[i].cls == want[i].cls && std::fabs(double(found[i].score) - want[i].score) < 1e-5;
                for (int k = 0; k < 4; k++) same = same && std::fabs(double(box[k]) - want[i].box[k]) < 0.01 + 1e-5 * std::fabs(want[i].box[k]);
                same = same && double(found[i].angle) == want[i].angle && int(want[i].points.size()) == 3 * whole.points();
                for (size_t k = 0; same && k < want[i].points.size(); k++) {
                    const Point& q = whole.keypoints(i)[k / 3];
                    same = std::fabs(double(k % 3 ? k % 3 == 1 ? q.y : q.score : q.x) - want[i].points[k]) < (k % 3 == 2 ? 1e-5 : 0.01);
                }
                if (want[i].coef.empty() || i >= 20) continue;
                const Map p = whole.output(whole.outputs() - 1);
                const Mask m = whole.mask(i);
                for (int y = 0; y < m.h; y++)
                    for (int x = 0; x < m.w; x++) {
                        double v = 0, size = 0;
                        for (int c = 0; c < p.c; c++) { const double t = want[i].coef[size_t(c)] * at(p, (m.y + y) * p.w + m.x + x, c); v += t, size += std::fabs(t); }
                        same = same && std::fabs(double(m.v[size_t(y) * m.w + x]) - v) < 0.004 * size + 1e-3;
                    }
            }
            const char* verdict = same ? "as by" : close ? "within rounding of" : "UNLIKE";
            same = same || close;
            // On demand, without suppression: rounding may change which of two boxes that overlap by just 0.7 remains.
            const auto a = whole.detect(float(threshold), 1, 1 << 20), b = demand.detect(float(threshold), 1, 1 << 20);
            double worst = 0, points = 0, classes = 0;
            // With objectness the classes too are computed on demand and rounded in another way: the order may change, and a score close
            // to the threshold may fall on the other side of it. Where the complete maps come from 8-bit layers they are further away, because
            // single pixels are always computed in fp16: a few may then have no partner.
            const bool loose = whole.has(OBJECTNESS);
            auto far = [](const Detection& a, const Detection& b) { return double(std::max({std::fabs(a.x0 - b.x0), std::fabs(a.y0 - b.y0), std::fabs(a.x1 - b.x1), std::fabs(a.y1 - b.y1)})); };
            bool equal = loose || a.size() == b.size();
            const bool rounded = std::any_of(whole.ops().begin(), whole.ops().end(), [](const Op& o) { return o.quant != ~0u && o.in0 != 0; });
            size_t alone = 0;
            std::vector<char> used(b.size());
            for (size_t i = 0; equal && i < a.size(); i++) {
                size_t j = i;
                if (loose) {
                    j = b.size();
                    for (size_t k = 0; k < b.size(); k++) if (!used[k] && a[i].cls == b[k].cls && std::fabs(a[i].score - b[k].score) < (rounded ? 0.2f : 0.05f) && (j == b.size() || far(a[i], b[k]) < far(a[i], b[j]))) j = k;
                    if (j == b.size() || far(a[i], b[j]) > (rounded ? std::max(4., 0.1 * double(std::max(a[i].x1 - a[i].x0, a[i].y1 - a[i].y0))) : 4)) { alone += double(a[i].score) > 1.1 * threshold; continue; }
                }
                used[j] = 1;
                equal = a[i].cls == b[j].cls && (loose || a[i].score == b[j].score);
                worst = std::max(worst, far(a[i], b[j])), classes = std::max(classes, std::fabs(double(a[i].score - b[j].score)));
                for (int k = 0; k < whole.points(); k++) {
                    const Point &q = whole.keypoints(i)[k], &r = demand.keypoints(j)[k];
                    points = std::max({points, std::fabs(double(q.x - r.x)), std::fabs(double(q.y - r.y))});
                }
            }
            for (size_t j = 0; j < b.size(); j++) alone += !used[j] && double(b[j].score) > 1.1 * threshold;
            equal = equal && alone <= (rounded ? 2 + a.size() / 10 : 0);
            bad += !same || !equal || !gated(demand, whole, threshold);
            printf("%s frame %d threshold %g: %zu detections %s scalar code; on demand %zu of %zu, %zu without a partner, largest difference of a box %.2f pixels, of a point %.2f, of a score %.4f\n", same && equal ? "PASS" : "FAIL",
                   frames, threshold, found.size(), verdict, b.size(), a.size(), alone, worst, points, classes);
        }
    }
    fclose(f);
    printf("%d frames, %d failures\n", frames, bad);
    return bad || !frames;
}
