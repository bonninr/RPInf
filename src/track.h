// Follows objects from frame to frame: association in two rounds, first the sure detections, then the weak ones against what
// is left (the idea of ByteTrack, arXiv 2110.06864), constant velocity filters and an optimal assignment. No dependencies.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace rpy {
struct Box { float x0, y0, x1, y1, score; int cls; };

inline float overlap(const Box& a, const Box& b) {
    const float w = std::min(a.x1, b.x1) - std::max(a.x0, b.x0), h = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (w <= 0 || h <= 0) return 0;
    return w * h / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - w * h);
}

// Pairs rows with columns so that the sum of cost - limit over all pairs is smallest; a pair of cost >= limit is never made.
// cost: rows x columns. Shortest augmenting paths with potentials; every row also has a column of its own at price limit.
class Assignment {
public:
    const std::vector<int>& solve(const std::vector<float>& cost, int rows, int columns, float limit) {    // per row: column or -1
        const int all = columns + 1;    // the last column stands for the row's own one: a path that reaches it ends there
        constexpr float kFar = 1e9f;
        u_.assign(size_t(rows), 0), v_.assign(size_t(all), 0), row_of_.assign(size_t(all), -1), to_.assign(size_t(rows), -1);
        for (int start = 0; start < rows; start++) {
            dist_.assign(size_t(all), kFar), from_.assign(size_t(all), -1), done_.assign(size_t(all), 0);
            int row = start, end = -1, column = -1;
            float reached = 0, best_own = kFar;     // the cheapest way to leave some row of the tree without a partner
            int own = -1, own_from = -1;
            for (;;) {
                const float* c = &cost[size_t(row) * size_t(columns)];
                if (const float d = reached + limit - u_[size_t(row)]; d < best_own) best_own = d, own = row, own_from = column;
                int next = -1;
                float least = kFar;
                for (int j = 0; j < columns; j++) {
                    if (done_[size_t(j)]) continue;
                    if (c[j] < limit) if (const float d = reached + c[j] - u_[size_t(row)] - v_[size_t(j)]; d < dist_[size_t(j)]) dist_[size_t(j)] = d, from_[size_t(j)] = column;
                    if (dist_[size_t(j)] < least) least = dist_[size_t(j)], next = j;
                }
                if (next < 0 || best_own <= least) { reached = best_own; end = -1; break; }
                reached = least, column = next, done_[size_t(column)] = 1;
                if (row_of_[size_t(column)] < 0) { end = column; break; }
                row = row_of_[size_t(column)];
            }
            u_[size_t(start)] += reached;
            for (int j = 0; j < columns; j++)
                if (done_[size_t(j)]) { if (row_of_[size_t(j)] >= 0) u_[size_t(row_of_[size_t(j)])] += reached - dist_[size_t(j)]; v_[size_t(j)] -= reached - dist_[size_t(j)]; }
            int j = end;
            if (end < 0) to_[size_t(own)] = -1, j = own_from;      // this row stays alone, its column goes to the row before it on the path
            while (j >= 0) {
                const int before = from_[size_t(j)], r = before < 0 ? start : row_of_[size_t(before)];
                row_of_[size_t(j)] = r, to_[size_t(r)] = j, j = before;
            }
        }
        return to_;
    }
private:
    std::vector<float> u_, v_, dist_;
    std::vector<int> row_of_, from_, to_;
    std::vector<uint8_t> done_;
};

// Position and speed of one coordinate. Noise is independent per coordinate, so four of these are the usual filter of eight states.
struct Motion {
    float x = 0, v = 0, xx = 0, xv = 0, vv = 0;     // mean and covariance
    void start(float z, float size) { x = z, v = 0, xx = sq(size / 10), xv = 0, vv = sq(size / 16); }
    void predict(float dt, float size) { x += v * dt, xx += dt * (2 * xv + dt * vv) + dt * sq(size / 20), xv += dt * vv, vv += dt * sq(size / 160); }
    void update(float z, float size) {
        const float s = 1 / (xx + sq(size / 20)), k = xx * s, l = xv * s, e = z - x;
        x += k * e, v += l * e, vv -= l * xv, xv -= k * xv, xx -= k * xx;
    }
    static float sq(float a) { return a * a; }
};

struct Track {
    int id = 0;             // from 1; the same object keeps it
    Box box{};              // filtered; score and class of the last detection
    int detection = -1;     // index in this frame's detections (for its mask or keypoints), -1: not seen now
    int seen = 0;           // frames with a detection
    float lost = 0;         // frames since the last one
    float unseen = 0;       // frames of prediction since the last detection
    float vx = 0, vy = 0;   // speed of the centre in pixels per frame
    Motion m[4];            // centre x, y, width, height
    bool sure = false;
};

struct TrackerOptions {
    float high = 0.5f, low = 0.1f, fresh = 0.6f;    // sure detections, weak ones, those that may start a track
    float match = 0.8f, second = 0.5f, young = 0.7f; // largest cost of a pair in the three rounds; cost = 1 - overlap (times score, but in the second)
    float keep = 30;                                // frames a lost object is remembered
    bool classes = true;                            // only pairs of the same class
};

class Tracker {
public:
    explicit Tracker(const TrackerOptions& o = {}) : o_(o) {}
    // dt: time since the last call in frames of the camera, more than 1 when frames were skipped. Detections in pixels of the picture.
    // Returns the tracks seen now, valid until the next call.
    const std::vector<Track>& update(const Box* d, int n, float dt = 1) {
        frame_++;
        high_.clear(), weak_.clear();
        for (int i = 0; i < n; i++) if (d[i].score > o_.high) high_.push_back(i); else if (d[i].score > o_.low) weak_.push_back(i);
        for (auto& t : all_) ahead(t, dt);
        who_.clear();
        for (int i = 0; i < int(all_.size()); i++) if (all_[size_t(i)].sure) who_.push_back(i);
        pair(d, high_, o_.match, true);
        std::erase_if(who_, [&](int i) { return all_[size_t(i)].lost > 0; });      // weak detections do not bring back what was lost
        pair(d, weak_, o_.second, false);
        who_.clear();
        for (int i = 0; i < int(all_.size()); i++) if (!all_[size_t(i)].sure) who_.push_back(i);
        pair(d, high_, o_.young, true);
        for (auto& t : all_) if (t.detection < 0) t.lost += dt;
        std::erase_if(all_, [&](const Track& t) { return t.lost > (t.sure ? o_.keep : 0); });
        for (int i : high_) if (d[i].score >= o_.fresh) {
            Track t;
            const float c[4] = {(d[i].x0 + d[i].x1) / 2, (d[i].y0 + d[i].y1) / 2, d[i].x1 - d[i].x0, d[i].y1 - d[i].y0};
            for (int j = 0; j < 4; j++) t.m[j].start(c[j], c[2 + j % 2]);
            t.box = d[i], t.detection = i, t.seen = 1, t.sure = frame_ == 1;
            all_.push_back(t);
        }
        twins();
        out_.clear();
        for (auto& t : all_) if (t.sure && t.detection >= 0) { if (!t.id) t.id = ++ids_; out_.push_back(t); }
        return out_;
    }
    // For programs that do not examine the whole picture every time (watch.h): everything known, also what was not seen last time. What is
    // taken out before update() and put back afterwards stays as it is.
    std::vector<Track>& all() { return all_; }
    // Where the object should be after this time.
    static void ahead(Track& t, float dt) {
        if (t.lost > 0) t.m[3].v = 0;           // an object that is hidden does not grow
        for (int j = 0; j < 4; j++) t.m[j].predict(dt, size(t, j));
        t.detection = -1, t.unseen += dt, place(t);
    }
private:
    static float size(const Track& t, int j) { return std::max(1.f, t.m[2 + j % 2].x); }
    static void place(Track& t) {
        const float w = std::max(1.f, t.m[2].x) / 2, h = std::max(1.f, t.m[3].x) / 2;
        t.box.x0 = t.m[0].x - w, t.box.x1 = t.m[0].x + w, t.box.y0 = t.m[1].x - h, t.box.y1 = t.m[1].x + h, t.vx = t.m[0].v, t.vy = t.m[1].v;
    }
    // Pairs the tracks of who_ with the detections in list; both keep what is left.
    void pair(const Box* d, std::vector<int>& list, float limit, bool by_score) {
        if (who_.empty() || list.empty()) return;
        cost_.assign(who_.size() * list.size(), 1);
        for (size_t i = 0; i < who_.size(); i++)
            for (size_t j = 0; j < list.size(); j++) {
                const Track& t = all_[size_t(who_[i])];
                const Box& b = d[list[j]];
                if (!o_.classes || t.box.cls == b.cls) cost_[i * list.size() + j] = 1 - overlap(t.box, b) * (by_score ? b.score : 1);
            }
        const auto& to = assign_.solve(cost_, int(who_.size()), int(list.size()), limit);
        for (size_t i = 0; i < who_.size(); i++) {
            if (to[i] < 0) continue;
            Track& t = all_[size_t(who_[i])];
            const int at = list[size_t(to[i])];
            const Box& b = d[at];
            const float c[4] = {(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, b.x1 - b.x0, b.y1 - b.y0};
            float s[4];
            for (int j = 0; j < 4; j++) s[j] = size(t, j);
            for (int j = 0; j < 4; j++) t.m[j].update(c[j], s[j]);
            place(t);
            t.box.score = b.score, t.box.cls = b.cls, t.detection = at, t.seen++, t.lost = t.unseen = 0, t.sure = true;
            list[size_t(to[i])] = -1, who_[i] = -1;
        }
        std::erase(list, -1), std::erase(who_, -1);
    }
    // A lost track and a visible one at the same place are one object: the older one stays.
    void twins() {
        for (size_t a = 0; a < all_.size(); a++)
            for (size_t b = 0; b < all_.size(); b++) {
                Track &p = all_[a], &q = all_[b];
                if (p.detection < 0 || q.detection >= 0 || !p.sure || !q.sure || p.seen < 0 || q.seen < 0 || overlap(p.box, q.box) <= 0.85f) continue;
                (p.seen > q.seen ? q : p).seen = -1;
            }
        std::erase_if(all_, [](const Track& t) { return t.seen < 0; });
    }
    TrackerOptions o_;
    int frame_ = 0, ids_ = 0;
    std::vector<Track> all_, out_;
    std::vector<int> high_, weak_, who_;
    std::vector<float> cost_;
    Assignment assign_;
};
}  // namespace rpy
