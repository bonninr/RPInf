// Objects in videos with much less work than a look at every whole picture: the network runs only where something moved or where a
// known object should be, on a small part of the picture and with a small input, and on the whole picture every few frames.
// Works with any network that gives boxes; without a second, smaller one it only leaves out pictures in which nothing moves.
#pragma once
#include <chrono>
#include <functional>

#include "picture.h"
#include "track.h"

namespace rpy {
// Compares pictures with the last one that was examined: means of cells of 8, 16 or 32 pixels, from half of the rows
// to a sixteenth.
class Changes {
public:
    enum Amount { STILL, SOME, MOST };
    int cell = 0, w = 0, h = 0;     // size of a cell in pixels, number of cells
    Amount look(const Picture& p) {
        const bool fresh = means(p);
        changed_.assign(now_.size(), 0), most_ = true;
        if (fresh || !kept_) return kept_ = false, MOST;
        // Light: most cells follow the same factor. Noise: half of the cells differ by less than the median.
        some_.clear();
        for (size_t i = 0; i < now_.size(); i += 7) if (ref_[i] > 16 * 16) some_.push_back(float(now_[i]) / float(ref_[i]));
        const float light = some_.size() < 20 ? 1 : middle();
        diff_.resize(now_.size());
        const int32_t factor = int32_t(light * 4096 + 0.5f);
        for (size_t i = 0; i < now_.size(); i++) diff_[i] = uint16_t(std::abs(int32_t(now_[i]) - ((int32_t(ref_[i]) * factor) >> 12)));
        some_.clear();
        for (size_t i = 0; i < now_.size(); i += 7) some_.push_back(diff_[i]);
        const float noise = 1.5f * middle();        // in 1/16 grey levels, as all means
        if (noise > 5 * 16) return MOST;
        const uint16_t weak = uint16_t(std::max(2.5f * 16, 5 * std::min(noise, 24.f))), strong = uint16_t(3 * weak);
        // one cell that changed much, or four of nine that changed a little
        level_.assign(size_t(w + 2) * size_t(h + 2), 0);
        for (int y = 0; y < h; y++) {
            const uint16_t* d = &diff_[size_t(y) * size_t(w)];
            uint8_t* l = &level_[size_t(y + 1) * size_t(w + 2) + 1];
            for (int x = 0; x < w; x++) l[x] = uint8_t(d[x] > weak);
        }
        int all = 0;
        for (int y = 0; y < h; y++) {
            const uint16_t* d = &diff_[size_t(y) * size_t(w)];
            const uint8_t *b = &level_[size_t(y + 1) * size_t(w + 2) + 1], *a = b - (w + 2), *c = b + (w + 2);
            uint8_t* o = &changed_[size_t(y) * size_t(w)];
            for (int x = 0; x < w; x++) {
                const uint8_t n = uint8_t(a[x - 1] + a[x] + a[x + 1] + b[x - 1] + b[x] + b[x + 1] + c[x - 1] + c[x] + c[x + 1]);
                o[x] = uint8_t((d[x] > strong) | ((b[x] != 0) & (n >= 4)));
            }
            for (int x = 0; x < w; x++) all += o[x];
        }
        if (5 * all > 2 * w * h) return MOST;
        most_ = false;
        int left = 0;       // without cells that keep changing where the network finds nothing, like leaves in the wind
        for (size_t i = 0; i < changed_.size(); i++) changed_[i] = uint8_t(changed_[i] && dull_[i] < kDull ? 1 : 2 * changed_[i]), left += changed_[i] == 1;
        return left ? SOME : STILL;
    }
    bool at(int x, int y) const { return changed_[size_t(y) * size_t(w) + size_t(x)] == 1; }
    bool any(const Box& b) const {      // did something change in this part of the picture?
        for (int y = first(b.y0); y < last(b.y1, h); y++) for (int x = first(b.x0); x < last(b.x1, w); x++) if (at(x, y)) return true;
        return false;
    }
    // The network has examined this part of the picture and found these objects.
    void examined(const Box& part, const std::vector<Box>& found) {
        covered_.assign(now_.size(), 0);
        for (auto& b : found) for (int y = first(b.y0); y < last(b.y1, h); y++) for (int x = first(b.x0); x < last(b.x1, w); x++) covered_[size_t(y) * size_t(w) + size_t(x)] = 1;
        const bool all = part.x0 <= 0 && part.y0 <= 0 && part.x1 >= float(pw_) && part.y1 >= float(ph_);
        // only cells that lie in it completely
        const int x0 = int(std::ceil(part.x0 / float(cell))), y0 = int(std::ceil(part.y0 / float(cell)));
        const int x1 = part.x1 >= float(pw_) ? w : int(part.x1) / cell, y1 = part.y1 >= float(ph_) ? h : int(part.y1) / cell;
        for (int y = std::max(0, y0); y < y1; y++) for (int x = std::max(0, x0); x < x1; x++) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            if (covered_[i]) dull_[i] = 0;
            else if (changed_[i] && !most_) dull_[i] = uint8_t(std::min(dull_[i] + 1, 3 * kDull));
            else if (all && dull_[i]) dull_[i]--;
            ref_[i] = now_[i];
        }
        kept_ |= all;
    }
    void keep(const Picture& p) { means(p), ref_ = now_, kept_ = true; }      // without a comparison
private:
    static constexpr int kDull = 4;
    int first(float v) const { return std::max(0, int(v) / cell); }
    int last(float v, int most) const { return std::min(most, int(v) / cell + 1); }
    float middle() { const auto m = some_.begin() + ptrdiff_t(some_.size() / 2); std::nth_element(some_.begin(), m, some_.end()); return *m; }
    // Four rows of each small cell, two of each larger one; packed and coloured pictures: 4:2:2 gives its luma, RGB its green. True if the size is new.
    bool means(const Picture& p) {
        const bool fresh = p.w != pw_ || p.h != ph_;
        if (fresh) {
            pw_ = p.w, ph_ = p.h;
            for (cell = 8; cell < 32 && p.w > 160 * cell; cell *= 2) {}
            w = (p.w + cell - 1) / cell, h = (p.h + cell - 1) / cell;
            now_.assign(size_t(w) * size_t(h), 0), ref_ = now_, dull_.assign(now_.size(), 0), kept_ = false;
        }
        const int rows = cell == 8 ? 4 : 2, step = cell / rows, eights = (p.w + 7) / 8, group = cell / 8, whole = p.w / 64 * 64;
        const size_t pixel = p.kind >= Picture::RGB ? 3 : p.kind == Picture::YUYV ? 2 : 1;
        sum_.assign(size_t(eights) * size_t(h) + 8, 0);
        const int piece = p.column ? 128 : p.w;     // the memory of a column is in one piece: one after the other
        for (int x0 = 0; x0 < p.w; x0 += piece) for (int y = 0; y < h; y++) {
            uint16_t* const sum = &sum_[size_t(y) * size_t(eights)];
            const int x1 = std::min(p.w, x0 + piece), end = std::max(x0, std::min(x1, whole));
            for (int k = 0; k < rows; k++) {
                const uint8_t* row = p.at(p.y, 0, std::min(p.h - 1, y * cell + k * step + step / 2)) + (p.column ? size_t(x0 / 128) * p.column - size_t(x0) : 0);
                for (int x = x0; x < end; x += 64) {
                    const uint8_t* s = row + size_t(x) * pixel;
                    uint8x16_t v[4];
                    for (int j = 0; j < 4; j++) v[j] = pixel == 1 ? vld1q_u8(s + 16 * j) : pixel == 2 ? vld2q_u8(s + 32 * j).val[0] : vld3q_u8(s + 48 * j).val[1];
                    const uint16x8_t a = vpaddq_u16(vpaddlq_u8(v[0]), vpaddlq_u8(v[1])), b = vpaddq_u16(vpaddlq_u8(v[2]), vpaddlq_u8(v[3]));
                    vst1q_u16(sum + x / 8, vaddq_u16(vld1q_u16(sum + x / 8), vpaddq_u16(a, b)));
                }
                for (int x = end; x < x1; x++) sum[x / 8] = uint16_t(sum[x / 8] + row[size_t(x) * pixel + (pixel == 3)]);
            }
        }
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            const uint16_t* const e = &sum_[size_t(y) * size_t(eights) + size_t(x * group)];     // the last cell may miss a part: always the same
            int s = e[0];
            for (int j = 1; j < group && x * group + j < eights; j++) s += e[j];
            now_[size_t(y) * size_t(w) + size_t(x)] = uint16_t(cell == 32 ? s / 4 : s / 2);      // of 64 or 32 pixels: 1/16 grey levels
        }
        return fresh;
    }
    int pw_ = 0, ph_ = 0;
    bool kept_ = false, most_ = true;
    std::vector<uint16_t> now_, ref_, diff_, sum_;
    std::vector<uint8_t> level_, changed_, dull_, covered_;     // changed_: 1 changed, 2 changed but dull
    std::vector<float> some_;
};

// A part of the picture that has to be examined. scale: it stands so many pixels of the picture per pixel of the network. weight: how urgent.
struct Part { float x0, y0, x1, y1, scale, weight = 1; };
// Puts parts together as long as they fit into one input of nw x nh. finest: no part is enlarged more than to this scale.
inline std::vector<Part> cover(std::vector<Part> v, int nw, int nh, int pw, int ph, float finest) {
    auto needs = [&](const Part& p) { return std::max((p.x1 - p.x0) / float(nw), (p.y1 - p.y0) / float(nh)); };
    for (;;) {
        size_t a = 0, b = 0;
        Part best{};
        float least = 1e9f;
        for (size_t i = 0; i < v.size(); i++) for (size_t j = i + 1; j < v.size(); j++) {
            const Part u{std::min(v[i].x0, v[j].x0), std::min(v[i].y0, v[j].y0), std::max(v[i].x1, v[j].x1), std::max(v[i].y1, v[j].y1), std::min(v[i].scale, v[j].scale), v[i].weight + v[j].weight};
            if (const float n = needs(u); n <= u.scale && n < least) least = n, best = u, a = i, b = j;
        }
        if (least > 1e8f) break;
        v[a] = best, v.erase(v.begin() + ptrdiff_t(b));
    }
    for (auto& p : v) {     // the shape of the input around the middle, moved into the picture
        const float s = std::max(needs(p), finest);
        auto place = [](float& a, float& b, float size, float most) {
            const float middle = (a + b) / 2;
            size = std::min(size, most), a = std::clamp(middle - size / 2, 0.f, most - size), b = a + size;
        };
        place(p.x0, p.x1, s * float(nw), float(pw)), place(p.y0, p.y1, s * float(nh), float(ph)), p.scale = s;
    }
    return v;
}

struct Finder {     // a network with its input size: adds what it finds in the picture, in pixels of the picture
    int w = 0, h = 0;
    std::function<void(const Picture&, std::vector<Box>&)> find;
    double cost = 0;    // milliseconds if known, else they are measured all the time
};
template <class E> Finder finder(E& net, float low, float iou = 0.7f) {
    return {net.width(), net.height(), [&net, low, iou](const Picture& p, std::vector<Box>& to) {
        const Letterbox at = net.picture(p);
        for (auto& d : net.detect(low, iou)) { const auto q = at.back(d); to.push_back({q.x0, q.y0, q.x1, q.y1, q.score, q.cls}); }
    }, 0};
}

struct WatchOptions {
    int every = 5;              // the whole picture is examined at the latest after so many frames
    // Who says where to look in between: what changed since the last look; or the small network with a look at the whole picture.
    enum By { CHANGE, SMALL } by = CHANGE;
    // What to do where more moves than a few parts can cover: look at the whole picture; let the parts take turns, while the other
    // objects move on by prediction; or let the small network look at the whole picture.
    enum Crowd { WHOLE, TURNS, COARSE } crowd = WHOLE;
    bool rest = true;           // no look at all if nothing changed
    bool parts = true;          // looks at parts
    bool predict = false;       // without a small network: known objects may move on without a look until the next one
    TrackerOptions track;
};

class Watch {
public:
    enum Look { NOTHING, PART, FULL };
    // small: the same network with a smaller input, or none
    Watch(Finder full, Finder small, const WatchOptions& o = {}) : full_(std::move(full)), small_(std::move(small)), o_(o), tracker_(o.track) {}
    // dt: frames of the camera since the last call. The result, in pixels of the picture, is valid until the next call. Objects that were not
    // looked at this time have detection -1.
    const std::vector<Track>& next(const Picture& p, float dt = 1) {
        const auto start = Clock::now();
        since_ += dt, looks = 0, spent_ = 0;
        w_ = float(p.w), h_ = float(p.h);
        const bool small = small_.find != nullptr;
        const auto amount = o_.by == WatchOptions::SMALL ? Changes::MOST : blind_ > 0 ? Changes::MOST : changes_.look(p);
        if (blind_ > 0 && --blind_ == 0) changes_.keep(p);      // the next one can be compared again
        asked_ += dt;
        const bool wanted = want_, due = since_ >= float(o_.every) || !seen_;
        look = FULL;
        if (amount == Changes::STILL) idle_ = 0;
        if (wanted || due) {}
        else if (amount == Changes::STILL) look = o_.rest ? NOTHING : FULL;
        else if (!small) look = amount == Changes::SOME && o_.predict && alone(dt) ? NOTHING : FULL;
        else if (amount == Changes::SOME && by_change(p, dt, o_.crowd == WatchOptions::TURNS)) look = PART, idle_ = 0;
        else {      // too much moved for a few parts
            if (o_.by == WatchOptions::SMALL || o_.crowd == WatchOptions::COARSE ? by_small(p, dt) : o_.crowd == WatchOptions::TURNS && by_change(p, dt, true, true)) look = PART;
            if (o_.by == WatchOptions::CHANGE && blind_ == 0 && (amount == Changes::MOST || o_.crowd != WatchOptions::TURNS) && ++idle_ > 3) blind_ = 8;    // the comparison costs time too
        }
        if (look == NOTHING) nothing(dt, amount != Changes::STILL);
        if (look == FULL) {
            boxes_.clear(), run(full_, p, boxes_, full_ms_);
            if (blind_ == 0 && o_.by != WatchOptions::SMALL) changes_.examined({0, 0, w_, h_, 0, 0}, boxes_);
            out_ = tracker_.update(boxes_.data(), int(boxes_.size()), dt), since_ = 0, seen_ = true, want_ = false;
        }
        if (look == FULL) why[due ? 0 : wanted ? 1 : amount == Changes::MOST ? 2 : 3]++;
        count[look]++, own_ms += ms(Clock::now() - start) - spent_;
        return out_;
    }
    Look look = FULL;               // what the last call did
    int looks = 0;                  // ... and how often the small network ran
    int64_t count[3] = {0, 0, 0};   // calls that did nothing, looked at parts, at the whole picture
    int64_t why[4] = {0, 0, 0, 0};  // looks at the whole picture that were due; for a known object that was gone or a new one that was cut off; because
                                    // most of the picture moved; because parts were not cheaper
    double own_ms = 0;              // everything but the networks, of all calls
private:
    using Clock = std::chrono::steady_clock;
    static double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
    static float area(const Box& b) { return std::max(0.f, b.x1 - b.x0) * std::max(0.f, b.y1 - b.y0); }
    static float shared(const Box& a, const Box& b) { return area({std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1), 0, 0}); }
    static bool same(const Box& a, const Box& b) { return a.cls == b.cls && shared(a, b) > 0.6f * std::min(area(a), area(b)); }    // also if one is a piece of the other
    void run(Finder& f, const Picture& p, std::vector<Box>& to, double& cost) {
        const auto a = Clock::now();
        f.find(p, to);
        const double t = f.cost > 0 ? f.cost : ms(Clock::now() - a);
        cost = cost > 0 ? cost + 0.1 * (std::min(t, 3 * cost) - cost) : t, spent_ += t;
    }
    // How many looks of the small network cost clearly less than one at the whole picture.
    int affordable() const {
        const double one = small_ms_ > 0 ? small_ms_ : full_ms_ * small_.w * small_.h / (full_.w * full_.h);
        return o_.parts ? std::min(6, int(0.88 * full_ms_ / one)) : 0;
    }
    float coarse() const { return std::max(w_ / float(full_.w), h_ / float(full_.h)); }     // pixels of the picture per pixel of the full network
    Box expected(const Track& t, float dt) const {
        Box b = t.box;
        const float x = t.vx * dt, y = t.vy * dt;
        return b.x0 += x, b.x1 += x, b.y0 += y, b.y1 += y, b;
    }
    // Where to look for an object that should be in this box: larger for fast ones and after a longer time.
    Part around(const Box& b, float vx, float vy, float dt) const {
        const float size = std::min(b.x1 - b.x0, b.y1 - b.y0), more = 16 + 0.12f * size, x = more + std::fabs(vx) * dt, y = more + std::fabs(vy) * dt;
        // large objects need no fine picture
        return {std::max(0.f, b.x0 - x), std::max(0.f, b.y0 - y), std::min(w_, b.x1 + x), std::min(h_, b.y1 + y), std::max(coarse(), size / 96), 1};
    }
    static bool inside(const Box& b, const Part& p, float slack) { return b.x0 >= p.x0 - slack && b.y0 >= p.y0 - slack && b.x1 <= p.x1 + slack && b.y1 <= p.y1 + slack; }
    Box clipped(Box b) const { return b.x0 = std::clamp(b.x0, 0.f, w_), b.x1 = std::clamp(b.x1, 0.f, w_), b.y0 = std::clamp(b.y0, 0.f, h_), b.y1 = std::clamp(b.y1, 0.f, h_), b; }

    // Adds connected cells that changed outside of the parts in need_.
    void moved() {
        const Changes& c = changes_;
        mark_.assign(size_t(c.w) * size_t(c.h), 0);
        for (int y = 0; y < c.h; y++) for (int x = 0; x < c.w; x++) if (c.at(x, y)) mark_[size_t(y) * size_t(c.w) + size_t(x)] = 1;
        const float k = float(c.cell);
        for (auto& p : need_)
            for (int y = int(p.y0 / k); y < std::min(c.h, int(p.y1 / k) + 1); y++) for (int x = int(p.x0 / k); x < std::min(c.w, int(p.x1 / k) + 1); x++) mark_[size_t(y) * size_t(c.w) + size_t(x)] = 0;
        for (int y = 0; y < c.h; y++) for (int x = 0; x < c.w; x++) if (mark_[size_t(y) * size_t(c.w) + size_t(x)]) {
            int x0 = x, x1 = x, y0 = y, y1 = y;
            stack_.assign(1, {x, y}), mark_[size_t(y) * size_t(c.w) + size_t(x)] = 0;
            while (!stack_.empty()) {
                const auto [a, b] = stack_.back();
                stack_.pop_back();
                x0 = std::min(x0, a), x1 = std::max(x1, a), y0 = std::min(y0, b), y1 = std::max(y1, b);
                for (int v = std::max(0, b - 2); v <= std::min(c.h - 1, b + 2); v++) for (int u = std::max(0, a - 2); u <= std::min(c.w - 1, a + 2); u++)
                    if (uint8_t& m = mark_[size_t(v) * size_t(c.w) + size_t(u)]) m = 0, stack_.push_back({u, v});
            }
            const float mx = std::max(2 * k, 0.25f * k * float(x1 - x0 + 1)), my = std::max(2 * k, 0.25f * k * float(y1 - y0 + 1));
            const float a = k * float(x0) - mx, b = k * float(y0) - my, d = k * float(x1 + 1) + mx, e = k * float(y1 + 1) + my;
            need_.push_back({std::max(0.f, a), std::max(0.f, b), std::min(w_, d), std::min(h_, e), std::max(coarse(), std::min(d - a, e - b) / 96), 1.5f});
        }
    }
    // Is every change at a known object? Then they may move on without a look, as long as the prediction is good.
    bool alone(float dt) {
        need_.clear();
        for (auto& t : tracker_.all()) if (t.lost == 0) {
            need_.push_back(around(expected(t, dt), t.vx, t.vy, dt));
            if (since_ > 1 && fast(t)) return false;
        }
        const size_t known = need_.size();
        moved();
        return need_.size() == known;
    }
    // Has it moved so far since the last detection that a prediction may be wrong?
    bool fast(const Track& t) const { return (t.unseen + 1) * std::hypot(t.vx, t.vy) > 0.4f * std::max(8.f, std::min(t.box.x1 - t.box.x0, t.box.y1 - t.box.y0)); }
    void nothing(float dt, bool moving) {
        out_.clear();
        for (auto& t : tracker_.all()) {
            if (t.lost > 0) t.lost += dt;
            else if (moving && changes_.any(around_box(t, dt))) Tracker::ahead(t, dt);
            else stop(t);
            if (t.lost == 0 && t.sure && t.id) out_.push_back(t);
        }
    }
    Box around_box(const Track& t, float dt) const { const Part a = around(expected(t, dt), t.vx, t.vy, dt); return {a.x0, a.y0, a.x1, a.y1, 0, 0}; }
    static void stop(Track& t) { for (auto& m : t.m) m.v = 0; t.vx = t.vy = 0, t.detection = -1; }

    // One look of the small network at a part of the picture. Boxes that end at its inner edges are pieces of something: they do not count.
    void part(const Picture& p, Part& c) {
        const int across = p.column ? 128 : 2;
        int x0 = int(c.x0) / across * across, y0 = int(c.y0) / 2 * 2;
        const int x1 = std::min(p.w, int(std::ceil(c.x1 / 2)) * 2), y1 = std::min(p.h, int(std::ceil(c.y1 / 2)) * 2);
        const Picture q = p.cut(x0, y0, x1 - x0, y1 - y0);
        c = {float(x0), float(y0), float(x0 + q.w), float(y0 + q.h), std::max(float(q.w) / float(small_.w), float(q.h) / float(small_.h))};
        raw_.clear(), run(small_, q, raw_, small_ms_), looks++;
        for (Box b : raw_) {
            b.x0 += c.x0, b.x1 += c.x0, b.y0 += c.y0, b.y1 += c.y0;
            const float e = 2.5f * c.scale;
            const bool piece = (c.x0 > 0 && b.x0 < c.x0 + e) || (c.y0 > 0 && b.y0 < c.y0 + e) || (c.x1 < w_ && b.x1 > c.x1 - e) || (c.y1 < h_ && b.y1 > c.y1 - e);
            if (piece) { pieces_.push_back(b); continue; }
            // two parts may show the same object
            const auto twin = std::find_if(boxes_.begin(), boxes_.end(), [&](const Box& o) { return same(o, b); });
            if (twin == boxes_.end()) boxes_.push_back(b); else if (overlap(*twin, b) > 0.5f ? twin->score < b.score : area(*twin) < area(b)) *twin = b;
        }
    }
    // Asks for a look at the whole picture next time, but not again and again for something that it does not find either.
    void want() { if (asked_ > 2 * float(o_.every)) want_ = true, asked_ = 0; }
    // Gives the tracker what was found in the parts in done_. Known objects outside of them stay as they are, or move on by prediction if
    // something changed there. all: everything may have moved, there was no comparison.
    void follow(float dt, bool all_moved) {
        parked_.clear();
        auto& all = tracker_.all();
        for (auto& t : all) {
            if (t.lost > 0) continue;
            const Box e = clipped(expected(t, dt));
            const bool looked = std::any_of(done_.begin(), done_.end(), [&](const Part& c) { return inside(e, c, 1); });
            const bool still = !all_moved && !changes_.any(e);
            const bool found = std::any_of(boxes_.begin(), boxes_.end(), [&](const Box& b) { return b.cls == t.box.cls && overlap(b, e) > 0.4f; });
            if (looked && (found || !still)) continue;
            if (found && !still) continue;
            if (still) stop(t); else if (Tracker::ahead(t, dt); fast(t)) want_ = true;
            parked_.push_back(t), t.seen = -1;
        }
        std::erase_if(all, [](const Track& t) { return t.seen < 0; });
        std::erase_if(boxes_, [&](const Box& b) { return std::any_of(parked_.begin(), parked_.end(), [&](const Track& t) { return same(t.box, b); }); });
        for (auto& b : pieces_) if (b.score >= o_.track.fresh) {        // something new that reaches out of the part
            auto known = [&](const Track& t) { const Box e = expected(t, dt); return shared(e, b) > 0.5f * std::min(area(e), area(b)); };
            if (std::none_of(all.begin(), all.end(), known) && std::none_of(parked_.begin(), parked_.end(), known)) want();
        }
        out_ = tracker_.update(boxes_.data(), int(boxes_.size()), dt);
        // a known object that is gone at once deserves a better look
        for (auto& t : all) if (t.sure && t.seen > 5 && t.lost > 0 && t.lost <= dt && t.box.x0 > 4 && t.box.y0 > 4 && t.box.x1 < w_ - 4 && t.box.y1 < h_ - 4) want();
        for (auto& t : parked_) { if (t.sure && t.id) out_.push_back(t); all.push_back(t); }
    }
    // Looks at the parts where something changed. turns: if they are too many, only at the most urgent ones; all: the whole picture moves.
    bool by_change(const Picture& p, float dt, bool turns, bool all = false) {
        need_.clear(), done_.clear(), boxes_.clear(), pieces_.clear();
        for (auto& t : tracker_.all()) if (t.lost == 0) {
            const Box e = expected(t, dt);
            if (!all && !changes_.any(clipped(e))) continue;
            need_.push_back(around(e, t.vx, t.vy, dt + t.unseen));
            // the longer nobody looked and the faster it is for its size, the worse is the prediction
            need_.back().weight = (1 + t.unseen) * (0.3f + 10 * std::hypot(t.vx, t.vy) / std::max(8.f, std::min(e.x1 - e.x0, e.y1 - e.y0)));
        }
        if (!all) moved();
        const int most = affordable();
        if (most < 1) return false;
        if (need_.size() > 40) return turns && !all && by_change(p, dt, true, true);     // changes everywhere
        done_ = cover(need_, small_.w, small_.h, int(w_), int(h_), std::max(1.f, coarse() / 1.5f));
        if (int(done_.size()) > most) {
            if (!turns) return false;
            std::partial_sort(done_.begin(), done_.begin() + most, done_.end(), [](const Part& a, const Part& b) { return a.weight > b.weight; });
            done_.resize(size_t(most));
        }
        for (auto& c : done_) part(p, c);
        if (all && int(done_.size()) < most) { Part whole{0, 0, w_, h_, 0}; part(p, whole); }       // something new may come in anywhere
        if (!all) for (auto& c : done_) changes_.examined({c.x0, c.y0, c.x1, c.y1, 0, 0}, boxes_);
        follow(dt, all);
        return true;
    }
    // The small network looks at the whole picture, and once more at the known objects that it did not find there.
    bool by_small(const Picture& p, float dt) {
        const int most = std::max(affordable(), small_ms_ > 0 ? 0 : 1);
        if (int(0.88 * full_ms_ / std::max(0.01, small_ms_)) < 1 && small_ms_ > 0) return false;
        need_.clear(), done_.clear(), boxes_.clear(), pieces_.clear();
        Part whole{0, 0, w_, h_, 0};
        part(p, whole);
        for (auto& t : tracker_.all()) {
            if (t.lost > 0) continue;
            const Box e = clipped(expected(t, dt));
            if (std::none_of(boxes_.begin(), boxes_.end(), [&](const Box& b) { return b.cls == t.box.cls && b.score > o_.track.low && overlap(b, e) > 0.4f; })) need_.push_back(around(e, t.vx, t.vy, dt));
        }
        if (!need_.empty() && most > 1) {
            done_ = cover(need_, small_.w, small_.h, int(w_), int(h_), std::max(1.f, coarse() / 1.5f));
            if (int(done_.size()) > most - 1) done_.clear();
            for (auto& c : done_) part(p, c);
        }
        follow(dt, true);
        return true;
    }

    Finder full_, small_;
    WatchOptions o_;
    Tracker tracker_;
    Changes changes_;
    float w_ = 0, h_ = 0, since_ = 0, asked_ = 1e6f;
    bool want_ = false, seen_ = false;      // the next look has to be a full one; there was one
    int idle_ = 0, blind_ = 0;              // frames in a row in which the comparison was of no use; so many are not compared now
    double full_ms_ = 0, small_ms_ = 0, spent_ = 0;
    std::vector<Box> boxes_, raw_, pieces_;
    std::vector<Part> need_, done_;
    std::vector<Track> out_, parked_;
    std::vector<uint8_t> mark_;
    std::vector<std::pair<int, int>> stack_;
};
}  // namespace rpy
