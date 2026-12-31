#include "capi.h"

#include <cstring>
#include <memory>
#include <string>

#include "draw.h"
#include "engine.h"
#include "flow.h"
#include "half.h"
#include "track.h"
#include "video.h"
using namespace rpy;

struct rpy_model {
    Engine net;
    Letterbox at{};
    std::vector<Mask> masks{};
    int cells = 0;                  // per row of the mask prototypes
    size_t found = 0;               // by the last rpy_detect()
    rpy_model(const char* path, int threads, bool raw) : net(path, threads, true, !raw) {}
};
struct rpy_tracker { Tracker t; };
struct rpy_video {
    std::unique_ptr<Source> source;
    std::unique_ptr<Ahead<Frame>> ahead{};      // decodes while the network works; a camera never waits: the newest frame counts
    Frame frame{};
};

namespace {
thread_local std::string error;

template <class F> auto guarded(F&& f) -> decltype(f()) {
    try { return f(); }
    catch (const std::bad_alloc&) { error = "not enough memory"; }
    catch (const std::exception& e) { error = e.what(); }
    catch (...) { error = "unknown failure"; }
    if constexpr (std::is_pointer_v<decltype(f())>) return nullptr; else return -1;
}

Picture picture(const rpy_picture* q) {
    if (!q || !q->y || q->w < 1 || q->h < 1 || q->w > 1 << 24 || q->h > 1 << 24 || q->kind < 0 || q->kind > Picture::BGR) throw std::invalid_argument("not a picture");
    Picture p;
    p.y = q->y, p.uv = q->uv, p.v = q->v, p.w = q->w, p.h = q->h, p.line = size_t(q->line), p.column = size_t(q->column);
    p.kind = Picture::Kind(q->kind), p.bt601 = q->bt601, p.full = q->full;
    if (!p.column && q->line < p.wide()) throw std::invalid_argument("the rows of the picture overlap");
    return p;
}
rpy_picture plain(const Picture& p) { return {p.y, p.uv, p.v, int64_t(p.line), int64_t(p.column), p.w, p.h, p.kind, p.bt601, p.full}; }

// Masks go to the caller in 16 bits, whatever the engine computes in.
std::vector<f16> halves(const uint16_t* p, size_t n) {
    std::vector<f16> v(n);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    memcpy(v.data(), p, 2 * n);
#else
    for (size_t i = 0; i < n; i++) v[i] = from_half(p[i]);
#endif
    return v;
}

// Bytes that are 1 where something was drawn.
class Plane {
public:
    Plane(uint8_t* p, int w, int h) : p_(p), w_(w), h_(h) {}
    int width() const { return w_; }
    int height() const { return h_; }
    void colour(Colour) {}
    void span(int x0, int x1, int y, bool) { memset(p_ + size_t(y) * size_t(w_) + x0, 1, size_t(x1 - x0)); }
private:
    uint8_t* p_;
    int w_, h_;
};
}  // namespace

extern "C" {
const char* rpy_error(void) { return error.c_str(); }
int rpy_version(void) { return 1; }

rpy_model* rpy_open(const char* path, int threads, int raw) {
    return guarded([&] {
        if (threads < 1 || threads > 64) throw std::invalid_argument("threads: 1 to 64");
        auto m = std::make_unique<rpy_model>(path, threads, raw != 0);
        for (size_t i = 0; i < m->net.outputs(); i++) if (m->net.role(i) == PROTOTYPES) m->cells = m->net.output(i).w;
        return m.release();
    });
}
void rpy_close(rpy_model* m) { delete m; }

int rpy_about(const rpy_model* m, rpy_info* to) {
    return guarded([&] {
        const Engine& e = m->net;
        *to = {e.width(), e.height(), 0, e.points(), e.has(SCORES), m->cells, e.has(ANGLES), e.stretched(), int(e.outputs())};
        for (size_t i = 0; i < e.outputs(); i++) if (e.role(i) == CLASSES || e.role(i) == SCORES) to->classes = int(e.output(i).c);
        return 0;
    });
}

int rpy_detect(rpy_model* m, const rpy_picture* p, float threshold, float iou, int most, float* out) {
    return guarded([&] {
        Engine& e = m->net;
        m->found = 0;
        m->at = e.picture(picture(p));
        struct Forget { Engine& e; ~Forget() { e.input(); } } after{e};     // the picture belongs to the caller
        const auto& found = e.detect(threshold, iou, most);
        for (size_t i = 0; i < found.size(); i++) {
            const Detection d = found[i].angle != 0 ? m->at.whole(found[i]) : m->at.back(found[i]);
            for (float v : {d.x0, d.y0, d.x1, d.y1, d.score, float(d.cls), d.angle}) *out++ = v;
            for (int k = 0; k < e.points(); k++) { const Point& q = e.keypoints(i)[k]; *out++ = m->at.px(q.x), *out++ = m->at.py(q.y), *out++ = q.score; }
        }
        return int(m->found = found.size());
    });
}

int rpy_classify(rpy_model* m, const rpy_picture* q, int most, float* out) {
    return guarded([&] {
        Engine& e = m->net;
        m->found = 0;
        const Picture p = picture(q);       // these networks learnt from the middle of pictures, without grey borders
        const int64_t side = std::min(int64_t(p.w) * e.height(), int64_t(p.h) * e.width());
        const int w = int(side / e.height()), h = int(side / e.width());
        e.picture(p.cut((p.w - w) / 2, (p.h - h) / 2, w, h));
        struct Forget { Engine& e; ~Forget() { e.input(); } } after{e};
        const auto& found = e.classify(most);
        for (auto& c : found) *out++ = float(c.cls), *out++ = c.score;
        return int(found.size());
    });
}

int64_t rpy_masks(rpy_model* m, int32_t (*size)[2], float (*place)[4]) {
    return guarded([&]() -> int64_t {
        if (!m->cells) throw std::invalid_argument("the network has no masks");
        const float cell = float(m->net.width()) / float(m->cells);
        int64_t all = 0;
        m->masks.clear();
        for (size_t i = 0; i < m->found; i++) {
            m->masks.push_back(m->net.mask(i));
            const Mask& k = m->masks.back();
            size[i][0] = k.w, size[i][1] = k.h, all += int64_t(k.v.size());
            place[i][0] = m->at.px(float(k.x) * cell), place[i][1] = m->at.py(float(k.y) * cell), place[i][2] = cell / m->at.sx, place[i][3] = cell / m->at.sy;
        }
        return all;
    });
}
int rpy_cells(const rpy_model* m, uint16_t* out) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    for (auto& k : m->masks) if (!k.v.empty()) memcpy(out, k.v.data(), k.v.size() * 2), out += k.v.size();
#else
    for (auto& k : m->masks) for (float v : k.v) *out++ = to_half(v);
#endif
    return 0;
}
int rpy_fill(const uint16_t* cells, const int32_t size[2], const float s[4], const float box[4], uint8_t* out, int w, int h) {
    return guarded([&] {
        if (size[0] > 0 && size[1] > 0) Painter{Plane(out, w, h)}.mask(halves(cells, size_t(size[0]) * size_t(size[1])).data(), size[0], size[1], s[0], s[1], s[2], s[3], box[0], box[1], box[2], box[3]);
        return 0;
    });
}

float rpy_bytes(const float* x, int64_t n, const float factor[3], const float term[3], uint8_t* out) {
    float worst = 0;
    for (int c = 0; c < 3; c++, x += n) {
        const float f = factor[c], t = term[c];
        float far = 0;
        for (int64_t i = 0; i < n; i++) {
            const float v = x[i] * f + t, b = std::min(std::max(v, 0.f), 255.f), r = float(int(b + 0.5f));
            far = std::max(far, std::fabs(v - r));
            out[3 * i + c] = uint8_t(int(r));
        }
        worst = std::max(worst, far);
    }
    return worst;
}
int rpy_run(rpy_model* m, const rpy_picture* q) {
    return guarded([&] {
        const Picture p = picture(q);
        if (p.w != m->net.width() || p.h != m->net.height()) throw std::invalid_argument("the picture has to have the size of the network");
        m->net.picture(p);
        struct Forget { Engine& e; ~Forget() { e.input(); } } after{m->net};
        m->net.run();
        return 0;
    });
}
int rpy_shape(const rpy_model* m, int output, int32_t shape[3]) {
    return guarded([&] {
        if (output < 0 || size_t(output) >= m->net.outputs()) throw std::invalid_argument("no such output");
        const Map a = m->net.output(size_t(output));
        shape[0] = m->net.role(size_t(output)) == QUERY_BOXES ? 4 : int(a.c), shape[1] = int(a.h), shape[2] = int(a.w);
        return 0;
    });
}
int rpy_output(const rpy_model* m, int output, float* out) {
    return guarded([&] {
        if (output < 0 || size_t(output) >= m->net.outputs()) throw std::invalid_argument("no such output");
        const Map a = m->net.output(size_t(output));
        if (!a.p) throw std::invalid_argument("the model was not opened for its output maps");
        const bool boxes = m->net.role(size_t(output)) == QUERY_BOXES;          // 4 floats in the place of 8 channels
        const size_t n = size_t(a.h) * size_t(a.w), channels = boxes ? 4 : size_t(a.c);
        for (size_t i = 0; i < n; i++) {
            const f16* v = a.p + i * size_t(a.cs);
            for (size_t c = 0; c < channels; c++) out[c * n + i] = boxes ? reinterpret_cast<const float*>(v)[c] : float(v[c]);
        }
        return 0;
    });
}

int rpy_draw(const rpy_picture* p, int n, const float* v, int points, const int32_t* ids, const char* const* texts, const uint16_t* cells, const int32_t (*size)[2],
             const float (*place)[4], int lines, const char* const* line) {
    return guarded([&] {
        std::vector<Shown> all;
        for (int i = 0; i < n; i++) {
            Shown s;
            s.box = {v[0], v[1], v[2], v[3], v[4], int(v[5])}, s.angle = v[6], v += 7;
            for (int k = 0; k < points; k++, v += 3) s.points.push_back({v[0], v[1], v[2]});
            s.id = ids ? ids[i] : 0, s.text = texts[i];
            if (cells) {
                const size_t count = size_t(size[i][0]) * size_t(size[i][1]);
                const std::vector<f16> v = halves(cells, count);
                s.mask.assign(v.begin(), v.end()), cells += count;
                s.mw = size[i][0], s.mh = size[i][1], s.mx = place[i][0], s.my = place[i][1], s.sx = place[i][2], s.sy = place[i][3];
            }
            all.push_back(std::move(s));
        }
        const Picture to = picture(p);
        Painter painter{PictureTarget(to)};
        draw(painter, all, std::vector<std::string>(line, line + lines), look(to.h));
        return 0;
    });
}

rpy_tracker* rpy_track(float high, float low, float fresh) {
    return guarded([&] {
        TrackerOptions o;
        o.high = high, o.low = low, o.fresh = fresh;
        return new rpy_tracker{Tracker(o)};
    });
}
void rpy_track_end(rpy_tracker* t) { delete t; }
int rpy_follow(rpy_tracker* t, const float* v, int n, int columns, float dt, float (*out)[6]) {
    return guarded([&] {
        std::vector<Box> boxes;
        for (int i = 0; i < n; i++, v += columns) boxes.push_back({v[0], v[1], v[2], v[3], v[4], int(v[5])});
        const auto& found = t->t.update(boxes.data(), n, dt);
        for (auto& k : found) for (int j = 0; float a : {float(k.detection), float(k.id), k.box.x0, k.box.y0, k.box.x1, k.box.y1}) out[&k - found.data()][j++] = a;
        return int(found.size());
    });
}

rpy_video* rpy_play(const char* name, int w, int h, double* fps) {
    return guarded([&] {
        const std::string s = name;
        const bool camera = s.rfind("/dev/", 0) == 0 || s == "pi" || s.rfind("pi:", 0) == 0;
        auto v = std::make_unique<rpy_video>();
        if (camera) v->source = std::make_unique<Camera>(s, w, h, *fps); else v->source = std::make_unique<Video>(s);
        *fps = v->source->fps;
        v->ahead = std::make_unique<Ahead<Frame>>([source = v->source.get()]() -> std::optional<Frame> {
            Frame f;
            if (!source->next(f)) return {};
            return f;
        }, v->source->live ? 1 : 3, v->source->live);
        return v.release();
    });
}
void rpy_stop(rpy_video* v) { delete v; }
int rpy_next(rpy_video* v, rpy_picture* p, double* time, int64_t* number) {
    return guarded([&] {
        v->frame = {};
        auto next = v->ahead->next();
        if (!next) return 0;
        v->frame = std::move(*next);
        *p = plain(v->frame.picture), *time = v->frame.time, *number = v->frame.number;
        return 1;
    });
}
int64_t rpy_copy(const rpy_picture* q, uint8_t* memory, rpy_picture* to) {
    return guarded([&]() -> int64_t {
        const Picture p = picture(q);
        if (memory) *to = plain(p.copy(memory));
        return int64_t(p.bytes());
    });
}
int rpy_colours(const rpy_picture* q, uint8_t* out, int bgr) {
    return guarded([&] {
        const Picture p = picture(q);
        Input in(p.w, p.h);             // scaled to its own size
        Input::Scratch s;
        in.set(p), in.start(s);
        for (int r = 0; r < p.h; r++, out += 3 * size_t(p.w)) {
            in.row(r, reinterpret_cast<int8_t*>(out), s);
            for (size_t i = 0; i < 3 * size_t(p.w); i++) out[i] ^= 128;
            if (bgr) for (size_t x = 0; x < size_t(p.w); x++) std::swap(out[3 * x], out[3 * x + 2]);
        }
        return 0;
    });
}
}
