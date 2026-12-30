// From logits to detections. A few dozen of the thousands of positions of a network become detections: in lazy mode boxes, angles,
// points and mask coefficients are computed for these alone, after the rest of the network, one pixel at a time. Some networks say
// at every position how likely there is any object; no class can be likelier, so the classes wait for that number too.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include "engine.h"
#include "exact.h"
#include "layers.h"

namespace rpy {
namespace {
constexpr uint32_t kNone = ~0u;
constexpr int kChunk = 16;  // pixels in one piece of work
constexpr float kLowest = 0.02f;    // the scores of tiles are made for thresholds from here on

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87)), vdupq_n_f32(88));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f)), r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693359375f), n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1 / 720.f);
    for (float c : {1 / 120.f, 1 / 24.f, 1 / 6.f, 0.5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

// Expected values of 4 distributions over 0, 1, 2, ..., given as logits.
void expect(const f16* s, int bins, float* d) {
    for (int side = 0; side < 4; side++, s += bins) {
        const float first[4] = {0, 1, 2, 3};
        float32x4_t sum = vdupq_n_f32(0), mean = sum, at = vld1q_f32(first), top = vdupq_n_f32(-65504);
        for (int j = 0; j < bins; j += 4) top = vmaxq_f32(top, vcvt_f32_f16(vld1_f16(s + j)));
        top = vdupq_n_f32(vmaxvq_f32(top));
        for (int j = 0; j < bins; j += 4, at = vaddq_f32(at, vdupq_n_f32(4))) {
            const float32x4_t p = exp4(vsubq_f32(vcvt_f32_f16(vld1_f16(s + j)), top));
            sum = vaddq_f32(sum, p);
            mean = vfmaq_f32(mean, p, at);
        }
        d[side] = vaddvq_f32(mean) / vaddvq_f32(sum);
    }
}

// Sets hit[p] for the pixels p in [p0, p1) of which any channel is above the limit.
void scan(const Map& m, f16 limit, int p0, int p1, uint8_t* hit) {
    const int last = (m.c - 1) / 8 * 8;
    const uint16_t count[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint16x8_t used = vcltq_u16(vld1q_u16(count), vdupq_n_u16(uint16_t(m.c - last)));  // the rest is padding
    for (int p = p0; p < p1; p += 8) {
        V top[8];
        for (int i = 0; i < 8; i++) {
            const f16* s = pixel(m, std::min(p + i, p1 - 1));
            top[i] = vbslq_f16(used, vld1q_f16(s + last), vdupq_n_f16(-65504));
            for (int c = 0; c < last; c += 8) top[i] = vmaxq_f16(top[i], vld1q_f16(s + c));
        }
        for (int n = 4; n; n /= 2) for (int i = 0; i < n; i++) top[i] = vpmaxq_f16(top[2 * i], top[2 * i + 1]);  // one lane per pixel
        uint64_t any = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcgtq_f16(top[0], vdupq_n_f16(limit)))), 0);
        for (int i = p; any && i < p1; i++, any >>= 8) if (any & 1) hit[i] = 1;
    }
}

#else
void expect(const f16* s, int bins, float* d) {
    for (int side = 0; side < 4; side++, s += bins) {
        const float top = *std::max_element(s, s + bins);
        float sum = 0, mean = 0;
        for (int j = 0; j < bins; j++) { const float p = std::exp(s[j] - top); sum += p, mean += p * float(j); }
        d[side] = mean / sum;
    }
}
void scan(const Map& m, f16 limit, int p0, int p1, uint8_t* hit) {
    const int last = (m.c - 1) / 8 * 8;
    for (int p = p0; p < p1; p++) {
        const f16* const s = pixel(m, p);
        bool any = false;
        if (last) {
            V top = vld1q_f16(s);
            for (int c = 8; c < last; c += 8) top = vmaxq_f16(top, vld1q_f16(s + c));
            any = any_above(top, limit);
        }
        for (int c = last; c < m.c; c++) any |= s[c] > limit;      // the rest is padding
        if (any) hit[p] = 1;
    }
}
#endif

// A k x k convolution at n pixels: src holds the k * k input pixels of each. Weights as in conv_direct.
void conv_pixels(const f16* const (*src)[9], int n, int ks, int K, int O, const f16* w, Act act, f16* out, int cs) {
    const f16* rows[kChunk * 9];
    const int calls = (n + kRun - 1) / kRun;
    int first[kChunk / kRun + 2] = {};
    for (int i = 0; i < calls; i++) {  // even split: a call with one or two pixels takes as long as with four
        first[i + 1] = n * (i + 1) / calls;
        const int T = first[i + 1] - first[i];
        for (int k = 0; k < ks; k++) for (int t = 0; t < T; t++) rows[first[i] * ks + k * T + t] = src[first[i] + t][k];
    }
    for (int o = 0, m; o < O; o += m, w += size_t(ks * K + 1) * m) {
        m = O - o <= 8 ? 8 : 16;
        for (int i = 0; i < calls; i++)
            gemm_fn(gemm_kind(act), m == 8, first[i + 1] - first[i])(rows + first[i] * ks, size_t(ks), size_t(K / 8), w, out + first[i] * cs + o, size_t(cs) * kSize, act.floor);
    }
}

// A depthwise 3 x 3 convolution at n pixels, bit for bit as depthwise().
void depthwise_pixels(const f16* const (*src)[9], int n, int C, const f16* w, Act act, f16* out, int cs) {
    const Silu silu;
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c += 8) {
            const f16* v = w + c * 10;
            auto tap = [&](V sum, int j) { return vfmaq_f16(sum, vld1q_f16(src[i][j] + c), vld1q_f16(v + j * 8)); };
            const V zero = vdupq_n_f16(0), a = tap(tap(tap(vld1q_f16(v + 72), 0), 3), 6), b = tap(tap(tap(zero, 1), 4), 7), d = tap(tap(tap(zero, 2), 5), 8);
            const V y = vaddq_f16(vaddq_f16(a, b), d);
            vst1q_f16(out + size_t(i) * cs + c, act == SILU ? silu(y) : act ? vmaxq_f16(y, vdupq_n_f16(act.floor)) : y);
        }
}

float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }
float logit(float p) { return p < 1 ? std::log(p / (1 - p)) : INFINITY; }
}  // namespace

// Decides at loading which maps are left to detect(): those that lead only to boxes and what else belongs to a detection, by operations
// that work on single pixels or 3 x 3 neighbours. Fills levels_, one for each stride: the output that is scanned (the classes, or how
// likely there is any object) and which of its positions are above the threshold; then lists or -1: classes if they are not scanned, boxes, ...
void Engine::defer(bool lazy) {
    const size_t nb = bufs_.size(), n = ops_.size();
    auto buf = [&](uint32_t tensor) { return t_[tensor].buf; };
    const Role scanned = has(OBJECTNESS) ? OBJECTNESS : CLASSES;
    auto place = [&](const Output& o, Level& l) -> int* {       // where the level keeps the list of an output
        switch (o.role) {
        case CLASSES: return scanned == CLASSES ? nullptr : &l.classes;
        case BOX: case BOX_DISTRIBUTIONS: case CENTRES: return &l.boxes;
        case ANGLES: return &l.angles;
        case COEFFICIENTS: return &l.coefs;
        case KEYPOINTS: return &l.points;
        default: return nullptr;
        }
    };
    Level none{};
    auto branch = [&](const Output& o) { return place(o, none) != nullptr; };
    std::vector<bool> graph(nb, !lazy);
    std::vector<size_t> read(nb, n), written(nb, 0);
    for (size_t i = n; i-- > 0;) for (uint32_t t : inputs(ops_[i])) read[buf(t)] = i;
    for (size_t i = 0; i < n; i++) written[buf(ops_[i].out)] = i;
    for (size_t b = 0; b < nb; b++) if (written[b] >= read[b]) graph[b] = true;  // its pixels would not be known in one go
    for (auto& o : outs_)               // a map with two outputs would need two lists
        if (!branch(o) || std::any_of(outs_.begin(), outs_.end(), [&](const Output& q) { return &q != &o && buf(q.tensor) == buf(o.tensor); })) graph[buf(o.tensor)] = true;
    for (bool again = true; again;) {
        again = false;
        for (size_t i = n; i-- > 0;) {
            const Op& o = ops_[i];
            if (!graph[buf(o.out)] && o.s == 1 && (o.k == 1 || o.k == 3) && (o.type == DWCONV || (o.type == CONV && !o.extra))) continue;
            std::vector<uint32_t> all = inputs(o);
            all.push_back(o.out);
            for (uint32_t t : all) if (!graph[buf(t)]) again = graph[buf(t)] = true;
        }
    }

    list_.assign(nb, -1);
    auto start = [&](uint32_t tensor) {
        const Buffer& b = bufs_[buf(tensor)];
        lists_.push_back({tensor, int(b.w), int(b.h), 0, {}, {}, std::vector<int>(size_t(b.w) * b.h, -1)});
        return int(lists_.size()) - 1;
    };
    for (size_t i = 0; i < outs_.size(); i++) {
        const Output& o = outs_[i];
        const Buffer& b = bufs_[buf(o.tensor)];
        if (graph[buf(o.tensor)]) kept_.push_back(buf(o.tensor));
        if (o.role == scanned) levels_.push_back({int(o.stride), int(b.w), int(b.h), int(i)});
        if (o.role == KEYPOINTS) points_ = int(t_[o.tensor].c / 3);
        if (o.role == PROTOTYPES) prototypes_ = i;
    }
    for (auto& l : levels_) {
        l.hit.resize(size_t(l.w) * l.h);
        for (auto& o : outs_) {
            if (!branch(o) || int(o.stride) != l.stride) continue;
            const int at = *place(o, l) = start(o.tensor);
            if (!graph[buf(o.tensor)]) list_[buf(o.tensor)] = at;
        }
    }
    std::sort(levels_.begin(), levels_.end(), [](const Level& a, const Level& b) { return a.stride < b.stride; });
    for (size_t i = n; i-- > 0;) {  // the readers of a map come before it here
        const uint32_t b = buf(ops_[i].out);
        if (graph[b] || list_[b] >= 0) continue;
        int same = -1;              // the list of all its readers, -2 if there is none
        for (auto& o : ops_) if (buf(o.in0) == b) { const int l = o.k == 1 ? list_[buf(o.out)] : -2; same = same == -1 || same == l ? l : -2; }
        list_[b] = same >= 0 ? same : start(ops_[i].out);
    }
    level_of_.assign(n, -1);
    for (size_t i = 0; i < n; i++) {
        Op& o = ops_[i];
        const int to = list_[buf(o.out)], from = list_[buf(o.in0)];
        for (size_t l = 0; l < levels_.size(); l++) if (buf(outs_[size_t(levels_[l].scan)].tensor) == buf(o.out)) level_of_[i] = int(l);
        if (to < 0) continue;
        if (o.type == CONV) o.extra = ON_DEMAND;
        o.quant = kNone;    // 8 bits would not pay for a few pixels
        lists_[size_t(to)].ops.push_back(int(i));
        if (from < 0) kept_.push_back(buf(o.in0));
        if (from < 0 || from == to) continue;
        lists_[size_t(to)].stage = std::max(lists_[size_t(to)].stage, lists_[size_t(from)].stage + 1);
        const Reach r{to, from, int(o.k) / 2};
        if (std::none_of(reach_.begin(), reach_.end(), [&](const Reach& q) { return q.to == r.to && q.from == r.from && q.by == r.by; })) reach_.push_back(r);
    }
    data_.resize(nb);
}

// Looks for detections in the pixels [p0, p1) of logits that were just computed.
void Engine::mark(int op, int p0, int p1) const {
    const int l = level_of_[size_t(op)];
    if (l < 0) return;
    Tensor a = t_[ops_[size_t(op)].out];
    const uint32_t scanned = outs_[size_t(levels_[size_t(l)].scan)].tensor;
    const Tensor& b = t_[scanned];
    const uint32_t end = std::min(a.c0 + a.c, b.c0 + b.c);  // the channels of this operation that count
    a.c0 = std::max(a.c0, b.c0);
    if (a.c0 >= end) return;
    Map m = map(scanned);
    m.p += a.c0 - b.c0;
    m.c = int(end - a.c0);
    scan(m, limit_, p0, p1, levels_[size_t(l)].hit.data());
}

void Engine::take(const Exact& from) {
    if (from.outputs() != outputs() || from.ops().empty()) throw std::runtime_error("outputs of another model");
    for (size_t i = 0; i < outputs(); i++) {
        const Map to = output(i);
        const Exact::View x = from.output(i);
        if (!to.p || x.c != to.c || x.h != to.h || x.w != to.w) throw std::runtime_error("this engine does not keep all outputs, or they are of another model");
        for (int p = 0; p < to.h * to.w; p++) {
            if (role(i) == QUERY_BOXES) memcpy(pixel(to, p), x.at(p), 16);
            else for (int c = 0; c < to.c; c++) pixel(to, p)[c] = f16(x.at(p)[c]);
        }
    }
    taken_ = true;
}

void Engine::mark_taken() {
    if (!scan_) return;
    for (auto& l : levels_) scan(output(size_t(l.scan)), limit_, 0, l.w * l.h, l.hit.data());
}

void Engine::need(int list, int at) {
    Pixels& l = lists_[size_t(list)];
    int& slot = l.slot[size_t(at)];
    if (slot < 0) slot = int(l.at.size()), l.at.push_back(at);
}

inline const f16* Engine::Source::at(int y, int x) const {
    if (y < 0 || x < 0 || y >= h || x >= w) return kZeros;
    const int i = y * w + x;
    return p + size_t(slot ? slot[i] : i) * cs;
}

// Where the pixels of a tensor are: all of them in a map, or those of its list one after the other.
Engine::Source Engine::source(uint32_t tensor) const {
    const Map m = map(tensor);
    const uint32_t b = t_[tensor].buf;
    if (list_[b] < 0) return {m.p, m.w, m.h, size_t(m.cs), nullptr};
    return {data_[b] + t_[tensor].c0, m.w, m.h, size_t(m.cs), lists_[size_t(list_[b])].slot.data()};
}

// Computes the pixels asked for by need(), after those of earlier maps that they depend on.
void Engine::evaluate() {
    for (size_t i = reach_.size(); i-- > 0;) {
        const Reach& r = reach_[i];
        const Pixels& to = lists_[size_t(r.to)];
        for (int p : to.at)
            for (int y = std::max(0, p / to.w - r.by); y <= std::min(to.h - 1, p / to.w + r.by); y++)
                for (int x = std::max(0, p % to.w - r.by); x <= std::min(to.w - 1, p % to.w + r.by); x++) need(r.from, y * to.w + x);
    }
    size_t total = 32;
    auto size = [&](size_t b) { return list_[b] < 0 ? 0 : (lists_[size_t(list_[b])].at.size() * size_t(round_up(int(bufs_[b].c), 8)) + 31) / 32 * 32; };
    for (size_t b = 0; b < bufs_.size(); b++) total += size(b);
    if (data_store_.size() < total) data_store_.resize(total);
    f16* next = reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(data_store_.data()) + 63) & ~uintptr_t(63));
    for (size_t b = 0; b < bufs_.size(); b++) data_[b] = next, next += size(b);

    struct Job { const Pixels* l; int a, b; };
    std::vector<Job> jobs;
    for (int s = 0, more = 1; more; s++) {  // stage by stage: a list waits for those it reads
        jobs.clear(), more = 0;
        for (auto& l : lists_) {
            const int n = l.ops.empty() ? 0 : int(l.at.size());
            more |= n && l.stage > s;
            if (l.stage == s) for (int a = 0; a < n; a += kChunk) jobs.push_back({&l, a, std::min(n, a + kChunk)});
        }
        pool_.run(int(jobs.size()), [&](int j) { const FlushSubnormals zero; for (int op : jobs[size_t(j)].l->ops) compute(op, jobs[size_t(j)].a, jobs[size_t(j)].b); });
    }
}

// One operation at the pixels [a, b) of the list of its output.
void Engine::compute(int op, int a, int b) const {
    const Op& o = ops_[size_t(op)];
    const Pixels& l = lists_[size_t(list_[t_[o.out].buf])];
    const Source x = source(o.in0), y = source(o.out);
    const f16* src[kChunk][9];
    const int k = int(o.k), n = b - a, K = round_up(int(t_[o.in0].c), 8), O = round_up(int(t_[o.out].c), 8);
    for (int i = 0; i < n; i++) {
        const int py = l.at[size_t(a + i)] / l.w - k / 2, px = l.at[size_t(a + i)] % l.w - k / 2;
        for (int j = 0; j < k * k; j++) src[i][j] = x.at(py + j / k, px + j % k);
    }
    const f16* w = w_ + w_off_[size_t(op)];
    f16* out = const_cast<f16*>(y.p) + size_t(a) * y.cs;
    if (o.type == CONV) conv_pixels(src, n, k * k, K, O, w, act(size_t(op)), out, int(y.cs));
    else depthwise_pixels(src, n, O, w, act(size_t(op)), out, int(y.cs));
}

const std::vector<Detection>& Engine::detect(float threshold, float iou, int most) {
    if (std::any_of(outs_.begin(), outs_.end(), [](const Output& o) { return o.role == QUERY_BOXES; })) return best_queries(threshold, most);
    struct Found { float v; int level, at, cls; };  // v: logit of the class, or the score if objectness is a part of it
    if (levels_.empty() || std::any_of(levels_.begin(), levels_.end(), [](const Level& l) { return l.boxes < 0; }))
        throw std::runtime_error(has(SCORES) ? "this network classifies whole pictures: use classify()" : "the model does not tell which outputs are classes and boxes: convert it again");
    threshold = std::clamp(threshold, 0.f, 1.f);
    const float limit = logit(threshold);
    limit_ = f16(limit - std::fabs(limit) * 0.002f);  // a little below: the exact comparison follows
    for (auto& l : levels_) std::fill(l.hit.begin(), l.hit.end(), 0);
    scan_ = true, some_ = gate && threshold >= kLowest;
    const std::array<float, 4> asked{threshold, iou, float(most), float(gate)};
    may_rest_ = asked == asked_, rested_ = false, asked_ = asked;
    run();
    scan_ = some_ = may_rest_ = false;
    if (rested_) return found_;

    const Level& first = levels_[0];
    const bool nms = this->nms(), objectness = first.classes >= 0;
    std::vector<Found> all;
    auto forget = [&] { for (auto& l : lists_) { for (int p : l.at) l.slot[size_t(p)] = -1; l.at.clear(); } };
    auto values = [&](int list, int at) { const Pixels& l = lists_[size_t(list)]; return source(l.tensor).at(at / l.w, at % l.w); };
    auto each = [&](auto&& f) {     // every position above the threshold in the scanned maps
        for (size_t l = 0; l < levels_.size(); l++) {
            const auto& hit = levels_[l].hit;
            for (auto h = std::find(hit.begin(), hit.end(), 1); h != hit.end(); h = std::find(h + 1, hit.end(), 1)) f(int(l), int(h - hit.begin()));
        }
    };
    forget();
    if (objectness) {
        each([&](int l, int p) { need(levels_[size_t(l)].classes, p); });
        evaluate();
    }
    const int classes = int(t_[objectness ? lists_[size_t(first.classes)].tensor : outs_[size_t(first.scan)].tensor].c);
    each([&](int l, int p) {
        const f16* s = pixel(output(size_t(levels_[size_t(l)].scan)), p);
        const float object = objectness ? sigmoid(float(s[0])) : 1, least = objectness ? logit(threshold / object) : limit;
        if (objectness) s = values(levels_[size_t(l)].classes, p);
        for (int c = 0; c < classes; c++) if (const float v = float(s[c]); v > least) all.push_back({objectness ? object * sigmoid(v) : v, l, p, c});
    });
    const size_t top = size_t(std::max(0, most));
    auto better = [](const Found& a, const Found& b) { return a.v != b.v ? a.v > b.v : std::tie(a.level, a.at, a.cls) < std::tie(b.level, b.at, b.cls); };
    if (!nms && all.size() > top) std::nth_element(all.begin(), all.begin() + ptrdiff_t(top), all.end(), better), all.resize(top);
    std::sort(all.begin(), all.end(), better);

    // What does not decide which detections remain is computed for these alone.
    auto rest = [&](const Found& q) { for (int list : {levels_[size_t(q.level)].coefs, levels_[size_t(q.level)].points}) if (list >= 0) need(list, q.at); };
    forget();
    for (auto& q : all) {
        need(levels_[size_t(q.level)].boxes, q.at);
        if (first.angles >= 0) need(levels_[size_t(q.level)].angles, q.at);
        if (!nms) rest(q);
    }
    evaluate();
    std::vector<std::vector<Detection>> box(levels_.size());  // of every position in the list
    const bool has_centres = has(CENTRES);
    for (size_t l = 0; l < levels_.size(); l++) {
        const Pixels& b = lists_[size_t(levels_[l].boxes)];
        const float stride = float(levels_[l].stride);
        for (int p : b.at) {
            const float x = float(p % b.w) + 0.5f, y = float(p / b.w) + 0.5f;
            const f16* v = values(levels_[l].boxes, p);
            float d[4] = {v[0], v[1], v[2], v[3]};      // left, top, right, bottom
            if (has_centres) {
                const float w = std::exp(d[2]) / 2, h = std::exp(d[3]) / 2;
                d[2] = w + d[0], d[3] = h + d[1], d[0] = w - d[0], d[1] = h - d[1];
            } else if (t_[b.tensor].c > 4) expect(v, int(t_[b.tensor].c) / 4, d);
            const float angle = first.angles < 0 ? 0 : float(*values(levels_[l].angles, p));
            if (turns()) {                              // the same size around the turned centre
                const float cx = (d[2] - d[0]) / 2, cy = (d[3] - d[1]) / 2, c = std::cos(angle), s = std::sin(angle);
                const float mx = cx * c - cy * s - cx, my = cx * s + cy * c - cy;
                d[0] -= mx, d[2] += mx, d[1] -= my, d[3] += my;
            }
            box[l].push_back({(x - d[0]) * stride, (y - d[1]) * stride, (x + d[2]) * stride, (y + d[3]) * stride, 0, 0, angle});
        }
    }

    found_.clear();
    std::vector<int> last(size_t(classes), -1), before;     // the detections kept so far, chained by class
    std::vector<Turned> shapes;
    std::vector<Found> kept;
    for (auto& q : all) {
        if (kept.size() == top) break;
        Detection d = box[size_t(q.level)][size_t(lists_[size_t(levels_[size_t(q.level)].boxes)].slot[size_t(q.at)])];
        d.score = objectness ? q.v : sigmoid(q.v), d.cls = q.cls;
        const Turned shape = nms && first.angles >= 0 ? turned(d) : Turned{};
        int other = nms ? last[size_t(q.cls)] : -1;
        while (other >= 0 && (first.angles >= 0 ? overlap(shapes[size_t(other)], shape) : overlap(found_[size_t(other)], d)) <= iou) other = before[size_t(other)];
        if (other >= 0) continue;
        before.push_back(last[size_t(q.cls)]);
        last[size_t(q.cls)] = int(kept.size());
        kept.push_back(q);
        found_.push_back(d);
        shapes.push_back(shape);
    }
    const bool masks = first.coefs >= 0;
    if (nms && (masks || points_)) {
        forget();
        for (auto& q : kept) rest(q);
        evaluate();
    }
    const size_t n = masks ? size_t(output(prototypes_).cs) : 0;
    coef_.assign(kept.size() * n, 0);
    point_.clear();
    for (size_t i = 0; i < kept.size(); i++) {
        const Level& l = levels_[size_t(kept[i].level)];
        if (masks) {
            const f16* v = values(l.coefs, kept[i].at);
            for (size_t c = 0; c < t_[lists_[size_t(l.coefs)].tensor].c; c++) coef_[i * n + c] = tanh() ? f16(std::tanh(float(v[c]))) : v[c];
        }
        const f16* v = points_ ? values(l.points, kept[i].at) : nullptr;
        const float x = float(kept[i].at % l.w) + 0.5f, y = float(kept[i].at / l.w) + 0.5f, stride = float(l.stride);
        for (int k = 0; k < points_; k++, v += 3) point_.push_back({(x + float(v[0])) * stride, (y + float(v[1])) * stride, sigmoid(float(v[2]))});
    }
    return found_;
}

const std::vector<Class>& Engine::classify(int most) {
    const auto scores = std::find_if(outs_.begin(), outs_.end(), [](const Output& o) { return o.role == SCORES; });
    if (scores == outs_.end()) throw std::runtime_error("this network does not classify whole pictures: use detect()");
    run();
    const Map m = map(scores->tensor);
    class_.clear();
    const float top = float(*std::max_element(m.p, m.p + m.c));
    float sum = 0;
    for (int c = 0; c < m.c; c++) class_.push_back({std::exp(float(m.p[c]) - top), c}), sum += class_.back().score;
    for (auto& c : class_) c.score /= sum;
    const auto end = class_.begin() + std::clamp(most, 0, m.c);
    std::partial_sort(class_.begin(), end, class_.end(), [](const Class& a, const Class& b) { return a.score != b.score ? a.score > b.score : a.cls < b.cls; });
    class_.erase(end, class_.end());
    return class_;
}

Mask Engine::mask(size_t i) const {
    if (coef_.empty()) return {};       // the network has no masks
    const Map p = output(prototypes_);
    const Detection& d = found_.at(i);
    const f16* k = coefficients(i);
    const float s = float(width_) / float(p.w);
    auto cell = [&](float v, int end) { return int(std::clamp(v, 0.f, float(end))); };
    Mask m{cell(std::floor(d.x0 / s), p.w), cell(std::floor(d.y0 / s), p.h), 0, 0, {}};
    m.w = std::max(0, cell(std::ceil(d.x1 / s), p.w) - m.x), m.h = std::max(0, cell(std::ceil(d.y1 / s), p.h) - m.y);
    m.v.resize(size_t(m.w) * m.h + 8);
    for (int y = 0; y < m.h; y++)
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        for (int x = 0; x < m.w; x++) {
            const f16* const q = pixel(p, (m.y + y) * p.w + m.x + x);
            V sum = vdupq_n_f16(0);
            for (int c = 0; c < p.cs; c += 8) sum = vfmaq_f16(sum, vld1q_f16(q + c), vld1q_f16(k + c));
            m.v[size_t(y) * m.w + x] = vaddvq_f16(sum);
        }
#else
        for (int x = 0; x < m.w; x += 8) {  // 8 products of vectors at a time; what is too much is overwritten by the next row
            V sum[8];
            for (int j = 0; j < 8; j++) {
                const f16* q = pixel(p, (m.y + y) * p.w + std::min(m.x + x + j, p.w - 1));
                sum[j] = vmulq_f16(vld1q_f16(q), vld1q_f16(k));
                for (int c = 8; c < p.cs; c += 8) sum[j] = vfmaq_f16(sum[j], vld1q_f16(q + c), vld1q_f16(k + c));
            }
            for (int n = 4; n; n /= 2) for (int j = 0; j < n; j++) sum[j] = vpaddq_f16(sum[2 * j], sum[2 * j + 1]);
            vst1q_f16(&m.v[size_t(y) * m.w + x], sum[0]);
        }
#endif
    m.v.resize(size_t(m.w) * m.h);
    return m;
}
}  // namespace rpy
