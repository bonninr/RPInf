// Layers of transformer networks in the engine: what a model says about them, how they are cut into stripes and what those read.
// The model file describes them in tools/detr.py and tools/dfine.py.
#include "tokens.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "engine.h"
#include "half.h"

namespace rpy {
namespace {
constexpr uint32_t kNone = ~0u;
enum Before { NORMED = 1, SHIFTED = 2 };    // k of LINEAR and FEED: the input is normalized; in1 is added to it before
size_t up16(size_t n) { return (n + 15) & ~size_t(15); }
// Numbers that are in fp16 in the file.
void from_halves(const void* from, f16* to, size_t n) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    memcpy(to, from, 2 * n);
#else
    const uint16_t* const h = static_cast<const uint16_t*>(from);
    for (size_t i = 0; i < n; i++) to[i] = from_half(h[i]);
#endif
}
}  // namespace

// Where the parts of the weights of an operation lie after packing, in elements.
struct Engine::Parts : Layout {
    Product p[2] = {};
    size_t scale_at = 0, table_at = 0;
    size_t size = 0;
};

Engine::Parts Engine::parts(const Op& o) const {
    Parts q{layout(o)};
#if defined __aarch64__
    const bool dot = q.dot;
#else
    const bool dot = false;         // 8-bit weights take part in products of 16 bits
#endif
    for (int i = 0; i < q.products; i++) q.p[i] = {q.k[i], q.n[i], dot, nullptr};
    size_t at = q.norm ? up16(norm_size(q.norm)) : 0;
    q.scale_at = at, at += up16(size_t(q.scale));
    q.table_at = at, at += up16(q.halves ? q.table : q.table * 4 / kSize);
    const f16* const w = w_ + (w_ ? w_off_[size_t(&o - ops_.data())] : 0);
    for (int i = 0; i < q.products; i++) q.p[i].w = w + at, at += (q.p[i].size() + 31) & ~size_t(31);
    q.size = (at + 31) & ~size_t(31);
    return q;
}

// All stripes of an attention layer need its keys and values in another layout, so that is a layer of its own: one row per window and head.
void Engine::prepare_tokens() {
    for (size_t i = 0; i < ops_.size(); i++) {
        Op o = ops_[i];
        if (o.type == WINDOWS) tokens_ = int(bufs_[t_[o.out].buf].h), window_ = tokens_ / int(o.s * o.s);
        if (o.type != ATTEND) continue;
        const int n = int(o.s), kd = int(t_[o.in1].c / o.k), dv = int(t_[third(o)].c / o.k);
        const uint32_t size = uint32_t(o.quant != kNone ? packed_dot_size(n, kd, dv) : packed_size(n, kd, dv));
        const Buffer& x = bufs_[t_[o.in0].buf];
        bufs_.push_back({size, o.k * (x.h * x.w / o.s), 1});
        t_.push_back({uint32_t(bufs_.size() - 1), 0, size});
        o.type = PACK, o.in0 = o.in1, o.in1 = third(o), o.out = uint32_t(t_.size() - 1), o.border = kNone;
        ops_[i].in1 = o.out, ops_[i].border = kNone;
        ops_.insert(ops_.begin() + ptrdiff_t(i++), o);
    }
}

size_t Engine::token_weights(const Op& o) const { return parts(o).size; }

void Engine::pack_token(size_t i, const float* values) {
    const Op& o = ops_[i];
    const Parts q = parts(o);
    const float* v = values + o.weights;
    f16* const w = w_ + w_off_[i];
    if (q.norm) {
        for (int c = 0; c < 2 * q.norm; c++) w[c] = f16(v[c]);
        memcpy(w + 2 * q.norm, v + 2 * q.norm, 4);
        v += 2 * q.norm + 1;
    }
    for (int c = 0; c < q.scale; c++) w[q.scale_at + size_t(c)] = f16(*v++);
    if (q.halves) from_halves(v, w + q.table_at, q.table); else memcpy(w + q.table_at, v, q.table * 4);
    v += q.halves ? (q.table + 1) / 2 : q.table;
    for (int j = 0; j < q.products; j++) {
        const Product& p = q.p[j];
        const size_t k = size_t(p.k), n = size_t(p.n);
        const int O = round_up(p.n, 8);
        f16* d = const_cast<f16*>(p.w);
#ifndef __aarch64__
        std::vector<float> from(n * k), bias(n);
        if (q.dot) {                                // back to floats; the bytes of the picture come in 256ths, without the scales of the file
            const float *inv = v, *zero = v + k, *out = zero + k;
            const int8_t* const w8 = reinterpret_cast<const int8_t*>(out + 3 * n);
            for (size_t c = 0; c < n; c++) {
                double sum = 0;
                for (size_t in = 0; in < k; in++) from[c * k + in] = float(w8[c * k + in]) * out[c] * (o.type == PATCH ? 256 : inv[in]), sum += double(w8[c * k + in]) * double(zero[in]);
                bias[c] = o.type == PATCH ? float(double(out[2 * n + c]) - double(out[c]) * sum) : out[2 * n + c];
            }
        } else from_halves(v + n, from.data(), n * k), memcpy(bias.data(), v, n * 4);
        for (int g = 0, m; g < O; g += m, d += pairs_size(p.k, m)) {
            m = O - g <= 8 ? 8 : 16;
            pack_pairs(d, m, p.k, [&](int c, int in) { return size_t(g + c) < n ? from[size_t(g + c) * k + size_t(in)] : 0.f; }, [&](int c) { return size_t(g + c) < n ? bias[size_t(g + c)] : 0.f; });
        }
#else
        if (p.dot) {
            const float *inv = v, *zero = v + k, *out = zero + k;
            const int8_t* const from = reinterpret_cast<const int8_t*>(out + 3 * n);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            std::vector<DotOutput> outputs(static_cast<size_t>(O));
            const float* const next = o.type == FEED && j == 0 ? v + q.values(p.k, p.n) : nullptr;      // what quantizes the inputs of the second product
            for (size_t c = 0; c < n; c++) outputs[c] = {double(out[c]), double(out[n + c]), double(out[2 * n + c]), next ? next[c] : 0, next ? next[n + c] : 0};
            const std::vector<int> z(zero, zero + k);
            pack_scales(inv, zero, p.k, d);
            dot_groups(p.k, O, reinterpret_cast<const char*>(d + 2 * k), [&](int g, bool eight, const char* to) {
                pack_group(const_cast<char*>(to), eight ? 8 : 16, p.k, true, &outputs[size_t(g)], z.data(), [&](int c, int in) { return size_t(g + c) < n ? int(from[size_t(g + c) * k + size_t(in)]) : 0; }); });
#else
            auto weight = [&](int c, int in) { return size_t(c) < n ? int(from[size_t(c) * k + size_t(in)]) : 0; };
            pack_byte_scales(inv, zero, p.k, d), d += 2 * k;
            for (int g = 0, m; g < O; g += m) {
                m = O - g <= 8 ? 8 : 16;
                pack_bytes(d, m, p.k, [&](int c, int in) { return weight(g + c, in); }, [&](int c) {
                    if (size_t(g + c) >= n) return 0.;
                    double sum = 0;
                    for (int in = 0; in < p.k; in++) sum += double(weight(g + c, in)) * double(zero[in]);
                    return double(out[2 * n + size_t(g + c)]) - double(out[g + c]) * sum;
                }, [&](int c) { return size_t(g + c) < n ? out[g + c] : 0.f; });
                d += bytes_size(p.k, m);
            }
#endif
        } else {
            std::vector<f16> from(n * k);
            from_halves(v + n, from.data(), n * k);
            for (int g = 0, m; g < O; g += m) {
                m = O - g <= 8 ? 8 : 16;
                for (int c = 0; c < m; c++) *d++ = g + c < p.n ? f16(v[g + c]) : f16(0);
                for (size_t in = 0; in < k; in++) for (int c = 0; c < m; c++) *d++ = g + c < p.n ? from[size_t(g + c) * k + in] : f16(0);
            }
        }
#endif
        v += q.values(p.k, p.n);
    }
}

// Stripes of tokens serve about 48 at a time, so that each group of weights is read once for all of them. None reaches across two windows.
std::vector<std::array<int, 2>> Engine::token_stripes(const Op& o) const {
    const Buffer& y = bufs_[t_[o.out].buf];
    const int h = int(y.h);
    if (o.type == TOPK || o.type == MOVE || o.type == CONSTANT) return {{0, h}};
    // In 8 bits smaller ones before layers that wait for all windows, and at the end: less time in which some cores have nothing left to do.
    size_t next = size_t(&o - ops_.data());
    while (next < ops_.size() && ops_[next].type != ATTEND) next++;
    const bool last = o.type == FEED && (next == ops_.size() || int(ops_[next].s) != window_);
    const int part = h == tokens_ ? window_ : h, at_once = y.w > 1 ? h > 40 ? 4 : 2 : o.type == PACK ? 2 : h == tokens_ ? (layout(o).dot && (o.type == LINEAR || last) ? 24 : 48) : 25, n = std::max(1, (part + at_once / 2) / at_once);
    std::vector<std::array<int, 2>> v;
    for (int first = 0; first < h; first += part)
        for (int i = 0; i < n; i++) {               // tokens go through the products 4 or 8 at a time
            auto border = [&](int j) { return first + (j == n ? part : y.w == 1 && o.type != PACK ? part * j / n / 4 * 4 : part * j / n); };
            if (border(i) < border(i + 1)) v.push_back({border(i), border(i + 1)});
        }
    return v;
}

std::vector<std::array<int, 3>> Engine::token_reads(const Op& o, int r0, int r1) const {
    constexpr int all = 1 << 30;
    const int in0 = int(o.in0), in1 = int(o.in1), in2 = int(third(o));
    std::vector<std::array<int, 3>> v;
    switch (o.type) {
    case PATCH: case CONSTANT: return {};
    case WINDOWS: {
        const Windows g{int(o.s), int(bufs_[t_[o.in0].buf].w)};
        const int n = g.tokens(), top = r0 / n / g.side * g.span();
        return {{in0, top + std::max(0, r0 % n - 1) / g.span(), top + std::max(0, (r1 - 1) % n - 1) / g.span() + 1}};
    }
    case UNWINDOW: {
        const Windows g{int(o.s), int(bufs_[t_[o.out].buf].w)};
        for (int r = r0; r < r1; r++) for (int x = 0; x < g.side; x++) v.push_back({in0, g.token(r, x), g.token(r, x) + g.span()});
        return v;
    }
    case ATTEND: return {{in0, r0, r1}, {in1, r0 / int(o.s) * int(o.k), (r0 / int(o.s) + 1) * int(o.k)}};
    case PACK:
        for (int r = r0; r < r1; r++) for (int q : {in0, in1}) v.push_back({q, r / int(o.k) * int(o.s), (r / int(o.k) + 1) * int(o.s)});
        return v;
    case TOPK: for (uint32_t q : inputs(o)) v.push_back({int(q), 0, all}); return v;
    case SAMPLE:
        v = {{in0, r0, r1}, {in2, r0, r1}};
        for (int i = 0; i < int(levels(o)); i++) v.push_back({in1 + i, 0, all});
        return v;
    }
    for (int q : {in0, in1, in2}) if (q != -1) v.push_back({q, r0, r1});
    return v;
}

void Engine::exec_token(const Task& t) const {
    const Op& o = ops_[size_t(t.op)];
    const Parts q = parts(o);
    const f16 *const w = w_ + w_off_[size_t(t.op)], *const table = w + q.table_at;
    const float* const floats = reinterpret_cast<const float*>(table);
    const Map x = map(o.in0), y = map(o.out);
    const int p0 = t.r0 * y.w, p1 = t.r1 * y.w, k = int(o.k), s = int(o.s);
    float scale;
    memcpy(&scale, &o.extra, 4);
    switch (o.type) {
    case PATCH: {
        static thread_local Input::Scratch rows;
        if (from_picture_) in_.start(rows);
        const size_t K = size_t(q.p[0].k), line = size_t(3 * k), width = size_t(3 * width_), first = product_scratch(q.p[0].k);
        f16* const buf = scratch(first + (width + 96) / 2 + size_t(y.w) * K * 3 / 2 + 64);
        int8_t *const row = reinterpret_cast<int8_t*>(buf + first), *const patches = row + width + 96;
        f16* const halves = reinterpret_cast<f16*>(patches + size_t(y.w) * K);
        for (int r = t.r0; r < t.r1; r++) {
            for (int j = 0; j < k; j++) {
                if (from_picture_) in_.row(r * k + j, row, rows); else RgbRows{image_.data(), width_}(r * k + j, row);
                for (int i = 0; i < y.w; i++) memcpy(patches + size_t(i) * K + size_t(j) * line, row + size_t(i) * line, line);
            }
            if (!q.p[0].dot) for (size_t i = 0; i < size_t(y.w) * K; i++) halves[i] = f16(float(patches[i]) / 256);
            for (int i = 0, n; i < y.w; i += n) {
                n = std::min(kTokens, y.w - i);
                const void* const in = q.p[0].dot ? static_cast<const void*>(patches + size_t(i) * K) : halves + size_t(i) * K;
                multiply(q.p[0], in, K, n, buf, [&](int c, int m, const f16* part) { put(part, n, c, m, y, r * y.w + i, nullptr, nullptr); });
            }
        }
        break;
    }
    case WINDOWS: windows(x, y, table, {s, x.w}, p0, p1); break;
    case UNWINDOW: unwindow(x, y, w, {s, y.w}, t.r0, t.r1); break;
    case NORM: norm(x, y, w, int(o.act), p0, p1); break;
    case LINEAR: {
        const Linear l{q.p[0], q.norm ? w : nullptr, w + q.scale_at, int(o.act)};
        const Map plus = o.in1 != kNone ? map(o.in1) : Map{}, residual = q.scale ? map(third(o)) : Map{};
        linear(x, plus.p ? &plus : nullptr, residual.p ? &residual : nullptr, y, l, p0, p1, scratch(linear_scratch(l)));
        break;
    }
    case FEED: {
        const Feed f{q.p[0], q.p[1], q.norm ? w : nullptr, w + q.scale_at, int(o.act)};
        feed(x, y, f, p0, p1, scratch(feed_scratch(f)));
        break;
    }
    case PACK: {
        const Map v = map(o.in1);
        const int kd = x.c / k, dv = v.c / k;
        for (int r = t.r0, h = r % k; r < t.r1; r++, h = r % k)
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            if (q.dot) pack_head_dot(pixel(x, r / k * s) + h * kd, size_t(x.cs), pixel(v, r / k * s) + h * dv, size_t(v.cs), s, y.row(r), kd, dv);
            else
#endif
            pack_head(x, v, y.row(r), r / k * s, s, kd, dv, h, scale);
        break;
    }
    case ATTEND:
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        if (q.dot) attend_dot(x, map(o.in1), y, k, s, scale, p0, p1, scratch(attend_dot_scratch(s, x.c / k)));
        else
#endif
        attend(x, map(o.in1), y, k, s, p0, p1, scratch(attend_scratch(s)));
        break;
    case TOPK: {
        Map classes[4], features[4];
        const int n = int(levels(o));
        for (int i = 0; i < n; i++) classes[i] = map(o.in0 + uint32_t(i)), features[i] = map(o.in1 + uint32_t(i));
        topk(classes, features, n, y, floats);
        break;
    }
    case MOVE: k == 2 ? shift_boxes(x, map(o.in1), y, p0, p1) : move_boxes(x, map(o.in1), y, k ? floats : nullptr, p0, p1); break;
    case POSITION: k ? numbers(x, y, p0, p1) : position(x, y, floats, p0, p1); break;
    case SAMPLE: {
        Levels v{{}, {}, int(levels(o))};
        for (int i = 0; i < v.n; i++) v.map[i] = map(o.in1 + uint32_t(i)), v.points[i] = int(Model::points(o, uint32_t(i)));
        sample(x, v, map(third(o)), y, k, s, p0, p1);
        break;
    }
    case GATE: rpy::gate(x, y, q.p[0], w, p0, p1, scratch(gate_scratch(q.p[0]))); break;
    case SIDES: sides(x, map(o.in1), y, floats, p0, p1); break;
    case QUALITY: quality(x, y, k, p0, p1); break;
    case CONSTANT: for (int p = p0; p < p1; p++) memcpy(pixel(y, p), table + size_t(p) * y.c, size_t(y.c) * kSize); break;
    }
}

// The best pairs of a query and a class: each object has a query of its own, nothing has to be suppressed.
const std::vector<Detection>& Engine::best_queries(float threshold, int most) {
    run();
    Map logits{}, boxes{};
    for (size_t i = 0; i < outs_.size(); i++) if (role(i) == CLASSES) logits = output(i); else if (role(i) == QUERY_BOXES) boxes = output(i);
    threshold = std::clamp(threshold, 0.f, 1.f);
    const float limit = std::log(threshold / (1 - threshold));
    found_.clear();
    for (int p = 0; p < logits.h; p++)
        for (int c = 0; c < logits.c; c++) {
            const float v = float(pixel(logits, p)[c]);
            if (!(v > limit)) continue;
            const float *b = box(boxes, p), W = float(width_), H = float(height_);
            found_.push_back({(b[0] - b[2] / 2) * W, (b[1] - b[3] / 2) * H, (b[0] + b[2] / 2) * W, (b[1] + b[3] / 2) * H, 1 / (1 + std::exp(-v)), c});
        }
    std::stable_sort(found_.begin(), found_.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    if (found_.size() > size_t(std::max(0, most))) found_.resize(size_t(std::max(0, most)));
    return found_;
}
}  // namespace rpy
