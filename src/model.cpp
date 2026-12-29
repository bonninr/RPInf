// Reads the files of tools/convert.py and tools/detr.py and checks them.
#include "model.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace rpy {
namespace {
constexpr uint32_t kNone = ~0u;
enum Before { NORMED = 1, SHIFTED = 2 };    // k of LINEAR and FEED: the input is normalized; in1 is added to it before
}  // namespace

std::vector<float> Model::read(const std::string& path) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), "rb"), fclose);
    if (!f) throw std::runtime_error("cannot open " + path);
    auto rd = [&](void* p, size_t n) { if (fread(p, 1, n, f.get()) != n) throw std::runtime_error("truncated model"); };
    char magic[4];
    uint32_t h[8];
    rd(magic, 4);
    if (memcmp(magic, "RPY6", 4)) throw std::runtime_error("not an RPInf model, or an old one: convert it again");
    rd(h, sizeof h);
    const uint64_t bytes = 36 + 12 * (uint64_t(h[1]) + h[2] + h[4]) + 48 * uint64_t(h[3]) + 4 * uint64_t(h[5]);
    if (fseek(f.get(), 0, SEEK_END) || uint64_t(ftell(f.get())) != bytes || fseek(f.get(), 36, SEEK_SET)) throw std::runtime_error("truncated model");
    width_ = int(h[0]), height_ = int(h[7] ? h[7] : h[0]);
    bufs_.resize(h[1]); t_.resize(h[2]); ops_.resize(h[3]); outs_.resize(h[4]);
    rd(bufs_.data(), bufs_.size() * sizeof(Buffer));
    rd(t_.data(), t_.size() * sizeof(Tensor));
    rd(ops_.data(), ops_.size() * sizeof(Op));
    rd(outs_.data(), outs_.size() * sizeof(Output));
    std::vector<float> w(h[5]);
    rd(w.data(), w.size() * 4);
    flags_ = h[6];
    check(w.size());
    return w;
}

std::vector<uint32_t> Model::inputs(const Op& o) {
    std::vector<uint32_t> v;
    const uint32_t n = is_token(o) ? levels(o) : 1;
    for (uint32_t i = 0; i < (o.type == TOPK ? n : 1); i++) v.push_back(o.in0 + i);
    if (o.in1 != kNone) for (uint32_t i = 0; i < n; i++) v.push_back(o.in1 + i);
    if (third(o) != kNone) v.push_back(third(o));
    return v;
}

// Everything in the file that decides which memory is used is checked here, once: the rest of the code relies on it.
void Model::check(size_t values) const {
    auto need = [](bool ok) { if (!ok) throw std::runtime_error("damaged model"); };
    auto up8 = [](uint64_t c) { return (c + 7) / 8 * 8; };
    auto shape = [&](uint32_t t) -> const Buffer& { return bufs_[t_[t].buf]; };
    auto scaled = [&](uint32_t a, uint32_t b, uint32_t by) { return shape(a).h * by == shape(b).h && shape(a).w * by == shape(b).w; };
    auto tiled = [&](uint32_t a, uint32_t b) { return (shape(a).h + 3) / 4 == shape(b).h && (shape(a).w + 3) / 4 == shape(b).w; };
    need(width_ > 0 && width_ <= 8192 && height_ > 0 && height_ <= 8192 && !t_.empty() && !ops_.empty());
    uint64_t all = 0;
    for (auto& b : bufs_) {
        need(b.c && b.h && b.w && b.c <= 4096 && b.h <= 8192 && b.w <= uint32_t(width_));
        need((all += up8(b.c) * b.h * b.w) < uint64_t(1) << 31);
    }
    for (auto& t : t_) need(t.buf < bufs_.size() && t.c && t.c <= 4096 && t.c0 < 4096 && t.c0 + t.c <= bufs_[t.buf].c);
    need(!t_[0].c0 && shape(0).c == 3 && t_[0].c == 3 && shape(0).h == uint32_t(height_) && shape(0).w == uint32_t(width_));
    auto filtered = [&](const Op& o) {      // whether the sizes fit a filter
        const Buffer &x = shape(o.in0), &y = shape(o.out);
        return y.h == (x.h + 2 * o.pad - o.k) / o.s + 1 && y.w == (x.w + 2 * o.pad - o.k) / o.s + 1;
    };
    auto map = [&](uint32_t t) { return t < t_.size() && t_[t].buf != t_[0].buf; };
    auto aligned = [&](uint32_t t) { return map(t) && t_[t].c0 % 8 == 0; };
    for (auto& o : ops_) {
        if (is_token(o)) { check_token(o, values); continue; }
        const bool two = o.type == ADD || (o.type == CONV && o.extra);
        need(o.type <= MAXPOOL2 && aligned(o.out) && (two ? aligned(o.in1) : o.in1 == ~0u) && (o.act <= RELU || o.act == FLOOR) && (!o.extra || o.type == CONV || o.type == ATTENTION));
        need(o.in0 ? aligned(o.in0) && !o.border : o.type == CONV && o.k >= 3 && !o.extra && is_dot(o) && o.border < 1 << 24);
        const uint64_t c = t_[o.in0].c, n = t_[o.out].c, limit = o.act == FLOOR;
        switch (o.type) {
        case CONV: {
            need((o.k == 1 && o.s == 1 && o.pad == 0) || (o.k == 3 && (o.s == 1 || o.s == 2) && o.pad == 1) || (o.k == 6 && o.s == 2 && o.pad == 2 && !o.in0));
            need(filtered(o));
            need(!o.extra || (o.extra == UPSAMPLED && o.k == 1 && scaled(o.in1, o.out, 2)) ||
                 (o.extra == RESIDUAL && o.k == 3 && o.s == 1 && !is_dot(o) && scaled(o.in1, o.out, 1) && t_[o.in1].c == n));
            const uint64_t in = c + (o.extra == UPSAMPLED ? t_[o.in1].c : 0), taps = n * in * o.k * o.k;
            need(o.weights + taps + n + limit <= values && (!is_dot(o) || o.quant + 2 * in + 3 * n + (taps + 3) / 4 <= values));
            break;
        }
        case ADD: need(c == n && t_[o.in1].c == n && scaled(o.in0, o.out, 1) && scaled(o.in1, o.out, 1)); break;
        case AVGPOOL2: need(c == n && shape(o.in0).h == shape(o.out).h + 1 && shape(o.in0).w == shape(o.out).w + 1); break;
        case MAXPOOL3: need(c == n && (shape(o.in0).h + 1) / 2 == shape(o.out).h && (shape(o.in0).w + 1) / 2 == shape(o.out).w); break;
        case UP2: need(c == n && scaled(o.in0, o.out, 2)); break;
        case SHUFFLE2: need(c >= 4 * up8(n) && scaled(o.in0, o.out, 2)); break;
        case TILEPOOL4: need(n == 2 * up8(c) && tiled(o.in0, o.out)); break;
        case DWCONV: need(c == n && (o.k == 3 || o.k == 5) && (o.s == 1 || o.s == 2) && o.pad == o.k / 2 && filtered(o) && o.weights + n * (o.k * o.k + 1) + limit <= values); break;
        case MEAN: need(c == n && shape(o.out).h == 1 && shape(o.out).w == 1); break;
        case ATTENTION: need(scaled(o.in0, o.out, 1) && o.k && n % (uint64_t(o.k) * 8) == 0 && o.s && o.s % 8 == 0 && uint64_t(o.k) * 2 * o.s + n <= c); break;
        default: need(c == n && scaled(o.in0, o.out, 1));
        }
    }
    const Output *classes = nullptr, *prototypes = nullptr, *points = nullptr;
    auto count = [&](uint32_t role, uint32_t stride) { return std::count_if(outs_.begin(), outs_.end(), [&](const Output& o) { return o.role == role && (!stride || o.stride == stride); }); };
    for (auto& o : outs_) {
        need(map(o.tensor) && o.role <= QUERY_BOXES && o.stride && o.stride <= uint32_t(width_));
        if (o.role == CLASSES) need(!classes || t_[classes->tensor].c == t_[o.tensor].c), classes = &o;
        if (o.role == KEYPOINTS) need(!points || t_[points->tensor].c == t_[o.tensor].c), points = &o;
        if (o.role == PROTOTYPES) need(!prototypes && !t_[o.tensor].c0), prototypes = &o;
    }
    for (auto& o : outs_) {
        const uint32_t c = t_[o.tensor].c;
        need(((o.role != BOX && o.role != CENTRES) || c == 4) && (o.role != BOX_DISTRIBUTIONS || c % 16 == 0) && (o.role != COEFFICIENTS || (prototypes && c == t_[prototypes->tensor].c)));
        need(((o.role != OBJECTNESS && o.role != ANGLES) || c == 1) && (o.role != KEYPOINTS || c % 3 == 0) && (o.role != SCORES || (shape(o.tensor).h == 1 && shape(o.tensor).w == 1)));
        need(o.role != QUERY_BOXES || (c == 8 && classes && count(CLASSES, 0) == 1 && scaled(classes->tensor, o.tensor, 1) && !points && !prototypes));   // best_queries() finds only boxes
        if (o.role == TILES) {
            need(c == 1 && count(TILES, o.stride) == 1 && count(CLASSES, o.stride) == 1);
            for (auto& q : outs_) need(q.role != CLASSES || q.stride != o.stride || tiled(q.tensor, o.tensor));
        }
        if (o.role == OBJECTNESS) need(count(CLASSES, o.stride) == 1);
        if (o.role != CLASSES) continue;    // the maps of a stride have one size; all strides have coefficients, angles, ... or none
        need(count(CLASSES, o.stride) == 1);
        for (uint32_t r : {COEFFICIENTS, OBJECTNESS, KEYPOINTS, ANGLES}) need(count(r, 0) ? count(r, o.stride) == 1 : true);
        for (auto& q : outs_) need(q.role == RAW || q.role == PROTOTYPES || q.role == SCORES || q.role == TILES || q.stride != o.stride || scaled(q.tensor, o.tensor, 1));
    }
}

Model::Layout Model::layout(const Op& o) const {
    Layout q;
    const int c = o.in0 ? int(t_[o.in0].c) : 0, n = int(t_[o.out].c);
    const Buffer& y = bufs_[t_[o.out].buf];
    auto product = [&](int inputs, int outputs) { q.k[q.products] = inputs, q.n[q.products++] = outputs; };
    q.wide = is_wide(o), q.dot = o.quant != kNone && !q.wide;
    switch (o.type) {
    case PATCH: product(3 * int(o.k * o.k), n); break;
    case WINDOWS: case CONSTANT: q.table = size_t(y.h) * y.w * n, q.halves = !q.wide; break;
    case NORM: case UNWINDOW: q.norm = c; break;
    case LINEAR: q.norm = o.k & NORMED ? c : 0, q.scale = third(o) != kNone ? n : 0, product(c, n); break;
    case FEED: q.norm = o.k & NORMED ? c : 0, q.scale = n, product(c, int(o.s)), product(int(o.s), n); break;
    case TOPK: for (uint32_t i = 0; i < levels(o); i++) { const Buffer& x = bufs_[t_[o.in0 + i].buf]; q.table += size_t(x.h) * x.w * 4; } break;
    case MOVE: q.table = o.k == 1 ? size_t(y.h) * 4 : 0; break;
    case POSITION: q.table = o.k ? 0 : size_t(n / 4); break;
    case GATE: q.norm = n, product(c, c); break;
    case SIDES: q.table = o.s; break;
    }
    return q;
}

void Model::check_token(const Op& o, size_t values) const {
    auto need = [](bool ok) { if (!ok) throw std::runtime_error("damaged model"); };
    auto map = [&](uint32_t t) { return t < t_.size() && t_[t].buf != t_[0].buf && t_[t].c0 % 8 == 0; };
    auto shape = [&](uint32_t t) -> const Buffer& { return bufs_[t_[t].buf]; };
    auto same = [&](uint32_t a, uint32_t b) { return shape(a).h == shape(b).h && shape(a).w == shape(b).w; };
    auto boxes = [&](uint32_t t) { return t_[t].c == 8 && shape(t).w == 1; };
    need(o.type <= QUALITY && map(o.out) && (o.type == PATCH ? o.in0 == 0 : map(o.in0)));
    const uint32_t c = t_[o.in0].c, n = t_[o.out].c;
    const Buffer &x = shape(o.in0), &y = shape(o.out);
    const bool second = o.type == ATTEND || o.type == TOPK || o.type == MOVE || o.type == SAMPLE || o.type == SIDES || (o.type == LINEAR && (o.k & SHIFTED));
    need(second ? map(o.in1) : o.in1 == kNone);
    need(o.type == ATTEND || o.type == SAMPLE || (o.type == LINEAR && third(o) != kNone) ? map(third(o)) : third(o) == kNone);
    need(o.act <= GELU && t_[o.out].buf != t_[o.in0].buf);
    auto grid = [&](const Buffer& g, const Buffer& tokens) {
        need(o.s && o.s <= 64 && g.h == g.w && g.w % o.s == 0 && tokens.w == 1 && tokens.h == o.s * o.s * (g.w / o.s * (g.w / o.s) + 1));
    };
    switch (o.type) {
    case PATCH: need(o.k && o.k <= 64 && 3 * o.k * o.k % 8 == 0 && x.h == y.h * o.k && x.w == y.w * o.k); break;
    case WINDOWS: need(c == n && n % 8 == 0), grid(x, y); break;
    case UNWINDOW: need(c == n && n % 8 == 0), grid(y, x); break;
    case NORM: need(c == n && c % 8 == 0 && same(o.in0, o.out)); break;
    case LINEAR:
        need(c % 8 == 0 && o.k <= 3 && same(o.in0, o.out) && (!(o.k & SHIFTED) || (t_[o.in1].c == c && same(o.in1, o.out))));
        need(third(o) == kNone || (t_[third(o)].c == n && same(third(o), o.out)));
        break;
    case FEED: need(c == n && c % 8 == 0 && o.k <= 1 && o.s && o.s <= 16384 && o.s % 8 == 0 && same(o.in0, o.out)); break;
    case ATTEND:
        need(o.k && o.k <= 64 && c % (8 * o.k) == 0 && n % (16 * o.k) == 0 && t_[o.in1].c == c && t_[third(o)].c == n);
        need(same(o.in0, o.out) && same(o.in1, o.out) && same(third(o), o.out) && o.s && (x.w == 1 ? x.h % o.s == 0 : o.s == x.h * x.w));
        break;
    case TOPK: {
        uint64_t pixels = 0;
        need(o.k <= 4 && t_[o.in1].c % 8 == 0 && n == t_[o.in1].c + 8 && y.w == 1);
        for (uint32_t i = 0; i < levels(o); i++) {
            const uint32_t a = o.in0 + i, b = o.in1 + i;
            need(map(a) && map(b) && same(a, b) && t_[a].c == c && t_[b].c == t_[o.in1].c && t_[a].buf != t_[o.out].buf && t_[b].buf != t_[o.out].buf);
            pixels += uint64_t(shape(a).h) * shape(a).w;
        }
        need(pixels >= y.h);
        break;
    }
    case MOVE: need(o.k <= 2 && c == 4 && x.w == 1 && boxes(o.in1) && boxes(o.out) && same(o.in0, o.out) && same(o.in1, o.out)); break;
    case POSITION: need(o.k <= 1 && boxes(o.in0) && (o.k ? n == 8 : n % 16 == 0) && same(o.in0, o.out)); break;
    case SAMPLE:
        need(o.k && o.k <= 64 && o.s && o.s <= 64 && c == 3 * o.k * o.s && n % (8 * o.k) == 0);
        for (uint32_t i = 0, all = 0; i < levels(o); i++) need(map(o.in1 + i) && t_[o.in1 + i].c == n && points(o, i) && (all += points(o, i)) <= o.s && (i + 1 < levels(o) || all == o.s));
        need(x.w == 1 && same(o.in0, o.out) && boxes(third(o)) && same(third(o), o.out));
        break;
    case GATE: need(c == 2 * n && n % 8 == 0 && x.w == 1 && same(o.in0, o.out)); break;
    case SIDES: need(o.s && c == 4 * o.s && x.w == 1 && boxes(o.in1) && boxes(o.out) && same(o.in0, o.out) && same(o.in1, o.out)); break;
    case QUALITY: need(o.k && o.k <= 16 && c % 4 == 0 && o.k <= c / 4 && n % 8 == 0 && n >= 4 * (o.k + 1) && x.w == 1 && same(o.in0, o.out)); break;
    }
    need(o.weights + layout(o).values() <= values);
}
}  // namespace rpy
