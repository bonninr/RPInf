// A picture and its way into the network: 8-bit 4:2:0 in lines (NV12), in columns of 128 bytes (NC12, what the H.265 decoder of
// the board writes) or in three planes (I420, what programs hand over), 4:2:2 from USB cameras (YUYV), RGB or BGR -> rows of
// letterboxed RGB, already shifted to signed bytes as the first convolution wants them.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "simd.h"

namespace rpy {
struct Picture {
    enum Kind : uint8_t { NV12, I420, YUYV, RGB, BGR };
    uint8_t *y = nullptr, *uv = nullptr;    // first byte of each plane, chroma as pairs Cb Cr; only y where all is in one plane
    int w = 0, h = 0;                       // visible size, even but for RGB and BGR
    size_t line = 0;                        // bytes from a row to the next
    size_t column = 0;                      // bytes from a column of 128 bytes to the next; 0: rows are in one piece
    bool bt601 = false, full = false;       // colour matrix (else BT.709) and range (else 16..235)
    Kind kind = NV12;                       // columns are for NV12 only
    uint8_t* v = nullptr;                   // I420: uv holds only Cb, this is Cr; the rows of both are line / 2 bytes apart
    uint8_t* at(uint8_t* plane, int x, int r) const { return plane + size_t(r) * line + (column ? size_t(x / 128) * column + size_t(x % 128) : size_t(x)); }
    int run(int x) const { return column ? 128 - x % 128 : 1 << 30; }   // bytes in one piece from here
    int wide() const { return kind >= RGB ? 3 * w : kind == YUYV ? 2 * w : w; }     // bytes of a row of the first plane
    size_t bytes() const { return size_t(wide()) * size_t(h) * (kind <= I420 ? 3 : 2) / 2; }   // without gaps
    // The same picture in this memory: in lines, without gaps, the planes one after the other.
    Picture copy(uint8_t* to) const {
        Picture p = *this;
        p.line = size_t(wide()), p.column = 0, p.y = to;
        rows(y, line, wide(), h, to);
        if (kind == NV12) rows(uv, line, w, h / 2, p.uv = to + size_t(w) * size_t(h));
        if (kind == I420) rows(uv, line / 2, w / 2, h / 2, p.uv = to + size_t(w) * size_t(h)), rows(v, line / 2, w / 2, h / 2, p.v = p.uv + size_t(w / 2) * size_t(h / 2));
        return p;
    }
    // A part of the picture, in the same memory. Its corner moves up and left to where a pair of pixels begins, in columns to where a
    // column begins: up to 127 pixels.
    Picture cut(int x, int r, int pw, int ph) const {
        const int across = column ? 128 : kind >= RGB ? 1 : 2, down = kind <= I420 ? 2 : 1;
        x -= x % across, r -= r % down;
        Picture p = *this;
        p.w = std::min(pw, w - x), p.h = std::min(ph, h - r);
        if (kind < RGB) p.w -= p.w % 2;
        p.h -= p.h % down;
        p.y = at(y, 0, r) + (column ? size_t(x / 128) * column : size_t(x) * size_t(kind >= RGB ? 3 : kind == YUYV ? 2 : 1));
        if (kind == NV12) p.uv = at(uv, x, r / 2);
        if (kind == I420) p.uv = uv + size_t(r / 2) * (line / 2) + x / 2, p.v = v + size_t(r / 2) * (line / 2) + x / 2;
        return p;
    }
private:
    void rows(const uint8_t* from, size_t gap, int n, int count, uint8_t* to) const {
        if (!column) { for (int r = 0; r < count; r++) memcpy(to + size_t(r) * size_t(n), from + size_t(r) * gap, size_t(n)); return; }
        for (int x = 0; x < n; x += 128) for (int r = 0; r < count; r++) {
            const uint8_t* s = from + size_t(x / 128) * column + size_t(r) * gap;
            uint8_t* d = to + size_t(r) * size_t(n) + x;
            if (n - x >= 128) memcpy(d, s, 128); else memcpy(d, s, size_t(n - x));
        }
    }
};

// Where the picture lies in the input of the network. The rest is grey (114).
struct Letterbox {
    int x, y, w, h;
    float sx, sy;       // network pixels per picture pixel
    int pw, ph;         // size of the picture
    Letterbox() = default;
    Letterbox(int pw_, int ph_, int nw, int nh, bool stretched = false) : pw(pw_), ph(ph_) {    // stretched: the picture fills everything
        const double s = std::min(double(nw) / pw, double(nh) / ph);
        auto even = [](double v, int most) { return std::clamp(int(std::lround(v / 2)) * 2, 2, most & ~1); };
        w = even(stretched ? nw : pw * s, nw), h = even(stretched ? nh : ph * s, nh);
        x = (nw - w) / 4 * 2, y = (nh - h) / 4 * 2;
        sx = float(w) / float(pw), sy = float(h) / float(ph);
    }
    float px(float v) const { return (v - float(x)) / sx; }     // back to the picture
    float py(float v) const { return (v - float(y)) / sy; }
    template <class B> B whole(B b) const { b.x0 = px(b.x0), b.x1 = px(b.x1), b.y0 = py(b.y0), b.y1 = py(b.y1); return b; }    // the same without cutting, for turned boxes
    // A box of the network in pixels of the picture, cut at its edges.
    template <class B> B back(B b) const {
        b.x0 = std::clamp(px(b.x0), 0.f, float(pw)), b.x1 = std::clamp(px(b.x1), 0.f, float(pw));
        b.y0 = std::clamp(py(b.y0), 0.f, float(ph)), b.y1 = std::clamp(py(b.y1), 0.f, float(ph));
        return b;
    }
};

// Weights of one axis, sum 256: the mean over the area of the new pixel, or linear interpolation when the picture grows.
struct Axis {
    int taps = 0;
    std::vector<int> first;
    std::vector<uint8_t> weight;    // taps per output
    Axis() = default;
    Axis(int in, int out, bool linear = false) {    // linear: also when it shrinks
        const double f = double(in) / out;
        const bool mean = f >= 1 && !linear;
        std::vector<std::vector<double>> v(static_cast<size_t>(out));
        first.resize(size_t(out));
        for (int i = 0; i < out; i++) {
            const double a = mean ? i * f : (i + 0.5) * f - 0.5, b = mean ? a + f : a + 1;
            const int p = int(std::floor(a + 1e-9));
            first[size_t(i)] = std::clamp(p, 0, in - 1);
            for (int j = p; j < b - 1e-9; j++) {
                const double w = mean ? (std::min(b, j + 1.) - std::max(a, double(j))) / f : j == p ? 1 - (a - p) : a - p;
                const size_t k = size_t(std::clamp(j, 0, in - 1) - first[size_t(i)]);
                if (k >= v[size_t(i)].size()) v[size_t(i)].resize(k + 1);
                v[size_t(i)][k] += w;
            }
            taps = std::max(taps, int(v[size_t(i)].size()));
        }
        if (in == out) { taps = 1; return; }    // nothing to do; elsewhere a weight of 256 becomes 255 + 1
        taps = std::min(std::max(taps, 2), in);
        weight.assign(size_t(out) * taps, 0);
        for (int i = 0; i < out; i++) {
            uint8_t* w = &weight[size_t(i) * taps];
            auto& e = v[size_t(i)];
            const int shift = std::max(0, first[size_t(i)] + taps - in);        // keep all taps inside
            first[size_t(i)] -= shift;
            e.insert(e.begin(), size_t(shift), 0.), e.resize(size_t(taps));
            int sum = 0;
            for (int t = 0; t < taps; t++) w[t] = uint8_t(std::min(255, int(e[size_t(t)] * 256))), sum += w[t];
            for (; sum < 256; sum++) {  // the largest remainders get the rest
                int best = -1;
                for (int t = 0; t < taps; t++) if (w[t] < 255 && (best < 0 || e[size_t(t)] * 256 - w[t] > e[size_t(best)] * 256 - w[best])) best = t;
                w[best]++;
            }
        }
    }
};

// Mean of rows: n bytes, weights with sum 256. Writes up to 31 bytes more.
template <int T> inline void rows_mean(const uint8_t* p, size_t line, const uint8_t* w, int, int n, uint8_t* out) {
    uint8x16_t k[T];
    for (int t = 0; t < T; t++) k[t] = vdupq_n_u8(w[t]);
    for (int x = 0; x < n; x += 32) {
        uint16x8_t s[4];
        for (auto& v : s) v = vdupq_n_u16(128);
        for (int t = 0; t < T; t++) {
            const uint8x16_t a = vld1q_u8(p + size_t(t) * line + x), b = vld1q_u8(p + size_t(t) * line + x + 16);
            s[0] = vmlal_u8(s[0], vget_low_u8(a), vget_low_u8(k[t])), s[1] = vmlal_high_u8(s[1], a, k[t]);
            s[2] = vmlal_u8(s[2], vget_low_u8(b), vget_low_u8(k[t])), s[3] = vmlal_high_u8(s[3], b, k[t]);
        }
        vst1q_u8(out + x, vuzp2q_u8(vreinterpretq_u8_u16(s[0]), vreinterpretq_u8_u16(s[1])));
        vst1q_u8(out + x + 16, vuzp2q_u8(vreinterpretq_u8_u16(s[2]), vreinterpretq_u8_u16(s[3])));
    }
}
inline void rows_copy(const uint8_t* p, size_t, const uint8_t*, int, int n, uint8_t* out) { memcpy(out, p, size_t(n)); }
inline void rows_mean_any(const uint8_t* p, size_t line, const uint8_t* w, int taps, int n, uint8_t* out) {
    for (int x = 0; x < n; x += 16) {
        uint16x8_t a = vdupq_n_u16(128), b = a;
        for (int t = 0; t < taps; t++) {
            const uint8x16_t v = vld1q_u8(p + size_t(t) * line + x);
            const uint8x16_t k = vdupq_n_u8(w[t]);
            a = vmlal_u8(a, vget_low_u8(v), vget_low_u8(k)), b = vmlal_high_u8(b, v, k);
        }
        vst1q_u8(out + x, vuzp2q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)));
    }
}

// Mean along a row. Exact halves are rounded down here and up in rows_mean: no bias remains. Four sums per vector: a table lookup
// collects 4 inputs for each, one udot weights them. Pictures more than about 7 times the size of the network take plain loops.
class Across {
public:
    Across() = default;
    Across(const Axis& a, int channels) : n_(int(a.first.size()) * channels), groups_((a.taps + 3) / 4), channels_(channels), axis_(a) {
        if (a.taps > 1 && groups_ < 3) for (int v = 0; v < (n_ + 15) / 16 * 4; v++)
            for (int g = 0; g < groups_; g++) {
                Step s{};
                auto pixel = [&](int j) { return size_t(std::min(v * 4 + j, n_ - channels) / channels); };
                auto in = [&](int j, int t) { return (a.first[pixel(j)] + std::min(g * 4 + t, a.taps - 1)) * channels + (v * 4 + j) % channels; };
                s.at = in(0, 0) - (v * 4) % channels;
                for (int j = 0; j < 4; j++)
                    for (int t = 0; t < 4; t++) {
                        const int k = in(j, t) - int(s.at);
                        if (k < 0 || k > 31) { steps_.clear(); return; }
                        s.index[j * 4 + t] = uint8_t(k);
                        s.weight[j * 4 + t] = g * 4 + t < a.taps ? a.weight[pixel(j) * size_t(a.taps) + size_t(g * 4 + t)] : uint8_t(0);
                    }
                steps_.push_back(s);
            }
    }
    void run(const uint8_t* in, uint8_t* out) const {      // reads up to 32 bytes past the end, writes up to 15 more
        axis_.taps == 1 ? void(memcpy(out, in, size_t(n_))) : steps_.empty() ? plain(in, out) : groups_ == 1 ? sums<1>(in, out) : sums<2>(in, out);
    }
private:
    struct Step { uint8_t index[16], weight[16]; int64_t at; };
    void plain(const uint8_t* in, uint8_t* out) const {
        for (int i = 0; i < n_; i++) {
            const size_t p = size_t(i / channels_);
            uint32_t s = 127;
            for (int t = 0; t < axis_.taps; t++) s += uint32_t(axis_.weight[p * size_t(axis_.taps) + size_t(t)]) * in[(axis_.first[p] + t) * channels_ + i % channels_];
            out[i] = uint8_t(s >> 8);
        }
    }
    template <int G> void sums(const uint8_t* in, uint8_t* out) const {
        const Step* s = steps_.data();
        for (int x = 0; x < n_; x += 16, s += 4 * G) {
            uint32x4_t v[4];
            for (int j = 0; j < 4; j++) {
                v[j] = vdupq_n_u32(127);
                for (int g = 0; g < G; g++) {
                    const Step& k = s[j * G + g];
                    const uint8x16x2_t p{{vld1q_u8(in + k.at), vld1q_u8(in + k.at + 16)}};
                    v[j] = vdotq_u32(v[j], vqtbl2q_u8(p, vld1q_u8(k.index)), vld1q_u8(k.weight));
                }
            }
            const uint16x8_t a = vuzp1q_u16(vreinterpretq_u16_u32(v[0]), vreinterpretq_u16_u32(v[1])), b = vuzp1q_u16(vreinterpretq_u16_u32(v[2]), vreinterpretq_u16_u32(v[3]));
            vst1q_u8(out + x, vuzp2q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)));
        }
    }
    int n_ = 0, groups_ = 1, channels_ = 1;
    Axis axis_;
    std::vector<Step> steps_;
};

// R, G, B in 1/128: ky y + ..., all coefficients in 1/128 as unsigned bytes. BT.709 and BT.601, limited and full range.
struct Matrix { uint8_t y, rv, gu, gv, bu; int black; };   // bu is halved
constexpr Matrix kMatrix[2][2] = {{{149, 230, 27, 68, 135, 16}, {128, 202, 24, 60, 119, 0}}, {{149, 204, 50, 104, 129, 16}, {128, 179, 44, 91, 113, 0}}};

// n pixels (a multiple of 2) of a row: luma and pairs of chroma for every second pixel -> RGB - 128. Writes up to 45 bytes more.
inline void colour_row(const uint8_t* y, const uint8_t* uv, int n, const Matrix& m, int8_t* out) {
    const uint8x16_t ky = vdupq_n_u8(m.y);
    const uint8x8_t rv = vdup_n_u8(m.rv), gu = vdup_n_u8(m.gu), gv = vdup_n_u8(m.gv), bu = vdup_n_u8(m.bu);
    const int base = 64 - m.black * m.y - 128 * 128;       // rounding, black level, shift to signed bytes
    // Sums modulo 65536, so without signs; the results fit into signed numbers.
    const uint16x8_t r0 = vdupq_n_u16(uint16_t(-128 * m.rv)), g0 = vdupq_n_u16(uint16_t(128 * (m.gu + m.gv))), b0 = vdupq_n_u16(uint16_t(-128 * m.bu)), t0 = vdupq_n_u16(uint16_t(base));
    for (int x = 0; x < n; x += 16) {
        const uint8x16_t l = vld1q_u8(y + x);
        const uint8x8x2_t c = vld2_u8(uv + x);
        const int16x8_t a0 = vreinterpretq_s16_u16(vaddq_u16(vmull_u8(vget_low_u8(l), vget_low_u8(ky)), t0)), a1 = vreinterpretq_s16_u16(vaddq_u16(vmull_high_u8(l, ky), t0));
        const int16x8_t r = vreinterpretq_s16_u16(vaddq_u16(vmull_u8(c.val[1], rv), r0));
        const int16x8_t g = vreinterpretq_s16_u16(vsubq_u16(g0, vmlal_u8(vmull_u8(c.val[0], gu), c.val[1], gv)));
        const int16x8_t b = vreinterpretq_s16_u16(vaddq_u16(vmull_u8(c.val[0], bu), b0));
        auto both = [&](int16x8_t p, int16x8_t q) {        // doubled with saturation: the result is the upper byte
            const int16x8_t u = vqaddq_s16(p, p), v = vqaddq_s16(q, q);
            return vreinterpretq_s8_u8(vuzp2q_u8(vreinterpretq_u8_s16(u), vreinterpretq_u8_s16(v)));
        };
        const int16x8_t b1 = vzip1q_s16(b, b), b2 = vzip2q_s16(b, b);
        const int8x16x3_t rgb{{both(vqaddq_s16(a0, vzip1q_s16(r, r)), vqaddq_s16(a1, vzip2q_s16(r, r))),
                               both(vqaddq_s16(a0, vzip1q_s16(g, g)), vqaddq_s16(a1, vzip2q_s16(g, g))),
                               both(vqaddq_s16(vqaddq_s16(a0, b1), b1), vqaddq_s16(vqaddq_s16(a1, b2), b2))}};
        vst3q_s8(out + 3 * x, rgb);
    }
}

// Makes the rows of the input of a network from a picture, any row at any time and on any thread.
class Input {
public:
    struct Scratch { std::vector<uint8_t> tall, wide[3]; int have = -1; };    // one per thread; have: the row of chroma in it
    Input(int nw, int nh, bool stretched = false) : nw_(nw), nh_(nh), stretched_(stretched) {}
    const Letterbox& box() const { return box_; }
    void set(const Picture& p) {
        if (p.w < 4 || p.h < 4 || (p.kind <= Picture::YUYV && p.w % 2) || (p.kind <= Picture::I420 && p.h % 2)) throw std::invalid_argument("picture smaller than 4 x 4, or of odd size with halved chroma");
        if (p.w != p_.w || p.h != p_.h || p.kind != p_.kind) {
            box_ = Letterbox(p.w, p.h, nw_, nh_, stretched_);
            const bool l = stretched_;          // networks that see stretched pictures learned from linear interpolation
            ly_ = Axis(p.h, box_.h, l), lx_ = Across(Axis(p.w, box_.w, l), 1);
            if (p.kind <= Picture::YUYV) cy_ = Axis(p.kind == Picture::YUYV ? p.h : p.h / 2, box_.h / 2, l), cx_ = Across(Axis(p.w / 2, box_.w / 2, l), 2);
        }
        p_ = p;
    }
    void start(Scratch& s) const {
        s.have = -1, s.tall.resize(size_t(std::max(p_.w, box_.w)) * 3 + 128);
        for (auto& v : s.wide) v.resize(size_t(std::max(p_.w, box_.w)) + 64);
    }
    // 3 * width bytes of row r, RGB - 128. start() must have seen this picture.
    void row(int r, int8_t* out, Scratch& s) const {
        const int q = r - box_.y, whole = box_.w / 16 * 16, rest = box_.w - whole;
        if (q < 0 || q >= box_.h) { memset(out, 114 - 128, size_t(nw_) * 3); return; }
        int8_t* const d = out + 3 * box_.x;
        alignas(16) int8_t last[96];        // the last pixels are written through here: out has no room behind them
        uint8_t *const tall = s.tall.data(), *const a = s.wide[0].data(), *const b = s.wide[1].data(), *const c = s.wide[2].data();
        if (p_.kind >= Picture::RGB) {
            mean(p_.y, p_.line, ly_, q, 3 * p_.w, tall);
            for (int x = 0; x < p_.w; x += 16) { const uint8x16x3_t v = vld3q_u8(tall + 3 * x); vst1q_u8(a + x, v.val[0]), vst1q_u8(b + x, v.val[1]), vst1q_u8(c + x, v.val[2]); }
            uint8_t* const plane[3] = {p_.kind == Picture::RGB ? a : c, b, p_.kind == Picture::RGB ? c : a};
            uint8_t* line[3] = {tall, tall + box_.w + 16, tall + 2 * (box_.w + 16)};
            for (int j = 0; j < 3; j++) lx_.run(plane[j], line[j]);
            auto mix = [&](int x, int8_t* to) {
                int8x16x3_t v;
                for (int j = 0; j < 3; j++) v.val[j] = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(line[j] + x), vdupq_n_u8(128)));
                vst3q_s8(to, v);
            };
            for (int x = 0; x < whole; x += 16) mix(x, d + 3 * x);
            if (rest) mix(whole, last), memcpy(d + 3 * whole, last, size_t(rest) * 3);
        } else {
            const bool packed = p_.kind == Picture::YUYV;
            auto part = [&](uint8_t* to, int which) {       // luma or chroma of a packed row
                for (int x = 0; x < p_.w; x += 16) { const uint8x16x2_t v = vld2q_u8(tall + 2 * x); vst1q_u8(to + x, v.val[which]); }
                return to;
            };
            mean(p_.y, p_.line, ly_, q, packed ? 2 * p_.w : p_.w, tall), lx_.run(packed ? part(c, 0) : tall, a);
            if (s.have != q / 2) {
                s.have = q / 2;
                if (p_.kind == Picture::I420) {
                    uint8_t* const d = tall + p_.w + 64;
                    mean(p_.uv, p_.line / 2, cy_, q / 2, p_.w / 2, c), mean(p_.v, p_.line / 2, cy_, q / 2, p_.w / 2, d);
                    for (int x = 0; x < p_.w / 2; x += 16) { const uint8x16x2_t v{{vld1q_u8(c + x), vld1q_u8(d + x)}}; vst2q_u8(tall + 2 * x, v); }
                } else mean(packed ? p_.y : p_.uv, p_.line, cy_, q / 2, packed ? 2 * p_.w : p_.w, tall);
                cx_.run(packed ? part(c, 1) : tall, b);
            }
            const Matrix& m = kMatrix[p_.bt601][p_.full];
            colour_row(a, b, whole, m, d);
            if (rest) colour_row(a + whole, b + whole, 16, m, last), memcpy(d + 3 * whole, last, size_t(rest) * 3);
        }
        memset(out, 114 - 128, size_t(box_.x) * 3);
        memset(d + 3 * box_.w, 114 - 128, size_t(nw_ - box_.x - box_.w) * 3);
    }
private:
    // n bytes of row r of the smaller picture; reads nothing outside the rows
    void mean(uint8_t* plane, size_t line, const Axis& a, int r, int n, uint8_t* out) const {
        const auto f = a.taps == 1 ? rows_copy : a.taps == 2 ? rows_mean<2> : a.taps == 3 ? rows_mean<3> : a.taps == 4 ? rows_mean<4> : rows_mean_any;
        const uint8_t* const w = a.weight.data() + size_t(r) * a.taps;
        const int first = a.first[size_t(r)];
        if (p_.column) {
            for (int x = 0; x < n; x += 128) f(p_.at(plane, x, first), line, w, a.taps, std::min(128, n - x), out + x);
            return;
        }
        const uint8_t* const p = plane + size_t(first) * line;
        const int whole = a.taps == 1 ? n : n / 32 * 32;
        f(p, line, w, a.taps, whole, out);
        if (whole == n) return;
        thread_local std::vector<uint8_t> end;      // the last bytes of each row with room behind them
        end.resize(size_t(a.taps) * 32);
        for (int t = 0; t < a.taps; t++) memcpy(&end[size_t(t) * 32], p + size_t(t) * line + whole, size_t(n - whole));
        f(end.data(), 32, w, a.taps, n - whole, out + whole);
    }
    int nw_, nh_;
    bool stretched_;
    Picture p_;
    Letterbox box_{};
    Axis ly_, cy_;
    Across lx_, cx_;
};
}  // namespace rpy
