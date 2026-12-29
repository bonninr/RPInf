// Draws results: boxes, labels, masks, points, lines. Every shape is a set of horizontal spans, so a target needs one function.
// Targets: a picture of any kind and a transparent 32-bit layer for a display plane of its own.
#pragma once
#include <cmath>
#include <string>
#include <string_view>

#include "font.h"
#include "picture.h"
#include "track.h"

namespace rpy {
struct Colour { uint8_t r, g, b; };
// 20 colours far apart, by the golden angle in hue; the same number always has the same colour.
inline Colour colour_of(int i) {
    const float h = std::fmod(float(i) * 0.618034f + 0.02f, 1.f) * 6, v = i % 2 ? 0.8f : 1.f, x = 1 - std::fabs(std::fmod(h, 2.f) - 1);
    const float c[6][3] = {{1, x, 0}, {x, 1, 0}, {0, 1, x}, {0, x, 1}, {x, 0, 1}, {1, 0, x}};
    auto q = [&](int k) { return uint8_t(255 * v * (0.12f + 0.88f * c[int(h) % 6][k])); };
    return {q(0), q(1), q(2)};
}

class PictureTarget {       // draws into the picture itself, whatever its kind
public:
    explicit PictureTarget(const Picture& p) : p_(p) {}
    int width() const { return p_.w; }
    int height() const { return p_.h; }
    void colour(Colour c) {
        const float kr = p_.bt601 ? .299f : .2126f, kb = p_.bt601 ? .114f : .0722f, y = kr * c.r + (1 - kr - kb) * c.g + kb * c.b, s = p_.full ? 1 : 219 / 255.f, t = p_.full ? 1 : 224 / 255.f;
        auto byte = [](float v) { return uint8_t(std::clamp(v + .5f, 0.f, 255.f)); };
        y_[0] = byte(float(p_.full ? 0 : 16) + y * s);
        uv_[0] = byte(128 + (float(c.b) - y) / (2 * (1 - kb)) * t), uv_[1] = byte(128 + (float(c.r) - y) / (2 * (1 - kr)) * t);
        rgb_[0] = c.r, rgb_[1] = c.g, rgb_[2] = c.b;
        if (p_.kind == Picture::BGR) std::swap(rgb_[0], rgb_[2]);
    }
    void span(int x0, int x1, int y, bool half = false) {
        const int c0 = x0 / 2, c1 = std::min(p_.w / 2, (x1 + 1) / 2);     // halved chroma: every pair of pixels that is touched
        if (p_.kind >= Picture::RGB) return fill<3>(p_.y + size_t(y) * p_.line + 3 * x0, x1 - x0, rgb_, half);
        if (p_.kind == Picture::YUYV) {
            uint8_t* const row = p_.y + size_t(y) * p_.line;
            fill<1, 2>(row + 2 * x0, x1 - x0, y_, half), fill<1, 4>(row + 4 * c0 + 1, c1 - c0, uv_, half), fill<1, 4>(row + 4 * c0 + 3, c1 - c0, uv_ + 1, half);
            return;
        }
        for (int x = x0, n; x < x1; x += n) n = std::min(p_.run(x), x1 - x), fill<1>(p_.at(p_.y, x, y), n, y_, half);
        if (y & 1) return;
        if (p_.kind == Picture::I420) {
            const size_t at = size_t(y / 2) * (p_.line / 2) + size_t(c0);
            fill<1>(p_.uv + at, c1 - c0, uv_, half), fill<1>(p_.v + at, c1 - c0, uv_ + 1, half);
        } else for (int x = 2 * c0, n; x < 2 * c1; x += n) n = std::min(p_.run(x), 2 * c1 - x), fill<2>(p_.at(p_.uv, x, y / 2), n / 2, uv_, half);
    }
private:
    // n times the N bytes of c, one group every S bytes
    template <int N, int S = N> static void fill(uint8_t* d, int n, const uint8_t* c, bool half) {
        if (half) for (int i = 0; i < n; i++) for (int k = 0; k < N; k++) d[i * S + k] = uint8_t((d[i * S + k] + c[k] + 1) >> 1);
        else for (int i = 0; i < n; i++) for (int k = 0; k < N; k++) d[i * S + k] = c[k];
    }
    Picture p_;
    uint8_t y_[1]{}, uv_[2]{128, 128}, rgb_[3]{};
};

class LayerTarget {     // 32 bits a pixel, colours already multiplied by the opacity: what display planes expect
public:
    LayerTarget(uint32_t* p, int w, int h, size_t stride) : p_(p), w_(w), h_(h), stride_(stride) {}
    int width() const { return w_; }
    int height() const { return h_; }
    void colour(Colour c) { full_ = 0xff000000u | uint32_t(c.r) << 16 | uint32_t(c.g) << 8 | c.b, half_ = (full_ >> 1 & 0x7f7f7f7fu); }
    void span(int x0, int x1, int y, bool half = false) { std::fill_n(p_ + size_t(y) * stride_ + x0, std::max(0, x1 - x0), half ? half_ : full_); }
private:
    uint32_t *p_, full_ = 0, half_ = 0;
    int w_, h_;
    size_t stride_;
};

template <class T> class Painter {
public:
    explicit Painter(T target) : t_(target) {}
    int width() const { return t_.width(); }
    int height() const { return t_.height(); }
    void colour(Colour c) { c_ = c, t_.colour(c); }
    void rectangle(int x0, int y0, int x1, int y1, bool half = false) { for (int y = std::max(0, y0); y < std::min(t_.height(), y1); y++) span(x0, x1, y, half); }
    void box(float fx0, float fy0, float fx1, float fy1, int thick = 2) {   // the line lies inside; even edges, so that chroma fits
        const int x0 = int(fx0 / 2 + .5f) * 2, y0 = int(fy0 / 2 + .5f) * 2, x1 = int(fx1 / 2 + .5f) * 2, y1 = int(fy1 / 2 + .5f) * 2;
        rectangle(x0, y0, x1, y0 + thick), rectangle(x0, y1 - thick, x1, y1), rectangle(x0, y0 + thick, x0 + thick, y1 - thick), rectangle(x1 - thick, y0 + thick, x1, y1 - thick);
    }
    // Text on a plate of the current colour whose lower left corner is at x, y; moved inside if it does not fit.
    void label(float fx, float fy, std::string_view s, const Font& f) {
        const Colour plate = c_;
        const int w = int(s.size()) * f.w + 8, h = f.h + 2, x = std::clamp(int(fx) & ~1, 0, std::max(0, t_.width() - w)) & ~1, up = (int(fy) & ~1) - h, y = std::clamp(up < 0 ? int(fy) & ~1 : up, 0, std::max(0, t_.height() - h)) & ~1;
        rectangle(x, y, x + w, y + h);
        t_.colour(299 * plate.r + 587 * plate.g + 114 * plate.b > 128000 ? Colour{0, 0, 0} : Colour{255, 255, 255});
        for (int r = 0; r < f.h; r++)
            for (size_t i = 0; i < s.size(); i++) {
                const int c = s[i] < 32 || s[i] > 126 ? '?' : s[i];
                for (uint32_t bits = uint32_t(f.rows[(c - 32) * f.h + r]) << 16; bits;) {
                    const int a = __builtin_clz(bits), n = __builtin_clz(~(bits << a));
                    span(x + 4 + int(i) * f.w + a, x + 4 + int(i) * f.w + a + n, y + 1 + r);
                    bits &= a + n >= 32 ? 0 : 0xffffffffu >> (a + n);
                }
            }
        t_.colour(plate);
    }
    // The area where a coarse map of w x h cells is above 0, half transparent and with its own edge: each row is interpolated between
    // two rows of cells, then between cells only where the sign changes. Cell (0, 0) covers picture pixels from x, y, each cell sx x sy.
    template <class F> void mask(const F* v, int w, int h, float x, float y, float sx, float sy, float left, float top, float right, float bottom) {
        const int r0 = std::max({0, int(std::ceil(y)), int(top)}), r1 = std::min({t_.height(), int(y + float(h) * sy), int(bottom) + 1});
        const float lo = std::max(0.f, left), hi = std::min(float(t_.width()), right);
        for (int r = r0; r < r1; r++) {
            const float c = std::clamp((float(r) + .5f - y) / sy - .5f, 0.f, float(h - 1)), b = c - float(int(c));
            const F *p = v + size_t(int(c)) * w, *q = v + size_t(std::min(int(c) + 1, h - 1)) * w;
            float before = -1, from = 0;
            for (int i = 0; i <= w; i++) {
                const float now = i < w ? float(p[i]) * (1 - b) + float(q[i]) * b : -1;
                if ((now > 0) == (before > 0)) { before = now; continue; }
                const float at = i == 0 ? x : i == w ? x + float(w) * sx : x + (float(i) - .5f + before / (before - now)) * sx;
                if (now > 0) from = at; else span(int(std::max(from, lo) + .5f), int(std::min(at, hi) + .5f), r, true);
                before = now;
            }
        }
    }
    void disc(float x, float y, float radius) {
        for (int r = std::max(0, int(y - radius)); r <= std::min(t_.height() - 1, int(y + radius)); r++) {
            const float d = radius * radius - (float(r) + .5f - y) * (float(r) + .5f - y);
            if (d > 0) span(int(x - std::sqrt(d) + .5f), int(x + std::sqrt(d) + .5f), r);
        }
    }
    void line(float x0, float y0, float x1, float y1, float thick) {
        if (y0 > y1) std::swap(x0, x1), std::swap(y0, y1);
        const float dx = x1 - x0, dy = y1 - y0, len = std::max(1e-3f, std::hypot(dx, dy)), wide = thick / 2 * len / std::max(dy, 1e-3f);   // half the length of a row's cut
        for (int r = std::max(0, int(y0 - thick / 2)); r <= std::min(t_.height() - 1, int(y1 + thick / 2)); r++) {
            const float c = x0 + (float(r) + .5f - y0) * dx / std::max(dy, 1e-3f), a = std::max(c - wide, std::min(x0, x1) - thick / 2), b = std::min(c + wide, std::max(x0, x1) + thick / 2);
            span(int(a + .5f), int(b + .5f), r);
        }
    }
    // A box turned around its centre by angle: radians, clockwise on the screen.
    void turned(const Box& b, float angle, float thick) {
        const float x = (b.x0 + b.x1) / 2, y = (b.y0 + b.y1) / 2, c = std::cos(angle), s = std::sin(angle), ux = (b.x1 - b.x0) / 2 * c, uy = (b.x1 - b.x0) / 2 * s, vx = (b.y0 - b.y1) / 2 * s, vy = (b.y1 - b.y0) / 2 * c;
        const float p[5][2] = {{x - ux - vx, y - uy - vy}, {x + ux - vx, y + uy - vy}, {x + ux + vx, y + uy + vy}, {x - ux + vx, y - uy + vy}, {x - ux - vx, y - uy - vy}};
        for (int i = 0; i < 4; i++) line(p[i][0], p[i][1], p[i + 1][0], p[i + 1][1], thick);
    }
    // Points of a body, those with at least this score. 17 points are those of COCO (nose, then eyes, ears, shoulders, elbows, wrists,
    // hips, knees, ankles, always left before right) and get lines between them, each side in its own colour.
    template <class P> void body(const std::vector<P>& p, float least, float size) {
        static constexpr int kLines[][2] = {{0, 1}, {0, 2}, {1, 3}, {2, 4}, {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10}, {5, 11}, {6, 12}, {11, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16}};
        const Colour before = c_;
        auto side = [](size_t i) { return !i ? Colour{255, 255, 255} : i % 2 ? Colour{60, 220, 90} : Colour{255, 150, 30}; };
        if (p.size() == 17) for (auto& [a, b] : kLines)
            if (p[size_t(a)].score >= least && p[size_t(b)].score >= least) colour(a && a % 2 == b % 2 ? side(size_t(b)) : side(0)), line(p[size_t(a)].x, p[size_t(a)].y, p[size_t(b)].x, p[size_t(b)].y, size);
        for (size_t i = 0; i < p.size(); i++) if (p[i].score >= least) colour(side(i)), disc(p[i].x, p[i].y, size);
        colour(before);
    }
private:
    void span(int x0, int x1, int y, bool half = false) { x0 = std::max(0, x0), x1 = std::min(t_.width(), x1); if (x0 < x1 && y >= 0 && y < t_.height()) t_.span(x0, x1, y, half); }
    T t_;
    Colour c_{};
};

// Everything known about one object, in pixels of the picture. Parts that a network does not give stay empty.
struct Shown {
    struct Spot { float x, y, score; };
    Box box{};
    float angle = 0;                // of the box around its centre, see turned()
    int id = 0;                     // of its track, 0 without tracking
    std::string text;               // on the plate at the box
    std::vector<float> mask;        // cells, above 0 on the object, the first one from picture pixel x, y on
    int mw = 0, mh = 0;
    float mx = 0, my = 0, sx = 1, sy = 1;       // sx, sy: size of a cell
    std::vector<Spot> points;
};
struct Look { const Font* font; int thick; float point = 0.5f; };      // point: smallest score of a point that is drawn
inline Look look(int h) { return h < 600 ? Look{&kFont8x16, 2} : h < 1600 ? Look{&kFont12x24, 4} : Look{&kFont16x32, 6}; }  // for pictures of this height

// Masks first, so that they cover no line; labels last, so that nothing covers them. lines: classes of the whole picture, top left.
template <class T> void draw(Painter<T>& p, const std::vector<Shown>& v, const std::vector<std::string>& lines, const Look& k) {
    auto colour = [&](const Shown& o) { p.colour(colour_of(o.id ? o.id : o.box.cls)); };
    for (auto& o : v) if (!o.mask.empty()) colour(o), p.mask(o.mask.data(), o.mw, o.mh, o.mx, o.my, o.sx, o.sy, o.box.x0, o.box.y0, o.box.x1, o.box.y1);
    for (auto& o : v) {
        colour(o);
        if (o.angle) p.turned(o.box, o.angle, float(k.thick)); else p.box(o.box.x0, o.box.y0, o.box.x1, o.box.y1, k.thick);
        p.body(o.points, k.point, float(k.thick));
    }
    for (auto& o : v) if (!o.text.empty() && o.box.x1 > 0 && o.box.y1 > 0 && o.box.x0 < float(p.width()) && o.box.y0 < float(p.height())) {
        // the plate stands on the upper edge of a straight box, on the highest corner of a turned one
        const float rise = std::fabs(std::cos(o.angle)) * (o.box.y1 - o.box.y0) / 2 + std::fabs(std::sin(o.angle)) * (o.box.x1 - o.box.x0) / 2;
        colour(o), p.label(o.box.x0, (o.box.y0 + o.box.y1) / 2 - rise, o.text, *k.font);
    }
    p.colour({32, 32, 32});
    for (size_t i = 0; i < lines.size(); i++) p.label(8, float(8 + int(i + 1) * (k.font->h + 2)), lines[i], *k.font);
}
}  // namespace rpy
