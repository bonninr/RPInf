// The same scene drawn into every kind of picture and onto the layer: all must agree, and nothing outside the picture may change.
// Then single shapes against geometry. test_draw [out.ppm]: also writes the scene to look at.
#include <cstdio>
#include <random>

#include "draw.h"
using namespace rpy;

static int bad = 0;
static void expect(bool ok, const char* what) { bad += !ok, printf("%-66s %s\n", what, ok ? "PASS" : "FAIL"); }

// A grey picture with room of 64 bytes before, behind and at the end of every row, which must stay as it is.
struct Canvas {
    std::vector<uint8_t> m;
    Picture p;
    Canvas(int w, int h, Picture::Kind kind, bool columns) {
        const size_t line = columns ? 128 : kind >= Picture::RGB ? size_t(3 * w) + 64 : kind == Picture::YUYV ? size_t(2 * w) + 64 : size_t(w) + 64;
        const size_t high = size_t(h) + 2, column = columns ? 128 * high * 3 / 2 : 0, all = columns ? size_t(w + 127) / 128 * column : line * high * 3 / 2;
        m.assign(all + 128, 128);
        p = {m.data() + 64, m.data() + 64 + line * high, w, h, line, column, false, false, kind, m.data() + 64 + line * high + line / 2 * (high / 2)};
        if (kind == Picture::I420) p.v = p.uv + line / 2 * (high / 2);
    }
    // the bytes that belong to the picture
    std::vector<bool> inside() const {
        std::vector<bool> v(m.size());
        auto rows = [&](const uint8_t* plane, size_t line, int n, int h) { for (int y = 0; y < h; y++) for (int x = 0; x < n; x++) v[size_t((p.column ? p.at(const_cast<uint8_t*>(plane), x, y) : plane + size_t(y) * line + x) - m.data())] = true; };
        rows(p.y, p.line, p.wide(), p.h);
        if (p.kind == Picture::NV12) rows(p.uv, p.line, p.w, p.h / 2);
        if (p.kind == Picture::I420) rows(p.uv, p.line / 2, p.w / 2, p.h / 2), rows(p.v, p.line / 2, p.w / 2, p.h / 2);
        return v;
    }
    bool untouched() const { const auto v = inside(); for (size_t i = 0; i < m.size(); i++) if (!v[i] && m[i] != 128) return false; return true; }
    std::vector<uint8_t> tight() const { std::vector<uint8_t> v(p.bytes()); p.copy(v.data()); return v; }
};

static std::vector<Shown> scene(int w, int h) {
    std::mt19937 g(3);
    std::uniform_real_distribution<float> u(0, 1);
    std::vector<Shown> v;
    for (int i = 0; i < 24; i++) {
        Shown o;
        const float x = (u(g) * 1.2f - .1f) * float(w), y = (u(g) * 1.2f - .1f) * float(h), a = u(g) * 200, b = u(g) * 160;    // some lie partly or wholly outside
        o.box = {x - a, y - b, x + a, y + b, .5f, i % 7}, o.id = i % 3 ? i : 0, o.text = "object {" + std::to_string(i) + "} ~|";
        if (i % 4 == 1) o.angle = u(g) * 3 - 1.5f;
        if (i % 4 == 2) {
            o.mw = 20 + i, o.mh = 17, o.sx = 2 * a / float(o.mw), o.sy = 2 * b / 17, o.mx = o.box.x0, o.my = o.box.y0;
            for (int c = 0; c < o.mw * o.mh; c++) o.mask.push_back(60 - std::hypot(float(c % o.mw) - 12, float(c / o.mw) - 8) * 8 + 10 * u(g));
        }
        if (i % 4 == 3) for (int k = 0; k < 17; k++) o.points.push_back({x + (u(g) - .5f) * 2 * a, y + (u(g) - .5f) * 2 * b, u(g) * 1.5f});
        v.push_back(o);
    }
    return v;
}

int main(int argc, char** argv) {
    const int w = 854, h = 482;
    const auto objects = scene(w, h);
    const std::vector<std::string> classes = {"tabby cat 0.83", "tiger cat 0.11"};
    const Look k = look(h);
    struct { const char* name; Picture::Kind kind; bool columns; } kinds[] = {{"NV12", Picture::NV12, false}, {"NV12 in columns", Picture::NV12, true}, {"I420", Picture::I420, false}, {"YUYV", Picture::YUYV, false}, {"RGB", Picture::RGB, false}, {"BGR", Picture::BGR, false}};
    std::vector<std::vector<uint8_t>> all;
    for (auto& q : kinds) {
        Canvas c(w, h, q.kind, q.columns);
        Painter p{PictureTarget(c.p)};
        draw(p, objects, classes, k);
        all.push_back(c.tight());
        expect(c.untouched(), (std::string(q.name) + ": nothing written outside").c_str());
    }
    std::vector<uint32_t> layer(size_t(w) * h);
    Painter p{LayerTarget(layer.data(), w, h, size_t(w))};
    draw(p, objects, classes, k);
    const auto &nv = all[0], &planar = all[2], &yuyv = all[3], &rgb = all[4], &bgr = all[5];
    expect(nv == all[1], "columns = lines");
    bool same = std::equal(nv.begin(), nv.begin() + w * h, planar.begin());
    for (int i = 0; i < w * h / 4; i++) same &= nv[size_t(w * h + 2 * i)] == planar[size_t(w * h + i)] && nv[size_t(w * h + 2 * i + 1)] == planar[size_t(w * h + w * h / 4 + i)];
    expect(same, "three planes = two");
    same = true;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) same &= yuyv[size_t(2 * (y * w + x))] == nv[size_t(y * w + x)] && (y % 2 || yuyv[size_t(2 * (y * w + x) + 1)] == nv[size_t(w * h + y / 2 * w + x)]);
    expect(same, "YUYV = NV12");
    same = true;
    for (size_t i = 0; i < size_t(w * h); i++) for (size_t c = 0; c < 3; c++) same &= rgb[3 * i + c] == bgr[3 * i + 2 - c];
    expect(same, "BGR = RGB");
    // a half transparent shape over another one rounds twice, and the layer keeps no more than 8 bits: 3 steps
    int worst = 0, luma = 0, drawn = 0;
    for (size_t i = 0; i < size_t(w * h); i++) {
        const int a = int(layer[i] >> 24);
        if (a == 0 || a == 255) for (int c = 0; c < 3; c++) worst = std::max(worst, std::abs(rgb[3 * i + size_t(c)] - (a ? int(layer[i] >> (16 - 8 * c) & 255) : 128)));
        drawn += a != 0;
        const double y = 16 + (.2126 * rgb[3 * i] + .7152 * rgb[3 * i + 1] + .0722 * rgb[3 * i + 2]) * 219 / 255;
        if (a == 255) luma = std::max(luma, int(std::fabs(y - nv[i]) + .5));
    }
    printf("drawn on %d of %d pixels, layer and RGB differ by %d, RGB and luma by %d\n", drawn, w * h, worst, luma);
    expect(worst == 0 && luma <= 1 && drawn > w * h / 10, "layer = RGB = luma where the drawing is opaque");
    if (argc > 1) if (FILE* f = fopen(argv[1], "wb")) fprintf(f, "P6 %d %d 255\n", w, h), fwrite(rgb.data(), 1, rgb.size(), f), fclose(f);

    // single shapes: count and centre of the pixels
    struct Found { double n = 0, x = 0, y = 0; int x0 = 9999, y0 = 9999, x1 = -1, y1 = -1; };
    auto shape = [&](auto&& f) {
        std::fill(layer.begin(), layer.end(), 0u);
        Painter q{LayerTarget(layer.data(), w, h, size_t(w))};
        q.colour({255, 255, 255}), f(q);
        Found r;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) if (layer[size_t(y * w + x)]) r.n++, r.x += x + .5, r.y += y + .5, r.x0 = std::min(r.x0, x), r.y0 = std::min(r.y0, y), r.x1 = std::max(r.x1, x), r.y1 = std::max(r.y1, y);
        r.x /= std::max(1., r.n), r.y /= std::max(1., r.n);
        return r;
    };
    auto near = [](double a, double b, double e) { return std::fabs(a - b) <= e; };
    auto d = shape([](auto& q) { q.disc(300.3f, 200.6f, 20); });
    expect(near(d.n, 3.14159 * 400, 15) && near(d.x, 300.3, .3) && near(d.y, 200.6, .3), "disc: area and centre");
    auto l = shape([](auto& q) { q.line(100, 100, 400, 250, 6); });
    expect(near(l.n, 6 * (std::hypot(300, 150) + 10), 80) && near(l.x, 250, .6) && near(l.y, 175, .6), "line: area and centre, the ends reach up to half its width further");
    l = shape([](auto& q) { q.line(400, 200, 100, 200, 4); });
    expect(near(l.n, 4 * 304, 8) && l.y0 == 198 && l.y1 == 201, "level line");
    const Box b{200, 100, 400, 200, 1, 0};
    auto t = shape([&](auto& q) { q.turned(b, 3.14159265f / 2, 4); });
    expect(near(t.x, 300, .5) && near(t.y, 150, .5) && near(t.x0, 248, 1) && near(t.x1, 351, 1) && near(t.y0, 48, 1) && near(t.y1, 251, 1), "box turned by a quarter");
    t = shape([&](auto& q) { q.turned(b, .4f, 4); });
    const double tx = 100 * std::cos(.4) + 50 * std::sin(.4), ty = 100 * std::sin(.4) + 50 * std::cos(.4);
    expect(near(t.x, 300, .5) && near(t.y, 150, .5) && near(t.x1 - t.x0, 2 * tx + 4, 4) && near(t.y1 - t.y0, 2 * ty + 4, 4), "box turned by 0.4");
    // positive angles turn the right end of the box down on the screen
    std::fill(layer.begin(), layer.end(), 0u);
    Painter q{LayerTarget(layer.data(), w, h, size_t(w))};
    q.colour({255, 255, 255}), q.turned(b, .4f, 4);
    expect(layer[size_t(int(150 + 100 * std::sin(.4)) * w + int(300 + 100 * std::cos(.4)))] != 0, "positive angles are clockwise");
    // a mask that is a slope: its edge lies where the slope is 0, between the cells
    std::vector<float> slope;
    for (int y = 0; y < 20; y++) for (int x = 0; x < 30; x++) slope.push_back(float(x) - 12.25f);     // 0 at cell 12.25, whose centre is at 12.75 cells
    t = shape([&](auto& s) { s.mask(slope.data(), 30, 20, 50.f, 40.f, 8.f, 8.f, 0.f, 0.f, 1e4f, 1e4f); });
    expect(near(t.x0, 50 + 12.75 * 8, 1) && t.x1 == 50 + 30 * 8 - 1 && t.y0 == 40 && t.y1 == 40 + 160 - 1, "mask: edge between the cells");
    t = shape([&](auto& s) { s.mask(slope.data(), 30, 20, 50.f, 40.f, 8.f, 8.f, 170.f, 60.f, 200.f, 100.f); });
    expect(t.x0 == 170 && t.x1 == 199 && t.y0 == 60 && t.y1 <= 100, "mask: cut at the box");
    // full range blue is the only colour whose chroma reaches 255
    Canvas c(64, 64, Picture::NV12, false);
    c.p.full = true;
    PictureTarget blue(c.p);
    blue.colour({0, 0, 255}), blue.span(0, 64, 0);
    expect(c.p.uv[0] == 255, "pure blue in full range");
    puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
