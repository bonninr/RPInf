// Tests for watch.h with made-up pictures and networks that know the truth.
#include "watch.h"

#include <cstdio>
#include <cstdlib>
#include <random>
using namespace rpy;

static int failed = 0;
#define CHECK(x) ((x) ? void() : void((printf("line %d: %s\n", __LINE__, #x), failed++)))

struct Scene {      // textured background, noise, light, textured objects
    int w, h;
    Picture::Kind kind;
    bool columns = false;
    float noise = 2, light = 1;
    int shift = 0;      // of the camera
    std::vector<Box> objects{};
    std::vector<uint8_t> memory{};
    std::mt19937 rng{1};
    Picture draw() {
        const size_t pixel = kind == Picture::RGB ? 3 : kind == Picture::YUYV ? 2 : 1, columns_ = size_t(w + 127) / 128;
        memory.resize(columns ? columns_ * 128 * size_t(h) * 3 / 2 : size_t(w) * size_t(h) * 3);
        Picture p;
        p.w = w, p.h = h, p.kind = kind, p.y = memory.data();
        p.line = columns ? 128 : size_t(w) * pixel, p.column = columns ? 128 * size_t(h) * 3 / 2 : 0, p.uv = p.y + (columns ? 128 * size_t(h) : size_t(w) * size_t(h));
        std::normal_distribution<float> n(0, noise);
        std::vector<float> grain(4099);
        for (auto& g : grain) g = n(rng);
        size_t at = rng() % 4099;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            const int u = x + shift;
            float v = 110 + float((u / 40 * 37 + y / 40 * 53) % 90);
            for (auto& o : objects) if (float(x) >= o.x0 && float(x) < o.x1 && float(y) >= o.y0 && float(y) < o.y1) v = 60 + float(((x - int(o.x0)) / 8 * 29 + (y - int(o.y0)) / 8 * 31) % 80);
            if (++at == 4099) at = 0;
            const uint8_t b = uint8_t(std::clamp(v * light + grain[at] + 0.5f, 0.f, 255.f));
            uint8_t* q = columns ? p.at(p.y, x, y) : p.y + size_t(y) * p.line + size_t(x) * pixel;
            for (size_t j = 0; j < pixel; j++) q[j] = b;
        }
        return p;
    }
};

static void changes(int w, int h, Picture::Kind kind, bool columns) {
    Scene s{w, h, kind, columns};
    Changes c;
    const Box all{0, 0, float(w), float(h), 0, 0};
    s.objects = {{200, 100, 260, 200, 1, 0}};
    CHECK(c.look(s.draw()) == Changes::MOST);       // nothing to compare with
    c.examined(all, s.objects);
    for (int i = 0; i < 20; i++) CHECK(c.look(s.draw()) == Changes::STILL);         // noise
    for (float l : {0.97f, 1.04f, 0.9f}) s.light = l, CHECK(c.look(s.draw()) == Changes::STILL);
    s.light = 1.03f, s.noise = 6;
    for (int i = 0; i < 20; i++) CHECK(c.look(s.draw()) == Changes::STILL);
    s.light = 1, s.noise = 2;
    s.objects[0].x0 += 4, s.objects[0].x1 += 4;     // moved a little
    CHECK(c.look(s.draw()) == Changes::SOME && c.any(s.objects[0]) && !c.any({400, 100, 500, 200, 0, 0}));
    CHECK(c.look(s.draw()) == Changes::SOME);       // still not examined
    c.examined({160, 60, 320, 260, 0, 0}, s.objects);
    CHECK(c.look(s.draw()) == Changes::STILL);
    s.objects.push_back({500, 300, 516, 324, 1, 0});        // something small and new
    CHECK(c.look(s.draw()) == Changes::SOME && c.any(s.objects[1]) && !c.any({150, 60, 320, 260, 0, 0}));
    for (int i = 0; i < 5; i++) {       // something that always changes and never is an object
        c.examined(all, {s.objects[0]});
        s.objects[1].x0 += i % 2 ? -16.f : 16.f, s.objects[1].x1 += i % 2 ? -16.f : 16.f;
        CHECK((c.look(s.draw()) == Changes::SOME) == (i < 4));
        if (i == 4) break;
    }
    s.shift = 30;
    CHECK(c.look(s.draw()) == Changes::MOST);
}

static void covers() {
    // two near ones share a part, the third one is far away
    auto v = cover({{100, 100, 200, 300, 3}, {400, 200, 500, 300, 3}, {1700, 900, 1800, 1000, 3}}, 320, 320, 1920, 1080, 2);
    CHECK(v.size() == 2);
    for (auto& p : v) CHECK(p.x0 >= 0 && p.y0 >= 0 && p.x1 <= 1920 && p.y1 <= 1080 && p.x1 - p.x0 >= 639 && p.x1 - p.x0 <= 961);
    CHECK(v[0].x0 <= 100 && v[0].x1 >= 500 && v[0].y1 >= 300);
    // an object too large for the finest scale gets a coarser one
    v = cover({{300, 20, 900, 1060, 12}}, 320, 320, 1920, 1080, 2);
    CHECK(v.size() == 1 && v[0].x0 <= 300 && v[0].x1 >= 900 && v[0].y0 <= 20 && v[0].y1 >= 1060);
    CHECK(cover({}, 320, 320, 1920, 1080, 2).empty());
}

// A network that sees what is drawn: objects of at least 8 of its pixels, cut off at the edges of the picture it gets.
struct Fake {
    Scene& s;
    int w, h, calls = 0;
    double pixels = 0;
    Finder finder() {
        return {w, h, [this](const Picture& p, std::vector<Box>& to) {
            calls++, pixels += double(w) * h;
            const ptrdiff_t at = p.y - s.memory.data();
            const float x = float(at % (s.w)), y = float(at / s.w), scale = std::max(float(p.w) / float(w), float(p.h) / float(h));
            for (Box b : s.objects) {
                b.x0 = std::max(b.x0 - x, 0.f), b.y0 = std::max(b.y0 - y, 0.f), b.x1 = std::min(b.x1 - x, float(p.w)), b.y1 = std::min(b.y1 - y, float(p.h));
                if (b.x1 - b.x0 >= 8 * scale && b.y1 - b.y0 >= 8 * scale) to.push_back(b);
            }
        }, w * h * 4e-5};
    }
};

struct Result { int64_t nothing, part, full; int missed, wrong, ids; double pixels; };
static Result watch(Scene& s, WatchOptions o, bool small, int frames, const std::function<void(int)>& move) {
    Fake a{s, 640, 384}, b{s, 320, 320};
    Watch w(a.finder(), small ? b.finder() : Finder{}, o);
    Result r{};
    for (int f = 0; f < frames; f++) {
        move(f);
        const auto& out = w.next(s.draw());
        for (auto& k : s.objects) {
            const Box c{std::max(k.x0, 0.f), std::max(k.y0, 0.f), std::min(k.x1, float(s.w)), std::min(k.y1, float(s.h)), 1, 0};
            if (c.x1 - c.x0 < 60 || c.y1 - c.y0 < 60) continue;
            if (std::none_of(out.begin(), out.end(), [&](const Track& t) { return overlap(t.box, c) > 0.5f; })) r.missed++;
        }
        for (auto& t : out) {
            r.ids = std::max(r.ids, t.id);
            if (std::none_of(s.objects.begin(), s.objects.end(), [&](const Box& k) { return overlap(t.box, k) > 0.3f; })) r.wrong++;
        }
    }
    return r.nothing = w.count[0], r.part = w.count[1], r.full = w.count[2], r.pixels = a.pixels + b.pixels, r;
}

static void decisions() {
    WatchOptions o;
    o.crowd = WatchOptions::TURNS;
    const Box standing{1000, 500, 1100, 700, 0.9f, 0}, walking{300, 300, 380, 460, 0.9f, 0};
    auto step = [](Box& b, float x) { b.x0 += x, b.x1 += x; };
    {   // nothing moves: only the regular looks
        Scene s{1920, 1080, Picture::NV12};
        s.objects = {standing};
        const Result r = watch(s, o, true, 30, [](int) {});
        CHECK(r.nothing == 24 && r.part == 0 && r.full == 6 && r.missed == 0 && r.wrong == 0 && r.ids == 1);
        const Result one = watch(s, o, false, 30, [](int) {});
        CHECK(one.nothing == 24 && one.full == 6 && one.missed == 0);
    }
    {   // one walks, one stands: parts in between; both keep their numbers
        Scene s{1920, 1080, Picture::NV12};
        s.objects = {standing, walking};
        const Result r = watch(s, o, true, 40, [&](int) { step(s.objects[1], 5); });
        CHECK(r.part >= 30 && r.full <= 9 && r.missed == 0 && r.wrong == 0 && r.ids == 2);
        s.objects = {standing, walking};
        const Result one = watch(s, o, false, 20, [&](int) { step(s.objects[1], 5); });
        CHECK(one.full == 20 && one.missed == 0);
        s.objects = {standing, walking}, o.predict = true;
        const Result guess = watch(s, o, false, 40, [&](int) { step(s.objects[1], 5); });
        CHECK(guess.nothing >= 20 && guess.missed == 0 && guess.ids == 2);
        o.predict = false;
    }
    {   // one comes in from the side
        Scene s{1920, 1080, Picture::NV12};
        s.objects = {standing, {-120, 300, -20, 500, 0.9f, 0}};
        o.every = 1000;
        const Result r = watch(s, o, true, 60, [&](int) { step(s.objects[1], 8); });
        CHECK(r.ids == 2 && r.missed <= 6 && r.full < 12);
        o.every = 5;
    }
    {   // the camera moves: parts take turns, or the small network looks at everything, or the full picture every time
        Scene s{1920, 1080, Picture::NV12};
        s.objects = {standing, walking};
        auto pan = [&](int) { s.shift += 7; for (auto& k : s.objects) step(k, -3); };
        const Result r = watch(s, o, true, 40, pan);
        CHECK(r.nothing == 0 && r.part >= 15 && r.missed == 0 && r.wrong == 0 && r.ids == 2);
        s.objects = {standing, walking}, o.crowd = WatchOptions::WHOLE;
        const Result full = watch(s, o, true, 40, pan);
        s.objects = {standing, walking}, o.crowd = WatchOptions::COARSE;
        const Result coarse = watch(s, o, true, 40, pan);
        CHECK(coarse.part >= 15 && coarse.missed == 0 && coarse.ids == 2);
        CHECK(full.full == 40 && full.missed == 0);
    }
}

int main() {
    changes(1920, 1080, Picture::NV12, true);
    changes(1920, 1080, Picture::NV12, false);
    changes(1280, 720, Picture::YUYV, false);
    changes(854, 480, Picture::RGB, false);
    covers();
    decisions();
    if (!failed) puts("all tests passed");
    return failed != 0;
}
