// The way from a picture to the rows of the network against exact arithmetic in double, for many sizes, lines and columns.
#include <array>
#include <cstdio>
#include <random>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "picture.h"
using namespace rpy;

// Memory of a picture that ends right before a page nobody may touch: reading past the end stops the test.
struct Memory {
    uint8_t* p;
    explicit Memory(size_t n) {
#ifdef __linux__
        const size_t page = size_t(sysconf(_SC_PAGESIZE)), whole = (n + page - 1) / page * page;
        uint8_t* m = static_cast<uint8_t*>(mmap(nullptr, whole + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        mprotect(m + whole, page, PROT_NONE), p = m + whole - n;       // never given back: the test is short
#else
        p = new uint8_t[n];
#endif
    }
};

static std::vector<double> mean(const std::vector<double>& in, int w, int h, int ow, int oh) {     // exact area mean or linear interpolation
    auto axis = [](int n, int o) {
        std::vector<std::vector<std::pair<int, double>>> v(static_cast<size_t>(o));
        const double f = double(n) / o;
        for (int i = 0; i < o; i++) {
            if (f >= 1) for (int j = int(i * f + 1e-9); j < (i + 1) * f - 1e-9; j++) v[size_t(i)].push_back({j, (std::min((i + 1) * f, j + 1.) - std::max(i * f, double(j))) / f});
            else { const double c = (i + .5) * f - .5; const int p = int(std::floor(c)); v[size_t(i)] = {{std::clamp(p, 0, n - 1), 1 - (c - p)}, {std::clamp(p + 1, 0, n - 1), c - p}}; }
        }
        return v;
    };
    const auto ax = axis(w, ow), ay = axis(h, oh);
    std::vector<double> out(size_t(ow) * oh);
    for (int y = 0; y < oh; y++) for (int x = 0; x < ow; x++) for (auto [j, a] : ay[size_t(y)]) for (auto [i, b] : ax[size_t(x)]) out[size_t(y) * ow + x] += a * b * in[size_t(j) * w + i];
    return out;
}

int main() {
    std::mt19937 rng(5);   // the limit of 5.5 below: a step of chroma is 2.1 steps of blue
    int bad = 0;
    const int sizes[][4] = {{1920, 1080, 640, 384}, {1920, 1080, 1088, 608}, {1920, 1080, 640, 640}, {1280, 720, 640, 384}, {3840, 2160, 640, 384}, {640, 480, 640, 640},
                            {640, 480, 640, 384}, {426, 640, 640, 640}, {500, 374, 320, 320}, {320, 240, 640, 640}, {1920, 1080, 416, 416}, {130, 98, 96, 64}, {2048, 1536, 1088, 608}, {64, 64, 64, 64}};
    for (auto& s : sizes) {
        const int w = s[0], h = s[1], nw = s[2], nh = s[3];
        for (int kind = 0; kind < 6; kind++) {     // noise or smooth; lines, columns or three planes
            const bool columns = kind % 3 == 1, planes = kind % 3 == 2, smooth = kind > 2, bt601 = smooth, full = (w / 2 + kind) % 3 == 0;
            const size_t cols = size_t(w + 127) / 128, high = size_t(h + 15) / 16 * 16, line = columns ? 128 : size_t(w), column = columns ? 128 * high * 3 / 2 : 0;
            Memory mem(columns ? cols * column : line * high * 3 / 2);
            Picture p{mem.p, mem.p + line * high, w, h, line, column, bt601, full, planes ? Picture::I420 : Picture::NV12, planes ? mem.p + line * high + line / 2 * (high / 2) : nullptr};
            auto chroma = [&](int x, int y, int c) { return planes ? (c ? p.v : p.uv) + size_t(y) * (line / 2) + x : p.at(p.uv, 2 * x + c, y); };
            std::vector<double> Y(size_t(w) * h), U(size_t(w / 2) * (h / 2)), V(U.size());
            auto value = [&](int x, int y, int c) { return smooth ? int(128 + 100 * std::sin(x * .013 * (c + 1) + y * .017)) : int(rng() & 255); };
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) Y[size_t(y) * w + x] = *p.at(p.y, x, y) = uint8_t(value(x, y, 0));
            for (int y = 0; y < h / 2; y++) for (int x = 0; x < w / 2; x++) U[size_t(y) * (w / 2) + x] = *chroma(x, y, 0) = uint8_t(value(x, y, 1)), V[size_t(y) * (w / 2) + x] = *chroma(x, y, 1) = uint8_t(value(x, y, 2));
            Input in(nw, nh);
            in.set(p);
            const Letterbox& b = in.box();
            const auto y = mean(Y, w, h, b.w, b.h), u = mean(U, w / 2, h / 2, b.w / 2, b.h / 2), v = mean(V, w / 2, h / 2, b.w / 2, b.h / 2);
            Input::Scratch sc;
            in.start(sc);
            std::vector<int8_t> row(size_t(nw) * 3 + 16, 77);
            double worst = 0, sum = 0, bias = 0;
            const double kr = bt601 ? .299 : .2126, kb = bt601 ? .114 : .0722, kg = 1 - kr - kb, sy = full ? 1 : 255. / 219, sc2 = full ? 1 : 255. / 224;
            for (int r = nh - 1; r >= 0; r--) {      // any order
                in.row(r, row.data(), sc);
                for (int i = 0; i < 16; i++) if (row[size_t(nw) * 3 + i] != 77) bad++, puts("written past the end");
                for (int x = 0; x < nw; x++) {
                    double t[3] = {114, 114, 114};
                    const int px = x - b.x, py = r - b.y;
                    if (px >= 0 && px < b.w && py >= 0 && py < b.h) {
                        const size_t c = size_t(py / 2) * (b.w / 2) + px / 2;
                        const double l = (y[size_t(py) * b.w + px] - (full ? 0 : 16)) * sy, cb = (u[c] - 128) * sc2, cr = (v[c] - 128) * sc2;
                        t[0] = l + 2 * (1 - kr) * cr, t[2] = l + 2 * (1 - kb) * cb, t[1] = l - (2 * (1 - kb) * kb * cb + 2 * (1 - kr) * kr * cr) / kg;
                        for (double& k : t) k = std::clamp(k, 0., 255.);
                    }
                    for (int c = 0; c < 3; c++) { const double e = row[size_t(x) * 3 + c] + 128 - t[c]; worst = std::max(worst, std::fabs(e)), sum += e * e, bias += e; }
                }
            }
            // a copy without gaps holds the same picture
            Memory tight(p.bytes());
            Input again(nw, nh);
            again.set(p.copy(tight.p));
            Input::Scratch sd;
            again.start(sd);
            std::vector<int8_t> other(size_t(nw) * 3);
            for (int r = 0; r < nh; r++) if (in.row(r, row.data(), sc), again.row(r, other.data(), sd), memcmp(row.data(), other.data(), other.size())) { bad++, puts("copy differs"); break; }
            const double n = double(nw) * nh * 3, rms = std::sqrt(sum / n);
            const bool ok = worst <= 5.5 && rms < 0.9 && std::fabs(bias / n) < 0.15;
            bad += !ok;
            printf("%4dx%-4d -> %4dx%-4d %-7s %-6s largest error %.2f rms %.3f mean %+.3f %s\n", w, h, nw, nh, columns ? "columns" : planes ? "planes" : "lines", smooth ? "smooth" : "noise", worst, rms, bias / n, ok ? "" : "FAIL");
        }
    }
    // One plane: RGB, BGR, YUYV; also odd sizes, and pictures many times the size of the network. No byte behind the last row.
    const int packed[][4] = {{1920, 1080, 640, 384}, {1280, 720, 640, 640}, {640, 480, 640, 640}, {333, 211, 320, 320}, {101, 77, 416, 416}, {4032, 3024, 320, 320}, {4671, 731, 640, 640}, {5000, 400, 320, 320}, {639, 639, 640, 640}, {4, 4, 64, 64}};
    for (auto& s : packed) for (const auto kind : {Picture::RGB, Picture::BGR, Picture::YUYV}) for (int smooth = 0; smooth < 2; smooth++) {
        const bool yuv = kind == Picture::YUYV;
        const int w = yuv ? s[0] & ~1 : s[0], h = s[1], nw = s[2], nh = s[3], bytes = yuv ? 2 : 3;
        const size_t line = size_t(w) * bytes + size_t(smooth * 24);
        Memory mem(line * (h - 1) + size_t(w) * bytes);
        Picture p{mem.p, nullptr, w, h, line, 0, false, false, kind};
        const int planes = 3;
        std::vector<double> v[3], small[3];
        for (int c = 0; c < planes; c++) v[c].resize(size_t(yuv && c ? w / 2 : w) * h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w * bytes; x++) {
            const int c = yuv ? x % 2 ? 1 + x / 2 % 2 : 0 : kind == Picture::BGR ? 2 - x % 3 : x % 3, at = yuv ? x % 2 ? x / 4 : x / 2 : x / 3;
            v[c][size_t(y) * (yuv && c ? w / 2 : w) + at] = mem.p[size_t(y) * line + x] = uint8_t(smooth ? int(128 + 100 * std::sin(at * .013 * (c + 1) + y * .017)) : int(rng() & 255));
        }
        Input in(nw, nh);
        in.set(p);
        const Letterbox& b = in.box();
        for (int c = 0; c < planes; c++) small[c] = yuv && c ? mean(v[c], w / 2, h, b.w / 2, b.h / 2) : mean(v[c], w, h, b.w, b.h);
        Input::Scratch sc;
        in.start(sc);
        std::vector<int8_t> row(size_t(nw) * 3 + 16, 77);
        double worst = 0, sum = 0, bias = 0;
        for (int r = nh - 1; r >= 0; r--) {
            in.row(r, row.data(), sc);
            for (int i = 0; i < 16; i++) if (row[size_t(nw) * 3 + i] != 77) bad++, puts("written past the end");
            for (int x = 0; x < nw; x++) {
                double t[3] = {114, 114, 114};
                const int px = x - b.x, py = r - b.y;
                if (px >= 0 && px < b.w && py >= 0 && py < b.h) {
                    if (yuv) {
                        const size_t c = size_t(py / 2) * (b.w / 2) + px / 2;
                        const double l = (small[0][size_t(py) * b.w + px] - 16) * 255 / 219, cb = (small[1][c] - 128) * 255 / 224, cr = (small[2][c] - 128) * 255 / 224;
                        t[0] = l + 1.5748 * cr, t[1] = l - .187324 * cb - .468124 * cr, t[2] = l + 1.8556 * cb;
                    } else for (int c = 0; c < 3; c++) t[c] = small[c][size_t(py) * b.w + px];
                    for (double& k : t) k = std::clamp(k, 0., 255.);
                }
                for (int c = 0; c < 3; c++) { const double e = row[size_t(x) * 3 + c] + 128 - t[c]; worst = std::max(worst, std::fabs(e)), sum += e * e, bias += e; }
            }
        }
        const double n = double(nw) * nh * 3, rms = std::sqrt(sum / n);
        const bool ok = worst <= (yuv ? 5.5 : 3.5) && rms < 0.9 && std::fabs(bias / n) < 0.15;
        bad += !ok;
        printf("%4dx%-4d -> %4dx%-4d %-7s %-6s largest error %.2f rms %.3f mean %+.3f %s\n", w, h, nw, nh, yuv ? "YUYV" : kind == Picture::RGB ? "RGB" : "BGR", smooth ? "smooth" : "noise", worst, rms, bias / n, ok ? "" : "FAIL");
    }
    // Parts of a picture: the number of a pixel is its value, so a wrong place shows. The last one ends where the memory ends.
    for (const auto kind : {Picture::NV12, Picture::I420, Picture::YUYV, Picture::RGB}) for (int columns = 0; columns <= (kind == Picture::NV12); columns++) {
        const int w = 400, h = 90, wide = Picture{nullptr, nullptr, w, h, 0, 0, false, false, kind}.wide();
        const size_t line = columns ? 128 : size_t(wide), column = columns ? 128 * h * 3 / 2 : 0, bytes = columns ? 4 * column : line * h * (kind <= Picture::I420 ? 3 : 2) / 2, luma = 128 * h;
        Memory mem(bytes), out(bytes);
        for (size_t i = 0; i < bytes; i++) mem.p[i] = uint8_t(i * 131 >> 3);
        const Picture p{mem.p, kind <= Picture::I420 ? mem.p + (columns ? luma : line * h) : nullptr, w, h, line, column, false, false, kind, kind == Picture::I420 ? mem.p + line * h * 5 / 4 : nullptr};
        bool same = true;
        for (auto& c : {std::array{0, 0, 400, 90}, {101, 7, 77, 31}, {131, 60, 999, 999}, {300, 45, 100, 45}}) {
            const Picture q = p.cut(c[0], c[1], c[2], c[3]), t = q.copy(out.p);
            const int across = columns ? 128 : kind >= Picture::RGB ? 1 : 2, x0 = c[0] / across * across, y0 = kind <= Picture::I420 ? c[1] & ~1 : c[1], unit = wide / w;
            same &= q.w > 0 && q.h > 0 && x0 + q.w <= w && y0 + q.h <= h && (c[2] > w || std::abs(q.w - c[2]) < 2) && t.w == q.w;
            for (int y = 0; y < q.h; y++) for (int x = 0; x < q.w * unit; x++) same &= t.y[size_t(y) * t.line + size_t(x)] == *p.at(p.y, x0 * unit + x, y0 + y);
            for (int y = 0; q.uv && y < q.h / 2; y++) for (int x = 0; x < (q.v ? q.w / 2 : q.w); x++)
                same &= q.v ? t.uv[y * (t.w / 2) + x] == p.uv[(y0 / 2 + y) * (w / 2) + x0 / 2 + x] && t.v[y * (t.w / 2) + x] == p.v[(y0 / 2 + y) * (w / 2) + x0 / 2 + x] : t.uv[y * t.w + x] == *p.at(p.uv, x0 + x, y0 / 2 + y);
            Input a(96, 64), b(96, 64);
            Input::Scratch sa, sb;
            std::vector<int8_t> ra(96 * 3), rb(96 * 3);
            a.set(q), b.set(t), a.start(sa), b.start(sb);
            for (int r = 0; r < 64; r++) a.row(r, ra.data(), sa), b.row(r, rb.data(), sb), same &= ra == rb;
        }
        bad += !same;
        printf("parts of a picture, kind %d%s: %s\n", kind, columns ? " in columns" : "", same ? "PASS" : "FAIL");
    }
    puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
