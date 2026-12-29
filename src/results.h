// What a network finds: boxes, also turned ones, the points of a body, masks and classes of the whole picture.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "neon.h"

namespace rpy {
// Corners in input pixels, not clipped to the image. A turned box is these corners turned around their centre by angle: radians,
// from the x axis to the y axis, that is clockwise on the screen.
struct Detection { float x0, y0, x1, y1, score; int cls; float angle = 0; };
struct Point { float x, y, score; };                    // in input pixels, and how sure the network is that it can be seen
struct Mask { int x, y, w, h; std::vector<f16> v; };    // cells of the prototype map, row by row: above 0 on the object
struct Class { float score; int cls; };                 // of the whole picture

struct Turned { float x, y, w, h, c, s; };              // centre, size, cosine and sine of the angle
inline Turned turned(const Detection& d) { return {(d.x0 + d.x1) / 2, (d.y0 + d.y1) / 2, d.x1 - d.x0, d.y1 - d.y0, std::cos(d.angle), std::sin(d.angle)}; }

// Area that two turned boxes share over the area of both together: box a, seen from b, is cut at the four sides of b.
inline float overlap(const Turned& a, const Turned& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, reach = std::sqrt(a.w * a.w + a.h * a.h) + std::sqrt(b.w * b.w + b.h * b.h);
    if (4 * (dx * dx + dy * dy) >= reach * reach || std::min({a.w, a.h, b.w, b.h}) <= 0) return 0;
    const float x = dx * b.c + dy * b.s, y = dy * b.c - dx * b.s, c = a.c * b.c + a.s * b.s, s = a.s * b.c - a.c * b.s;
    const float ux = a.w / 2 * c, uy = a.w / 2 * s, vx = -a.h / 2 * s, vy = a.h / 2 * c;
    float p[2][20][2] = {{{x - ux - vx, y - uy - vy}, {x + ux - vx, y + uy - vy}, {x + ux + vx, y + uy + vy}, {x - ux + vx, y - uy + vy}}, {}};
    int n = 4, now = 0;                 // every cut adds one corner at most; where rounding bends a side, half as many as there are
    for (int side = 0; side < 4; side++, now ^= 1) {
        const int axis = side / 2;
        const float sign = side % 2 ? -1.f : 1.f, half = (axis ? b.h : b.w) / 2;
        int m = 0;
        for (int i = 0; i < n; i++) {
            const float *q = p[now][i], *r = p[now][i + 1 < n ? i + 1 : 0], d = half - sign * q[axis], e = half - sign * r[axis];
            float (*to)[2] = p[now ^ 1];
            if (d >= 0) to[m][0] = q[0], to[m++][1] = q[1];
            if ((d >= 0) != (e >= 0)) to[m][0] = q[0] + d / (d - e) * (r[0] - q[0]), to[m++][1] = q[1] + d / (d - e) * (r[1] - q[1]);
        }
        n = m;
    }
    float twice = 0;
    for (int i = 0; i < n; i++) {
        const float *q = p[now][i], *r = p[now][i + 1 < n ? i + 1 : 0];
        twice += q[0] * r[1] - r[0] * q[1];
    }
    const float area = std::fabs(twice) / 2;
    return area / (a.w * a.h + b.w * b.h - area);
}

inline float overlap(const Detection& a, const Detection& b) {
    if (a.angle != 0 || b.angle != 0) return overlap(turned(a), turned(b));
    const float w = std::min(a.x1, b.x1) - std::max(a.x0, b.x0), h = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (w <= 0 || h <= 0) return 0;
    return w * h / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - w * h);
}
}  // namespace rpy
