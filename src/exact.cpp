#include "exact.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace rpy {
namespace {
constexpr uint32_t kNone = ~0u;
constexpr int kBlock = 16;      // outputs of a product that are computed together

float half(uint16_t h) {        // fp16 to fp32
    const int e = h >> 10 & 31, m = h & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24);
    return h >> 15 ? -v : v;
}
std::vector<float> halves(const float* from, size_t n) {
    std::vector<uint16_t> h(n);
    memcpy(h.data(), from, 2 * n);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) v[i] = half(h[i]);
    return v;
}

void activate(uint32_t act, float* p, int n, float limit = 0) {
    if (act == SILU) for (int i = 0; i < n; i++) p[i] /= 1 + std::exp(-p[i]);
    if (act == RELU || act == FLOOR) for (int i = 0; i < n; i++) p[i] = std::max(p[i], limit);
    if (act == GELU) for (int i = 0; i < n; i++) p[i] *= 0.5f * std::erfc(p[i] * -0.707106781f);
}

// y = (x - mean) / deviation * g + h over the c channels of a pixel. w: g, h, epsilon.
void normalize(const float* x, float* y, int c, const float* w) {
    double sum = 0, squares = 0;
    for (int i = 0; i < c; i++) sum += double(x[i]);
    const double mean = sum / c;
    for (int i = 0; i < c; i++) squares += (double(x[i]) - mean) * (double(x[i]) - mean);
    const double by = 1 / std::sqrt(squares / c + double(w[2 * c]));
    for (int i = 0; i < c; i++) y[i] = float((double(x[i]) - mean) * by) * w[i] + w[c + i];
}

void softmax(float* s, int n) {
    const float top = *std::max_element(s, s + n);
    double sum = 0;
    for (int i = 0; i < n; i++) s[i] = std::exp(s[i] - top), sum += double(s[i]);
    for (int i = 0; i < n; i++) s[i] = float(double(s[i]) / sum);
}
}  // namespace

Exact::Exact(const std::string& path, int threads) : pool_(threads) {
    const std::vector<float> values = read(path);
    for (auto& b : bufs_) maps_.emplace_back(size_t(b.c) * b.h * b.w);
    image_.resize(size_t(width_) * size_t(height_) * 3);
    weights_.resize(ops_.size());
    for (size_t i = 0; i < ops_.size(); i++) prepare(i, values.data());
}

// weight(o, i): of output o and input i
template <class F> Exact::Product Exact::product(int k, int n, F&& weight, const float* bias) {
    Product p{k, n, std::vector<float>(size_t(n + kBlock - 1) / kBlock * kBlock * size_t(k)), std::vector<float>(size_t(n + kBlock - 1) / kBlock * kBlock)};
    std::copy(bias, bias + n, p.b.begin());
    for (int o = 0; o < n; o++) for (int i = 0; i < k; i++) p.w[size_t(o / kBlock) * kBlock * size_t(k) + size_t(i) * kBlock + size_t(o % kBlock)] = weight(size_t(o), size_t(i));
    return p;
}

void Exact::prepare(size_t i, const float* values) {
    const Op& o = ops_[i];
    Weights& to = weights_[i];
    const float* v = values + o.weights;
    const int n = int(t_[o.out].c);
    if (o.type == CONV) {
        const int c = int(t_[o.in0].c + (o.extra == UPSAMPLED ? t_[o.in1].c : 0)), taps = int(o.k * o.k), k = c * taps;
        to.p[0] = product(k, n, [&](size_t out, size_t in) { return v[(out * size_t(c) + in % size_t(c)) * size_t(taps) + in / size_t(c)]; }, v + size_t(n) * size_t(k));
        if (o.act == FLOOR) to.limit = v[size_t(n) * size_t(k + 1)];
    } else if (o.type == DWCONV) {      // [tap][channel], then biases
        const size_t taps = o.k * o.k;
        for (size_t t = 0; t < taps; t++) for (size_t c = 0; c < size_t(n); c++) to.table.push_back(v[c * taps + t]);
        to.table.insert(to.table.end(), v + size_t(n) * taps, v + size_t(n) * (taps + 1));
        if (o.act == FLOOR) to.limit = v[size_t(n) * (taps + 1)];
    } else if (is_token(o)) {
        const Layout l = layout(o);
        if (l.norm) to.norm.assign(v, v + 2 * l.norm + 1), v += 2 * l.norm + 1;
        to.scale.assign(v, v + l.scale), v += l.scale;
        if (l.halves) to.table = halves(v, l.table), v += (l.table + 1) / 2; else to.table.assign(v, v + l.table), v += l.table;
        for (int j = 0; j < l.products; j++) {
            const size_t k = size_t(l.k[j]), m = size_t(l.n[j]);
            if (l.wide) to.p[j] = product(int(k), int(m), [&](size_t out, size_t in) { return v[m + out * k + in]; }, v);
            else if (l.dot) {           // inv, zero, unit, start, b, W in 8 bits
                const float *inv = v, *unit = v + 2 * k, *b = unit + 2 * m;
                const int8_t* const w = reinterpret_cast<const int8_t*>(b + m);
                to.p[j] = product(int(k), int(m), [&](size_t out, size_t in) { return float(w[out * k + in]) * unit[out] * inv[in]; }, b);
            } else {
                const std::vector<float> w = halves(v + m, m * k);
                to.p[j] = product(int(k), int(m), [&](size_t out, size_t in) { return w[out * k + in]; }, v);
            }
            v += l.values(l.k[j], l.n[j]);
        }
    }
}

void Exact::each_row(int rows, const std::function<void(int, int)>& f) {
    const int jobs = std::min(rows, 4 * pool_.size());
    pool_.run(jobs, [&](int j) { f(int(int64_t(rows) * j / jobs), int(int64_t(rows) * (j + 1) / jobs)); });
}

// in: the inputs of the first pixel, a number of spans, then those of the next one. The outputs of the pixels are step apart.
void Exact::multiply(const Product& p, const Span* in, int spans, int pixels, float* out, int step) {
    for (int o = 0; o < p.n; o += kBlock) {
        const int m = std::min(kBlock, p.n - o);
        for (int i = 0; i < pixels; i++) {
            float sum[kBlock] = {};
            const float* w = &p.w[size_t(o) * size_t(p.k)];
            for (int s = 0; s < spans; s++) {
                const Span& x = in[i * spans + s];
                for (int j = 0; j < x.n; j++, w += kBlock) for (int q = 0; q < kBlock; q++) sum[q] += x.p[j] * w[q];
            }
            for (int q = 0; q < m; q++) out[size_t(i) * size_t(step) + size_t(o + q)] = sum[q] + p.b[size_t(o + q)];
        }
    }
}

void Exact::convolve(const Op& o, const Weights& w) {
    const View x = map(o.in0), y = map(o.out), z = o.extra ? map(o.in1) : View{};
    const int k = int(o.k), s = int(o.s), pad = int(o.pad);
    std::vector<float> beyond(size_t(x.c));             // what lies around the map
    if (!o.in0) for (int c = 0; c < 3; c++) beyond[size_t(c)] = float(o.border >> 8 * c & 255) / 255;
    each_row(y.h, [&](int r0, int r1) {
        std::vector<Span> in;
        for (int r = r0; r < r1; r++) {
            in.clear();
            for (int q = 0; q < y.w; q++) {
                for (int t = 0; t < k * k; t++) {
                    const int a = r * s - pad + t / k, b = q * s - pad + t % k;
                    in.push_back({a >= 0 && b >= 0 && a < x.h && b < x.w ? x.at(a, b) : beyond.data(), x.c});
                }
                if (o.extra == UPSAMPLED) in.push_back({z.at(r / 2, q / 2), z.c});
            }
            multiply(w.p[0], in.data(), int(in.size()) / y.w, y.w, y.at(r, 0), y.cs);
            for (int q = 0; q < y.w; q++) {
                float* const to = y.at(r, q);
                activate(o.act, to, y.c, w.limit);
                if (o.extra == RESIDUAL) for (int c = 0; c < y.c; c++) to[c] += z.at(r, q)[c];
            }
        }
    });
}

void Exact::depthwise(const Op& o, const Weights& w) {
    const View x = map(o.in0), y = map(o.out);
    const int k = int(o.k), s = int(o.s), pad = int(o.pad);
    each_row(y.h, [&](int r0, int r1) {
        std::vector<float> sum(static_cast<size_t>(y.c));
        for (int i = r0 * y.w; i < r1 * y.w; i++) {
            std::copy_n(&w.table[size_t(k * k) * sum.size()], sum.size(), sum.begin());
            for (int t = 0; t < k * k; t++) {
                const int a = i / y.w * s - pad + t / k, b = i % y.w * s - pad + t % k;
                if (a < 0 || b < 0 || a >= x.h || b >= x.w) continue;
                const float *const v = x.at(a, b), *const f = &w.table[size_t(t) * sum.size()];
                for (size_t c = 0; c < sum.size(); c++) sum[c] += v[c] * f[c];
            }
            activate(o.act, sum.data(), y.c, w.limit);
            std::copy(sum.begin(), sum.end(), y.at(i));
        }
    });
}

// Within windows of so many pixels: y(i) = sum over j of softmax_j(q(i) k(j) scale) v(j), for every head with its kd channels of queries and
// keys and its share of the values. The channels of the next head begin so far apart, or 0: right behind those of this one.
void Exact::attention(const View& q, const View& k, const View& v, const View& y, int heads, int kd, int apart, int window, float scale) {
    const int dv = y.c / heads, keys = apart ? apart : kd, values = apart ? apart : dv;
    each_row(y.h * y.w, [&](int p0, int p1) {
        std::vector<float> share(static_cast<size_t>(window)), sum(static_cast<size_t>(dv));
        for (int p = p0; p < p1; p++)
            for (int h = 0; h < heads; h++) {
                const int first = p / window * window;
                const float* const a = q.at(p) + h * keys;
                for (int j = 0; j < window; j++) {
                    const float* const b = k.at(first + j) + h * keys;
                    float s = 0;
                    for (int c = 0; c < kd; c++) s += a[c] * b[c];
                    share[size_t(j)] = s * scale;
                }
                softmax(share.data(), window);
                std::fill(sum.begin(), sum.end(), 0.f);
                for (int j = 0; j < window; j++) {
                    const float* const b = v.at(first + j) + h * values;
                    for (int c = 0; c < dv; c++) sum[size_t(c)] += share[size_t(j)] * b[c];
                }
                std::copy(sum.begin(), sum.end(), y.at(p) + h * dv);
            }
    });
}

void Exact::start() {
    for (size_t i = 0; i < image_.size(); i++) maps_[t_[0].buf][i] = float(image_[i]) / 255;
}

void Exact::run(const std::function<void(size_t)>& after) {
    start();
    for (size_t i = 0; i < ops_.size(); i++) {
        layer(i);
        if (after) after(i);
    }
}

void Exact::layer(size_t i) {
    const Op& o = ops_[i];
    if (o.type == CONV) return convolve(o, weights_[i]);
    if (o.type == DWCONV) return depthwise(o, weights_[i]);
    if (is_token(o)) return token(o, weights_[i]);
    const View x = map(o.in0), y = map(o.out), z = o.in1 == kNone ? View{} : map(o.in1);
    float scale;
    memcpy(&scale, &o.extra, 4);
    if (o.type == ATTENTION) {      // every head has its queries, keys and values side by side
        const int kd = int(o.s);
        View k = x, v = x;
        k.p += kd, v.p += 2 * kd;
        return attention(x, k, v, y, int(o.k), kd, 2 * kd + y.c / int(o.k), x.h * x.w, scale);
    }
    // the mean or the maximum over the pixels [y0, y1) x [x0, x1) that lie on the map
    auto over = [&](int c, int y0, int y1, int x0, int x1, bool mean) {
        double sum = 0;
        float top = -INFINITY;
        y0 = std::max(y0, 0), x0 = std::max(x0, 0), y1 = std::min(y1, x.h), x1 = std::min(x1, x.w);
        for (int r = y0; r < y1; r++) for (int q = x0; q < x1; q++) sum += double(x.at(r, q)[c]), top = std::max(top, x.at(r, q)[c]);
        return mean ? float(sum / ((y1 - y0) * (x1 - x0))) : top;
    };
    each_row(y.h, [&](int r0, int r1) {
        for (int r = r0; r < r1; r++)
            for (int q = 0; q < y.w; q++) {
                float* const to = y.at(r, q);
                const int up = (x.c + 7) / 8 * 8, part = (y.c + 7) / 8 * 8;     // where the second half of TILEPOOL4 begins; the pixels of SHUFFLE2
                for (int c = 0; c < (o.type == TILEPOOL4 ? x.c : y.c); c++)
                    switch (o.type) {
                    case ADD: to[c] = x.at(r, q)[c] + z.at(r, q)[c]; break;
                    case AVGPOOL2: to[c] = over(c, r, r + 2, q, q + 2, true); break;
                    case MAXPOOL5: to[c] = over(c, r - 2, r + 3, q - 2, q + 3, false); break;
                    case MAXPOOL3: to[c] = over(c, 2 * r - 1, 2 * r + 2, 2 * q - 1, 2 * q + 2, false); break;
                    case MAXPOOL2: to[c] = std::max(over(c, r, r + 2, q, q + 2, false), r + 1 < x.h && q + 1 < x.w ? -INFINITY : 0.f); break;
                    case MEAN: to[c] = over(c, 0, x.h, 0, x.w, true); break;
                    case UP2: to[c] = x.at(r / 2, q / 2)[c]; break;
                    case SHUFFLE2: to[c] = x.at(r / 2, q / 2)[(r % 2 * 2 + q % 2) * part + c]; break;
                    case COPY: to[c] = x.at(r, q)[c]; break;
                    case TILEPOOL4: for (bool mean : {true, false}) to[mean ? c : up + c] = over(c, 4 * r, 4 * r + 4, 4 * q, 4 * q + 4, mean); break;
                    }
            }
    });
}

// ---- layers of transformer networks, described in tools/detr.py and tools/dfine.py ----
void Exact::token(const Op& o, const Weights& w) {
    const View x = map(o.in0), y = map(o.out), z = o.in1 == kNone ? View{} : map(o.in1), third = o.border == kNone ? View{} : map(o.border);
    const int k = int(o.k), s = int(o.s), span = o.type == WINDOWS ? x.w / s : o.type == UNWINDOW ? y.w / s : 0, tokens = span * span + 1;
    auto pixels = [&](auto&& f) { each_row(y.h * y.w, [&](int p0, int p1) { for (int p = p0; p < p1; p++) f(p); }); };
    float scale;
    memcpy(&scale, &o.extra, 4);
    switch (o.type) {
    case PATCH:
        pixels([&](int p) {
            std::vector<float> in;
            for (int r = 0; r < k; r++) for (int j = 0; j < 3 * k; j++) in.push_back(float(int(image_[size_t((p / y.w * k + r) * x.w * 3 + p % y.w * k * 3 + j)]) - 128) / 256);
            const Span a{in.data(), int(in.size())};
            multiply(w.p[0], &a, 1, 1, y.at(p), 0);
        });
        break;
    case WINDOWS:           // tokens in the order of their windows, a class token first: that is the table alone
        pixels([&](int p) {
            const int g = p / tokens, i = p % tokens - 1;
            const float* const from = i < 0 ? nullptr : x.at(g / s * span + i / span, g % s * span + i % span);
            for (int c = 0; c < y.c; c++) y.at(p)[c] = w.table[size_t(p) * size_t(y.c) + size_t(c)] + (from ? from[c] : 0);
        });
        break;
    case UNWINDOW:
        pixels([&](int p) {
            const int r = p / y.w, q = p % y.w;
            normalize(x.at((r / span * s + q / span) * tokens + 1 + r % span * span + q % span), y.at(p), y.c, w.norm.data());
        });
        break;
    case NORM: pixels([&](int p) { normalize(x.at(p), y.at(p), y.c, w.norm.data()), activate(o.act, y.at(p), y.c); }); break;
    case LINEAR: case FEED:
        pixels([&](int p) {
            std::vector<float> in(x.at(p), x.at(p) + x.c), out(size_t(w.p[0].n));
            if (z.p) for (int c = 0; c < x.c; c++) in[size_t(c)] += z.at(p)[c];
            if (!w.norm.empty()) normalize(in.data(), in.data(), x.c, w.norm.data());
            for (const Product* q = w.p; q < w.p + (o.type == FEED ? 2 : 1); q++) {
                const Span a{in.data(), q->k};
                out.resize(size_t(q->n));
                multiply(*q, &a, 1, 1, out.data(), 0);
                if (q == w.p) activate(o.act, out.data(), q->n);
                in.swap(out);
            }
            const float* const rest = o.type == FEED ? x.at(p) : third.p ? third.at(p) : nullptr;
            for (int c = 0; c < y.c; c++) y.at(p)[c] = rest ? rest[c] + in[size_t(c)] * w.scale[size_t(c)] : in[size_t(c)];
        });
        break;
    case ATTEND: attention(x, z, third, y, k, x.c / k, 0, s, scale); break;
    case TOPK: {            // the pixels of all maps with the largest logits: their features, then their boxes. None whose box has no width
        std::vector<std::pair<float, int>> best;
        std::vector<const float*> features;
        for (uint32_t m = 0; m < levels(o); m++) {
            const View a = map(o.in0 + m), b = map(o.in1 + m);
            for (int p = 0; p < a.h * a.w; p++) {
                const int number = int(best.size());
                best.push_back({w.table[size_t(number) * 4 + 2] > 0 ? -*std::max_element(a.at(p), a.at(p) + a.c) : 1e9f, number});
                features.push_back(b.at(p));
            }
        }
        std::partial_sort(best.begin(), best.begin() + y.h, best.end());
        for (int i = 0; i < y.h; i++) { const size_t p = size_t(best[size_t(i)].second); std::copy_n(&w.table[p * 4], 4, std::copy_n(features[p], z.c, y.at(i))); }
        break;
    }
    case MOVE:              // the centre by a share of the size, the size by a factor; then the same with a table
        if (k == 2) {       // or each number in front of a sigmoid
            pixels([&](int p) { for (int i = 0; i < 4; i++) { const double b = std::clamp(double(z.at(p)[i]), 1e-5, 1 - 1e-5); y.at(p)[i] = float(1 / (1 + std::exp(-double(x.at(p)[i])) * (1 - b) / b)); } });
            break;
        }
        pixels([&](int p) {
            float b[4];
            std::copy_n(z.at(p), 4, b);
            for (const float* d : {static_cast<const float*>(x.at(p)), k ? &w.table[size_t(p) * 4] : nullptr})
                if (d) for (int i = 0; i < 2; i++) b[i] += d[i] * b[2 + i], b[2 + i] *= std::exp(d[2 + i]);
            std::copy_n(b, 4, y.at(p));
        });
        break;
    case POSITION:          // sines and cosines, taking turns, of y, x, width and height
        pixels([&](int p) {
            const int n = y.c / 4;
            if (k) return void(std::fill(std::copy_n(x.at(p), 4, y.at(p)), y.at(p) + y.c, 0.f));
            for (int j = 0; j < 4; j++)
                for (int i = 0; i < n; i++) {
                    const float v = x.at(p)[j < 2 ? 1 - j : j] * w.table[size_t(i)];
                    y.at(p)[j * n + i] = i % 2 ? std::cos(v) : std::sin(v);
                }
        });
        break;
    case SAMPLE: sample(o); break;
    case GATE:              // two maps side by side, each with a factor for every channel
        pixels([&](int p) {
            std::vector<float> g(size_t(x.c)), sum(size_t(y.c));
            const Span a{x.at(p), x.c};
            multiply(w.p[0], &a, 1, 1, g.data(), 0);
            for (int c = 0; c < x.c; c++) sum[size_t(c % y.c)] += x.at(p)[c] / (1 + std::exp(-g[size_t(c)]));
            normalize(sum.data(), y.at(p), y.c, w.norm.data());
        });
        break;
    case SIDES: case QUALITY:       // 4 distributions: their means move the sides of a box; or the largest shares and the mean of these
        pixels([&](int p) {
            const int n = x.c / 4;
            float by[4], b[4] = {};
            for (int j = 0; j < 4; j++) {
                std::vector<float> share(x.at(p) + j * n, x.at(p) + (j + 1) * n);
                softmax(share.data(), n);
                by[j] = 0;
                if (o.type == SIDES) { for (int i = 0; i < n; i++) by[j] += share[size_t(i)] * w.table[size_t(i)]; continue; }
                std::partial_sort(share.begin(), share.begin() + k, share.end(), std::greater<float>());
                float* const to = std::copy_n(share.begin(), k, y.at(p) + j * (k + 1));
                for (int i = 0; i < k; i++) by[j] += share[size_t(i)] / float(k);
                *to = by[j];
            }
            if (o.type == QUALITY) return void(std::fill(y.at(p) + 4 * (k + 1), y.at(p) + y.c, 0.f));
            std::copy_n(z.at(p), 4, b);
            for (int i = 0; i < 2; i++) y.at(p)[i] = b[i] + b[2 + i] * (by[2 + i] - by[i]) / 2, y.at(p)[2 + i] = b[2 + i] * (1 + by[i] + by[2 + i]);
        });
        break;
    case CONSTANT: std::copy(w.table.begin(), w.table.end(), y.p); break;
    }
}

// Every head reads the maps of values at a few points around the centre of the box and adds them with weights from a softmax. Per head and
// point an offset x, y in halves of the box divided by the number of points, then per head the weights.
void Exact::sample(const Op& o) {
    const View x = map(o.in0), boxes = map(o.border), y = map(o.out);
    const int heads = int(o.k), points = int(o.s), D = y.c / heads;
    each_row(y.h, [&](int p0, int p1) {
        for (int p = p0; p < p1; p++)
            for (int h = 0; h < heads; h++) {
                const float *const b = boxes.at(p), *const off = x.at(p) + 2 * h * points;
                std::vector<float> share(x.at(p) + (2 * heads + h) * points, x.at(p) + (2 * heads + h + 1) * points);
                softmax(share.data(), points);
                float* const out = y.at(p) + h * D;
                std::fill_n(out, D, 0.f);
                for (int i = 0, level = 0, end = int(Model::points(o, 0)); i < points; i++) {
                    if (i == end) end += int(Model::points(o, uint32_t(++level)));
                    const View values = map(o.in1 + uint32_t(level));
                    const float by = 0.5f / float(points);      // more than a pixel beyond the edge all is zero: the limits keep the numbers small
                    const float px = std::clamp((b[0] + off[2 * i] * by * b[2]) * float(values.w) - 0.5f, -2.f, float(values.w) + 1);
                    const float py = std::clamp((b[1] + off[2 * i + 1] * by * b[3]) * float(values.h) - 0.5f, -2.f, float(values.h) + 1);
                    const int x0 = int(std::floor(px)), y0 = int(std::floor(py));
                    const float fx = px - float(x0), fy = py - float(y0);
                    for (int j = 0; j < 4; j++) {
                        const int xx = x0 + j % 2, yy = y0 + j / 2;
                        if (xx < 0 || yy < 0 || xx >= values.w || yy >= values.h) continue;
                        const float f = share[size_t(i)] * (j % 2 ? fx : 1 - fx) * (j / 2 ? fy : 1 - fy), *const from = values.at(yy, xx) + h * D;
                        for (int c = 0; c < D; c++) out[c] += f * from[c];
                    }
                }
            }
    });
}
}  // namespace rpy
