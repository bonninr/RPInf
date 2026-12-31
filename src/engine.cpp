#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "layers.h"

namespace rpy {
namespace {
f16* align64(std::vector<f16>& v, size_t n) {
    v.assign(n + 64, 0);
    return reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
}
#ifdef __aarch64__
uint64_t ticks() { uint64_t t; asm volatile("mrs %0, cntvct_el0" : "=r"(t)); return t; }
double ms_per_tick() { uint64_t f; asm volatile("mrs %0, cntfrq_el0" : "=r"(f)); return 1e3 / double(f); }
#else
uint64_t ticks() { return uint64_t(std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1)); }
double ms_per_tick() { return 1e-6; }
#endif
bool is_wino(const Op& o) { return o.type == CONV && o.k == 3 && o.s == 1 && o.pad == 1 && !is_dot(o) && o.extra != ON_DEMAND; }

// Whether 8-bit products save more in a Winograd layer than quantizing its inputs and converting the sums costs: 36 / 32 cycles per tile,
// input and output against 16 per input and per output. The kernels need 32 inputs.
bool wide(int c, int o) { return c >= 32 && 9 * c * o > 128 * (c + o); }
// Winograd F(4,3) at points 0, +-3/4, +-3/2, infinity: every constant is exact in fp16, and the worst rounding error on YOLO9-t is about
// a third of that of the usual 0, +-1, +-2. The normalisation of the input transform and a part of the output transform live here.
constexpr double kA = 0.5625, kB = 2.25, nA = 1 / (2 * kA * (kA - kB)), nB = 1 / (2 * kB * (kB - kA));
constexpr double kG[6][3] = {{1 / (kA * kB), 0, 0}, {nA, 0.75 * nA, kA * nA}, {nA, -0.75 * nA, kA * nA},
                             {nB, 1.5 * nB, kB * nB}, {nB, -1.5 * nB, kB * nB}, {0, 0, 64 / 27.}};
}  // namespace

Engine::Engine(const std::string& path, int threads, bool stream, bool lazy, bool keep) : keep_(keep), pool_(threads) {
    std::vector<float> w = read(path);
    if (std::any_of(ops_.begin(), ops_.end(), is_wide)) throw std::runtime_error("this file has its weights in fp32: it is only a reference for tests/precision.cpp");
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    // Files with 8-bit forms have the exact weights too. Products of 16-bit integers need no other form; without them 8 bits pay where there is no Winograd.
    // So has the first layer: 16 bits keep these exact in files where no other layer has 8.
    exact_rgb_ = kPairs || std::none_of(ops_.begin(), ops_.end(), [](const Op& o) { return is_dot(o) && o.in0; });
    for (auto& o : ops_) if (!is_token(o) && o.in0 && (kPairs || (o.k == 3 && o.s == 1 && o.pad == 1))) o.quant = ~0u;
#endif
    prepare_attention();
    prepare_tokens();
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    if (stream) join();
#endif
    if (!keep) narrow(w);
    defer(lazy);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    // Networks with 8-bit layers use 8-bit products in Winograd layers too. Not to tell a thousand classes apart: these need more exact sums.
    const bool coarse = std::any_of(ops_.begin(), ops_.end(), [](const Op& o) { return is_dot(o) && o.in0; }) &&
                        std::none_of(outs_.begin(), outs_.end(), [](const Output& o) { return o.role == SCORES; });
    for (auto& o : ops_) wino_dot_.push_back(coarse && is_wino(o) && wide(round_up(int(t_[o.in0].c), 8), round_up(int(t_[o.out].c), 8)));
#else
    for (auto& o : ops_) {
        const int c = round_up(int(t_[o.in0].c), 8), n = round_up(int(t_[o.out].c), 8);
        wino_dot_.push_back(kPairs && is_wino(o) && wide(c, n));
        pairs_.push_back(kPairs && o.type == CONV && !is_wino(o) && !is_dot(o) && (!o.extra || o.extra == UPSAMPLED) && (o.k == 1 || o.k == 3) && c >= 16 && n >= 24);
    }
#endif
    find_gates();
    keep_bytes(w.data());
    for (auto& o : ops_) {
        const size_t c = t_[o.in0].c + (is_up(o) ? t_[o.in1].c : 0), out = t_[o.out].c;
        floor_.push_back(o.act == FLOOR ? f16(w[o.weights + (o.type == DWCONV ? 1 : c) * o.k * o.k * out + out]) : f16(0));
    }
    size_t n = 0;
    for (auto& o : ops_) {
        w_off_.push_back(n);
        if (is_token(o)) { n += token_weights(o); continue; }
        const size_t K = size_t(round_up(int(t_[o.in0].c), 8) + (is_up(o) ? round_up(int(t_[o.in1].c), 8) : 0)), O = size_t(round_up(int(t_[o.out].c), 8));
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        if (is_dot(o) && o.in0) n += 2 * K + O * 4 + K * o.k * o.k * O / 4;
        else
#endif
        if (is_dot(o)) n += 2 * K + O * (24 + std::max(K, size_t(4)) * o.k * o.k) / 2;
        else if (o.type == CONV) n += (is_wino(o) ? wino_weights(w_off_.size() - 1) : K * o.k * o.k * O) + O + (scales_[t_[o.out].buf].empty() ? 0 : 2 * O);
        if (o.type == DWCONV) n += K * (o.k * o.k + 1);
        n = (n + 31) & ~size_t(31);
    }
    w_ = align64(w_store_, n);
    for (int i = keep ? 2 : 1; i-- > 0;) {
        if (i) keep_ = false;           // the usual plan comes first and waits in other_
        ring_.resize(bufs_.size());
        for (size_t b = 0; b < bufs_.size(); b++) ring_[b] = bufs_[b].h;
        cut(stream && !keep_);
        if (stream) order();
        plan();
        link();
        if (i) swap_plans(), keep_ = true;
    }
    for (size_t i = 0; i < ops_.size(); i++) {
        is_token(ops_[i]) ? pack_token(i, w.data()) : is_dot(ops_[i]) ? pack_dot(i, w.data()) : pack(i, w.data());
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        const Tensor& y = t_[ops_[i].out];
        if (const auto& s = scales_[y.buf]; !s.empty() && is_wino(ops_[i]))
            pack_scales(&s[y.c0], &s[bufs_[y.buf].c + y.c0], int(y.c), w_ + w_off_[i] + wino_weights(i) + round_up(int(y.c), 8));
#endif
    }
    image_.resize(size_t(width_) * height_ * 3);
    in_ = Input(width_, height_, stretched());
}

void Engine::swap_plans() {
    std::swap(tasks_, other_.tasks), std::swap(succ_, other_.succ), std::swap(ring_, other_.ring), std::swap(off_, other_.off);
    std::swap(arena_store_, other_.store), std::swap(arena_, other_.arena);
}

// All stripes of an attention layer need the keys and values in another layout, so that is a layer of its own: one row per head.
void Engine::prepare_attention() {
    for (size_t i = 0; i < ops_.size(); i++) {
        if (ops_[i].type != ATTENTION) continue;
        Op o = ops_[i];
        const Buffer& x = bufs_[t_[o.in0].buf];
        const uint32_t values = t_[o.out].c / o.k, size = uint32_t(Keys::size(int(x.w * x.h), int(o.s), int(values)));
        bufs_.push_back({size, o.k, 1});
        t_.push_back({uint32_t(bufs_.size() - 1), 0, size});
        ops_[i].in1 = o.out = uint32_t(t_.size() - 1);
        o.type = KEYS, o.pad = values;
        ops_.insert(ops_.begin() + ptrdiff_t(i++), o);
    }
}

// Makes a pooling part of the 8-bit convolution that follows, if nothing else reads its result: that map is as large as any.
void Engine::join() {
    auto buf = [&](uint32_t t) { return t_[t].buf; };
    for (size_t i = 0; i < ops_.size(); i++) {
        const Op pool = ops_[i];
        if (pool.type != AVGPOOL2) continue;
        const uint32_t b = buf(pool.out);
        auto reads = [&](const Op& o) { const auto all = inputs(o); return std::any_of(all.begin(), all.end(), [&](uint32_t t) { return buf(t) == b; }); };
        const auto next = std::find_if(ops_.begin(), ops_.end(), reads);
        if (next == ops_.end() || std::count_if(ops_.begin(), ops_.end(), reads) > 1 || std::any_of(outs_.begin(), outs_.end(), [&](const Output& o) { return buf(o.tensor) == b; })) continue;
        if (!is_dot(*next) || next->k != 3 || next->extra || next->in0 != pool.out) continue;
        next->in0 = pool.in0, next->extra = POOLED;
        ops_.erase(ops_.begin() + ptrdiff_t(i--));
    }
}

Map Engine::map(uint32_t t) const {
    const Buffer& b = bufs_[t_[t].buf];
    const uint32_t ring = ring_[t_[t].buf];
    const bool bytes = !scales_[t_[t].buf].empty();
    return {arena_ + off_[t_[t].buf] + t_[t].c0 / (bytes ? 2 : 1), int(t_[t].c), int(b.h), int(b.w), int(stride(t_[t].buf)), ring < b.h ? int(ring) : 0, bytes};
}

// Finds the maps that only 8-bit convolutions read, all with the same scales, and that only these and Winograd layers write.
void Engine::keep_bytes(const float* values) {
    scales_.resize(bufs_.size());
    std::vector<char> no(bufs_.size());
    no[0] = true;
    for (auto& o : outs_) no[t_[o.tensor].buf] = true;
    for (uint32_t b : kept_) no[b] = true;
    std::vector<std::vector<float>> found(bufs_.size());
    for (size_t i = 0; i < ops_.size(); i++) {
        const Op& o = ops_[i];
        if (is_token(o)) {      // these read and write fp16
            no[t_[o.out].buf] = true;
            for (uint32_t q : inputs(o)) no[t_[q].buf] = true;
            continue;
        }
        no[t_[o.out].buf] |= !(is_dot(o) ? o.act : is_wino(o) && scores_[i] < 0) || t_[o.out].c0 % 8;
        const uint32_t c = t_[o.in0].c, all = c + (is_up(o) ? t_[o.in1].c : 0);
        for (uint32_t q : {o.in0, o.in1}) {
            if (q == ~0u) continue;
            const Tensor& x = t_[q];
            const uint32_t n = bufs_[x.buf].c;
            auto& f = found[x.buf];
            if (!is_dot(o) || o.extra == POOLED || x.c0 % 8) { no[x.buf] = true; continue; }
            f.resize(2 * n);                                                // inv is never 0 in a model
            const float* inv = values + o.quant + (q == o.in0 ? 0 : c);
            for (uint32_t j = 0; j < x.c; j++) {
                float &a = f[x.c0 + j], &z = f[n + x.c0 + j];
                no[x.buf] |= a != 0 && (a != inv[j] || z != inv[all + j]);
                a = inv[j], z = inv[all + j];
            }
        }
    }
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    for (size_t b = 0; b < bufs_.size(); b++) if (!no[b]) scales_[b] = found[b];
#endif
}

// Size of the transformed weights of a Winograd layer; its biases follow.
size_t Engine::wino_weights(size_t i) const {
    const size_t K = size_t(round_up(int(t_[ops_[i].in0].c), 8)), O = size_t(round_up(int(t_[ops_[i].out].c), 8));
    return 36 * O * (wino_dot_[i] ? K / 2 + 1 : K);
}

// The same with plain addressing, valid for the rows from first to the next multiple of 8.
Map Engine::rows(uint32_t t, int first) const {
    Map m = map(t);
    if (m.ring) m.p -= ptrdiff_t(first / m.ring * m.ring) * m.w * m.cs, m.ring = 0;
    return m;
}

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
// The values are laid out as tools/convert.py stores them.
void Engine::pack_dot(size_t i, const float* values) {
    const Op& o = ops_[i];
    f16* d = w_ + w_off_[i];
    const int c = int(t_[o.in0].c), u = o.extra == UPSAMPLED ? int(t_[o.in1].c) : 0, all = c + u, n = int(t_[o.out].c), kk = int(o.k * o.k);
    const int K = round_up(c, 8), U = round_up(u, 8), O = round_up(n, 8);
    const float *inv = values + o.quant, *zero = inv + all, *out = zero + all;
    const int8_t* w = reinterpret_cast<const int8_t*>(out + 3 * n);
    std::vector<DotOutput> outputs(static_cast<size_t>(O));
    const Tensor& y = t_[o.out];
    const std::vector<float>& to = scales_[y.buf];
    for (int q = 0; q < n; q++) outputs[size_t(q)] = {double(out[q]), double(out[n + q]), double(out[2 * n + q])};
    if (!to.empty()) for (uint32_t q = 0; q < uint32_t(n); q++) outputs[q].inv = to[y.c0 + q], outputs[q].zero = to[bufs_[y.buf].c + y.c0 + q];
    const bool low = o.in0 ? dot_low(u ? K + U : K * kk, !to.empty()) : dot_rgb_low(!to.empty());
    auto weight = [&](int q, int channel, int tap) { return q < n && channel < all ? int(w[(size_t(q) * all + channel) * kk + tap]) : 0; };
    auto groups = [&](char* first, int k, auto&& input, const char* next = nullptr) {  // input(i): channel and tap, or none
        std::vector<int> z;
        for (int j = 0; j < k; j++) z.push_back(input(j).first < all ? int(zero[input(j).first]) : 0);
        dot_groups(k, O, first, [&](int g, bool eight, const char* p) {
            pack_group(const_cast<char*>(p), eight ? 8 : 16, k, low, &outputs[size_t(g)], z.data(), [&](int q, int j) { return weight(g + q, input(j).first, input(j).second); },
                       next ? next + size_t(g) * (12 + K) : nullptr); });
    };
    const int side = int(o.k), run = rgb_run(side);
    if (o.in0 == 0) return groups(reinterpret_cast<char*>(d), side * run, [&](int j) { return std::pair{j % run < 3 * side ? j % run % 3 : all, j / run * side + j % run / 3}; });
    pack_scales(inv, zero, c, d);
    d += 2 * K;
    if (!u) return groups(reinterpret_cast<char*>(d), kk * K, [&](int j) { return std::pair{j % K < c ? j % K : all, j / K}; });
    pack_scales(inv + c, zero + c, u, d);
    char *const wu = reinterpret_cast<char*>(d + 2 * U), *const wx = wu + size_t(O) * (12 + U);
    groups(wx, K, [&](int j) { return std::pair{j < c ? j : all, 0}; });
    groups(wu, U, [&](int j) { return std::pair{j < u ? c + j : all, 0}; }, wx);
}
#else
// The first layer: runs of pixels as conv_pairs_rgb or, only on Arm, conv_dot_rgb wants them. Others, only on Arm: for conv_bytes.
void Engine::pack_dot(size_t i, const float* values) {
    const Op& o = ops_[i];
    f16* d = w_ + w_off_[i];
    const int n = int(t_[o.out].c), k = int(o.k);
    if (!o.in0 && exact_rgb_) {
        const int run = pairs_rgb_run(k);
        const float *const w = values + o.weights, *const b = w + size_t(n) * size_t(3 * k * k);
        for (int g = 0, m; g < round_up(n, 8); g += m) {
            m = round_up(n, 8) - g <= 8 ? 8 : 16;
            pack_pairs(d, m, k * run, [&](int q, int j) { const int x = j % run; return g + q < n && x < 3 * k ? w[(size_t(g + q) * 3 + size_t(x % 3)) * size_t(k * k) + size_t(j / run * k + x / 3)] : 0.f; },
                       [&](int q) { return g + q < n ? b[g + q] : 0.f; });
            d += pairs_size(k * run, m);
        }
        return;
    }
#ifdef __aarch64__
    const int c = int(t_[o.in0].c), u = is_up(o) ? int(t_[o.in1].c) : 0, all = c + u, kk = k * k, O = round_up(n, 8);
    const float *const inv = values + o.quant, *const zero = inv + all, *const out = zero + all;
    const int8_t* const q8 = reinterpret_cast<const int8_t*>(out + 3 * n);
    auto weight = [&](int q, int channel, int tap) { return int(q8[(size_t(q) * size_t(all) + size_t(channel)) * size_t(kk) + size_t(tap)]); };
    auto groups = [&](int size, auto&& input) {         // input(q, j): the weight of input j for output q
        for (int g = 0, m; g < O; g += m) {
            m = O - g <= 8 ? 8 : 16;
            pack_bytes(d, m, size, [&](int q, int j) { return g + q < n ? input(g + q, j) : 0; }, [&](int q) {
                if (g + q >= n) return 0.;
                double sum = 0;
                for (int j = 0; j < all; j++) for (int tap = 0; tap < kk; tap++) sum += double(weight(g + q, j, tap)) * double(zero[j]);
                return double(out[2 * n + g + q]) - double(out[g + q]) * sum;
            }, [&](int q) { return g + q < n ? out[g + q] : 0.f; });
            d += bytes_size(size, m);
        }
    };
    auto pixels = [&](int from, int channels) {         // these channels, all of a pixel before the next pixel
        const int K = round_up(channels, 8);
        groups(kk * K, [&](int q, int j) { return j % K < channels ? weight(q, from + j % K, j / K) : 0; });
    };
    const int run = rgb_run(k);
    if (!o.in0) return groups(k * run, [&](int q, int j) { const int x = j % run; return x < 3 * k ? weight(q, x % 3, j / run * k + x / 3) : 0; });
    pack_byte_scales(inv, zero, c, d), d += 2 * round_up(c, 8);
    if (u) pack_byte_scales(inv + c, zero + c, u, d), d += 2 * round_up(u, 8), pixels(c, u);
    pixels(0, c);
#endif
}
#endif

void Engine::pack(size_t i, const float* values) {
    const Op& o = ops_[i];
    const float* w = values + o.weights;
    f16* d = w_ + w_off_[i];
    const int c = int(t_[o.in0].c), n = int(t_[o.out].c), kk = int(o.k * o.k), O = round_up(n, 8);
    if (o.in0 == 0) throw std::runtime_error("the first convolution must be quantized");
    if (o.type == DWCONV) {
        for (int q = 0; q < O; q++)
            for (int k = 0; k <= kk; k++) d[(q / 8 * (kk + 1) + k) * 8 + q % 8] = q < n ? f16(k < kk ? w[q * kk + k] : w[size_t(n) * kk + q]) : f16(0);
    } else if (o.type == CONV) {
        const int K = round_up(c, 8);
        const float* b = w + size_t(n) * c * kk;
        if (o.extra == UPSAMPLED) {  // file: channels of in0, then in1; here: in1 with biases, then in0
            const int cu = int(t_[o.in1].c);
            b = w + size_t(n) * (c + cu);
            for (int part = 0; part < 2; part++)
                for (int g = 0, m; g < O; g += m) {
                    m = O - g <= 8 ? 8 : 16;
                    const int cc = part ? c : cu, first = part ? 0 : c;
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
                    if (pairs_[i]) {
                        pack_pairs(d, m, round_up(cc, 8), [&](int q, int j) { return g + q < n && j < cc ? w[size_t(g + q) * size_t(c + cu) + size_t(first + j)] : 0.f; }, [&](int q) { return !part && g + q < n ? b[g + q] : 0.f; });
                        d += pairs_size(round_up(cc, 8), m);
                        continue;
                    }
#endif
                    if (!part) for (int q = 0; q < m; q++) *d++ = g + q < n ? f16(b[g + q]) : f16(0);
                    for (int j = 0; j < round_up(cc, 8); j++)
                        for (int q = 0; q < m; q++) *d++ = g + q < n && j < cc ? f16(w[size_t(g + q) * (c + cu) + first + j]) : f16(0);
                }
            return;
        }
        const bool wino = is_wino(o);
        // of a transformed filter: output q, input j, frequency k
        auto transformed = [&](int q, int j, int k) {
            double v = 0;
            if (q < n && j < c) for (int a = 0; a < 9; a++) v += kG[k / 6][a / 3] * kG[k % 6][a % 3] * w[(size_t(q) * c + j) * 9 + a];
            return v;
        };
        for (int g = 0, m; g < O; g += m) {
            m = O - g <= 8 ? 8 : 16;
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            if (pairs_[i]) {
                pack_pairs(d, m, kk * K, [&](int q, int j) { return g + q < n && j % K < c ? w[(size_t(g + q) * size_t(c) + size_t(j % K)) * size_t(kk) + size_t(j / K)] : 0.f; }, [&](int q) { return g + q < n ? b[g + q] : 0.f; });
                d += pairs_size(kk * K, m);
                continue;
            }
#endif
            if (!wino) for (int q = 0; q < m; q++) *d++ = g + q < n ? f16(b[g + q]) : f16(0);
            if (wino_dot_[i]) {
                for (int k = 0; k < 36; k++, d += (K / 2 + 1) * m) pack_wino_dot(d, m, K, [&](int q, int j) { return transformed(g + q, j, k); });
                continue;
            }
            for (int k = 0; k < (wino ? 36 : kk); k++)
                for (int j = 0; j < K; j++)
                    for (int q = 0; q < m; q++) *d++ = wino ? f16(transformed(g + q, j, k)) : g + q < n && j < c ? f16(w[(size_t(g + q) * c + j) * kk + k]) : f16(0);
        }
        if (wino) for (int q = 0; q < O; q++) *d++ = q < n ? f16(b[q]) : f16(0);
    }
}

int Engine::stripe(size_t i) const {
    const Op& o = ops_[i];
    return o.type == KEYS ? 1 : bufs_[t_[o.out].buf].h > 25 || is_wino(o) || predicts_[i] ? 4 : 2;
}

// Files have 2 x 2 convolutions as 3 x 3 ones with zeros in front. With few channels the plain products take less time than the transforms.
void Engine::narrow(std::vector<float>& values) {
    for (auto& o : ops_) {
        const size_t c = t_[o.in0].c, n = t_[o.out].c, from = o.weights;
        if (!is_wino(o) || o.extra || c > 32 || n > 32) continue;
        bool zero = true;
        for (size_t i = 0; i < c * n * 9 && zero; i++) zero = (i % 9 >= 3 && i % 3) || values[from + i] == 0;
        if (!zero) continue;
        o.weights = uint32_t(values.size()), o.k = 2, o.pad = 0;
        for (size_t i = 0; i < c * n * 4; i++) values.push_back(values[from + i / 4 * 9 + 4 + i % 4 / 2 * 3 + i % 2]);
        for (size_t i = 0; i < n + (o.act == FLOOR); i++) values.push_back(values[from + c * n * 9 + i]);
    }
}

// The convolution that a pooling goes along with, row by row on the same core: one that writes the other channels of its buffer. Else two
// cores would take turns with every cache line of that buffer.
int Engine::partner(size_t op) const {
    const uint32_t from = t_[ops_[op].in0].buf, to = t_[ops_[op].out].buf;
    if (ops_[op].type != MAXPOOL2 || bufs_[to].h == 1) return -1;
    for (size_t i = op; i-- > 0;) {
        const uint32_t b = t_[ops_[i].out].buf;
        if (b == to) return ops_[i].type == CONV && stripe(i) == stripe(op) ? int(i) : -1;
        if (b == from) break;
    }
    return -1;
}

void Engine::cut(bool pairs) {
    for (size_t i = 0; i < ops_.size(); i++) {
        const Op& o = ops_[i];
        if (is_token(o)) for (auto [a, b] : token_stripes(o)) tasks_.push_back({int(i), a, b, 0, 0, 0, false});
        if (is_token(o) || list_[t_[o.out].buf] >= 0) continue;
        if (const int first = pairs ? partner(i) : -1; first >= 0) {
            for (Task& t : tasks_) if (t.op == first) t.with = int(i);
            continue;
        }
        const int h = int(bufs_[t_[o.out].buf].h), rows = stripe(i);
        const bool large = is_wino(o) && size_t(wino_dot_[i] ? 36 : 72) * t_[o.in0].c * t_[o.out].c > 1 << 18;  // transformed weights: half of L2
        // A layer on a map of one pixel has only its outputs to share, and most of a classifier's weights.
        const int n = round_up(int(t_[o.out].c), 8);
        if (!(i < pairs_.size() && pairs_[i]) && h == 1 && bufs_[t_[o.out].buf].w == 1 && o.type == CONV && o.k == 1 && !is_dot(o) && !o.extra && level_of_[i] < 0 && scores_[i] < 0 && n >= 256) {
            for (int c = 0, part = round_up(n / 4, 16); c < n; c += part) tasks_.push_back({int(i), 0, 1, 0, 0, 0, false, c, std::min(n, c + part)});
            continue;
        }
        for (int r = 0; r < h; r += rows) tasks_.push_back({int(i), r, std::min(h, r + rows), 0, 0, 0, large});
    }
}

// The first layers have maps far larger than the caches. Sorts their stripes so that every row is used soon after it was
// computed: always the deepest layer that has its input. The rest stays in the order of the network, which needs less memory.
// Then keeps only as many rows of each buffer as that order needs, plus some for other cores to work ahead.
void Engine::order() {
    const size_t n = tasks_.size();
    std::vector<std::vector<Access>> acc(n);
    std::vector<std::vector<size_t>> touch(bufs_.size()), next(n);
    std::vector<int> wait(n);
    for (size_t i = 0; i < n; i++) {
        acc[i] = accesses(tasks_[i], int(i));
        for (auto& a : acc[i]) {
            for (size_t j : touch[a.buf])
                for (auto& b : acc[j])
                    if (b.buf == a.buf && b.write && tasks_[j].op != tasks_[i].op && a.r0 < b.r1 && b.r0 < a.r1 && a.c0 < b.c1 && b.c0 < a.c1) next[j].push_back(i), wait[i]++;
        }
        for (auto& a : acc[i]) if (touch[a.buf].empty() || touch[a.buf].back() != i) touch[a.buf].push_back(i);
    }
    // Layers behind the last change of resolution lead only to outputs. They come right after the layer that they start from, while
    // its result is in the caches.
    const size_t m = ops_.size();
    std::vector<bool> last_size(m, true);
    std::vector<int> rank(m, -1);       // place of every layer in the order
    auto reads = [&](const Op& o, const Op& from) { for (uint32_t q : inputs(o)) if (t_[q].buf == t_[from.out].buf) return true; return false; };
    auto height = [&](const Op& o) { return bufs_[t_[o.out].buf].h; };
    for (size_t i = m; i-- > 0;)
        for (size_t j = i + 1; j < m; j++)
            if (list_[t_[ops_[j].out].buf] < 0 && reads(ops_[j], ops_[i]) && (!last_size[j] || (height(ops_[j]) != height(ops_[i]) && ops_[j].type != KEYS && ops_[i].type != KEYS && ops_[j].type != TILEPOOL4))) last_size[i] = false;
    auto known = [&](size_t j) { for (size_t i = 0; i < j; i++) if (rank[i] < 0 && reads(ops_[j], ops_[i])) return false; return true; };
    for (size_t i = 0, next = 0; i < m; i++) {
        if (rank[i] < 0) rank[i] = int(next++); else continue;
        for (size_t j = i + 1; j < m; j++) if (rank[j] < 0 && last_size[j] && known(j)) rank[j] = int(next++);
    }
    auto streamed = [&](int op) { return bufs_[t_[ops_[size_t(op)].in0].buf].h >= uint32_t(height_) / 4; };
    std::vector<size_t> ready;
    std::vector<Task> sorted;
    for (size_t i = 0; i < n; i++) if (!wait[i]) ready.push_back(i);
    while (!ready.empty()) {
        const auto best = std::max_element(ready.begin(), ready.end(), [&](size_t a, size_t b) {
            const int p = tasks_[a].op, q = tasks_[b].op;
            const bool sp = streamed(p), sq = streamed(q);
            if (sp != sq) return sq;
            return p != q ? sp ? p < q : rank[size_t(p)] > rank[size_t(q)] : tasks_[a].r0 > tasks_[b].r0; });
        const size_t t = *best;
        ready.erase(best);
        sorted.push_back(tasks_[t]);
        for (size_t s : next[t]) if (!--wait[s]) ready.push_back(s);
    }
    tasks_ = sorted;
    if (keep_) return;
    constexpr uint32_t kAhead = 8;
    std::vector<std::vector<size_t>> last(bufs_.size());  // per row: the last stripe that uses it
    for (size_t b = 0; b < bufs_.size(); b++) last[b].resize(bufs_[b].h);
    for (size_t i = 0; i < n; i++) for (auto& a : accesses(tasks_[i], int(i))) for (uint32_t q = a.r0; q < a.r1; q++) last[a.buf][q] = i;
    std::vector<uint32_t> need(bufs_.size());
    for (size_t i = 0; i < n; i++)
        for (auto& a : accesses(tasks_[i], int(i))) {
            if (!a.write) continue;
            uint32_t low = 0;
            while (low < a.r0 && last[a.buf][low] < i) low++;
            need[a.buf] = std::max(need[a.buf], a.r1 - low);
        }
    for (uint32_t b : kept_) need[b] = 1u << 20;
    for (size_t i = 0; i < n; i++) if (is_token(ops_[size_t(tasks_[i].op)])) for (auto& a : accesses(tasks_[i], int(i))) need[a.buf] = 1u << 20;   // these layers see whole maps
    for (size_t b = 0; b < bufs_.size(); b++) {
        const uint32_t rows = (need[b] + kAhead + 7) / 8 * 8;
        if (rows * 4 <= bufs_[b].h * 3) ring_[b] = rows;
    }
}

// First fit over buffer lifetimes. Wrong choices here cost speed, never correctness: link() finds every overlap.
void Engine::plan() {
    const int end = int(tasks_.size());
    std::vector<std::array<int, 2>> life(bufs_.size(), {end, -1});
    for (int i = 0; i < end; i++)
        for (auto& a : accesses(tasks_[size_t(i)], i)) { auto& l = life[a.buf]; l[0] = std::min(l[0], i); l[1] = std::max(l[1], i); }
    for (uint32_t b : kept_) life[b][1] = end;
    if (keep_) for (auto& l : life) if (l[1] >= 0) l = {0, end};
    auto size = [&](size_t b) { return life[b][1] < 0 ? 0 : (stride(b) * ring_[b] * bufs_[b].w + 63) & ~size_t(31); };
    size_t total = ~size_t(0);
    for (int by = 0; by < 3; by++) {  // largest first, longest lived first, by the product; the smallest result has the best cache use
        auto key = [&](size_t b) {
            const double len = life[b][1] - life[b][0] + 1;
            return by == 0 ? double(size(b)) : by == 1 ? len : len * double(size(b));
        };
        std::vector<size_t> order(bufs_.size()), placed, off(bufs_.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(a) > key(b); });
        size_t top = 0;
        for (size_t b : order) {
            size_t p = 0;
            for (size_t q : placed)
                if (life[q][0] <= life[b][1] && life[b][0] <= life[q][1]) {
                    if (p + size(b) <= off[q]) break;
                    p = std::max(p, off[q] + size(q));
                }
            off[b] = p;
            placed.insert(std::upper_bound(placed.begin(), placed.end(), b, [&](size_t x, size_t y) { return off[x] < off[y]; }), b);
            top = std::max(top, p + size(b));
        }
        if (top < total) total = top, off_ = off;
    }
    arena_ = align64(arena_store_, total);
}

std::vector<Engine::Access> Engine::accesses(const Task& t, int id) const {
    const Op& o = ops_[size_t(t.op)];
    std::vector<Access> v;
    if (t.with >= 0) v = accesses({t.with, t.r0, t.r1, 0, 0, 0, false}, id);
    auto put = [&](uint32_t q, int a, int b, bool write) {
        const Tensor& x = t_[q];
        const int h = int(bufs_[x.buf].h);
        v.push_back({id, x.buf, uint32_t(std::max(0, a)), uint32_t(std::min(h, b)), x.c0, x.c0 + uint32_t(round_up(int(x.c), 8)), write});
    };
    int a = t.r0, b = t.r1;
    if (is_token(o)) {
        for (auto [q, r0, r1] : token_reads(o, a, b)) put(uint32_t(q), r0, r1, false);
        put(o.out, a, b, true);
        return v;
    }
    switch (o.type) {
    case CONV: case DWCONV: a = a * int(o.s) - int(o.pad); b = (t.r1 - 1) * int(o.s) - int(o.pad) + int(o.k) + (o.type == CONV && o.extra == POOLED); break;
    case AVGPOOL2: case MAXPOOL2: b++; break;
    case MAXPOOL5: a -= 2; b += 2; break;
    case MAXPOOL3: a = 2 * a - 1; b = 2 * b; break;
    case UP2: case SHUFFLE2: a /= 2; b = (b + 1) / 2; break;
    case TILEPOOL4: a *= 4; b *= 4; break;
    case ATTENTION: case KEYS: case MEAN: a = 0; b = 1 << 30; break;
    }
    if (o.in0) put(o.in0, a, b, false);     // 0 is the image
    if (o.type == CONV && o.extra == UPSAMPLED) put(o.in1, t.r0 / 2, (t.r1 + 1) / 2, false);
    else if (o.type == CONV && o.extra == RESIDUAL) put(o.in1, t.r0, t.r1, false);
    else if (o.in1 != ~0u) put(o.in1, a, b, false);
    if (scores_[size_t(t.op)] >= 0) put(uint32_t(scores_[size_t(t.op)]), (t.r0 - around_[size_t(t.op)]) / 4, (t.r1 - 1 + around_[size_t(t.op)]) / 4 + 1, false);
    put(o.out, t.r0, t.r1, true);
    if (t.c1) v.back().c1 = v.back().c0 + uint32_t(t.c1), v.back().c0 += uint32_t(t.c0);
    return v;
}

void Engine::link() {
    const size_t n = tasks_.size(), words = n / 64 + 1;
    std::vector<std::vector<Access>> acc(n);
    auto stride = [&](const Access& a) { return size_t(bufs_[a.buf].w) * this->stride(a.buf); };
    auto clash = [&](const Access& a, const Access& b) {  // rows already reduced to their place in the ring
        if (!a.write && !b.write) return false;
        if (a.buf == b.buf) return a.r0 < b.r1 && b.r0 < a.r1 && a.c0 < b.c1 && b.c0 < a.c1;
        return off_[a.buf] + a.r0 * stride(a) < off_[b.buf] + b.r1 * stride(b) && off_[b.buf] + b.r0 * stride(b) < off_[a.buf] + a.r1 * stride(a);
    };
    std::vector<uint64_t> before(n * words);  // everything a task already waits for, directly or not
    std::vector<std::vector<int>> succ(n);
    for (size_t i = 0; i < n; i++) {
        for (Access a : accesses(tasks_[i], int(i))) {
            const uint32_t ring = ring_[a.buf], n0 = a.r0 % ring, len = std::min(ring, a.r1 - a.r0);
            a.r0 = n0, a.r1 = std::min(ring, n0 + len);
            acc[i].push_back(a);
            if (n0 + len > ring) a.r0 = 0, a.r1 = n0 + len - ring, acc[i].push_back(a);
        }
        for (size_t j = i; j-- > 0;) {
            if (before[i * words + j / 64] >> (j % 64) & 1) continue;
            bool hit = false;
            for (auto& a : acc[i]) for (auto& b : acc[j]) hit |= clash(a, b);
            if (!hit) continue;
            succ[j].push_back(int(i));
            tasks_[i].preds++;
            before[i * words + j / 64] |= uint64_t(1) << (j % 64);
            for (size_t w = 0; w < words; w++) before[i * words + w] |= before[j * words + w];
        }
    }
    for (size_t i = 0; i < n; i++) {
        tasks_[i].succ0 = int(succ_.size());
        succ_.insert(succ_.end(), succ[i].begin(), succ[i].end());
        tasks_[i].succ1 = int(succ_.size());
    }
    wait_.resize(n);
    ready_.reserve(n);
}

void Engine::exec(const Task& t) const {
    const Op& o = ops_[size_t(t.op)];
    if (is_token(o)) return exec_token(t);
    if (t.with >= 0) compute({t.with, t.r0, t.r1, 0, 0, 0, false}, rows(ops_[size_t(t.with)].out, t.r0));
    if (some_ ? scores_[size_t(t.op)] >= 0 : predicts_[size_t(t.op)]) return some_ ? exec_some(t) : void();
    compute(t, rows(o.out, t.r0));
    if (scan_) mark(t.op, t.r0 * int(bufs_[t_[o.out].buf].w), t.r1 * int(bufs_[t_[o.out].buf].w));
}

// Rows [r0, r1) of a layer; y is its output or a map of the same size.
void Engine::compute(const Task& t, const Map& y) const {
    const Op& o = ops_[size_t(t.op)];
    const int r0 = t.r0, r1 = t.r1;
    const Act act = this->act(size_t(t.op));
    const bool around = o.type == CONV || o.type == DWCONV ? o.k > 1 : o.type == AVGPOOL2 || o.type == MAXPOOL2 || o.type == MAXPOOL5 || o.type == MAXPOOL3 || o.type == ATTENTION || o.type == KEYS || o.type == MEAN;
    const Map x = around ? map(o.in0) : rows(o.in0, o.type == UP2 || o.type == SHUFFLE2 ? r0 / 2 : o.type == TILEPOOL4 ? r0 * 4 : r0);
    const f16* w = w_ + w_off_[size_t(t.op)];
    switch (o.type) {
    case CONV:
        if (is_dot(o)) {
            const int k = int(o.k), s = int(o.s);
#ifdef __aarch64__
            if (o.in0 == 0)
#endif
            {
                static thread_local Input::Scratch rows;
                if (from_picture_ && direct_) in_.start(rows);
                auto fill = [&, whole = RgbRows{direct_ ? image_.data() : seen_.data(), x.w}](int r, int8_t* to) { from_picture_ && direct_ ? in_.row(r, to, rows) : whole(r, to); };
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
                if (exact_rgb_) conv_pairs_rgb(fill, x.h, x.w, y, k, s, w, act, r0, r1, scratch(pairs_rgb_scratch(x.w, k)), o.border);
#endif
#if defined __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
                conv_dot_rgb(fill, x.h, x.w, y, k, s, w, act, r0, r1, scratch(dot_rgb_scratch(x.w, k)), o.border);
#elif defined __aarch64__
                else conv_dot_rgb(fill, x.h, x.w, y, k, s, w, act, r0, r1, scratch(dot_rgb_scratch(x.w, k)), o.border);
#endif
            }
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            else if (o.extra == UPSAMPLED) conv_dot_upsample(x, rows(o.in1, r0 / 2), y, w, act, r0, r1, scratch(dot_upsample_scratch(x.c, int(t_[o.in1].c), y.w)));
            else if (k == 1) conv_dot1(x, y, w, act, r0 * y.w, r1 * y.w, scratch(dot1_scratch()));
            else conv_dot3(x, y, s, w, act, r0, r1, scratch(dot3_scratch(x.c, x.w)), o.extra == POOLED);
#elif defined __aarch64__
            else if (is_up(o)) conv_bytes_upsample(x, rows(o.in1, r0 / 2), y, w, act, r0, r1, scratch(bytes_upsample_scratch(x.c, int(t_[o.in1].c), y.w)));
            else conv_bytes(x, y, k, s, int(o.pad), w, act, r0 * y.w, r1 * y.w, scratch(bytes_scratch(x.c, x.w, k, (r1 - r0 - 1) * s + k)));
#endif
        } else if (is_wino(o)) {
            const bool dot = wino_dot_[size_t(t.op)];
            const f16* b = w + wino_weights(size_t(t.op));
            const Map z = o.extra == RESIDUAL ? rows(o.in1, r0) : Map{};
            const Map* plus = o.extra == RESIDUAL ? &z : nullptr;
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            if (y.bytes) conv_wino_bytes(x, y, w, b, plus, act, r0 / 4, (r1 + 3) / 4, b + round_up(y.c, 8), scratch(wino_bytes_scratch(x.c, y, dot)), dot);
            else
#endif
            conv_wino(x, y, w, b, plus, act, r0 / 4, (r1 + 3) / 4, scratch(wino_scratch(x.c, dot)), dot);
        }
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        else if (o.extra == UPSAMPLED && pairs_[size_t(t.op)]) conv_pairs_upsample(x, rows(o.in1, r0 / 2), y, w, act, r0, r1, scratch(pairs_upsample_scratch(x.c, int(t_[o.in1].c), y.w, y.c)));
#endif
        else if (o.extra == UPSAMPLED) conv_upsample(x, rows(o.in1, r0 / 2), y, w, act, r0, r1, scratch(upsample_scratch(y.w, y.c)));
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        else if (pairs_[size_t(t.op)]) conv_pairs(x, y, int(o.k), int(o.s), int(o.pad), w, act, r0 * y.w, r1 * y.w, scratch(pairs_scratch(x.c, x.w, int(o.k), (r1 - r0 - 1) * int(o.s) + int(o.k))));
#endif
        else if (t.c1) conv_direct(x, {y.p + t.c0, t.c1 - t.c0, 1, 1, y.cs}, 1, 1, 0, w + size_t(t.c0) * size_t(round_up(x.c, 8) + 1), act, 0, 1);
        else conv_direct(x, y, int(o.k), int(o.s), int(o.pad), w, act, r0 * y.w, r1 * y.w);
        break;
    case ADD: add(x, rows(o.in1, r0), y, r0, r1); break;
    case AVGPOOL2: avgpool2(x, y, r0, r1); break;
    case MAXPOOL5: maxpool5(x, y, r0, r1); break;
    case MAXPOOL3: maxpool3(x, y, r0, r1); break;
    case MAXPOOL2: maxpool2(x, y, r0, r1); break;
    case UP2: up2(x, y, r0, r1); break;
    case SHUFFLE2: shuffle2(x, y, r0, r1); break;
    case COPY: copy(x, y, r0, r1); break;
    case TILEPOOL4: tilepool4(x, y, r0, r1); break;
    case DWCONV: depthwise(x, y, int(o.k), int(o.s), w, act, r0, r1); break;
    case MEAN: mean(x, y); break;
    case ATTENTION: {
        float scale;
        memcpy(&scale, &o.extra, 4);
        attention(x, map(o.in1), y, int(o.k), int(o.s), scale, r0, r1);
        break;
    }
    case KEYS: for (int h = r0; h < r1; h++) prepare_keys(x, y.row(h), int(o.s), int(o.pad), h); break;
    default: throw std::runtime_error("bad op");
    }
}

void Engine::run_serial(const std::function<void(size_t)>& after) {
    const FlushSubnormals zero;
    direct_ = true, valid_ = false;     // the kept maps no longer belong to seen_
    for (size_t i = 0; i < tasks_.size(); i++) {
        exec(tasks_[i]);
        if (after && (i + 1 == tasks_.size() || tasks_[i + 1].op != tasks_[i].op)) after(size_t(tasks_[i].op));
    }
}

void Engine::run() {
    if (taken_) return mark_taken();
    const auto start = std::chrono::steady_clock::now();
    if (epsilon_ >= 0 && !begin_lazy() && may_rest_) { rested_ = true; return; }
    ready_.clear();
    large_ = -1;
    for (size_t i = 0; i < tasks_.size(); i++)
        if (!(wait_[i] = tasks_[i].preds)) ready_.push_back(int(i));
    left_ = int(tasks_.size());
    queued_ = int(ready_.size());
    if (profile) op_ms.assign(ops_.size() * size_t(pool_.size()), 0), idle_ms.assign(size_t(pool_.size()), 0);
    pool_.run(pool_.size(), [this](int me) { work(me); });
    if (profile) {
        for (size_t i = ops_.size(); i < op_ms.size(); i++) op_ms[i % ops_.size()] += op_ms[i];
        op_ms.resize(ops_.size());
    }
    if (epsilon_ >= 0) end_lazy(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

void Engine::work(int me) {
    static const double unit = ms_per_tick();
    const FlushSubnormals zero;
    auto lock = [&] { while (lock_.test_and_set(std::memory_order_acquire)) relax(); };
    int done = -1;
    uint64_t t0 = ticks();
    for (;;) {
        int next = -1;
        if (done >= 0 || queued_.load(std::memory_order_relaxed)) {
            lock();
            const size_t old = ready_.size();
            if (done >= 0)
                for (int s = tasks_[size_t(done)].succ0; s < tasks_[size_t(done)].succ1; s++)
                    if (!--wait_[size_t(succ_[size_t(s)])]) ready_.push_back(succ_[size_t(s)]);
            if (!ready_.empty()) {
                size_t best = old < ready_.size() ? old : 0;  // prefer what this stripe unlocked: its input is in this core's cache
                // Cores that stream the weights of different large layers push each other's out of L3: one such layer at a time,
                // the next one only when nothing else is ready.
                const int end = int(tasks_.size());
                auto place = [&](size_t i) { const Task& t = tasks_[size_t(ready_[i])]; return ready_[i] + (t.large && t.op != large_ ? end : 0); };
                for (size_t i = best + 1; i < ready_.size(); i++) if (place(i) < place(best)) best = i;
                if (place(best) >= end) for (size_t i = 0; i < old; i++) if (place(i) < place(best)) best = i;
                next = ready_[best];
                if (tasks_[size_t(next)].large) large_ = tasks_[size_t(next)].op;
                ready_[best] = ready_.back();
                ready_.pop_back();
            }
            queued_.store(int(ready_.size()), std::memory_order_relaxed);
            lock_.clear(std::memory_order_release);
        }
        if (done >= 0) left_--, done = -1;
        if (next < 0) {
            if (!left_.load()) break;
            relax();
            continue;
        }
        const uint64_t t1 = ticks();
        epsilon_ >= 0 && !streams_ ? exec_part(tasks_[size_t(next)]) : exec(tasks_[size_t(next)]);
        if (profile) {
            const uint64_t t2 = ticks();
            idle_ms[size_t(me)] += double(t1 - t0) * unit;
            op_ms[size_t(me) * ops_.size() + size_t(tasks_[size_t(next)].op)] += double(t2 - t1) * unit;
            t0 = t2;
        }
        done = next;
    }
    if (profile) idle_ms[size_t(me)] += double(ticks() - t0) * unit;
}
}  // namespace rpy
