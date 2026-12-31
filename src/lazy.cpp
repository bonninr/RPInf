// Runs that compute only what changed. The picture is compared with the kept one in blocks of 8 x 8 pixels; every layer computes the tiles
// of 4 x 4 outputs (4 x 2 on small maps) that see a changed tile of its input. A tile whose new values differ from the kept ones by at most epsilon
// steps of 8 bits keeps the old ones and counts as unchanged: nothing behind it is computed, and slow changes add up until they pass epsilon.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "engine.h"
#include "layers.h"
#include "simd.h"

namespace rpy {
namespace {
constexpr int kBlock = 8;               // of the picture
constexpr float kPicture = 2;           // mean difference of a block that counts as unchanged, of 255
using Bits = unsigned __int128;
constexpr Bits kOne = 1;
Bits first_bits(int n) { return n >= 128 ? ~Bits(0) : (kOne << n) - 1; }
int count(Bits b) { return __builtin_popcountll(uint64_t(b)) + __builtin_popcountll(uint64_t(b >> 64)); }
int lowest(Bits b) { return uint64_t(b) ? __builtin_ctzll(uint64_t(b)) : 64 + __builtin_ctzll(uint64_t(b >> 64)); }
// Calls f(first, end) for every run of ones.
template <class F> void each_run(Bits b, F&& f) {
    while (b) {
        const int a = lowest(b);
        const Bits rest = ~(b >> a);
        const int n = rest ? lowest(rest) : 128;
        f(a, a + n);
        b &= a + n >= 128 ? Bits(0) : ~first_bits(a + n);
    }
}
#ifdef __aarch64__
uint64_t ticks() { uint64_t t; asm volatile("mrs %0, cntvct_el0" : "=r"(t)); return t; }
#else
uint64_t ticks() { return uint64_t(std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1)); }
#endif
// Sum of the differences of 24 bytes.
uint32_t apart(const uint8_t* a, const uint8_t* b) {
#ifdef __aarch64__
    return vaddlvq_u8(vabdq_u8(vld1q_u8(a), vld1q_u8(b))) + vaddlv_u8(vabd_u8(vld1_u8(a + 16), vld1_u8(b + 16)));
#else
    const __m128i s = _mm_sad_epu8(vld1q_u8(a), vld1q_u8(b)), t = _mm_sad_epu8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + 16)), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 16)));
    return uint32_t(_mm_cvtsi128_si32(s) + _mm_extract_epi16(s, 4) + _mm_cvtsi128_si32(t));
#endif
}
f16* store(size_t n) {      // per thread, apart from scratch(), which the layers use
    thread_local std::vector<f16> v;
    if (v.size() < n + 64) v.resize(n + 64);
    return reinterpret_cast<f16*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
}

// The rows or columns of an input that the outputs [a, b) see.
std::array<int, 2> reach(const Op& o, bool second, int a, int b) {
    const int k = int(o.k), s = int(o.s), pad = int(o.pad);
    switch (o.type) {
    case CONV: case DWCONV:
        if (second) return o.extra == UPSAMPLED ? std::array{a / 2, (b + 1) / 2} : std::array{a, b};
        return {a * s - pad, (b - 1) * s - pad + k + (o.type == CONV && o.extra == POOLED)};
    case AVGPOOL2: case MAXPOOL2: return {a, b + 1};
    case MAXPOOL5: return {a - 2, b + 2};
    case MAXPOOL3: return {2 * a - 1, 2 * b};
    case UP2: case SHUFFLE2: return {a / 2, (b + 1) / 2};
    case TILEPOOL4: return {4 * a, 4 * b};
    case ADD: case COPY: return {a, b};
    default: throw std::runtime_error("this network has layers that see everything: lazy() does not know them");
    }
}

// Whether h x w pixels of c channels differ by more than the limits; steps in bytes from pixel to pixel and row to row.
bool differ(const char* a, size_t as, size_t ar, const char* b, size_t bs, size_t br, int h, int w, int c, bool bytes, const f16* limits, uint8_t limit) {
    for (int j = 0; j < h; j++, a += ar, b += br) {
#ifdef __aarch64__          // elsewhere no map has bytes
        if (bytes) {
            uint8x16_t most = vdupq_n_u8(0);
            for (int i = 0; i < w; i++) {
                const int8_t *p = reinterpret_cast<const int8_t*>(a + size_t(i) * as), *q = reinterpret_cast<const int8_t*>(b + size_t(i) * bs);
                int k = 0;
                for (; k + 16 <= c; k += 16) most = vmaxq_u8(most, vreinterpretq_u8_s8(vabdq_s8(vld1q_s8(p + k), vld1q_s8(q + k))));
                if (k < c) most = vmaxq_u8(most, vcombine_u8(vreinterpret_u8_s8(vabd_s8(vld1_s8(p + k), vld1_s8(q + k))), vdup_n_u8(0)));
            }
            if (vmaxvq_u8(most) > limit) return true;
            continue;
        }
#else
        (void)bytes, (void)limit;
#endif
        {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            uint16x8_t any = vdupq_n_u16(0);
            for (int i = 0; i < w; i++) {
                const f16 *p = reinterpret_cast<const f16*>(a + size_t(i) * as), *q = reinterpret_cast<const f16*>(b + size_t(i) * bs);
                for (int k = 0; k < c; k += 8) any = vorrq_u16(any, vcgtq_f16(vabdq_f16(vld1q_f16(p + k), vld1q_f16(q + k)), vld1q_f16(limits + k)));
            }
            if (vmaxvq_u16(any)) return true;
#elif !defined __aarch64__
            V most = vdupq_n_f16(-1);
            for (int i = 0; i < w; i++) {
                const f16 *p = reinterpret_cast<const f16*>(a + size_t(i) * as), *q = reinterpret_cast<const f16*>(b + size_t(i) * bs);
                for (int k = 0; k < c; k += 8) most = vmaxq_f16(most, vsubq_f16(vabsq_f16(vsubq_f16(vld1q_f16(p + k), vld1q_f16(q + k))), vld1q_f16(limits + k)));
            }
            if (any_above(most, 0)) return true;
#else
            uint32x4_t any = vdupq_n_u32(0);
            for (int i = 0; i < w; i++) {
                const f16 *p = reinterpret_cast<const f16*>(a + size_t(i) * as), *q = reinterpret_cast<const f16*>(b + size_t(i) * bs);
                for (int k = 0; k < c; k += 4) any = vorrq_u32(any, vcgtq_f32(vabdq_f32(vld1q_f32(p + k), vld1q_f32(q + k)), vld1q_f32(limits + k)));
            }
            if (vmaxvq_u32(any)) return true;
#endif
        }
    }
    return false;
}
}  // namespace

void Engine::lazy(float epsilon) {
    if (!keep_) throw std::runtime_error("lazy() needs an engine that keeps its maps");
    epsilon_ = epsilon, fresh_ = true, known_ = valid_ = false, kept_ops_.clear(), asked_ = {}, late_ = -0.1, long_ = 16, wild_ = 0, direct_ = epsilon < 0;
    full_ms_ = -1, pause_ = 3;      // the first pictures tell how long a full run takes, without the very first one
    if (epsilon < 0) { if (streams_) swap_plans(), streams_ = false; return; }
    if (width_ > 1024 || width_ % 8 || height_ % 8) throw std::runtime_error("lazy() needs a width of at most 1024 and sides that are multiples of 8");
    seen_.resize(image_.size());
    blocks_.assign(size_t(height_ / kBlock), 0);
    kept_ops_.resize(ops_.size());
    for (size_t i = 0; i < ops_.size(); i++) {
        const Op& o = ops_[i];
        const Buffer& y = bufs_[t_[o.out].buf];
        Kept& k = kept_ops_[i];
        if (list_[t_[o.out].buf] >= 0) continue;        // left to detect()
        if (is_token(o)) reach(o, false, 0, 1);         // throws
        k.high = stripe(i), k.across = int(y.w + 3) / 4;
        const size_t rows = (y.h + size_t(k.high) - 1) / size_t(k.high);
        k.stale.assign(rows, 0), k.changed.assign(rows, 0), k.done.assign(rows, 0);
        for (bool second : {false, true}) {
            const uint32_t in = second ? o.in1 : o.in0;
            if (in == ~0u) continue;
            auto cover = [&](int width, int cell) {     // per tile of the output the tiles of the input that it sees
                std::vector<Bits> v;
                for (int c = 0; c < k.across; c++) {
                    auto [a, b] = reach(o, second, 4 * c, std::min(4 * c + 4, int(y.w)));
                    a = std::max(a, 0), b = std::min(b, width);
                    v.push_back(first_bits((b - 1) / cell + 1) & ~first_bits(a / cell));
                }
                return v;
            };
            if (in == 0) { k.reads.push_back({-1, height_, second, cover(width_, kBlock)}); continue; }
            const Tensor& x = t_[in];
            const uint32_t c1 = x.c0 + uint32_t(round_up(int(x.c), 8));
            for (size_t j = 0; j < i; j++) {
                const Tensor& w = t_[ops_[j].out];
                if (w.buf == x.buf && w.c0 < c1 && x.c0 < w.c0 + uint32_t(round_up(int(w.c), 8)))
                    k.reads.push_back({int(j), int(bufs_[x.buf].h), second, cover(int(bufs_[x.buf].w), 4)});
            }
        }
    }
    // The step of a channel is that of the layers that read the map in 8 bits. The other maps get theirs from the first full run.
    steps_.assign(bufs_.size(), {});
    for (size_t b = 0; b < bufs_.size(); b++) steps_[b].assign(size_t(round_up(int(bufs_[b].c), 8)), 0.f);
    for (size_t i = 0; i < ops_.size(); i++) {
        const Op& o = ops_[i];
        if (!is_dot(o) || o.in0 == 0) continue;
        const f16* scales = w_ + w_off_[i];
        for (uint32_t in : {o.in0, o.extra == UPSAMPLED ? o.in1 : ~0u}) {
            if (in == ~0u) continue;
            const Tensor& x = t_[in];
            for (uint32_t c = 0; c < x.c; c++) if (const float inv = float(scales[c / 8 * 16 + 8 + c % 8]); inv > 0) steps_[x.buf][x.c0 + c] = 1 / inv;
            scales += 2 * round_up(int(x.c), 8);
        }
    }
}

// Limits for the comparison of a map in floats, after a full run.
void Engine::limits(size_t i) {
    Kept& k = kept_ops_[i];
    const Tensor& t = t_[ops_[i].out];
    const Map y = k.high ? map(ops_[i].out) : Map{};
    if (!k.high || y.bytes) return;
    std::vector<float>& s = steps_[t.buf];
    k.limits.resize(size_t(round_up(y.c, 8)));
    for (int c = 0; c < round_up(y.c, 8); c += 8) {
        V lo = vdupq_n_f16(0), hi = lo;
        for (int p = 0; p < y.h * y.w; p++) { const V v = vld1q_f16(pixel(y, p) + c); lo = vminq_f16(lo, v), hi = vmaxq_f16(hi, v); }
        f16 least[8], most[8];
        vst1q_f16(least, lo), vst1q_f16(most, hi);
        for (int j = 0; j < 8; j++) {
            float step = s[t.c0 + size_t(c + j)];
            if (step <= 0) step = std::max(float(most[j]) - float(least[j]), 0.05f) / 255;
            k.limits[size_t(c + j)] = f16(epsilon_ * step);
        }
    }
}

// Takes over the blocks of the picture that changed and returns their share.
float Engine::look() {
    const size_t line = size_t(width_) * 3;
    const uint32_t limit = uint32_t(kPicture * kBlock * kBlock * 3);
    pool_.run(height_ / kBlock, [&](int r) {
        thread_local std::vector<uint8_t> own;
        const uint8_t* from = &image_[size_t(r) * kBlock * line];
        if (from_picture_) {
            thread_local Input::Scratch rows;
            own.resize(kBlock * line + 64);
            in_.start(rows);
            for (int j = 0; j < kBlock; j++) in_.row(r * kBlock + j, reinterpret_cast<int8_t*>(&own[size_t(j) * line]), rows);
            for (size_t i = 0; i < kBlock * line; i++) own[i] ^= 128;
            from = own.data();
        }
        uint8_t* const to = &seen_[size_t(r) * kBlock * line];
        blocks_[size_t(r)] = first_bits(width_ / kBlock);
        if (fresh_) { memcpy(to, from, kBlock * line); return; }
        for (int c = 0; c < width_ / kBlock; c++) {
            uint32_t sum = 0;
            for (int j = 0; j < kBlock; j++) {
                const uint8_t *a = from + size_t(j) * line + c * 24, *b = to + size_t(j) * line + c * 24;
                sum += apart(a, b);
            }
            if (sum <= limit) blocks_[size_t(r)] &= ~(kOne << c);
            else for (int j = 0; j < kBlock; j++) memcpy(to + size_t(j) * line + c * 24, from + size_t(j) * line + c * 24, 24);
        }
    });
    int n = 0;
    for (Bits b : blocks_) n += count(b);
    return float(n) / float(width_ / kBlock * (height_ / kBlock));
}

// The tiles of the stripe from row r0 on that the scores of the network leave to be computed.
Engine::Bits Engine::open(int op, int r0) const {
    const Kept& k = kept_ops_[size_t(op)];
    if (!some_ && predicts_[size_t(op)]) return 0;
    if (!some_ || scores_[size_t(op)] < 0) return first_bits(k.across);
    int list[128];
    Bits b = 0;
    for (int i = 0, n = tiles(op, r0 / 4, r0 / 4 + 1, list); i < n; i++) b |= kOne << list[i];
    return b;
}

void Engine::exec_part(const Task& t) const {
    const Op& o = ops_[size_t(t.op)];
    Kept& k = kept_ops_[size_t(t.op)];
    const size_t r = size_t(t.r0 / k.high);
    const Bits open = this->open(t.op, t.r0);
    if (full_) {
        exec(t);
        k.stale[r] = first_bits(k.across) & ~open;
        k.done[r] = uint8_t(count(open));
        return;
    }
    Bits need = k.stale[r];
    for (auto& i : k.reads) {
        auto [a, b] = reach(o, i.second, t.r0, t.r1);
        a = std::max(a, 0), b = std::min(b, i.h);
        const int high = i.from < 0 ? kBlock : kept_ops_[size_t(i.from)].high;
        const Bits* rows = i.from < 0 ? blocks_.data() : kept_ops_[size_t(i.from)].changed.data();
        Bits in = 0;
        for (int q = a / high; q <= (b - 1) / high; q++) in |= rows[q];
        if (in) for (int c = 0; c < k.across; c++) need |= Bits((in & i.cover[size_t(c)]) != 0) << c;
    }
    k.stale[r] = need & ~open, need &= open;
    k.changed[r] = need ? o.type == CONV && o.k == 3 && o.s == 1 && o.pad == 1 && !is_dot(o) ? fill_wino(t, need) : fill(t, need) : 0;
    k.done[r] = uint8_t(count(need));
    if (scan_ && level_of_[size_t(t.op)] >= 0) {
        const int w = int(bufs_[t_[o.out].buf].w);
        each_run(open, [&](int a, int b) { for (int j = t.r0; j < t.r1; j++) mark(t.op, j * w + 4 * a, j * w + std::min(w, 4 * b)); });
    }
}

// Computes these tiles of a stripe of a Winograd layer, keeps those that differ from the kept ones and returns them.
Engine::Bits Engine::fill_wino(const Task& t, Bits need) const {
    const Op& o = ops_[size_t(t.op)];
    const Map x = map(o.in0), y = map(o.out), z = o.extra == RESIDUAL ? map(o.in1) : Map{};
    const f16* const w = w_ + w_off_[size_t(t.op)];
    const int O = round_up(y.c, 8);
    const bool dot = wino_dot_[size_t(t.op)];
    const f16* const bias = w + wino_weights(size_t(t.op));
    const size_t size = size_t(t.r1 - t.r0) * size_t(y.w) * size_t(O) + 64;
    f16* const own = store(size + size / 2);
    int list[128], n = 0;
    for (Bits b = need; b; b &= b - 1) list[n++] = lowest(b);
    Map part = y, s = y;
    part.cs = O, part.bytes = false, part.p = own - ptrdiff_t(t.r0) * y.w * O;
    s.cs = O / 2, s.p = own + size - ptrdiff_t(t.r0) * y.w * s.cs;
    conv_wino(x, part, w, bias, o.extra == RESIDUAL ? &z : nullptr, act(size_t(t.op)), t.r0 / 4, 0, scratch(wino_scratch(x.c, dot)), dot, list, n);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    if (y.bytes) each_run(need, [&](int a, int b) {
        for (int r = t.r0; r < t.r1; r++) rpy_quantize(at(part, r, 4 * a), reinterpret_cast<int8_t*>(at(s, r, 4 * a)), size_t(std::min(y.w, 4 * b) - 4 * a), size_t(O / 8), 0, bias + O);
    });
#endif
    return take_over(t, y.bytes ? s : part, false, need);
}

// The same for all other layers.
Engine::Bits Engine::fill(const Task& t, Bits need) const {
    const Op& o = ops_[size_t(t.op)];
    const Kept& k = kept_ops_[size_t(t.op)];
    const Map y = map(o.out);
    const int h = t.r1 - t.r0, n = count(need), O = round_up(y.c, 8);
    const Act act = this->act(size_t(t.op));
    const f16* w = w_ + w_off_[size_t(t.op)];
    const Map x = o.in0 ? map(o.in0) : Map{}, u = o.type == CONV && o.extra == UPSAMPLED ? map(o.in1) : Map{};
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    const bool pairs = false;
#else
    const bool pairs = pairs_[size_t(t.op)];
#endif
    const bool packed = (is_dot(o) || pairs) && o.k == 1 && y.w % 4 == 0 && n < k.across;
    const size_t size = size_t(h) * size_t(round_up(y.w, 4)) * size_t(O) + 64, apart = size_t(h) * 4 * size_t(n) * size_t(round_up(x.c, 8) + round_up(u.c, 8)) + 128;
    f16* const own = store(size + (packed ? apart : 0));
    Map s = y;
    s.cs = y.bytes ? O / 2 : O;
    s.p = own - ptrdiff_t(t.r0) * y.w * s.cs;
    if (packed) {                       // the inputs of the tiles next to each other: a map of h rows
        auto gather = [&](const Map& m, f16* to, int high, int wide) {
            Map g = m;
            const size_t c = size_t(round_up(m.c, 8)) * (m.bytes ? 1 : kSize), step = size_t(m.cs) * kSize;
            g.p = to, g.cs = int(c / kSize), g.h = high, g.w = wide * n;
            char* d = reinterpret_cast<char*>(to);
            for (int j = 0; j < high; j++)
                each_run(need, [&](int a, int b) {
                    const char* from = reinterpret_cast<const char*>(at(m, t.r0 * wide / 4 + j, a * wide));
                    if (step == c) { memcpy(d, from, c * size_t((b - a) * wide)), d += c * size_t((b - a) * wide); return; }
                    for (int i = 0; i < (b - a) * wide; i++, from += step, d += c) for (size_t e = 0; e < c; e += 8) memcpy(d + e, from + e, 8);
                });
            return g;
        };
        s.p = own, s.h = h, s.w = 4 * n;
        const Map gx = gather(x, own + size, h, 4);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        if (u.p) conv_dot_upsample(gx, gather(u, own + size + size_t(gx.h) * gx.w * gx.cs + 32, h / 2, 2), s, w, act, 0, h, scratch(dot_upsample_scratch(x.c, u.c, s.w)));
        else conv_dot1(gx, s, w, act, 0, h * s.w, scratch(dot1_scratch()));
#elif !defined __aarch64__
        if (u.p) conv_pairs_upsample(gx, gather(u, own + size + size_t(gx.h) * gx.w * gx.cs + 32, h / 2, 2), s, w, act, 0, h, scratch(pairs_upsample_scratch(x.c, u.c, s.w, y.c)));
        else conv_pairs(gx, s, 1, 1, 0, w, act, 0, h * s.w, scratch(pairs_scratch(x.c, s.w, 1, h)));
#else
        if (u.p) conv_bytes_upsample(gx, gather(u, own + size + size_t(gx.h) * gx.w * gx.cs + 32, h / 2, 2), s, w, act, 0, h, scratch(bytes_upsample_scratch(x.c, u.c, s.w)));
        else conv_bytes(gx, s, 1, 1, 0, w, act, 0, h * s.w, scratch(bytes_scratch(x.c, s.w, 1, h)));
#endif
    } else if (is_dot(o) && !o.in0) {
        each_run(need, [&](int a, int b) {
            const int from = std::max(0, a * kBlock - 8) * 3, to = std::min(width_, b * kBlock + 8) * 3;
            const auto image = [&](int r, int8_t* d) { const uint8_t* p = &seen_[size_t(r) * size_t(width_) * 3]; for (int i = from; i < to; i++) d[i] = int8_t(p[i] ^ 128); };
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            if (exact_rgb_) return conv_pairs_rgb(image, height_, width_, s, int(o.k), int(o.s), w, act, t.r0, t.r1, scratch(pairs_rgb_scratch(width_, int(o.k))), o.border, 4 * a, std::min(y.w, 4 * b));
#endif
#ifdef __aarch64__
            conv_dot_rgb(image, height_, width_, s, int(o.k), int(o.s), w, act, t.r0, t.r1, scratch(dot_rgb_scratch(width_, int(o.k))), o.border, 4 * a, std::min(y.w, 4 * b));
#endif
        });
    } else if (is_dot(o) && o.k == 3) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        each_run(need, [&](int a, int b) { conv_dot3(x, s, int(o.s), w, act, t.r0, t.r1, scratch(dot3_scratch(x.c, x.w)), o.extra == POOLED, 4 * a, std::min(y.w, 4 * b)); });
#elif defined __aarch64__
        const int k = int(o.k), q = int(o.s);
        each_run(need, [&](int a, int b) { conv_bytes(x, s, k, q, int(o.pad), w, act, t.r0 * y.w, t.r1 * y.w, scratch(bytes_scratch(x.c, x.w, k, (h - 1) * q + k)), 4 * a, std::min(y.w, 4 * b)); });
#endif
    }
#ifndef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    else if (pairs && !o.extra) {
        each_run(need, [&](int a, int b) { conv_pairs(x, s, int(o.k), int(o.s), int(o.pad), w, act, t.r0 * y.w, t.r1 * y.w, scratch(pairs_scratch(x.c, x.w, int(o.k), (h - 1) * int(o.s) + int(o.k))), 4 * a, std::min(y.w, 4 * b)); });
    }
#endif
    else if (o.type == CONV && o.k == 1 && !o.extra && !is_dot(o)) {
        each_run(need, [&](int a, int b) { for (int r = t.r0; r < t.r1; r++) conv_direct(x, s, 1, 1, 0, w, act, r * y.w + 4 * a, r * y.w + std::min(y.w, 4 * b)); });
    } else if (o.type == TILEPOOL4) {
        each_run(need, [&](int a, int b) { tilepool4(x, s, t.r0, t.r1, 4 * a, std::min(y.w, 4 * b)); });
    } else compute(t, s);               // rare layers compute the whole stripe
    return take_over(t, s, packed, need);
}

// Compares new tiles of a row with the kept ones, copies those that differ and returns them. packed: they are next to each other.
Engine::Bits Engine::take_over(const Task& t, const Map& s, bool packed, Bits need) const {
    const Map y = map(ops_[size_t(t.op)].out);
    const uint64_t start = profile ? ticks() : 0;
    const int O = round_up(y.c, 8), h = t.r1 - t.r0;
    const f16* const limits = kept_ops_[size_t(t.op)].limits.data();
    Bits changed = 0;
    const size_t ys = size_t(y.cs) * kSize, ss = size_t(s.cs) * kSize, bytes = size_t(O) * (y.bytes ? 1 : kSize);
    int i = 0;
    for (Bits b = need; b; b &= b - 1, i++) {
        const int c = lowest(b), wide = std::min(4, y.w - 4 * c);
        const char* a = reinterpret_cast<const char*>(packed ? at(s, 0, 4 * i) : at(s, t.r0, 4 * c));
        char* d = reinterpret_cast<char*>(at(y, t.r0, 4 * c));
        if (!differ(a, ss, ss * size_t(s.w), d, ys, ys * size_t(y.w), h, wide, O, y.bytes, limits, uint8_t(std::min(epsilon_, 255.f)))) continue;
        changed |= kOne << c;
        for (int j = 0; j < h; j++, a += ss * size_t(s.w), d += ys * size_t(y.w))
            for (int p = 0; p < wide; p++) for (size_t e = 0; e < bytes; e += 8) memcpy(d + size_t(p) * ys + e, a + size_t(p) * ss + e, 8);
    }
    if (profile) compare_ticks += ticks() - start;
    return changed;
}

// Looks at the picture and decides how to run: tiles if at most a limit of it changed. Else everything, and without keeping the maps, which takes
// 30 % longer; that is done once when the picture is calmer again. Returns whether there is anything to do.
// To look at a picture costs time as well. In a pause only the last one is stored, for the next one to be compared with.
bool Engine::begin_lazy() {
    constexpr int patience = 3, rest = 8;
    direct_ = adapt && pause_ > 1;
    const bool compared = !direct_ && !fresh_;
    share_ = direct_ ? 1 : look(), fresh_ = direct_;
    const bool calm = share_ <= limit_share_ * (valid_ || !adapt ? 1.f : 0.8f) && !(adapt && pause_);
    if (pause_) pause_--;
    else if (compared && adapt && (wild_ = calm ? 0 : wild_ + 1) >= patience) pause_ = rest;
    full_ = !calm || !valid_, valid_ = calm;
    if (calm == streams_) swap_plans(), streams_ = !calm;
    return full_ || share_ > 0;
}

// If tiles take longer than everything for some runs, everything is computed for a while; every time that happens again, for twice as long.
void Engine::end_lazy(double ms) {
    if (valid_ && !known_) pool_.run(int(ops_.size()), [&](int i) { if (list_[t_[ops_[size_t(i)].out].buf] < 0) limits(size_t(i)); }), known_ = true;
    if (streams_ && (direct_ || full_ms_ < 0)) full_ms_ = full_ms_ < 0 ? 0 : full_ms_ > 0 ? 0.8 * full_ms_ + 0.2 * std::min(ms, 1.5 * full_ms_) : ms;
    if (!adapt || full_ || full_ms_ <= 0) return;
    late_ = 0.8 * late_ + 0.2 * std::clamp(ms / full_ms_ - 1, -1., 1.);
    if (late_ > 0) pause_ = long_, long_ = std::min(2 * long_, 256), late_ = -0.1;
    else if (late_ < -0.15) long_ = 16;
}
double Engine::left_of(size_t op) const {
    if (streams_) return 1;
    const Kept& k = kept_ops_[op];
    double n = 0;
    for (uint8_t d : k.done) n += d;
    return k.high ? n / (double(k.done.size()) * k.across) : 0;
}
double Engine::left(int stride) const {
    if (streams_) return 1;
    double done = 0, all = 0;
    for (size_t i = 0; i < kept_ops_.size(); i++) {
        const Kept& k = kept_ops_[i];
        if (!k.high || (stride && int(bufs_[t_[ops_[i].out].buf].w) * stride != width_)) continue;
        const double cost = double(t_[ops_[i].in0].c) * t_[ops_[i].out].c * (ops_[i].type == CONV ? ops_[i].k == 3 && ops_[i].s == 1 ? 2.25 : ops_[i].k * ops_[i].k : 0) * k.high;
        for (uint8_t n : k.done) done += n * cost;
        all += double(k.done.size()) * k.across * cost;
    }
    return all > 0 ? done / all : 0;
}
}  // namespace rpy
