// Class logits only where an object can be. Of thousands of positions a few dozen have a logit above the threshold. A model may
// contain a predictor (tools/predict.py): a few cheap operations estimate the largest logit in every tile of 4 x 4 positions.
// The convolutions between their common input and the class logits are then computed for the tiles that reach the threshold.
#include "engine.h"
#include "layers.h"

namespace rpy {
// Decides at loading which operations can leave out tiles.
void Engine::find_gates() {
    const size_t n = ops_.size();
    scores_.assign(n, -1), around_.assign(n, 0), predicts_.assign(n, false);
    auto buf = [&](uint32_t tensor) { return t_[tensor].buf; };
    auto whole = [&](uint32_t tensor) { return !t_[tensor].c0 && t_[tensor].c == bufs_[buf(tensor)].c; };
    // The operation that writes a map which nothing but reader (or an output, if reader is n) uses, or n.
    auto source = [&](uint32_t tensor, size_t reader) {
        size_t from = n;
        for (size_t i = 0; i < n; i++) {
            const Op& o = ops_[i];
            if (buf(o.out) == buf(tensor)) { if (from < n) return n; from = i; }
            for (uint32_t t : inputs(o)) if (i != reader && buf(t) == buf(tensor)) return n;
        }
        const auto outputs = std::count_if(outs_.begin(), outs_.end(), [&](const Output& o) { return buf(o.tensor) == buf(tensor); });
        return whole(tensor) && outputs == (reader == n) ? from : n;
    };
    for (auto& s : outs_) {
        if (s.role != TILES) continue;
        size_t last = n;                // the first operation that needs the scores has to come after the one that computes them
        for (size_t i = source(s.tensor, n); i < n; i = source(ops_[i].in0, i)) {
            if (last == n) last = i;
            predicts_[i] = true;
        }
        for (auto& c : outs_) {
            if (c.role != CLASSES || c.stride != s.stride) continue;
            int by = 0;
            for (size_t i = source(c.tensor, n); i < n && i > last; i = source(ops_[i].in0, i)) {
                const Op& o = ops_[i];
                const bool wino = o.type == CONV && o.k == 3 && o.s == 1 && !o.extra && o.quant == ~0u, single = o.type == CONV && o.k == 1 && !o.extra;
                if (!((o.type == DWCONV && o.s == 1) || single || (wino && o.out != c.tensor))) break;
                scores_[i] = int(s.tensor), around_[i] = by;
                by += int(o.k) / 2;
                if (by > 4) break;
            }
        }
    }
}

// Lists the tiles of 4 x 4 pixels in the tile rows [r0, r1) that have to be computed, numbered from tile row r0 on.
int Engine::tiles(int op, int r0, int r1, int* at) const {
    const Map s = map(uint32_t(scores_[size_t(op)]));
    const int by = around_[size_t(op)] > 0;
    int n = 0;
    for (int r = r0; r < r1; r++)
        for (int c = 0; c < s.w; c++) {
            bool any = false;
            for (int j = std::max(0, r - by); j <= std::min(s.h - 1, r + by); j++)
                for (int i = std::max(0, c - by); i <= std::min(s.w - 1, c + by); i++) any |= *pixel(s, j * s.w + i) >= limit_;
            if (any) at[n++] = (r - r0) * s.w + c;
        }
    return n;
}

// Runs of pixels [x[2 i], x[2 i + 1]) in a row that have to be computed.
int Engine::runs(int op, int r, int* x) const {
    const Map s = map(uint32_t(scores_[size_t(op)]));
    const Buffer& b = bufs_[t_[ops_[size_t(op)].out].buf];
    const int by = around_[size_t(op)], t0 = std::max(0, r - by) / 4, t1 = std::min(int(b.h) - 1, r + by) / 4;
    int n = 0;
    for (int c = 0; c < s.w; c++) {
        bool any = false;
        for (int j = t0; j <= t1; j++) any |= *pixel(s, j * s.w + c) >= limit_;
        if (!any) continue;
        const int from = std::max(0, 4 * c - by), to = std::min(int(b.w), 4 * c + 4 + by);
        if (n && from <= x[2 * n - 1]) x[2 * n - 1] = to;
        else x[2 * n] = from, x[2 * n + 1] = to, n++;
    }
    return n;
}

void Engine::exec_some(const Task& t) const {
    const Op& o = ops_[size_t(t.op)];
    const Map y = rows(o.out, t.r0), x = o.k > 1 ? map(o.in0) : rows(o.in0, t.r0);
    const f16* w = w_ + w_off_[size_t(t.op)];
    const Act act = this->act(size_t(t.op));
    int list[8192 / 4 * 4];
    if (o.type == CONV && o.k == 3) {
        const int n = tiles(t.op, t.r0 / 4, (t.r1 + 3) / 4, list);
        const bool dot = wino_dot_[size_t(t.op)];
        if (n) conv_wino(x, y, w, w + wino_weights(size_t(t.op)), nullptr, act, t.r0 / 4, 0, scratch(wino_scratch(x.c, dot)), dot, list, n);
        return;
    }
    for (int r = t.r0; r < t.r1; r++)
        for (int i = 0, n = runs(t.op, r, list); i < n; i++) {
            const int x0 = list[2 * i], x1 = list[2 * i + 1], p0 = r * y.w + x0, p1 = r * y.w + x1;
            if (o.type == DWCONV) depthwise(x, y, int(o.k), 1, w, act, r, r + 1, x0, x1);
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            else if (o.quant != ~0u) conv_dot1(x, y, w, act, p0, p1, scratch(dot1_scratch()));
#else
#ifdef __aarch64__
            else if (is_dot(o)) conv_bytes(x, y, 1, 1, 0, w, act, p0, p1, scratch(bytes_scratch(x.c, x.w, 1, 1)));
#endif
            else if (pairs_[size_t(t.op)]) conv_pairs(x, y, 1, 1, 0, w, act, p0, p1, scratch(pairs_scratch(x.c, x.w, 1, 1)));
#endif
            else conv_direct(x, y, 1, 1, 0, w, act, p0, p1);
            mark(t.op, p0, p1);
        }
}
}  // namespace rpy
