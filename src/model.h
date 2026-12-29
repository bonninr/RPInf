// A model file of tools/convert.py, read and checked: what the engine (engine.h) and the exact arithmetic (exact.h) have in common.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rpy {
struct Buffer { uint32_t c, h, w; };
struct Tensor { uint32_t buf, c0, c; };
struct Op { uint32_t type, in0, in1, out, k, s, pad, act, weights, extra, quant, border; };
struct Output { uint32_t tensor, role, stride; };
enum OpType { CONV, ADD, AVGPOOL2, MAXPOOL5, UP2, COPY, DWCONV, ATTENTION, SHUFFLE2, MAXPOOL3, MEAN, TILEPOOL4, MAXPOOL2, KEYS,  // the last one is inserted at loading, before ATTENTION
    // layers of transformer networks, see tools/detr.py, tools/dfine.py and src/tokens.cpp; the last one is inserted at loading, before ATTEND
    PATCH = 20, WINDOWS, UNWINDOW, NORM, LINEAR, FEED, ATTEND, TOPK, MOVE, POSITION, SAMPLE, CONSTANT, GATE, SIDES, QUALITY, PACK };
enum ConvExtra { UPSAMPLED = 1, RESIDUAL = 2, ON_DEMAND = 3, POOLED = 4 };  // see tools/convert.py; the last two are set at loading: left to detect(), after AVGPOOL2
enum Role { RAW, CLASSES, BOX_DISTRIBUTIONS, BOX, COEFFICIENTS, PROTOTYPES, OBJECTNESS, CENTRES, KEYPOINTS, ANGLES, SCORES, TILES, QUERY_BOXES };
enum Flags { NMS = 1, TANH = 2, TURNED = 4, STRETCHED = 8 };

inline bool is_dot(const Op& o) { return o.type == CONV && o.quant != ~0u; }     // a convolution with an 8-bit form
inline bool is_up(const Op& o) { return o.type == CONV && o.extra == UPSAMPLED; }    // the extra word of other layers is a scale
enum Activation { NONE, SILU, RELU, GELU, FLOOR };     // GELU only in layers of transformer networks, FLOOR only in convolutions: max(x, limit), behind the biases

class Model {
public:
    int width() const { return width_; }
    int height() const { return height_; }
    size_t outputs() const { return outs_.size(); }
    Role role(size_t i) const { return Role(outs_[i].role); }
    uint32_t output_tensor(size_t i) const { return outs_[i].tensor; }
    bool nms() const { return flags_ & NMS; }    // the network finds objects several times
    bool tanh() const { return flags_ & TANH; }  // mask coefficients in output() still need it
    bool turns() const { return flags_ & TURNED; }  // the way from a cell to the centre of its box is given in the frame of the turned box
    bool has(Role r) const { return std::any_of(outs_.begin(), outs_.end(), [&](const Output& o) { return o.role == r; }); }
    bool stretched() const { return flags_ & STRETCHED; }   // the picture fills the whole input instead of keeping its proportions
    const std::vector<Op>& ops() const { return ops_; }
    static std::vector<uint32_t> inputs(const Op&);     // all tensors that it reads

protected:
    // The values of a layer of a transformer network, one part after the other: factors and offsets of a normalization and its epsilon, scale
    // of the outputs in front of a residual sum, a table and up to two products of k inputs and n outputs. A table in fp16 has two values in
    // the place of a 32-bit one.
    struct Layout {
        int norm = 0, scale = 0, products = 0, k[2] = {}, n[2] = {};
        size_t table = 0;
        bool halves = false, dot = false, wide = false;     // the table is in fp16; the products are in 8 bits; they and the table are in fp32
        uint64_t values(int k, int n) const { const uint64_t K = uint64_t(k), N = uint64_t(n); return wide ? N + N * K : dot ? 2 * K + 3 * N + (N * K + 3) / 4 : N + (N * K + 1) / 2; }
        uint64_t values() const {
            uint64_t v = (norm ? 2 * uint64_t(norm) + 1 : 0) + uint64_t(scale) + (halves ? (table + 1) / 2 : table);
            for (int i = 0; i < products; i++) v += values(k[i], n[i]);
            return v;
        }
    };
    std::vector<float> read(const std::string& path);   // returns the values
    void check(size_t values) const;
    void check_token(const Op&, size_t values) const;
    Layout layout(const Op&) const;
    static bool is_token(const Op& o) { return o.type >= PATCH; }
    static uint32_t third(const Op& o) { return is_token(o) ? o.border : ~0u; }     // another input, or ~0
    // The maps that TOPK looks at (twice as many) and SAMPLE, tensors that follow each other; the points on each of them.
    static uint32_t levels(const Op& o) { return o.type == TOPK ? std::max(o.k, 1u) : o.type != SAMPLE || o.extra < 256 ? 1 : o.extra < 65536 ? 2 : o.extra < 1 << 24 ? 3 : 4; }
    static uint32_t points(const Op& o, uint32_t level) { return o.extra ? o.extra >> 8 * level & 255 : o.s; }
    static bool is_wide(const Op& o) { return is_token(o) && o.quant == 1; }    // only for exact.h

    uint32_t flags_ = 0;
    int width_ = 0, height_ = 0;
    std::vector<Buffer> bufs_;
    std::vector<Tensor> t_;
    std::vector<Op> ops_;
    std::vector<Output> outs_;
};
}  // namespace rpy
