// Runs a model in fp32 with plain loops and the exact functions: slow, and as close to the original network as the file allows. It is
// the reference that shows what the fp16 and 8-bit arithmetic of the engine costs. The file has every convolution in fp32, whether it
// is quantized or not. The products of transformer networks are there in fp16 or in 8 bits only, and are computed with these weights: for
// them detr.py --wide makes a file with weights in fp32.
#pragma once
#include <functional>
#include <vector>

#include "model.h"
#include "pool.h"

namespace rpy {
class Exact : public Model {
public:
    // Pixel by pixel; the values of the next pixel are cs further on. Boxes of RF-DETR are the first 4 of their 8 channels.
    struct View {
        float* p;
        int c, h, w, cs;
        float* at(int i) const { return p + size_t(i) * size_t(cs); }
        float* at(int y, int x) const { return at(y * w + x); }
    };
    explicit Exact(const std::string& model, int threads = 4);
    uint8_t* input() { return image_.data(); }          // interleaved RGB
    void run(const std::function<void(size_t)>& after = {});    // after() is called with the index of each finished layer
    // The steps of run(): the picture as numbers, then one layer after the other. Every map keeps its values, so that others can be put in.
    void start();
    void layer(size_t op);
    View map(uint32_t tensor) const {
        const Tensor& t = t_[tensor];
        const Buffer& b = bufs_[t.buf];
        return {const_cast<float*>(maps_[t.buf].data()) + t.c0, int(t.c), int(b.h), int(b.w), int(b.c)};
    }
    View output(size_t i) const { return map(outs_[i].tensor); }
    uint32_t buffers() const { return uint32_t(bufs_.size()); }
    std::vector<float>& buffer(uint32_t i) { return maps_[i]; }
    uint32_t buffer_of(uint32_t tensor) const { return t_[tensor].buf; }        // tensors can be parts of one buffer

private:
    // y = W x + b for n outputs. w: for each block of outputs the weights of the first input, of the second one, ...
    struct Product { int k = 0, n = 0; std::vector<float> w, b; };
    struct Span { const float* p; int n; };             // inputs that lie side by side
    struct Weights { Product p[2]; std::vector<float> norm, scale, table; float limit = 0; };     // limit: of FLOOR
    template <class F> static Product product(int k, int n, F&& weight, const float* bias);
    static void multiply(const Product&, const Span* in, int spans, int pixels, float* out, int step);
    void prepare(size_t op, const float* values);
    void each_row(int rows, const std::function<void(int, int)>& f);
    void convolve(const Op&, const Weights&);
    void depthwise(const Op&, const Weights&);
    void attention(const View& q, const View& k, const View& v, const View& y, int heads, int kd, int apart, int window, float scale);
    void token(const Op&, const Weights&);
    void sample(const Op&);

    std::vector<uint8_t> image_;
    std::vector<std::vector<float>> maps_;              // per buffer
    std::vector<Weights> weights_;
    Pool pool_;
};
}  // namespace rpy
