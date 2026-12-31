// Runs models produced by tools/convert.py.
#pragma once
#include <atomic>
#include <cstdint>
#include <array>
#include <functional>
#include <string>
#include <vector>

#include "model.h"
#include "nhwc.h"
#include "picture.h"
#include "pool.h"
#include "results.h"

namespace rpy {
class Exact;
class Engine : public Model {
public:
    // stream: keep only a few rows of maps that are used soon after. Turn it off to look at intermediate maps.
    // lazy: leave boxes, angles, points and mask coefficients to detect(), which computes them where it finds something; where the network
    // says how likely there is any object, the classes too. They have no output() then.
    // keep: whole maps stay in memory from one run to the next, as lazy() needs them.
    Engine(const std::string& model, int threads, bool stream = true, bool lazy = false, bool keep = false);
    uint8_t* input() { from_picture_ = false; return image_.data(); }  // interleaved RGB; run() leaves it untouched
    // Reads the next frames from here instead of input(): any size, scaled and coloured on the way into the first layer. The picture
    // must stay as it is while run() or detect() works. Boxes are in pixels of the network: the result says how to get back.
    const Letterbox& picture(const Picture& p) { in_.set(p), from_picture_ = true; return in_.box(); }
    Map output(size_t i) const { Map m = map(outs_[i].tensor); if (list_[t_[outs_[i].tensor].buf] >= 0) m.p = nullptr; return m; }
    void run();
    // From now on run() computes nothing: the outputs are those of another run of the same model, in fp32 (exact.h), and detect() and
    // classify() find what is in them. They are rounded to fp16 here, except the boxes of RF-DETR. The engine must not be lazy.
    void take(const Exact&);
    // Runs the network on input(). Every class above the threshold at any position counts, the best come first and at most
    // so many are returned. Where a network finds objects several times, those that overlap a better one of their class by
    // more than iou are dropped. The result is valid until the next call.
    const std::vector<Detection>& detect(float threshold = 0.25f, float iou = 0.7f, int most = 300);
    const f16* coefficients(size_t i) const { return &coef_[i * size_t(output(prototypes_).cs)]; }  // of the i-th detection
    Mask mask(size_t i) const;      // of the i-th detection: the cells that its box touches
    int points() const { return points_; }  // of a body, per detection; 0 if the network has none
    const Point* keypoints(size_t i) const { return &point_[i * size_t(points_)]; }     // of the i-th detection
    // For networks that classify the whole picture: the most likely classes, the best first. Valid until the next call.
    const std::vector<Class>& classify(int most = 5);
    // Models may contain a small predictor: for tiles of 4 x 4 positions an estimate of the largest class logit there. detect()
    // computes the class logits only where it reaches the threshold; the rest of their output() is undefined then.
    bool gate = true;
    // One layer after the other on the calling thread; after() is called with the index of each finished layer.
    void run_serial(const std::function<void(size_t)>& after = {});
    Map map(uint32_t tensor) const;
    const std::vector<float>& scales(uint32_t tensor) const { return scales_[t_[tensor].buf]; }  // see scales_
    size_t first(uint32_t tensor) const { return t_[tensor].c0; }  // channel of its buffer
    size_t tasks() const { return tasks_.size(); }
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    const char* arithmetic(size_t op) const { return wino_dot_[op] ? "8-bit Winograd" : is_dot(ops_[op]) || (is_token(ops_[op]) && layout(ops_[op]).products && ops_[op].quant != ~0u) ? "8 bits" : "fp16"; }
#else
    const char* arithmetic(size_t op) const { return is_dot(ops_[op]) ? !ops_[op].in0 && exact_rgb_ ? "16 bits" : "8 bits" : wino_dot_[op] ? "16-bit Winograd" : pairs_[op] ? "16 bits" : "fp32"; }
#endif
    bool profile = false;
    // From now on run() computes only what changed since the last run: tiles whose input changed by more than epsilon steps of 8 bits. The
    // results then belong to a mixture of the last pictures. Below 0: everything again. Needs keep, and a network without attention.
    void lazy(float epsilon);
    bool adapt = true;              // everything is computed for a while when that turns out to be faster
    bool full() const { return full_; }             // the last run computed everything
    float share() const { return share_; }          // of the picture that changed
    double left(int stride = 0) const;              // share of the products of the last run that were computed, of maps with this stride or all
    mutable std::atomic<uint64_t> compare_ticks{0}; // of all cores for comparing with kept maps and copying to them, when profile is set
    double left_of(size_t op) const;                // share of its tiles
    // Everything is computed if more of the picture changed than this.
    void limit_share(float v) { limit_share_ = v; }
    const uint8_t* seen() const { return seen_.data(); }    // the picture that the results belong to if epsilon is 0 and adapt is off
    bool deferred(size_t op) const { return list_[t_[ops_[op].out].buf] >= 0 || predicts_[op]; }   // its map is not there after run()
    std::vector<double> op_ms;      // time of all cores together, when profile is set
    std::vector<double> idle_ms;    // per core

private:
    // Every layer is cut into stripes of rows. A stripe runs as soon as the stripes it reads from are done, on any
    // core: no core waits for a layer to finish, and data is often still in its cache.
    struct Task { int op, r0, r1, preds, succ0, succ1; bool large; int c0 = 0, c1 = 0, with = -1; };    // c: only these outputs, if set; with: see partner()
    struct Access { int task; uint32_t buf, r0, r1, c0, c1; bool write; };
    void keep_bytes(const float* values);
    size_t wino_weights(size_t op) const;
    Act act(size_t op) const { return {ops_[op].act == FLOOR ? int(RELU) : int(ops_[op].act), floor_[op]}; }     // of a convolution
    size_t stride(size_t buf) const { return size_t(round_up(int(bufs_[buf].c), 8)) / (scales_[buf].empty() ? 1 : 2); }  // elements per pixel
    void pack(size_t op, const float* values);
    void pack_dot(size_t op, const float* values);
    Map rows(uint32_t tensor, int first) const;
    void prepare_attention();
    void join();
    void narrow(std::vector<float>& values);
    int partner(size_t op) const;
    void cut(bool pairs);
    void order();
    void plan();
    void link();
    void swap_plans();
    std::vector<Access> accesses(const Task&, int id) const;
    void exec(const Task&) const;
    void compute(const Task&, const Map& y) const;
    int stripe(size_t op) const;    // rows of a task
    void work(int me);

    // lazy.cpp
    using Bits = unsigned __int128;                 // tiles of a row
    struct Reads { int from, h; bool second; std::vector<Bits> cover; };    // from: operation, or -1 for the picture; h: height of its map
    struct Kept {
        int high = 0, across = 0;                   // rows of a tile, tiles in a row
        std::vector<Reads> reads;
        std::vector<Bits> stale, changed;           // per row of tiles: inputs changed since they were computed; changed in this run
        std::vector<uint8_t> done;
        std::vector<f16> limits;                    // per channel of a map in fp16: differences up to here do not count
    };
    void limits(size_t op);
    float look();
    bool begin_lazy();
    void end_lazy(double ms);
    Bits open(int op, int r0) const;
    void exec_part(const Task&) const;
    Bits fill_wino(const Task&, Bits need) const;
    Bits fill(const Task&, Bits need) const;
    Bits take_over(const Task&, const Map& from, bool packed, Bits need) const;
    float epsilon_ = -1, share_ = 1, limit_share_ = 0.35f;
    bool fresh_ = true, known_ = false, valid_ = false, full_ = true, streams_ = false;     // no picture yet; limits are known; the kept maps belong to seen_; the last run computed everything, and did not keep it
    bool may_rest_ = false, rested_ = false;    // may_rest_: nothing has to be done if the picture is the same
    std::array<float, 4> asked_{};                  // arguments of the last detect()
    double full_ms_ = 0, late_ = 0;                 // time of a full run; how much longer tiles took lately, as a share of it
    int pause_ = 0, long_ = 16;                     // full runs to come before tiles are tried again; the next time as many
    int wild_ = 0;                                  // pictures in a row of which too much changed
    bool direct_ = true;                            // the first layer reads the picture itself, not seen_
    std::vector<uint8_t> seen_;                     // the picture that the kept maps belong to
    std::vector<Bits> blocks_;                      // its blocks that changed
    mutable std::vector<Kept> kept_ops_;
    std::vector<std::vector<float>> steps_;         // per buffer and channel

    // tokens.cpp: layers of transformer networks
    struct Parts;
    Parts parts(const Op&) const;
    void prepare_tokens();
    size_t token_weights(const Op&) const;
    void pack_token(size_t op, const float* values);
    std::vector<std::array<int, 2>> token_stripes(const Op&) const;
    std::vector<std::array<int, 3>> token_reads(const Op&, int r0, int r1) const;   // tensor, first row, end
    void exec_token(const Task&) const;
    const std::vector<Detection>& best_queries(float threshold, int most);
    int window_ = 0, tokens_ = 0;   // tokens of a window, of all

    // detect.cpp. Maps left to detect() are computed at a list of pixels. Maps that need the same pixels share a list and are
    // computed together, those read with their neighbours have their own.
    struct Level { int stride, w, h, scan, classes = -1, boxes = -1, angles = -1, coefs = -1, points = -1; std::vector<uint8_t> hit = {}; };  // see defer()
    struct Pixels { uint32_t tensor; int w, h, stage; std::vector<int> ops, at, slot; };        // at: y * w + x; slot: index in at, or -1
    struct Reach { int to, from, by; };                                                         // the pixels of list to need those of list from up to so far away
    struct Source { const f16* p; int w, h; size_t cs; const int* slot; const f16* at(int y, int x) const; };
    void defer(bool lazy);
    void mark(int op, int p0, int p1) const;
    void mark_taken();
    void need(int list, int at);
    void evaluate();
    void compute(int op, int a, int b) const;
    Source source(uint32_t tensor) const;

    // gate.cpp
    void find_gates();
    int tiles(int op, int r0, int r1, int* at) const;
    int runs(int op, int r, int* x) const;
    void exec_some(const Task&) const;
    std::vector<int> scores_;       // per operation: the tensor with the scores of the tiles of its output, or -1
    std::vector<int> around_;       // per operation: it has to be computed so many pixels around the tiles too
    std::vector<bool> predicts_;    // per operation: only the scores depend on it
    bool some_ = false;             // leave out tiles with scores below limit_

    size_t prototypes_ = 0;
    f16 limit_ = 0;                 // logits above it count; the maps are scanned if scan_ is set
    bool scan_ = false;
    bool taken_ = false;            // outputs come from take()
    std::vector<uint32_t> kept_;    // buffers in use after the last stripe
    mutable std::vector<Level> levels_;
    std::vector<int> level_of_;     // per operation: the level whose scanned logits it computes, or -1
    std::vector<int> list_;         // per buffer: its list, or -1 if the graph computes it
    std::vector<Pixels> lists_;
    std::vector<Reach> reach_;
    std::vector<f16*> data_;        // per buffer with a list: its pixels in the order of the list
    std::vector<f16> data_store_, coef_;
    std::vector<Detection> found_;
    std::vector<Point> point_;
    std::vector<Class> class_;
    int points_ = 0;

    std::vector<uint8_t> image_;
    std::vector<f16> floor_;      // per operation: the smallest output
    std::vector<bool> wino_dot_;  // per operation: Winograd with products of 8-bit integers, where there is no fp16 of 16-bit ones
    bool exact_rgb_ = false;      // the first layer has products of 16-bit integers, only without fp16
    std::vector<bool> pairs_;     // per operation: products of 16-bit integers without Winograd, only without fp16
    Input in_{0, 0};
    bool from_picture_ = false;
    bool keep_ = false;
    struct Plan { std::vector<Task> tasks; std::vector<int> succ; std::vector<uint32_t> ring; std::vector<size_t> off; std::vector<f16> store; f16* arena = nullptr; } other_;   // with keep_: the one not in use
    std::vector<uint32_t> ring_;  // rows kept of each buffer
    std::vector<std::vector<float>> scales_;    // per buffer kept in 8 bits: its values are round(x inv) + zero; inv of all channels, then zero
    std::vector<size_t> off_, w_off_;
    std::vector<f16> arena_store_, w_store_;
    f16 *arena_ = nullptr, *w_ = nullptr;
    std::vector<Task> tasks_;
    std::vector<int> succ_, wait_, ready_;
    int large_ = -1;            // layer with large weights in work
    std::atomic_flag lock_ = ATOMIC_FLAG_INIT;
    std::atomic<int> left_{0}, queued_{0};
    Pool pool_;
};
}  // namespace rpy
