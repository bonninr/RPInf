// The decoder of the board does everything from the entropy coding on. What is left for us: find the pictures in the file, read their
// headers (H.265 clause 7.3), keep the list of reference pictures (8.3) and put the pictures into the order of display (C.5.2).
#include "hevc.h"

#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <linux/media.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>

#ifdef V4L2_CID_STATELESS_HEVC_SPS      // kernel headers from 6.0 on
namespace rpy {
namespace {
struct Unusable : std::runtime_error { using std::runtime_error::runtime_error; };     // the stream: not supported, or damaged
void need(bool ok, const char* what) { if (!ok) throw Unusable(what); }
int control(int fd, unsigned long request, void* arg) {
    int r;
    do r = ioctl(fd, request, arg); while (r < 0 && errno == EINTR);
    return r;
}
void must(int fd, unsigned long request, void* arg, const char* what) { if (control(fd, request, arg)) throw std::runtime_error(std::string("H.265 decoder: ") + what + ": " + strerror(errno)); }
int bits_for(uint32_t n) { return n > 1 ? 32 - __builtin_clz(n - 1) : 0; }      // Ceil(Log2(n))

// Reads the header of a unit of the stream, without the bytes 3 that keep start codes out of the data.
class Bits {
public:
    Bits(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    uint32_t u(int n) {
        fill(size_t(n));
        uint32_t r = 0;
        for (; n > 0; n--, at_++) r = r << 1 | (v_[at_ / 8] >> (7 - at_ % 8) & 1);
        return r;
    }
    bool flag() { return u(1); }
    uint32_t ue(uint32_t most) {
        int zeros = 0;
        while (!flag()) need(++zeros < 32, "bad number in a header");
        const uint32_t r = (1u << zeros) - 1 + u(zeros);
        need(r <= most, "number out of range in a header");
        return r;
    }
    int se(int most) {      // -most..most
        const uint32_t r = ue(uint32_t(most) * 2);
        return r & 1 ? int(r / 2 + 1) : -int(r / 2);
    }
    void skip(size_t n) { fill(n), at_ += n; }
    size_t at() const { return at_; }
    size_t raw() const {    // bytes of the unit up to here, those left out included
        const size_t k = (at_ + 7) / 8;
        return k + size_t(std::upper_bound(skipped_.begin(), skipped_.end(), k) - skipped_.begin());
    }
private:
    void fill(size_t bits) {
        while (v_.size() * 8 < at_ + bits) {
            need(next_ < n_, "header ends too early");
            const uint8_t c = p_[next_++];
            if (zeros_ >= 2 && c == 3) skipped_.push_back(v_.size()), zeros_ = 0; else zeros_ = c ? 0 : zeros_ + 1, v_.push_back(c);
        }
    }
    const uint8_t* p_;
    size_t n_, next_ = 0, at_ = 0;
    int zeros_ = 0;
    std::vector<uint8_t> v_;
    std::vector<size_t> skipped_;
};

struct Lists {      // scaling lists in the order of the stream: sizes 4x4, 8x8, 16x16, 32x32
    uint8_t v[4][6][64], dc[4][6];
    Lists() { for (int s = 0; s < 4; s++) for (int m = 0; m < 6; m++) standard(s, m); }
    void standard(int s, int m) {       // tables 7-5 and 7-6
        static constexpr uint8_t kIntra[64] = {16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115};
        static constexpr uint8_t kInter[64] = {16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91};
        if (s) memcpy(v[s][m], m < 3 ? kIntra : kInter, 64); else memset(v[s][m], 16, 64);
        dc[s][m] = 16;
    }
    void read(Bits& b) {
        for (int s = 0; s < 4; s++) for (int m = 0; m < 6; m += s == 3 ? 3 : 1) {
            if (!b.flag()) {
                const int from = m - int(b.ue(5)) * (s == 3 ? 3 : 1);
                need(from >= 0, "bad scaling list");
                if (from == m) standard(s, m); else memcpy(v[s][m], v[s][from], 64), dc[s][m] = dc[s][from];
                continue;
            }
            int next = 8;
            if (s > 1) next = b.se(248) + 8, dc[s][m] = uint8_t(next);
            for (int i = 0; i < (s ? 64 : 16); i++) next = (next + b.se(128) + 256) % 256, v[s][m][i] = uint8_t(next);
        }
    }
    v4l2_ctrl_hevc_scaling_matrix raster() const {      // the decoder wants rows, the stream goes along diagonals from the lower left
        v4l2_ctrl_hevc_scaling_matrix r{};
        for (int s = 0; s < 4; s++) for (int m = 0; m < 6; m += s == 3 ? 3 : 1) {
            const int n = s ? 8 : 4;
            uint8_t* const to = s == 0 ? r.scaling_list_4x4[m] : s == 1 ? r.scaling_list_8x8[m] : s == 2 ? r.scaling_list_16x16[m] : r.scaling_list_32x32[m / 3];
            int i = 0;
            for (int d = 0; d < 2 * n - 1; d++) for (int x = std::max(0, d - n + 1); x <= std::min(d, n - 1); x++) to[(d - x) * n + x] = v[s][m][i++];
            if (s == 2) r.scaling_list_dc_coef_16x16[m] = dc[s][m];
            if (s == 3) r.scaling_list_dc_coef_32x32[m / 3] = dc[s][m];
        }
        return r;
    }
};

struct References {     // a short-term reference picture set: distances in display order, those before from near to far, then those after
    int before = 0, after = 0;
    struct { int d; bool used; } v[16];
    void add(int d, bool used) { need(before + after < 16, "too many reference pictures"), v[before + after] = {d, used}, d < 0 ? before++ : after++; }
    static References read(Bits& b, const std::vector<References>& known, size_t index, bool in_slice) {
        References r;
        if (index && b.flag()) {        // as another set, shifted
            const size_t back = in_slice ? b.ue(uint32_t(index) - 1) + 1 : 1;
            const References& o = known[index - back];
            const bool minus = b.flag();
            const int shift = int(b.ue(32767) + 1) * (minus ? -1 : 1), n = o.before + o.after;
            bool used[17], keep[17];
            for (int j = 0; j <= n; j++) used[j] = b.flag(), keep[j] = used[j] || b.flag();
            auto take = [&](int j, int sign) { const int d = (j < n ? o.v[j].d : 0) + shift; if (d * sign > 0 && keep[j]) r.add(d, used[j]); };
            for (int j = n - 1; j >= o.before; j--) take(j, -1);
            take(n, -1);
            for (int j = 0; j < o.before; j++) take(j, -1);
            for (int j = o.before - 1; j >= 0; j--) take(j, 1);
            take(n, 1);
            for (int j = o.before; j < n; j++) take(j, 1);
            return r;
        }
        const int m = int(b.ue(16)), p = int(b.ue(16));
        for (int i = 0, d = 0; i < m; i++) d -= int(b.ue(32767)) + 1, r.add(d, b.flag());
        for (int i = 0, d = 0; i < p; i++) d += int(b.ue(32767)) + 1, r.add(d, b.flag());
        return r;
    }
};

struct Sps {
    v4l2_ctrl_hevc_sps c{};
    std::vector<uint8_t> text;      // as it is in the stream
    int left = 0, right = 0, top = 0, bottom = 0, reorder = 0;      // cut off, in luma pixels; pictures that may wait for display
    std::vector<References> sets;
    std::vector<std::pair<uint32_t, bool>> distant;     // long-term references: low bits of the number, used by the picture
    Lists lists;
    int matrix = 2;         // 2: not said
    bool full = false;
    double fps = 0;
    int ctb() const { return 1 << (c.log2_min_luma_coding_block_size_minus3 + 3 + c.log2_diff_max_min_luma_coding_block_size); }
    int across() const { return (c.pic_width_in_luma_samples + ctb() - 1) / ctb(); }
    int down() const { return (c.pic_height_in_luma_samples + ctb() - 1) / ctb(); }
    void flag(bool on, uint64_t f) { if (on) c.flags |= f; }

    explicit Sps(Bits b) {
        b.skip(16);
        c.video_parameter_set_id = uint8_t(b.u(4));
        const int layers = c.sps_max_sub_layers_minus1 = uint8_t(b.u(3));
        need(layers < 7, "bad header");
        b.skip(1 + 88 + 8);     // the profile; what we need of it follows below in other words
        bool profile[8], level[8];
        for (int i = 0; i < layers; i++) profile[i] = b.flag(), level[i] = b.flag();
        if (layers) b.skip(size_t(8 - layers) * 2);
        for (int i = 0; i < layers; i++) b.skip((profile[i] ? 88u : 0u) + (level[i] ? 8u : 0u));
        c.seq_parameter_set_id = uint8_t(b.ue(15));
        c.chroma_format_idc = uint8_t(b.ue(3));
        need(c.chroma_format_idc == 1, "only 4:2:0");
        c.pic_width_in_luma_samples = uint16_t(b.ue(4096)), c.pic_height_in_luma_samples = uint16_t(b.ue(4096));
        if (b.flag()) left = 2 * int(b.ue(2048)), right = 2 * int(b.ue(2048)), top = 2 * int(b.ue(2048)), bottom = 2 * int(b.ue(2048));
        need(c.pic_width_in_luma_samples - left - right >= 32 && c.pic_height_in_luma_samples - top - bottom >= 32, "smaller than 32 x 32");
        need(b.ue(8) == 0 && b.ue(8) == 0, "only 8 bits");
        const uint32_t low = b.ue(12);
        c.log2_max_pic_order_cnt_lsb_minus4 = uint8_t(low);
        for (int i = b.flag() ? 0 : layers; i <= layers; i++) c.sps_max_dec_pic_buffering_minus1 = uint8_t(b.ue(15)), c.sps_max_num_reorder_pics = uint8_t(b.ue(15)), c.sps_max_latency_increase_plus1 = uint8_t(std::min(b.ue(UINT32_MAX - 1), 255u));
        reorder = c.sps_max_num_reorder_pics;
        c.log2_min_luma_coding_block_size_minus3 = uint8_t(b.ue(3)), c.log2_diff_max_min_luma_coding_block_size = uint8_t(b.ue(3));
        c.log2_min_luma_transform_block_size_minus2 = uint8_t(b.ue(3)), c.log2_diff_max_min_luma_transform_block_size = uint8_t(b.ue(3));
        c.max_transform_hierarchy_depth_inter = uint8_t(b.ue(4)), c.max_transform_hierarchy_depth_intra = uint8_t(b.ue(4));
        need(ctb() <= 64, "bad header");
        if (b.flag()) { flag(true, V4L2_HEVC_SPS_FLAG_SCALING_LIST_ENABLED); if (b.flag()) lists.read(b); }
        flag(b.flag(), V4L2_HEVC_SPS_FLAG_AMP_ENABLED), flag(b.flag(), V4L2_HEVC_SPS_FLAG_SAMPLE_ADAPTIVE_OFFSET);
        if (b.flag()) {
            flag(true, V4L2_HEVC_SPS_FLAG_PCM_ENABLED);
            c.pcm_sample_bit_depth_luma_minus1 = uint8_t(b.u(4)), c.pcm_sample_bit_depth_chroma_minus1 = uint8_t(b.u(4));
            c.log2_min_pcm_luma_coding_block_size_minus3 = uint8_t(b.ue(2)), c.log2_diff_max_min_pcm_luma_coding_block_size = uint8_t(b.ue(2));
            flag(b.flag(), V4L2_HEVC_SPS_FLAG_PCM_LOOP_FILTER_DISABLED);
        }
        c.num_short_term_ref_pic_sets = uint8_t(b.ue(64));
        for (size_t i = 0; i < c.num_short_term_ref_pic_sets; i++) sets.push_back(References::read(b, sets, i, false));
        if (b.flag()) {
            flag(true, V4L2_HEVC_SPS_FLAG_LONG_TERM_REF_PICS_PRESENT), c.num_long_term_ref_pics_sps = uint8_t(b.ue(32));
            for (int i = 0; i < c.num_long_term_ref_pics_sps; i++) { const uint32_t v = b.u(int(low) + 4); distant.push_back({v, b.flag()}); }
        }
        flag(b.flag(), V4L2_HEVC_SPS_FLAG_SPS_TEMPORAL_MVP_ENABLED), flag(b.flag(), V4L2_HEVC_SPS_FLAG_STRONG_INTRA_SMOOTHING_ENABLED);
        if (!b.flag()) return;
        if (b.flag() && b.u(8) == 255) b.skip(32);      // shape of the pixels
        if (b.flag()) b.skip(1);
        if (b.flag()) { b.skip(3), full = b.flag(); if (b.flag()) b.skip(16), matrix = int(b.u(8)); }
        if (b.flag()) b.ue(5), b.ue(5);
        b.skip(3);
        if (b.flag()) for (int i = 0; i < 4; i++) b.ue(4096);
        if (b.flag()) { const double tick = b.u(32), scale = b.u(32); if (tick > 0) fps = scale / tick; }
    }
};

struct Pps {
    v4l2_ctrl_hevc_pps c{};
    int sps;
    bool own_lists = false;
    Lists lists;
    void flag(bool on, uint64_t f) { if (on) c.flags |= f; }
    explicit Pps(Bits b) {
        b.skip(16);
        c.pic_parameter_set_id = uint8_t(b.ue(63)), sps = int(b.ue(15));
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_DEPENDENT_SLICE_SEGMENT_ENABLED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_OUTPUT_FLAG_PRESENT);
        c.num_extra_slice_header_bits = uint8_t(b.u(3));
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_SIGN_DATA_HIDING_ENABLED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_CABAC_INIT_PRESENT);
        c.num_ref_idx_l0_default_active_minus1 = uint8_t(b.ue(14)), c.num_ref_idx_l1_default_active_minus1 = uint8_t(b.ue(14));
        c.init_qp_minus26 = int8_t(b.se(26));
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_CONSTRAINED_INTRA_PRED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_TRANSFORM_SKIP_ENABLED);
        if (b.flag()) flag(true, V4L2_HEVC_PPS_FLAG_CU_QP_DELTA_ENABLED), c.diff_cu_qp_delta_depth = uint8_t(b.ue(3));
        c.pps_cb_qp_offset = int8_t(b.se(12)), c.pps_cr_qp_offset = int8_t(b.se(12));
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_PPS_SLICE_CHROMA_QP_OFFSETS_PRESENT);
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_WEIGHTED_PRED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_WEIGHTED_BIPRED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_TRANSQUANT_BYPASS_ENABLED);
        const bool tiles = b.flag();
        flag(tiles, V4L2_HEVC_PPS_FLAG_TILES_ENABLED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_ENTROPY_CODING_SYNC_ENABLED);
        bool across = true;
        if (tiles) {
            c.num_tile_columns_minus1 = uint8_t(b.ue(19)), c.num_tile_rows_minus1 = uint8_t(b.ue(21));
            if (b.flag()) flag(true, V4L2_HEVC_PPS_FLAG_UNIFORM_SPACING);
            else {
                for (int i = 0; i < c.num_tile_columns_minus1; i++) c.column_width_minus1[i] = uint8_t(b.ue(255));
                for (int i = 0; i < c.num_tile_rows_minus1; i++) c.row_height_minus1[i] = uint8_t(b.ue(255));
            }
            across = b.flag();
        }
        flag(across, V4L2_HEVC_PPS_FLAG_LOOP_FILTER_ACROSS_TILES_ENABLED), flag(b.flag(), V4L2_HEVC_PPS_FLAG_PPS_LOOP_FILTER_ACROSS_SLICES_ENABLED);
        if (b.flag()) {
            flag(true, V4L2_HEVC_PPS_FLAG_DEBLOCKING_FILTER_CONTROL_PRESENT), flag(b.flag(), V4L2_HEVC_PPS_FLAG_DEBLOCKING_FILTER_OVERRIDE_ENABLED);
            if (b.flag()) flag(true, V4L2_HEVC_PPS_FLAG_PPS_DISABLE_DEBLOCKING_FILTER); else c.pps_beta_offset_div2 = int8_t(b.se(6)), c.pps_tc_offset_div2 = int8_t(b.se(6));
        }
        if (b.flag()) own_lists = true, lists.read(b);
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_LISTS_MODIFICATION_PRESENT);
        c.log2_parallel_merge_level_minus2 = uint8_t(b.ue(4));
        flag(b.flag(), V4L2_HEVC_PPS_FLAG_SLICE_SEGMENT_HEADER_EXTENSION_PRESENT);
        if (b.flag()) need(b.u(8) == 0, "only the profile Main");
    }
    void tiles(const Sps& s) {      // the decoder reads the sizes of all tiles, also of even ones
        const int columns = c.num_tile_columns_minus1 + 1, rows = c.num_tile_rows_minus1 + 1;
        need(columns <= s.across() && rows <= s.down(), "bad tiles");
        const bool even = c.flags & V4L2_HEVC_PPS_FLAG_UNIFORM_SPACING;
        int w = s.across(), h = s.down();
        for (int i = 0; i < columns; w -= c.column_width_minus1[i] + 1, i++) if (even) c.column_width_minus1[i] = uint8_t((i + 1) * s.across() / columns - i * s.across() / columns - 1); else if (i == columns - 1) need(w > 0, "bad tiles"), c.column_width_minus1[i] = uint8_t(w - 1);
        for (int i = 0; i < rows; h -= c.row_height_minus1[i] + 1, i++) if (even) c.row_height_minus1[i] = uint8_t((i + 1) * s.down() / rows - i * s.down() / rows - 1); else if (i == rows - 1) need(h > 0, "bad tiles"), c.row_height_minus1[i] = uint8_t(h - 1);
    }
};

// The file: units of the stream (without start codes or lengths) and the time of the picture they belong to.
class File {
public:
    explicit File(const std::string& name) {
        const int fd = open(name.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat s{};
        need(fd >= 0 && !fstat(fd, &s) && S_ISREG(s.st_mode) && s.st_size > 16, "no file");
        n_ = size_t(s.st_size);
        void* const p = mmap(nullptr, n_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        need(p != MAP_FAILED, "no file");
        p_ = static_cast<const uint8_t*>(p);
        madvise(p, n_, MADV_SEQUENTIAL);
        try {
            if (!memcmp(p_ + 4, "ftyp", 4) || !memcmp(p_ + 4, "moov", 4) || !memcmp(p_ + 4, "wide", 4)) mp4();
            else { need(!p_[0] && !p_[1] && (p_[2] == 1 || (!p_[2] && p_[3] == 1)), "neither MP4 nor Annex B"); at_ = start(0); }
        } catch (...) { munmap(p, n_); throw; }
    }
    ~File() { munmap(const_cast<uint8_t*>(p_), n_); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    struct Unit { const uint8_t* p; size_t n; double time; };       // time < 0: unknown
    bool next(Unit& u) {
        if (first_ < units_.size()) { u = units_[first_++]; return true; }
        if (!length_) {
            if (at_ >= n_) return false;
            const size_t end = start(at_);
            size_t stop = end >= n_ ? n_ : end - 3;
            u = {p_ + at_, 0, -1}, at_ = end;
            while (stop && p_ + stop > u.p && !p_[stop - 1]) stop--;    // zeros between two units
            u.n = size_t(p_ + stop - u.p);
            return true;
        }
        for (;; sample_++, inside_ = 0) {
            if (sample_ >= samples_.size()) return false;
            const Sample& s = samples_[sample_];
            if (inside_ + length_ >= s.n) continue;
            size_t n = 0;
            for (size_t i = 0; i < length_; i++) n = n << 8 | p_[s.at + inside_ + i];
            inside_ += length_;
            if (n > s.n - inside_) continue;        // damaged
            u = {p_ + s.at + inside_, n, s.time}, inside_ += n;
            return true;
        }
    }
    double fps = 0;
    int matrix = 2;
    size_t largest() const { return largest_; }
    size_t lost() const { return lost_; }       // pictures in the index of an MP4 that lie behind its end
private:
    struct Sample { size_t at, n; double time; };
    struct Part { const uint8_t *p, *end; };
    size_t start(size_t at) const {     // behind the next start code
        while (at + 2 < n_) {
            const void* one = memchr(p_ + at + 2, 1, n_ - at - 2);
            if (!one) break;
            at = size_t(static_cast<const uint8_t*>(one) - p_) - 1;
            if (!p_[at] && !p_[at - 1]) return at + 2;
        }
        return n_;
    }
    static uint32_t word(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
    // Calls f(type, contents) for every box.
    template <class F> static void boxes(Part b, F&& f) {
        while (b.end - b.p >= 8) {
            uint64_t n = word(b.p);
            size_t head = 8;
            if (n == 1) { if (b.end - b.p < 16) return; n = uint64_t(word(b.p + 8)) << 32 | word(b.p + 12), head = 16; }
            if (!n) n = uint64_t(b.end - b.p);
            if (n < head || n > uint64_t(b.end - b.p)) return;
            f(std::string(reinterpret_cast<const char*>(b.p + 4), 4), Part{b.p + head, b.p + n});
            b.p += n;
        }
    }
    static Part child(Part b, const char* type) { Part r{nullptr, nullptr}; boxes(b, [&](const std::string& t, Part c) { if (!r.p && t == type) r = c; }); return r; }
    // A table: entries of `size` bytes behind a head of `head` bytes whose last word is their number.
    static Part table(Part b, size_t head, size_t size) { need(b.p && size_t(b.end - b.p) >= head && word(b.p + head - 4) <= size_t(b.end - b.p - head) / size, "bad MP4"); return {b.p + head, b.p + head + word(b.p + head - 4) * size}; }
    void mp4() {
        const Part moov = child({p_, p_ + n_}, "moov");
        need(moov.p, "MP4 without moov");
        Part track{nullptr, nullptr};
        boxes(moov, [&](const std::string& t, Part b) { if (t == "trak" && !track.p) if (const Part h = child(child(b, "mdia"), "hdlr"); h.p && h.end - h.p >= 12 && !memcmp(h.p + 8, "vide", 4)) track = b; });
        need(track.p, "MP4 without video");
        const Part head = child(track, "tkhd"), media = child(track, "mdia"), clock = child(media, "mdhd"), all = child(child(media, "minf"), "stbl"), kind = child(all, "stsd");
        need(head.p && head.end - head.p >= 84 && clock.p && clock.end - clock.p >= 24 && kind.p && kind.end - kind.p >= 16 + 78, "bad MP4");
        const uint8_t* const turn = head.p + (head.p[0] ? 52 : 40);
        need(head.end - turn >= 36 && word(turn) == 0x10000 && !word(turn + 4) && !word(turn + 12) && word(turn + 16) == 0x10000, "turned picture");
        const double scale = word(clock.p + (clock.p[0] ? 20 : 12));
        need(scale > 0, "bad MP4");
        const Part entry{kind.p + 16, std::min(kind.end, kind.p + 8 + word(kind.p + 8))};       // the first description
        need(!memcmp(kind.p + 12, "hvc1", 4) || !memcmp(kind.p + 12, "hev1", 4), "not H.265");
        need(entry.end - entry.p > 78, "bad MP4");
        const Part config = child({entry.p + 78, entry.end}, "hvcC"), colour = child({entry.p + 78, entry.end}, "colr");
        need(config.p && config.end - config.p >= 23, "MP4 without the headers of H.265");
        if (colour.p && colour.end - colour.p >= 10 && !memcmp(colour.p, "nclx", 4)) matrix = colour.p[8] << 8 | colour.p[9];
        length_ = size_t(config.p[21] & 3) + 1;
        const uint8_t* q = config.p + 23;
        for (int arrays = config.p[22]; arrays > 0 && config.end - q >= 3; arrays--) {
            int n = q[1] << 8 | q[2];
            for (q += 3; n > 0 && config.end - q >= 2; n--) {
                const size_t size = size_t(q[0] << 8 | q[1]);
                need(size_t(config.end - q) >= 2 + size, "bad MP4");
                units_.push_back({q + 2, size, -1}), q += 2 + size;
            }
        }
        // sizes, places and times of all pictures
        const Part sizes = child(all, "stsz"), wide = child(all, "co64");
        const Part places = table(wide.p ? wide : child(all, "stco"), 8, wide.p ? 8 : 4), groups = table(child(all, "stsc"), 8, 12), steps = table(child(all, "stts"), 8, 8), late = child(all, "ctts");
        need(sizes.p && sizes.end - sizes.p >= 12, "bad MP4");
        const uint32_t same = word(sizes.p + 4), count = word(sizes.p + 8);
        need(count && (same || count <= size_t(sizes.end - sizes.p - 12) / 4), "MP4 in fragments");
        need(count <= n_, "bad MP4");
        const size_t chunks = size_t(places.end - places.p) / (wide.p ? 8 : 4);
        const uint8_t* g = groups.p;
        for (size_t chunk = 0; chunk < chunks && samples_.size() < count; chunk++) {
            while (g + 12 < groups.end && word(g + 12) <= chunk + 1) g += 12;
            need(g < groups.end, "bad MP4");
            uint64_t at = wide.p ? uint64_t(word(places.p + 8 * chunk)) << 32 | word(places.p + 8 * chunk + 4) : word(places.p + 4 * chunk);
            for (uint32_t i = word(g + 4); i > 0 && samples_.size() < count; i--) {
                const size_t n = same ? same : word(sizes.p + 12 + 4 * samples_.size());
                if (at > n_ || n > n_ - at) { samples_.push_back({0, 0, 0}), at += n, lost_++; continue; }        // the file was cut
                samples_.push_back({size_t(at), n, 0}), at += n, largest_ = std::max(largest_, n);
            }
        }
        double t = 0;
        size_t i = 0;
        for (const uint8_t* s = steps.p; s < steps.end; s += 8) for (uint32_t k = word(s); k > 0 && i < samples_.size(); k--) samples_[i++].time = t, t += word(s + 4);
        if (t > 0) fps = double(i) * scale / t;
        i = 0;
        if (late.p) { const Part l = table(late, 8, 8); for (const uint8_t* s = l.p; s < l.end; s += 8) for (uint32_t k = word(s); k > 0 && i < samples_.size(); k--) samples_[i++].time += int32_t(word(s + 4)); }
        double least = 1e300;
        for (auto& s : samples_) least = std::min(least, s.time);
        for (auto& s : samples_) s.time = (s.time - least) / scale;
    }
    const uint8_t* p_;
    size_t n_, at_ = 0, length_ = 0, sample_ = 0, inside_ = 0, first_ = 0, largest_ = 0, lost_ = 0;
    std::vector<Unit> units_;
    std::vector<Sample> samples_;
};

// The device and its memory. Lives as long as anybody holds one of its pictures.
class Device {
public:
    static constexpr int kSlots = 4, kHeld = 9;     // pictures under way; those that may be in other hands: see flow.h
    struct Buffer { int fd = -1; uint8_t* p = nullptr; int users = 0; bool busy = false; };        // busy: with the decoder
    struct Slot { int request = -1; uint8_t* p = nullptr; size_t n = 0; bool busy = false; };
    std::vector<Buffer> b;
    std::vector<Slot> slots;
    size_t bytes = 0, column = 0, chroma = 0;

    Device(const Sps& s, size_t largest) {
        try { open_all(s, largest); } catch (...) { close_all(); throw; }
    }
    ~Device() { close_all(); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    int take() {        // memory for the next picture
        for (;;) {
            std::unique_lock l(m_);
            bool busy = false;
            for (size_t i = 0; i < b.size(); i++) {
                if (!b[i].users && !b[i].busy) return b[i].users = 1, int(i);
                busy |= !b[i].users;
            }
            if (busy) { l.unlock(), collect(); continue; }
            if (free_.wait_for(l, std::chrono::seconds(20)) == std::cv_status::timeout) throw std::runtime_error("too many frames of the video are held at the same time");
        }
    }
    void add(int i) { std::lock_guard l(m_); b[size_t(i)].users++; }
    void drop(int i) { { std::lock_guard l(m_); b[size_t(i)].users--; } free_.notify_all(); }
    Slot& slot() {
        Slot& s = slots[at_++ % slots.size()];
        if (s.busy) {
            wait(s.request, POLLPRI);
            v4l2_plane plane{};
            v4l2_buffer v = buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, V4L2_MEMORY_MMAP, 0, plane);
            must(fd_, VIDIOC_DQBUF, &v, "take back data"), must(s.request, MEDIA_REQUEST_IOC_REINIT, nullptr, "use a request again");
            s.busy = false;
        }
        return s;
    }
    void decode(Slot& s, size_t n, int to, uint64_t number, std::vector<v4l2_ext_control>& c) {
        v4l2_ext_controls all{};
        all.which = V4L2_CTRL_WHICH_REQUEST_VAL, all.request_fd = s.request, all.count = uint32_t(c.size()), all.controls = c.data();
        must(fd_, VIDIOC_S_EXT_CTRLS, &all, "headers");
        v4l2_plane plane{};
        v4l2_buffer v = buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, V4L2_MEMORY_DMABUF, uint32_t(to), plane);
        plane.m.fd = b[size_t(to)].fd, plane.length = uint32_t(bytes);
        must(fd_, VIDIOC_QBUF, &v, "memory for a picture");
        { std::lock_guard l(m_); b[size_t(to)].busy = true; }
        plane = {};
        v = buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, V4L2_MEMORY_MMAP, uint32_t(&s - slots.data()), plane);
        plane.bytesused = uint32_t(n), plane.length = uint32_t(s.n);
        v.flags = V4L2_BUF_FLAG_REQUEST_FD, v.request_fd = s.request;
        v.timestamp = {time_t(number / 1000000), suseconds_t(number % 1000000)};        // the name of the picture when it is a reference
        must(fd_, VIDIOC_QBUF, &v, "data"), must(s.request, MEDIA_REQUEST_IOC_QUEUE, nullptr, "start");
        s.busy = true;
    }
    void finish(int i) { while (busy(i)) collect(); }       // until this picture is there
    // Hands a use of the picture to others: it ends with the last copy of the pointer.
    static std::shared_ptr<void> hold(const std::shared_ptr<Device>& d, int i) {
        d->sync(i, DMA_BUF_SYNC_START);     // what the caches still have of the memory is old
        return {nullptr, [d, i](void*) { d->sync(i, DMA_BUF_SYNC_END), d->drop(i); }};
    }
private:
    static v4l2_buffer buffer(uint32_t type, uint32_t memory, uint32_t index, v4l2_plane& plane) {
        v4l2_buffer v{};
        v.type = type, v.memory = memory, v.index = index, v.length = 1, v.m.planes = &plane;
        return v;
    }
    bool busy(int i) { std::lock_guard l(m_); return b[size_t(i)].busy; }
    void sync(int i, uint64_t what) const { dma_buf_sync s{what | DMA_BUF_SYNC_READ}; control(b[size_t(i)].fd, DMA_BUF_IOCTL_SYNC, &s); }
    static void wait(int fd, short what) {
        pollfd p{fd, what, 0};
        int r;
        do r = poll(&p, 1, 3000); while (r < 0 && errno == EINTR);
        if (r <= 0) throw std::runtime_error("the H.265 decoder does not answer");
    }
    void collect() {        // waits for the next picture that the decoder completes
        v4l2_plane plane{};
        v4l2_buffer v = buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, V4L2_MEMORY_DMABUF, 0, plane);
        while (control(fd_, VIDIOC_DQBUF, &v)) {
            if (errno != EAGAIN) throw std::runtime_error(std::string("H.265 decoder: ") + strerror(errno));
            wait(fd_, POLLIN);
        }
        std::lock_guard l(m_);
        b[v.index].busy = false;
    }
    void open_all(const Sps& s, size_t largest) {
        // the device that takes slices of H.265, and the one for requests to it
        for (int i = 0; i < 64 && fd_ < 0; i++) {
            const int f = ::open(("/dev/video" + std::to_string(i)).c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK);
            if (f < 0) continue;
            v4l2_fmtdesc d{};
            for (d.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE; !control(f, VIDIOC_ENUM_FMT, &d); d.index++) if (d.pixelformat == V4L2_PIX_FMT_HEVC_SLICE) fd_ = f;
            v4l2_fmtdesc c{};
            bool columns = false;
            if (fd_ >= 0) for (c.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE; !control(f, VIDIOC_ENUM_FMT, &c); c.index++) columns |= c.pixelformat == v4l2_fourcc('N', 'C', '1', '2');
            if (!columns) close(f), fd_ = -1;
        }
        need(fd_ >= 0, "no H.265 decoder");
        v4l2_capability mine{};
        must(fd_, VIDIOC_QUERYCAP, &mine, "query");
        for (int i = 0; i < 16 && media_ < 0; i++) {
            const int f = ::open(("/dev/media" + std::to_string(i)).c_str(), O_RDWR | O_CLOEXEC);
            media_device_info d{};
            if (f >= 0 && !control(f, MEDIA_IOC_DEVICE_INFO, &d) && !strncmp(d.driver, reinterpret_cast<const char*>(mine.driver), 16)) media_ = f;
            else if (f >= 0) close(f);
        }
        need(media_ >= 0, "no device for requests to the H.265 decoder");

        v4l2_format f{};
        f.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
        f.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_HEVC_SLICE, f.fmt.pix_mp.width = s.c.pic_width_in_luma_samples, f.fmt.pix_mp.height = s.c.pic_height_in_luma_samples, f.fmt.pix_mp.num_planes = 1;
        // no level allows a picture of more than half its size without compression
        f.fmt.pix_mp.plane_fmt[0].sizeimage = uint32_t(std::clamp<size_t>(largest ? largest + 4096 : size_t(s.c.pic_width_in_luma_samples) * s.c.pic_height_in_luma_samples, 1 << 18, 1 << 24));
        must(fd_, VIDIOC_S_FMT, &f, "format of the data");
        v4l2_ctrl_hevc_sps sps = s.c;
        v4l2_ext_control c[3]{};
        c[0].id = V4L2_CID_STATELESS_HEVC_SPS, c[0].size = sizeof sps, c[0].ptr = &sps;
        c[1].id = V4L2_CID_STATELESS_HEVC_DECODE_MODE, c[1].value = V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED;
        c[2].id = V4L2_CID_STATELESS_HEVC_START_CODE, c[2].value = V4L2_STATELESS_HEVC_START_CODE_NONE;
        v4l2_ext_controls all{};
        all.which = V4L2_CTRL_WHICH_CUR_VAL, all.count = 3, all.controls = c;
        must(fd_, VIDIOC_S_EXT_CTRLS, &all, "size of the picture");
        f = {}, f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        f.fmt.pix_mp.pixelformat = v4l2_fourcc('N', 'C', '1', '2'), f.fmt.pix_mp.width = s.c.pic_width_in_luma_samples, f.fmt.pix_mp.height = s.c.pic_height_in_luma_samples, f.fmt.pix_mp.num_planes = 1;
        must(fd_, VIDIOC_S_FMT, &f, "format of the pictures");
        need(f.fmt.pix_mp.pixelformat == v4l2_fourcc('N', 'C', '1', '2') && f.fmt.pix_mp.num_planes == 1, "no pictures in columns");
        // of this format bytesperline is the number of rows of a column
        bytes = f.fmt.pix_mp.plane_fmt[0].sizeimage, column = size_t(f.fmt.pix_mp.plane_fmt[0].bytesperline) * 128, chroma = size_t(f.fmt.pix_mp.height) * 128;

        v4l2_requestbuffers r{};
        r.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, r.memory = V4L2_MEMORY_MMAP, r.count = kSlots;
        must(fd_, VIDIOC_REQBUFS, &r, "memory for data");
        for (uint32_t i = 0; i < r.count; i++) {
            v4l2_plane plane{};
            v4l2_buffer v = buffer(V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, V4L2_MEMORY_MMAP, i, plane);
            must(fd_, VIDIOC_QUERYBUF, &v, "memory for data");
            void* const p = mmap(nullptr, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, off_t(plane.m.mem_offset));
            need(p != MAP_FAILED, "memory for data");
            slots.push_back({-1, static_cast<uint8_t*>(p), plane.length});
            must(media_, MEDIA_IOC_REQUEST_ALLOC, &slots.back().request, "request");
        }
        r = {}, r.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, r.memory = V4L2_MEMORY_DMABUF, r.count = uint32_t(std::min(32, s.c.sps_max_dec_pic_buffering_minus1 + 1 + kSlots + kHeld));
        must(fd_, VIDIOC_REQBUFS, &r, "memory for pictures");
        // cached memory from the system: what the driver has itself is slow for the processor
        int heap = ::open("/dev/dma_heap/vidbuf_cached", O_RDWR | O_CLOEXEC);
        if (heap < 0) heap = ::open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
        need(heap >= 0, "no memory for the decoder (/dev/dma_heap)");
        b.resize(r.count);
        bool ok = true;
        for (auto& q : b) {
            dma_heap_allocation_data a{};
            a.len = bytes, a.fd_flags = O_RDWR | O_CLOEXEC;
            if (!(ok = ok && !control(heap, DMA_HEAP_IOCTL_ALLOC, &a))) break;
            q.fd = int(a.fd);
            void* const p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, q.fd, 0);       // only to read: the decoder needs it unchanged
            if (!(ok = p != MAP_FAILED)) break;
            q.p = static_cast<uint8_t*>(p);
        }
        close(heap);
        need(ok, "not enough memory for the decoder");
        for (int type : {V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE}) must(fd_, VIDIOC_STREAMON, &type, "start");
    }
    void close_all() {
        if (fd_ >= 0) for (int type : {V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE}) control(fd_, VIDIOC_STREAMOFF, &type);
        for (auto& s : slots) { munmap(s.p, s.n); if (s.request >= 0) close(s.request); }
        for (auto& q : b) { if (q.p) munmap(q.p, bytes); if (q.fd >= 0) close(q.fd); }
        if (media_ >= 0) close(media_);
        if (fd_ >= 0) close(fd_);
    }
    int fd_ = -1, media_ = -1;
    size_t at_ = 0;
    std::mutex m_;
    std::condition_variable free_;
};

class Hevc : public Source {
public:
    explicit Hevc(const std::string& name) : file_(name) {
        // the headers in front of the first picture tell whether we can do it
        while (dpb_.empty()) need(step(), "no picture");
        running_ = true;
        const Sps& s = *sps_;
        width = s.c.pic_width_in_luma_samples - s.left - s.right, height = s.c.pic_height_in_luma_samples - s.top - s.bottom;
        fps = file_.fps > 0 ? file_.fps : s.fps > 0 ? s.fps : 25;
        how = "decoder of the board";
        if (file_.lost()) how += ", the file was cut: " + std::to_string(file_.lost()) + " pictures are missing";
    }
    bool next(Frame& f) override {
        while (ready_.empty()) if (!step()) { show(0); if (ready_.empty()) return false; }
        const Out o = ready_.front();
        ready_.pop_front();
        o.device->finish(o.buffer);
        f = {};
        f.hold = Device::hold(o.device, o.buffer);
        uint8_t* const p = o.device->b[size_t(o.buffer)].p;
        const Sps& s = *o.sps;
        const int matrix = s.matrix != 2 ? s.matrix : file_.matrix, h = s.c.pic_height_in_luma_samples - s.top - s.bottom;
        f.picture = {p + s.top * 128, p + o.device->chroma + s.top / 2 * 128, s.c.pic_width_in_luma_samples - s.right, h, 128, o.device->column, matrix == 5 || matrix == 6 || matrix == 4 || (matrix != 1 && h < 720), s.full};
        f.number = shown_++, f.time = o.time >= 0 ? o.time : double(f.number) / fps;
        return true;
    }
private:
    struct Pic { int buffer, number; uint64_t name; bool waits; double time; bool reference = true, distant = false; };     // waits: for its turn to be shown
    struct Out { std::shared_ptr<Device> device; int buffer; std::shared_ptr<Sps> sps; double time; };
    using Slice = v4l2_ctrl_hevc_slice_params;
    struct Far { int number; bool used, whole; };        // a long-term reference; not whole: only the low bits of its number

    // Reads on until a picture is on its way to the decoder. False at the end of the file.
    bool step() {
        for (;;) {
            File::Unit u;
            if (again_) u = *again_, again_.reset();
            else if (!file_.next(u)) { const bool any = !slices_.empty(); submit(); return any; }
            if (u.n < 3 || (u.p[0] & 1) || u.p[1] >> 3) continue;       // other layers
            const int type = u.p[0] >> 1 & 63;
            const bool slice = type < 10 || (type > 15 && type < 22), begins = slice ? u.p[2] >> 7 : type >= 32 && type != 38 && type != 40;
            if (begins && !slices_.empty()) { again_ = u, submit(); return true; }
            try { unit(u, type, slice); } catch (const Unusable&) { if (!running_) throw; }     // later on it is damage: go on with the next one
        }
    }
    void unit(const File::Unit& u, int type, bool slice) {
        if (slice) this->slice(u, type);
        else if (type == 33) {
            std::vector<uint8_t> text(u.p, u.p + u.n);
            auto s = std::make_shared<Sps>(Bits(u.p, u.n));
            auto& known = known_sps_[s->c.seq_parameter_set_id];
            if (known && known->text == text) return;       // only repeated: the pictures so far stay valid
            need(s->left == 0, "cut off at the left"), s->text = std::move(text), known = s;
        } else if (type == 34) { Pps p(Bits(u.p, u.n)); known_pps_.insert_or_assign(p.c.pic_parameter_set_id, p); }
        else if (type == 36 || type == 37) fresh_ = true;
    }

    // Moves pictures to the exit, in the order of display, until at most so many wait.
    void show(int most) {
        for (;;) {
            Pic* least = nullptr;
            int n = 0;
            for (auto& p : dpb_) if (p.waits) { n++; if (!least || p.number < least->number) least = &p; }
            if (n <= most) return;
            least->waits = false, device_->add(least->buffer), ready_.push_back({device_, least->buffer, sps_, least->time});
        }
    }
    void forget() { std::erase_if(dpb_, [&](const Pic& p) { if (p.reference || p.waits) return false; device_->drop(p.buffer); return true; }); }

    void slice(const File::Unit& u, int type) {
        Bits b(u.p, u.n);
        b.skip(16);
        const bool first = b.flag(), key = type >= 16;
        if (key) b.skip(1);
        const uint32_t id = b.ue(63);
        if (first) skipping_ = !begin(type, id);
        if (skipping_ || (!first && slices_.empty())) return;
        const Sps& s = *sps_;
        const Pps& p = *pps_;
        auto has = [&](uint64_t f) { return (p.c.flags & f) != 0; };
        auto with = [&](uint64_t f) { return (s.c.flags & f) != 0; };
        Slice h{};
        bool dependent = false;
        uint32_t address = 0;
        if (!first) dependent = has(V4L2_HEVC_PPS_FLAG_DEPENDENT_SLICE_SEGMENT_ENABLED) && b.flag(), address = b.u(bits_for(uint32_t(s.across() * s.down())));
        need(address < uint32_t(s.across() * s.down()), "bad slice");
        if (dependent) h = slices_.back(), h.flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_DEPENDENT_SLICE_SEGMENT;
        else {
            b.skip(p.c.num_extra_slice_header_bits);
            h.nal_unit_type = uint8_t(type), h.nuh_temporal_id_plus1 = uint8_t(u.p[1] & 7);
            h.slice_type = uint8_t(b.ue(2));
            const bool shown = !has(V4L2_HEVC_PPS_FLAG_OUTPUT_FLAG_PRESENT) || b.flag();
            References near;
            std::vector<Far> far;
            bool motion = false;
            const int low_bits = s.c.log2_max_pic_order_cnt_lsb_minus4 + 4;
            int low = 0;
            if (type != 19 && type != 20) {
                low = int(b.u(low_bits));
                if (!b.flag()) { const size_t at = b.at(); near = References::read(b, s.sets, s.sets.size(), true), h.short_term_ref_pic_set_size = uint16_t(b.at() - at); }
                else { need(!s.sets.empty(), "bad slice"); const size_t i = s.sets.size() > 1 ? b.u(bits_for(uint32_t(s.sets.size()))) : 0; need(i < s.sets.size(), "bad slice"), near = s.sets[i]; }
                if (with(V4L2_HEVC_SPS_FLAG_LONG_TERM_REF_PICS_PRESENT)) {
                    const size_t at = b.at(), listed = s.distant.empty() ? 0 : b.ue(uint32_t(s.distant.size())), own = b.ue(16);
                    uint32_t cycles = 0;
                    for (size_t i = 0; i < listed + own; i++) {
                        std::pair<uint32_t, bool> v;
                        if (i < listed) { const size_t k = s.distant.size() > 1 ? b.u(bits_for(uint32_t(s.distant.size()))) : 0; need(k < s.distant.size(), "bad slice"), v = s.distant[k]; }
                        else v.first = b.u(low_bits), v.second = b.flag();
                        const bool whole = b.flag();
                        if (i == 0 || i == listed) cycles = 0;
                        if (whole) cycles += b.ue(1 << 20);
                        if (first) far.push_back({int(v.first), v.second, whole});
                        if (first && whole) far.back().number += order(low) - low - (int(cycles) << low_bits);
                    }
                    h.long_term_ref_pic_set_size = uint16_t(b.at() - at);
                }
                motion = with(V4L2_HEVC_SPS_FLAG_SPS_TEMPORAL_MVP_ENABLED) && b.flag();
            }
            if (first && (skipping_ = !references(type, h.nuh_temporal_id_plus1, low, near, far, shown, u.time))) return;
            auto on = [&](bool v, uint64_t f) { if (v) h.flags |= f; return v; };
            on(motion, V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_TEMPORAL_MVP_ENABLED);
            bool smooth = false;
            if (with(V4L2_HEVC_SPS_FLAG_SAMPLE_ADAPTIVE_OFFSET)) smooth |= on(b.flag(), V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_SAO_LUMA), smooth |= on(b.flag(), V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_SAO_CHROMA);
            h.slice_pic_order_cnt = dpb_.back().number;
            on(true, V4L2_HEVC_SLICE_PARAMS_FLAG_COLLOCATED_FROM_L0);
            if (h.slice_type != V4L2_HEVC_SLICE_TYPE_I) {
                const bool both = h.slice_type == V4L2_HEVC_SLICE_TYPE_B;
                int n[2] = {p.c.num_ref_idx_l0_default_active_minus1 + 1, both ? p.c.num_ref_idx_l1_default_active_minus1 + 1 : 0};
                if (b.flag()) { n[0] = int(b.ue(14)) + 1; if (both) n[1] = int(b.ue(14)) + 1; }
                h.num_ref_idx_l0_active_minus1 = uint8_t(n[0] - 1), h.num_ref_idx_l1_active_minus1 = uint8_t(both ? n[1] - 1 : 0);
                const uint32_t total = uint32_t(before_.size() + after_.size() + far_.size());
                need(total, "picture without references");
                for (int l = 0; l < 1 + both; l++) {
                    std::vector<uint8_t> all;
                    while (int(all.size()) < std::max(n[l], int(total))) for (auto* q : {l ? &after_ : &before_, l ? &before_ : &after_, &far_}) all.insert(all.end(), q->begin(), q->end());
                    const bool chosen = has(V4L2_HEVC_PPS_FLAG_LISTS_MODIFICATION_PRESENT) && total > 1 && b.flag();
                    uint8_t* const to = l ? h.ref_idx_l1 : h.ref_idx_l0;
                    for (int i = 0; i < n[l]; i++) { const uint32_t k = chosen ? b.u(bits_for(total)) : uint32_t(i); need(k < all.size(), "bad slice"), to[i] = all[k]; }
                }
                if (both) on(b.flag(), V4L2_HEVC_SLICE_PARAMS_FLAG_MVD_L1_ZERO);
                if (has(V4L2_HEVC_PPS_FLAG_CABAC_INIT_PRESENT)) on(b.flag(), V4L2_HEVC_SLICE_PARAMS_FLAG_CABAC_INIT);
                if (motion) {
                    const bool from0 = !both || b.flag();
                    if (!from0) h.flags &= ~uint64_t(V4L2_HEVC_SLICE_PARAMS_FLAG_COLLOCATED_FROM_L0);
                    if (n[from0 ? 0 : 1] > 1) h.collocated_ref_idx = uint8_t(b.ue(uint32_t(n[from0 ? 0 : 1]) - 1));
                }
                if (has(both ? V4L2_HEVC_PPS_FLAG_WEIGHTED_BIPRED : V4L2_HEVC_PPS_FLAG_WEIGHTED_PRED)) weights(b, h.pred_weight_table, n);
                h.five_minus_max_num_merge_cand = uint8_t(b.ue(4));
            }
            h.slice_qp_delta = int8_t(b.se(77));
            if (has(V4L2_HEVC_PPS_FLAG_PPS_SLICE_CHROMA_QP_OFFSETS_PRESENT)) h.slice_cb_qp_offset = int8_t(b.se(12)), h.slice_cr_qp_offset = int8_t(b.se(12));
            bool sharp = has(V4L2_HEVC_PPS_FLAG_PPS_DISABLE_DEBLOCKING_FILTER);
            h.slice_beta_offset_div2 = p.c.pps_beta_offset_div2, h.slice_tc_offset_div2 = p.c.pps_tc_offset_div2;
            if (has(V4L2_HEVC_PPS_FLAG_DEBLOCKING_FILTER_OVERRIDE_ENABLED) && b.flag()) { sharp = b.flag(); if (!sharp) h.slice_beta_offset_div2 = int8_t(b.se(6)), h.slice_tc_offset_div2 = int8_t(b.se(6)); }
            on(sharp, V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_DEBLOCKING_FILTER_DISABLED);
            bool across = has(V4L2_HEVC_PPS_FLAG_PPS_LOOP_FILTER_ACROSS_SLICES_ENABLED);
            if (across && (smooth || !sharp)) across = b.flag();
            on(across, V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_LOOP_FILTER_ACROSS_SLICES_ENABLED);
        }
        h.num_entry_point_offsets = 0;
        if (has(V4L2_HEVC_PPS_FLAG_TILES_ENABLED) || has(V4L2_HEVC_PPS_FLAG_ENTROPY_CODING_SYNC_ENABLED))
            if (const uint32_t n = b.ue(65535)) h.num_entry_point_offsets = n, b.skip(size_t(b.ue(31) + 1) * n);
        if (has(V4L2_HEVC_PPS_FLAG_SLICE_SEGMENT_HEADER_EXTENSION_PRESENT)) b.skip(size_t(b.ue(256)) * 8);
        need(b.flag(), "bad slice");
        h.slice_segment_addr = address;
        // both positions count from the start of the memory with the data of all slices
        need(b.raw() < u.n, "slice without data");
        need(used_ + u.n <= slot_->n, "picture larger than expected");
        memcpy(slot_->p + used_, u.p, u.n);
        h.data_byte_offset = uint32_t(used_ + b.raw()), used_ += u.n, h.bit_size = uint32_t(used_ * 8);
        slices_.push_back(h);
    }

    static void weights(Bits& b, v4l2_hevc_pred_weight_table& w, const int (&n)[2]) {
        const int luma = int(b.ue(7)), chroma = luma + b.se(7);
        need(chroma >= 0 && chroma <= 7, "bad weights");
        w.luma_log2_weight_denom = uint8_t(luma), w.delta_chroma_log2_weight_denom = int8_t(chroma - luma);
        for (int l = 0; l < 2; l++) {
            bool y[16], c[16];
            for (int i = 0; i < n[l]; i++) y[i] = b.flag();
            for (int i = 0; i < n[l]; i++) c[i] = b.flag();
            for (int i = 0; i < n[l]; i++) {
                if (y[i]) (l ? w.delta_luma_weight_l1 : w.delta_luma_weight_l0)[i] = int8_t(b.se(128)), (l ? w.luma_offset_l1 : w.luma_offset_l0)[i] = int8_t(b.se(128));
                if (c[i]) for (int j = 0; j < 2; j++) {
                    const int d = b.se(128), o = b.se(512);
                    (l ? w.delta_chroma_weight_l1 : w.delta_chroma_weight_l0)[i][j] = int8_t(d);
                    (l ? w.chroma_offset_l1 : w.chroma_offset_l0)[i][j] = int8_t(std::clamp(128 + o - ((128 * ((1 << chroma) + d)) >> chroma), -128, 127));
                }
            }
        }
    }

    // A new picture: its headers, and the device if the size has changed. False: leave the picture out.
    bool begin(int type, uint32_t id) {
        const auto q = known_pps_.find(int(id));
        if (q == known_pps_.end()) return false;
        const auto s = known_sps_.find(q->second.sps);
        if (s == known_sps_.end()) return false;
        const bool key = type >= 16;
        if (!sps_ && !key) return false;        // nothing to start from
        restart_ = key && (type < 21 || fresh_);
        if (key) no_leading_ = restart_;
        if ((type == 8 || type == 9) && no_leading_) return false;      // refers to pictures before the one we started from
        if (s->second != sps_) {
            need(!sps_ || key, "new size without a key picture");
            for (auto& p : dpb_) p.reference = false;
            show(0), forget();
            const bool same = sps_ && !memcmp(&sps_->c, &s->second->c, sizeof sps_->c);
            sps_ = s->second;
            if (!same) try { device_ = std::make_shared<Device>(*sps_, file_.largest()); } catch (const Unusable& e) { throw std::runtime_error(e.what()); }
        }
        pps_ = q->second, pps_->tiles(*sps_);
        return true;
    }
    int order(int low) const {      // the number of the picture in the order of display (8.3.1)
        if (restart_) return low;
        const int m = 1 << (sps_->c.log2_max_pic_order_cnt_lsb_minus4 + 4), last = last_ & (m - 1), high = last_ - last;
        return low + (low < last && last - low >= m / 2 ? high + m : low > last && low - last > m / 2 ? high - m : high);
    }
    // Which pictures stay (8.3.2), what is shown now, and memory for the new one. False: leave it out.
    bool references(int type, int layer, int low, const References& near, const std::vector<Far>& far, bool shown, double time) {
        const int number = order(low), mask = (1 << (sps_->c.log2_max_pic_order_cnt_lsb_minus4 + 4)) - 1;
        if (layer == 1 && (type >= 16 || (type % 2 && type < 6))) last_ = number;      // the others may be missing without harm
        if (restart_) for (auto& p : dpb_) p.reference = false;
        std::vector<Pic*> keep, lists[3];       // used by this picture: before, after, far
        bool missing = false;
        auto want = [&](bool used, int list, auto&& is) {
            Pic* p = nullptr;
            for (auto& q : dpb_) if (q.reference && is(q)) p = &q;
            if (!p && !used) return;
            if (!p) for (auto& q : dpb_) if (q.reference && (!p || std::abs(q.number - number) < std::abs(p->number - number))) p = &q;     // lost: the nearest one is better than none
            if (!p) { missing = true; return; }
            keep.push_back(p);
            if (used) lists[list].push_back(p);
        };
        if (type != 19 && type != 20) {
            for (auto& f : far) want(f.used, 2, [&](Pic& p) { return (f.whole ? p.number : p.number & mask) == f.number && (p.distant = true); });
            for (int i = 0; i < near.before + near.after; i++) want(near.v[i].used, i < near.before ? 0 : 1, [&](const Pic& p) { return !p.distant && p.number == number + near.v[i].d; });
        }
        if (missing) return false;
        for (auto& p : dpb_) p.reference = std::find(keep.begin(), keep.end(), &p) != keep.end();
        // the decoder wants the list of all references, also those that only later pictures use
        entries_ = {};
        std::vector<uint8_t> index(dpb_.size());
        for (size_t i = 0; i < dpb_.size(); i++) if (const Pic& p = dpb_[i]; p.reference) {
            need(entries_.num_active_dpb_entries < 16, "too many reference pictures");
            auto& e = entries_.dpb[index[i] = entries_.num_active_dpb_entries++];
            e.timestamp = p.name * 1000, e.pic_order_cnt_val = p.number, e.flags = p.distant ? V4L2_HEVC_DPB_ENTRY_LONG_TERM_REFERENCE : 0;
        }
        auto fill = [&](std::vector<uint8_t>& to, const std::vector<Pic*>& from, uint8_t& n, uint8_t* all) {
            need(from.size() <= 16, "too many reference pictures");
            to.clear();
            for (Pic* p : from) all[to.size()] = index[size_t(p - dpb_.data())], to.push_back(index[size_t(p - dpb_.data())]);
            n = uint8_t(to.size());
        };
        fill(before_, lists[0], entries_.num_poc_st_curr_before, entries_.poc_st_curr_before);
        fill(after_, lists[1], entries_.num_poc_st_curr_after, entries_.poc_st_curr_after);
        fill(far_, lists[2], entries_.num_poc_lt_curr, entries_.poc_lt_curr);
        entries_.pic_order_cnt_val = number;
        if (type >= 16) entries_.flags |= V4L2_HEVC_DECODE_PARAM_FLAG_IRAP_PIC;
        if (type == 19 || type == 20) entries_.flags |= V4L2_HEVC_DECODE_PARAM_FLAG_IDR_PIC;
        if (restart_) show(0);      // numbers start again
        forget();
        fresh_ = false;
        slot_ = &device_->slot(), used_ = 0;
        dpb_.push_back({device_->take(), number, ++names_, shown, time});
        return true;
    }
    void submit() {
        if (slices_.empty()) return;
        Pps& p = *pps_;
        entries_.short_term_ref_pic_set_size = slices_[0].short_term_ref_pic_set_size, entries_.long_term_ref_pic_set_size = slices_[0].long_term_ref_pic_set_size;
        auto lists = (p.own_lists ? p.lists : sps_->lists).raster();
        std::vector<v4l2_ext_control> c;
        auto add = [&](uint32_t id, void* v, size_t n) { v4l2_ext_control q{}; q.id = id, q.size = uint32_t(n), q.ptr = v, c.push_back(q); };
        add(V4L2_CID_STATELESS_HEVC_SPS, &sps_->c, sizeof sps_->c), add(V4L2_CID_STATELESS_HEVC_PPS, &p.c, sizeof p.c);
        add(V4L2_CID_STATELESS_HEVC_DECODE_PARAMS, &entries_, sizeof entries_), add(V4L2_CID_STATELESS_HEVC_SLICE_PARAMS, slices_.data(), slices_.size() * sizeof(Slice));
        if (sps_->c.flags & V4L2_HEVC_SPS_FLAG_SCALING_LIST_ENABLED) add(V4L2_CID_STATELESS_HEVC_SCALING_MATRIX, &lists, sizeof lists);
        const Pic now = dpb_.back();
        device_->decode(*slot_, used_, now.buffer, now.name, c);
        slices_.clear();
        show(sps_->reorder);
    }

    File file_;
    std::map<int, std::shared_ptr<Sps>> known_sps_;
    std::map<int, Pps> known_pps_;
    std::shared_ptr<Sps> sps_;                  // of this picture
    std::optional<Pps> pps_;
    std::shared_ptr<Device> device_;
    std::vector<Pic> dpb_;                      // references and pictures that wait to be shown; the newest is the last
    std::deque<Out> ready_;
    std::optional<File::Unit> again_;           // read already, belongs to the next picture
    std::vector<Slice> slices_;
    v4l2_ctrl_hevc_decode_params entries_{};
    std::vector<uint8_t> before_, after_, far_; // references of this picture, places in entries_
    Device::Slot* slot_ = nullptr;
    size_t used_ = 0;                           // bytes in it
    bool fresh_ = true, restart_ = false, no_leading_ = false, skipping_ = true, running_ = false;    // the next key picture starts a new sequence; this one does; ...
    int last_ = 0;
    uint64_t names_ = 0;
    int64_t shown_ = 0;
};
}  // namespace

std::unique_ptr<Source> open_hevc(const std::string& name, bool must) {
    try { return std::make_unique<Hevc>(name); }
    catch (const std::exception& e) { if (must) throw std::runtime_error(name + ": " + e.what()); }
    return nullptr;
}
}  // namespace rpy
#else
#warning "kernel headers older than 6.0: H.265 goes through ffmpeg and costs 50 times the processor time"
namespace rpy {
std::unique_ptr<Source> open_hevc(const std::string&, bool must) {
    if (must) throw std::runtime_error("built without the decoder of the board: the kernel headers are older than 6.0");
    return nullptr;
}
}  // namespace rpy
#endif
