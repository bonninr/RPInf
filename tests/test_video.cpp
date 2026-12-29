// Frames from the decoder of the board against those of ffmpeg, byte by byte; a camera that is only pretended; files with single
// pictures; programs that fail. test_video [-d] [videos...]: without videos only what needs no file and no device; -d: read damaged
// copies of the videos (H.265), without the decoder.
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <stdexcept>

#include <linux/media.h>
#include <linux/videodev2.h>
#include <poll.h>

#include "video.h"
using namespace rpy;

static int bad = 0;
static bool expect(bool ok, const std::string& what) { bad += !ok, printf("%-90s %s\n", what.c_str(), ok ? "PASS" : "FAIL"), fflush(stdout); return ok; }

// The camera: a file in memory stands for the device, and ioctl(), which this program defines itself, plays the driver.
static struct {
    int file = -1, frames = 0, w = 64, h = 48, streaming = 0, damaged = 2;
    uint32_t format = 0, only = V4L2_PIX_FMT_YUYV;
    std::deque<int> queued;
    size_t line() const { return size_t(w) * (format == V4L2_PIX_FMT_YUYV ? 2 : 1) + 32; }
    size_t bytes() const { return line() * size_t(h) * (format == V4L2_PIX_FMT_YUYV ? 2 : 3) / 2; }
    size_t room() const { return (bytes() + 65535) / 65536 * 65536; }
} camera;
static uint8_t sample(int frame, size_t i) { return uint8_t(i * 7 + size_t(frame) * 13); }
static int pretend(unsigned long request, void* arg) {
    auto& c = camera;
    auto fail = [](int e) { errno = e; return -1; };
    switch (request) {
    case VIDIOC_QUERYCAP: static_cast<v4l2_capability*>(arg)->capabilities = V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING; return 0;
    case VIDIOC_S_FMT: {
        auto& f = static_cast<v4l2_format*>(arg)->fmt.pix;
        f.pixelformat = c.only, f.width = uint32_t(c.w), f.height = uint32_t(c.h), c.format = c.only, f.bytesperline = uint32_t(c.line()), f.sizeimage = uint32_t(c.bytes());
        f.colorspace = V4L2_COLORSPACE_SRGB, f.ycbcr_enc = V4L2_YCBCR_ENC_601, f.quantization = V4L2_QUANTIZATION_DEFAULT;
        return 0;
    }
    case VIDIOC_S_PARM: static_cast<v4l2_streamparm*>(arg)->parm.capture.timeperframe = {1, 25}; return 0;
    case VIDIOC_REQBUFS: static_cast<v4l2_requestbuffers*>(arg)->count = 4; return ftruncate(c.file, off_t(4 * c.room()));
    case VIDIOC_QUERYBUF: { auto* b = static_cast<v4l2_buffer*>(arg); b->length = uint32_t(c.bytes()), b->m.offset = b->index * uint32_t(c.room()); return 0; }
    case VIDIOC_QBUF: c.queued.push_back(int(static_cast<v4l2_buffer*>(arg)->index)); return 0;
    case VIDIOC_STREAMON: c.streaming = 1; return 0;
    case VIDIOC_STREAMOFF: c.streaming = 0; return 0;
    case VIDIOC_DQBUF: {
        auto* b = static_cast<v4l2_buffer*>(arg);
        if (!c.streaming) return fail(EINVAL);
        if (c.frames == 20) return fail(ENODEV);        // unplugged
        static bool wait = false;
        if ((wait = !wait) || c.queued.empty()) return fail(EAGAIN);
        b->index = uint32_t(c.queued.front()), c.queued.pop_front();
        std::vector<uint8_t> v(c.bytes());
        for (size_t i = 0; i < v.size(); i++) v[i] = sample(c.frames, i);
        if (pwrite(c.file, v.data(), v.size(), off_t(b->index * c.room())) != ssize_t(v.size())) return fail(EIO);
        b->bytesused = uint32_t(c.bytes()), b->flags = c.frames == c.damaged ? V4L2_BUF_FLAG_ERROR : 0, b->sequence = uint32_t(100 + c.frames), b->timestamp = {50, c.frames * 40000};
        c.frames++;
        return 0;
    }
    }
    return fail(ENOTTY);
}
// The decoder for damaged files: everything that would reach the driver ends here, and has to be something it can work with.
static struct { bool on = false; std::deque<uint32_t> queued; int pictures = 0, wrong = 0; } decoder;
static int pretend_decoder(unsigned long request, void* arg) {
    auto& d = decoder;
    if (request == VIDIOC_QBUF || request == VIDIOC_DQBUF) {
        auto* b = static_cast<v4l2_buffer*>(arg);
        if (b->type != V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) return 0;
        if (request == VIDIOC_QBUF) { d.wrong += std::find(d.queued.begin(), d.queued.end(), b->index) != d.queued.end(), d.queued.push_back(b->index), d.pictures++; return 0; }
        if (d.queued.empty()) return errno = EAGAIN, -1;
        b->index = d.queued.front(), d.queued.pop_front();
    } else if (request == VIDIOC_STREAMOFF) d.queued.clear();
    else if (request == VIDIOC_S_EXT_CTRLS) {
        const auto* all = static_cast<v4l2_ext_controls*>(arg);
        const v4l2_ctrl_hevc_decode_params* p = nullptr;
        for (uint32_t i = 0; i < all->count; i++) if (all->controls[i].id == V4L2_CID_STATELESS_HEVC_DECODE_PARAMS) p = static_cast<v4l2_ctrl_hevc_decode_params*>(all->controls[i].ptr);
        for (uint32_t i = 0; i < all->count; i++) if (const auto& c = all->controls[i]; p && c.id == V4L2_CID_STATELESS_HEVC_SLICE_PARAMS)
            for (auto* s = static_cast<v4l2_ctrl_hevc_slice_params*>(c.ptr); s < static_cast<v4l2_ctrl_hevc_slice_params*>(c.ptr) + c.size / sizeof *s; s++) {
                d.wrong += s->data_byte_offset * 8 >= s->bit_size || s->num_ref_idx_l0_active_minus1 > 15 || s->num_ref_idx_l1_active_minus1 > 15;
                for (int k = 0; s->slice_type != 2 && k <= s->num_ref_idx_l0_active_minus1; k++) d.wrong += s->ref_idx_l0[k] >= p->num_active_dpb_entries;
                for (int k = 0; s->slice_type == 0 && k <= s->num_ref_idx_l1_active_minus1; k++) d.wrong += s->ref_idx_l1[k] >= p->num_active_dpb_entries;
            }
    }
    return 0;
}
extern "C" int poll(pollfd* p, nfds_t n, int ms) {
    if (decoder.on) return p->revents = POLLIN | POLLPRI, 1;
    const timespec t{ms / 1000, ms % 1000 * 1000000L};
    return ppoll(p, n, ms < 0 ? nullptr : &t, nullptr);
}
extern "C" int ioctl(int fd, unsigned long request, ...) noexcept {
    va_list a;
    va_start(a, request);
    void* const arg = va_arg(a, void*);
    va_end(a);
    char here[64], there[64] = {};
    snprintf(here, sizeof here, "/proc/self/fd/%d", fd);
    if (camera.file >= 0 && readlink(here, there, sizeof there - 1) > 0 && strstr(there, "pretended")) return pretend(request, arg);
    for (const unsigned long r : {VIDIOC_QBUF, VIDIOC_DQBUF, VIDIOC_STREAMON, VIDIOC_STREAMOFF, VIDIOC_S_EXT_CTRLS, ulong(MEDIA_REQUEST_IOC_QUEUE), ulong(MEDIA_REQUEST_IOC_REINIT)}) if (decoder.on && request == r) return pretend_decoder(request, arg);
    return int(syscall(SYS_ioctl, fd, request, arg));
}

static void cameras() {
    for (const uint32_t format : {V4L2_PIX_FMT_YUYV, V4L2_PIX_FMT_NV12}) {
        camera = {}, camera.only = format;
        camera.file = memfd_create("pretended", 0);
        const std::string name = "/proc/self/fd/" + std::to_string(camera.file);
        std::vector<Frame> held;
        bool same = true, gone = false;
        int n = 0;
        {
            Camera c(name, 64, 48, 25);
            same = c.live && c.fps == 25 && c.width == 64;
            Frame f;
            try {
                for (; c.next(f); n++) {
                    const int real = n < 2 ? n : n + 1;     // the damaged one is left out
                    same &= f.number == real && std::fabs(f.time - real * .04) < 1e-6 && f.picture.bt601 && !f.picture.full && (f.picture.kind == Picture::YUYV) == (format == V4L2_PIX_FMT_YUYV);
                    for (int y = 0; y < 48; y++) for (int x = 0; x < f.picture.wide(); x++) same &= *(f.picture.y + size_t(y) * f.picture.line + x) == sample(real, size_t(y) * camera.line() + size_t(x));
                    if (f.picture.uv) same &= f.picture.uv[5] == sample(real, 48 * camera.line() + 5);
                    held.push_back(f);
                    if (held.size() > 2) held.erase(held.begin());
                }
            } catch (const std::runtime_error&) { gone = true; }
        }
        const bool lives = camera.streaming;        // frames outlive the camera
        const uint8_t last = held.back().picture.y[9];
        held.clear();
        expect(same && gone && n == 19 && lives && last == sample(19, 9) && !camera.streaming, std::string("pretended USB camera, ") + (format == V4L2_PIX_FMT_YUYV ? "YUYV" : "NV12"));
        close(camera.file), camera.file = -1;
    }
}

static void pictures() {
    char folder[] = "/tmp/test_video.XXXXXX";
    if (!mkdtemp(folder)) return;
    const std::string at = folder;
    const int w = 37, h = 23;
    std::vector<uint8_t> v(size_t(w) * h * 3);
    for (size_t i = 0; i < v.size(); i++) v[i] = uint8_t(i / 3 * 5 + i % 3 * 60);
    Picture p{v.data(), nullptr, w, h, size_t(w) * 3, 0, false, true, Picture::RGB};
    bool same = true;
    for (const char* kind : {"ppm", "bmp", "png"}) {
        const std::string name = at + "/a." + kind;
        Writer out(name, p, 1);
        out.put(p), out.finish();
        const Frame f = Still(name).get();
        same &= f.picture.w == w && f.picture.h == h;
        for (int y = 0; same && y < h; y++) for (int x = 0; x < w; x++) for (int c = 0; c < 3; c++) same &= f.picture.y[size_t(y) * f.picture.line + size_t(3 * x + (f.picture.kind == Picture::BGR ? 2 - c : c))] == v[size_t(y * w + x) * 3 + size_t(c)];
        remove(name.c_str());
    }
    expect(same, "PPM, BMP and PNG written and read again");
    // a video of planes, as rpicam-vid gives them, through a program that takes its place
    const std::string program = at + "/rpicam-vid";
    if (FILE* f = fopen(program.c_str(), "wb")) fputs("#!/bin/sh\nexec ffmpeg -nostdin -v error -f lavfi -i testsrc2=size=128x96:rate=10 -frames:v 5 -pix_fmt yuv420p -f rawvideo -\n", f), fclose(f);
    chmod(program.c_str(), 0755);
    const std::string path = getenv("PATH");
    setenv("PATH", (at + ":" + path).c_str(), 1);
    try {
        Camera c("pi", 128, 96, 10);
        Frame f;
        int n = 0;
        while (c.next(f)) n++;
        expect(n == 5 && c.live && f.picture.kind == Picture::I420 && f.picture.bt601, "a program in place of rpicam-vid");
    } catch (const std::exception& e) { expect(false, e.what()); }
    setenv("PATH", path.c_str(), 1);
    remove(program.c_str()), rmdir(folder);
    auto fails = [](auto&& f) { try { f(); } catch (const std::exception& e) { printf("  as expected: %s\n", e.what()); return true; } return false; };
    expect(fails([] { Video v("/nowhere.mp4"); }) && fails([] { Still("/nowhere.jpg").get(); }) && fails([] { Still("/nowhere.ppm").get(); }) && fails([] { Camera c("/dev/null", 640, 480); }) && fails([] { Program p({"/no/such/program"}, Program::READ); })
           && fails([&] { Writer w("/nowhere/a.mp4", p, 30); for (int i = 0; i < 1000; i++) w.put(p); w.finish(); }), "errors are exceptions");
}

static void compare(const std::string& name) {
    try {
        std::unique_ptr<Video> own;
        try { own = std::make_unique<Video>(name, Video::OWN); } catch (const std::exception& e) { printf("%s\n  goes to ffmpeg\n", e.what()); return; }
        Video other(name, Video::FFMPEG_SOFTWARE);
        Frame a, b;
        int n = 0, wrong = 0, first = -1;
        double ms = 0, late = 0;
        std::vector<uint8_t> x, y, z;
        bool sizes = own->width == other.width && own->height == other.height, more = false;
        for (;; n++) {
            const auto t = std::chrono::steady_clock::now();
            const bool m = own->next(a);
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            const bool o = other.next(b);
            if (m != o) more = true;
            if (!m || !o) break;
            if (a.picture.w != own->width) {     // ffmpeg has one size for the whole pipe: from here on only count
                printf("  another size from frame %d on: not compared\n", n);
                for (n++; own->next(a); n++) {}
                break;
            }
            sizes &= a.picture.w == b.picture.w && a.picture.h == b.picture.h && a.picture.bt601 == b.picture.bt601 && a.picture.full == b.picture.full;
            if (!sizes) break;
            late = std::max(late, std::fabs(a.time - b.time));
            x.resize(a.picture.bytes()), y.resize(x.size()), z.resize(x.size());
            a.picture.copy(x.data()), b.picture.copy(y.data());
            const size_t luma = size_t(a.picture.w) * size_t(a.picture.h);
            memcpy(z.data(), y.data(), luma);
            for (size_t i = 0; i < luma / 4; i++) z[luma + 2 * i] = y[luma + i], z[luma + 2 * i + 1] = y[luma + luma / 4 + i];
            if (x != z) { if (!wrong++) first = n; }
        }
        char text[200];
        snprintf(text, sizeof text, "%s: %d frames, %d differ (first %d), %s%stimes differ by %.4f s, %.2f ms each", name.substr(name.rfind('/') + 1).c_str(), n, wrong, first, sizes ? "" : "SIZES OR COLOURS DIFFER, ", more ? "NUMBER DIFFERS, " : "", late, ms / std::max(1, n));
        expect(n && !wrong && sizes && !more, text);
    } catch (const std::exception& e) { expect(false, name + ": " + e.what()); }
}

// Files with wrong bytes: either an error or pictures, and nothing that the driver could not take.
static void damaged(const std::string& name) {
    std::vector<uint8_t> v;
    if (FILE* f = fopen(name.c_str(), "rb")) { uint8_t b[65536]; for (size_t n; (n = fread(b, 1, sizeof b, f));) v.insert(v.end(), b, b + n); fclose(f); }
    const std::string at = "/dev/shm/test_video." + std::to_string(getpid());
    uint32_t random = 1;
    auto next = [&](size_t n) { random = random * 1664525 + 1013904223; return size_t(random >> 8) % n; };
    decoder = {}, decoder.on = true;
    int refused = 0, failed = 0;
    const int tries = 400;
    for (int i = 0; i < tries && v.size() > 5000; i++) {
        auto w = v;
        const size_t from = i % 2 ? 0 : next(w.size() - 4000);       // the heads at both ends of the file more often
        for (size_t k = 0, n = 1 + next(12); k < n; k++) w[(i % 4 == 1 ? w.size() - 4000 : from) + next(4000)] = uint8_t(next(256));
        if (i % 10 == 0) w.resize(1000 + next(w.size() - 1000));
        if (FILE* f = fopen(at.c_str(), "wb")) fwrite(w.data(), 1, w.size(), f), fclose(f);
        std::unique_ptr<Video> s;
        try { s = std::make_unique<Video>(at, Video::OWN); } catch (const std::exception&) { refused++; continue; }
        try { Frame f; for (int n = 0; n < 1000 && s->next(f); n++) { volatile uint8_t last = f.picture.y[127]; (void)last; } } catch (const std::exception&) { failed++; }
    }
    decoder.on = false, remove(at.c_str());
    char text[200];
    snprintf(text, sizeof text, "%s damaged %d times: %d refused, %d with an error later, %d pictures, %d bad", name.substr(name.rfind('/') + 1).c_str(), tries, refused, failed, decoder.pictures, decoder.wrong);
    expect(decoder.pictures && !decoder.wrong, text);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    cameras(), pictures();
    const bool damage = argc > 1 && !strcmp(argv[1], "-d");
    for (int i = 1 + damage; i < argc; i++) if (damage) damaged(argv[i]); else compare(argv[i]);
    puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
