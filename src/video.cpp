#include "video.h"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

#include "hevc.h"

extern char** environ;

namespace rpy {
using std::to_string;
static std::runtime_error fail(const std::string& what) { return std::runtime_error(what); }
static std::runtime_error fail_errno(const std::string& what) { return std::runtime_error(what + ": " + strerror(errno)); }

Program::Program(const std::vector<std::string>& args, Way way) : name_(args[0]), way_(way) {
    int p[2];
    if (pipe2(p, O_CLOEXEC)) throw fail_errno("pipe");
    const int theirs = way == READ ? p[1] : p[0];
    fd_ = way == READ ? p[0] : p[1];
    fcntl(fd_, F_SETPIPE_SZ, 1 << 20);      // fewer switches between the two; as much as is allowed without privileges
    std::vector<char*> v;
    for (auto& a : args) v.push_back(const_cast<char*>(a.c_str()));
    v.push_back(nullptr);
    posix_spawn_file_actions_t files;
    posix_spawn_file_actions_init(&files);
    posix_spawn_file_actions_adddup2(&files, theirs, way == READ ? 1 : 0);
    if (way == READ) posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
    else posix_spawn_file_actions_addopen(&files, 1, "/dev/null", O_WRONLY, 0);
    posix_spawnattr_t attr;                 // a signal that we ignore would be ignored there too; Ctrl-C is for us alone, we end them
    posix_spawnattr_init(&attr);
    sigset_t set;
    sigemptyset(&set), sigaddset(&set, SIGPIPE);
    posix_spawnattr_setsigdefault(&attr, &set), posix_spawnattr_setpgroup(&attr, 0), posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETPGROUP);
    const int e = posix_spawnp(&pid_, args[0].c_str(), &files, &attr, v.data(), environ);
    posix_spawnattr_destroy(&attr), posix_spawn_file_actions_destroy(&files), close(theirs);
    if (e) close(fd_), errno = e, throw fail_errno("cannot start " + name_);
    // The threads of the network wait for each other: when one has to share its core, all of them lose time. So the program gets what
    // the network leaves over.
    setpriority(PRIO_PROCESS, id_t(pid_), kBehind);
}
Program::~Program() {
    if (pid_ < 0) return;
    kill(pid_, way_ == READ ? SIGKILL : SIGTERM);       // who only gives us something has nothing to complete and would complain about the pipe
    close(fd_), fd_ = -1;
    for (int i = 0; i < 100; i++) if (waitpid(pid_, nullptr, WNOHANG)) return; else usleep(10000);
    kill(pid_, SIGKILL), waitpid(pid_, nullptr, 0);
}
size_t Program::read(void* to, size_t n) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd_, static_cast<char*>(to) + got, n - got);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw fail_errno("reading from " + name_);
        if (!r) break;
        got += size_t(r);
    }
    return got;
}
void Program::write(const void* from, size_t n) {
    for (size_t put = 0; put < n;) {
        const ssize_t r = ::write(fd_, static_cast<const char*>(from) + put, n - put);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw fail_errno("writing to " + name_);
        put += size_t(r);
    }
}
int Program::finish() {
    if (pid_ < 0) return status_;
    close(fd_), fd_ = -1;
    int s = 0;
    rusage u{};
    while (wait4(pid_, &s, 0, &u) < 0 && errno == EINTR) {}
    pid_ = -1;
    auto ms = [](const timeval& t) { return double(t.tv_sec) * 1e3 + double(t.tv_usec) / 1e3; };
    cpu_ms_ = ms(u.ru_utime) + ms(u.ru_stime);
    return status_ = WIFEXITED(s) ? WEXITSTATUS(s) : 128 + WTERMSIG(s);
}

struct Buffers::Stock {
    size_t bytes;
    std::mutex m;
    std::vector<uint8_t*> v;
    ~Stock() { for (auto* p : v) free(p); }
};
Buffers::Buffers(size_t bytes) : s_(std::make_shared<Stock>()) { s_->bytes = (bytes + 4095) / 4096 * 4096; }
std::shared_ptr<uint8_t> Buffers::take() {
    uint8_t* p = nullptr;
    { std::lock_guard l(s_->m); if (!s_->v.empty()) p = s_->v.back(), s_->v.pop_back(); }
    if (!p && !(p = static_cast<uint8_t*>(aligned_alloc(4096, s_->bytes)))) throw std::bad_alloc();
    return {p, [s = s_](uint8_t* q) { std::lock_guard l(s->m); s->v.push_back(q); }};
}

// ffmpeg takes a colon for a protocol and a dash for an option: a:b.mp4 and -a.mp4 are files too.
static std::string exact(const std::string& name) { return name.find("://") == name.npos ? "file:" + name : name; }
static std::string input(const std::string& name) { return access(name.c_str(), F_OK) ? name : exact(name); }

// What ffprobe says about the first video in a file.
static std::map<std::string, std::string> probe(const std::string& name) {
    Program p({"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,pix_fmt,color_space,color_range,avg_frame_rate", "-of", "default=noprint_wrappers=1", "-i", input(name)}, Program::READ);
    std::string text(65536, 0);
    text.resize(p.read(text.data(), text.size()));
    if (p.finish() || text.empty()) throw fail("no video in " + name);
    std::map<std::string, std::string> v;
    std::istringstream in(text);
    for (std::string l; std::getline(in, l);) if (const size_t e = l.find('='); e != l.npos) v[l.substr(0, e)] = l.substr(e + 1);
    return v;
}
static double ratio(const std::string& s) {
    double a = 0, b = 1;
    return sscanf(s.c_str(), "%lf%*[/:]%lf", &a, &b) >= 1 && a > 0 && b > 0 ? a / b : 0;
}

// Frames of a program that prints them one after the other in three planes: with the headers of YUV4MPEG2, which tell size and
// range, or bare if the size is given.
class Pipe : public Source {
public:
    Pipe(const std::vector<std::string>& args, const std::string& what, bool bt601, bool with_headers, int w, int h, double rate) : p_(args, Program::READ), what_(what), bt601_(bt601), headers_(with_headers) {
        width = w, height = h, fps = rate;
        if (headers_) {
            char c;
            std::string line;
            while (line.size() < 1000 && p_.read(&c, 1) == 1 && c != '\n') line += c;
            std::istringstream in(line);
            std::string word;
            in >> word;
            if (word != "YUV4MPEG2") throw fail("cannot decode " + what_);
            while (in >> word) {
                if (word[0] == 'W') width = atoi(&word[1]);
                else if (word[0] == 'H') height = atoi(&word[1]);
                else if (word[0] == 'F' && !fps) fps = ratio(word.substr(1));
                else if (word == "XCOLORRANGE=FULL") full_ = true;
                else if (word[0] == 'C' && word.compare(1, 3, "420")) throw fail("unexpected layout of colours " + word);
            }
        }
        if (width < 4 || height < 4 || width % 2 || height % 2 || width > 16384 || height > 16384) throw fail("unusable size of " + what_ + ": " + to_string(width) + "x" + to_string(height));
        pool_ = Buffers(size_t(width) * size_t(height) * 3 / 2);
    }
    bool next(Frame& f) override {
        if (done_) return false;
        char mark[6];
        const size_t size = size_t(width) * size_t(height);
        std::shared_ptr<uint8_t> b = pool_.take();
        size_t head = 0;
        const bool whole = (!headers_ || ((head = p_.read(mark, 6)) == 6 && !memcmp(mark, "FRAME\n", 6))) && p_.read(b.get(), size * 3 / 2) == size * 3 / 2;
        if (!whole) {       // a rest that is no whole frame: the program was stopped
            done_ = true;
            if (const int s = p_.finish()) throw fail(p_.name() + " failed on " + what_ + " (status " + to_string(s) + ")");
            return false;
        }
        f = {};
        f.picture = {b.get(), b.get() + size, width, height, size_t(width), 0, bt601_, full_, Picture::I420, b.get() + size + size / 4};
        f.number = count_++, f.time = fps ? double(f.number) / fps : 0, f.hold = std::move(b);
        return true;
    }
    double cpu_ms() const override { return p_.cpu_ms(); }
private:
    Program p_;
    std::string what_;
    bool bt601_, headers_, full_ = false, done_ = false;
    int64_t count_ = 0;
    Buffers pool_{0};
};

static std::unique_ptr<Source> ffmpeg(const std::string& name, bool hardware, const std::vector<std::string>& before = {}) {
    std::map<std::string, std::string> v;
    if (before.empty()) v = probe(name);
    const int h = atoi(v["height"].c_str());
    const std::string matrix = v["color_space"];
    const bool bt601 = matrix == "bt470bg" || matrix == "smpte170m" || matrix == "fcc" || (matrix != "bt709" && (h < 720 || !before.empty()));      // JPEG is always BT.601
    std::vector<std::string> a = {"ffmpeg", "-nostdin", "-v", "error"};
    if (hardware) a.insert(a.end(), {"-hwaccel", "drm"});       // the board has it for H.265 only, ffmpeg falls back by itself
    a.insert(a.end(), before.begin(), before.end());
    if (name.rfind("rtsp://", 0) == 0) a.insert(a.end(), {"-rtsp_transport", "tcp"});
    // passthrough: every frame once, whatever the time stamps say
    a.insert(a.end(), {"-i", before.empty() ? input(name) : name, "-map", "0:v:0", "-fps_mode", "passthrough", "-vf", std::string(atoi(v["width"].c_str()) % 2 || h % 2 ? "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0:exact=1," : "") + "format=pix_fmts=yuv420p|yuvj420p", "-strict", "-1", "-f", "yuv4mpegpipe", "-"});
    auto s = std::make_unique<Pipe>(a, name, bt601, true, 0, 0, ratio(v["avg_frame_rate"]));
    s->how = "ffmpeg", s->live = !before.empty() || (name.find("://") != name.npos && name.rfind("file://", 0) != 0 && name.rfind("http", 0) != 0);
    if (hardware && v["codec_name"] == "hevc") s->how += ", hardware decoder";
    return s;
}

static void take_over(Source& to, const Source& from) { to.width = from.width, to.height = from.height, to.fps = from.fps, to.live = from.live, to.how = from.how; }

Video::Video(const std::string& name, Decoder d) {
    if (d == BEST || d == OWN) s_ = open_hevc(name, d == OWN);
    if (!s_) s_ = ffmpeg(name, d != FFMPEG_SOFTWARE);
    take_over(*this, *s_);
}
Video::~Video() = default;
bool Video::next(Frame& f) { return s_->next(f); }
double Video::cpu_ms() const { return s_->cpu_ms(); }

static int control(int fd, unsigned long request, void* arg) {
    int r;
    do r = ioctl(fd, request, arg); while (r < 0 && errno == EINTR);
    return r;
}

// A camera that hands over pictures as they are. The picture stays in the buffer of the driver, which goes back with the frame.
class Usb : public Source {
    struct Device {
        int fd = -1;
        struct Part { void* p; size_t n; };
        std::vector<Part> parts;
        ~Device() {
            int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (!parts.empty()) control(fd, VIDIOC_STREAMOFF, &type);
            for (auto& b : parts) munmap(b.p, b.n);
            if (fd >= 0) close(fd);
        }
        void give(uint32_t i) {
            v4l2_buffer b{};
            b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, b.memory = V4L2_MEMORY_MMAP, b.index = i;
            control(fd, VIDIOC_QBUF, &b);       // fails only if the camera is gone, which the next poll() says
        }
    };
public:
    // Nothing if the camera has none of our formats in this size.
    static std::unique_ptr<Source> open(const std::string& name, int w, int h, double rate) {
        auto d = std::make_shared<Device>();
        if ((d->fd = ::open(name.c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK)) < 0) throw fail_errno(name);
        v4l2_capability c{};
        if (control(d->fd, VIDIOC_QUERYCAP, &c)) throw fail_errno(name + " is no camera");
        const uint32_t caps = c.capabilities & V4L2_CAP_DEVICE_CAPS ? c.device_caps : c.capabilities;
        if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) throw fail(name + " is no camera");
        for (const uint32_t format : {V4L2_PIX_FMT_NV12, V4L2_PIX_FMT_YUYV}) {
            v4l2_format f{};
            f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            f.fmt.pix.width = uint32_t(w), f.fmt.pix.height = uint32_t(h), f.fmt.pix.pixelformat = format, f.fmt.pix.field = V4L2_FIELD_ANY;
            if (control(d->fd, VIDIOC_S_FMT, &f) || f.fmt.pix.pixelformat != format || int(f.fmt.pix.width) != w || int(f.fmt.pix.height) != h) continue;
            // cameras offer large pictures without compression only at a few frames per second
            v4l2_streamparm s{};
            s.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, s.parm.capture.timeperframe = {1000, uint32_t(rate * 1000 + .5)};
            double real = rate;
            if (!control(d->fd, VIDIOC_S_PARM, &s) && s.parm.capture.timeperframe.numerator) real = double(s.parm.capture.timeperframe.denominator) / s.parm.capture.timeperframe.numerator;
            if (real < rate * .7) continue;
            return std::unique_ptr<Source>(new Usb(d, f.fmt.pix, real, name));
        }
        return nullptr;
    }
    bool next(Frame& f) override {
        v4l2_buffer b{};
        for (;;) {
            b = {}, b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, b.memory = V4L2_MEMORY_MMAP;
            if (!control(d_->fd, VIDIOC_DQBUF, &b)) {
                if (!(b.flags & V4L2_BUF_FLAG_ERROR) && b.bytesused >= least_) break;
                d_->give(b.index);      // a damaged picture
                continue;
            }
            if (errno != EAGAIN) throw fail_errno(name_);
            pollfd p{d_->fd, POLLIN, 0};
            const int r = poll(&p, 1, 5000);
            if (r == 0) throw fail(name_ + ": no picture for 5 seconds");
            if (r < 0 && errno != EINTR) throw fail_errno(name_);
        }
        uint8_t* const y = static_cast<uint8_t*>(d_->parts[b.index].p);
        const double t = double(b.timestamp.tv_sec) + double(b.timestamp.tv_usec) / 1e6;
        if (first_) first_ = false, start_ = t, sequence_ = b.sequence;
        f = {};
        f.picture = {y, yuyv_ ? nullptr : y + line_ * size_t(height), width, height, line_, 0, bt601_, full_, yuyv_ ? Picture::YUYV : Picture::NV12};
        f.time = t - start_, f.number = int64_t(b.sequence - sequence_);
        f.hold = std::shared_ptr<void>(nullptr, [d = d_, i = b.index](void*) { d->give(i); });
        return true;
    }
private:
    Usb(std::shared_ptr<Device> d, const v4l2_pix_format& f, double rate, const std::string& name) : d_(std::move(d)), name_(name) {
        width = int(f.width), height = int(f.height), fps = rate, live = true;
        yuyv_ = f.pixelformat == V4L2_PIX_FMT_YUYV, how = std::string("camera, ") + (yuyv_ ? "YUYV" : "NV12");
        line_ = std::max<size_t>(f.bytesperline, size_t(width) * (yuyv_ ? 2 : 1)), least_ = line_ * size_t(height) * (yuyv_ ? 2 : 3) / 2;
        bt601_ = f.ycbcr_enc == V4L2_YCBCR_ENC_601 || (f.ycbcr_enc != V4L2_YCBCR_ENC_709 && f.colorspace != V4L2_COLORSPACE_REC709);      // USB cameras: 601 unless they say otherwise
        full_ = f.quantization == V4L2_QUANTIZATION_FULL_RANGE;
        v4l2_requestbuffers r{};
        r.count = 6, r.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, r.memory = V4L2_MEMORY_MMAP;     // up to 3 in our hands, the others for the camera
        if (control(d_->fd, VIDIOC_REQBUFS, &r)) throw fail_errno(name + ": buffers");
        for (uint32_t i = 0; i < r.count; i++) {
            v4l2_buffer b{};
            b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, b.memory = V4L2_MEMORY_MMAP, b.index = i;
            if (control(d_->fd, VIDIOC_QUERYBUF, &b)) throw fail_errno(name + ": buffers");
            void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, d_->fd, b.m.offset);
            if (p == MAP_FAILED) throw fail_errno(name + ": buffers");
            d_->parts.push_back({p, b.length});
            if (b.length < least_) throw fail(name + ": buffers smaller than a picture");
            d_->give(i);
        }
        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (control(d_->fd, VIDIOC_STREAMON, &type)) throw fail_errno(name + ": start");
    }
    std::shared_ptr<Device> d_;
    std::string name_;
    bool yuyv_ = false, bt601_ = true, full_ = false, first_ = true;
    size_t line_ = 0, least_ = 0;
    double start_ = 0;
    uint32_t sequence_ = 0;
};

Camera::Camera(const std::string& name, int w, int h, double rate) {
    const std::string size = to_string(w) + "x" + to_string(h);
    if (name.rfind("pi", 0) == 0) {
        if (w % 64) throw fail("cameras of the board need a width that is a multiple of 64");      // else there are gaps between the rows
        // from 720 lines on rpicam-vid uses BT.709, below BT.601
        const std::vector<std::string> a = {"rpicam-vid", "-n", "-v", "0", "-t", "0", "--camera", name.size() > 3 ? name.substr(3) : "0", "--width", to_string(w), "--height", to_string(h), "--framerate", to_string(rate), "--codec", "yuv420", "--flush", "-o", "-"};
        s_ = std::make_unique<Pipe>(a, "camera " + name, w < 1280 && h < 720, false, w, h, rate);
        s_->how = "rpicam-vid", s_->live = true;
    } else if (!(s_ = Usb::open(name, w, h, rate))) {
        s_ = ffmpeg(name, false, {"-f", "v4l2", "-input_format", "mjpeg", "-video_size", size, "-framerate", to_string(rate)});
        s_->how = "camera, MJPEG through ffmpeg";
    }
    take_over(*this, *s_);
}
Camera::~Camera() = default;
bool Camera::next(Frame& f) { return s_->next(f); }
double Camera::cpu_ms() const { return s_->cpu_ms(); }

// PPM (P6, 8 bits) from any reader.
template <class F> static Frame ppm(F&& read, const std::string& name) {
    int v[3], n = 0;
    char c = 0;
    char magic[2];
    if (read(magic, 2) != 2 || magic[0] != 'P' || magic[1] != '6') throw fail("cannot read " + name);
    for (bool digits = false; n < 3;) {
        if (read(&c, 1) != 1) throw fail("cannot read " + name);
        if (c >= '0' && c <= '9') v[n] = (digits ? v[n] : 0) * 10 + (c - '0'), digits = true;
        else {
            if (digits) n++, digits = false;
            if (c == '#') while (c != '\n') if (read(&c, 1) != 1) throw fail("cannot read " + name);
        }
        if (digits && v[n] > 65535) throw fail("cannot read " + name);
    }
    if (v[0] < 4 || v[1] < 4 || v[2] != 255) throw fail(name + ": smaller than 4 x 4 or not of 8 bits");
    const size_t bytes = size_t(v[0]) * size_t(v[1]) * 3;
    std::shared_ptr<uint8_t> b = Buffers(bytes).take();
    if (read(b.get(), bytes) != bytes) throw fail(name + " ends too early");
    Frame f;
    f.picture = {b.get(), nullptr, v[0], v[1], size_t(v[0]) * 3, 0, false, true, Picture::RGB}, f.hold = std::move(b);
    return f;
}
// BMP without compression, 24 or 32 bits a pixel.
static Frame bmp(const std::string& name) {
    struct Close { void operator()(FILE* f) const { fclose(f); } };
    std::unique_ptr<FILE, Close> f(fopen(name.c_str(), "rb"));
    if (!f) throw fail_errno(name);
    uint8_t h[54];
    if (fread(h, 1, 54, f.get()) != 54) throw fail("cannot read " + name);
    auto word = [&](int at) { return int32_t(h[at] | h[at + 1] << 8 | h[at + 2] << 16 | uint32_t(h[at + 3]) << 24); };
    const int w = word(18), rows = word(22), bits = h[28] | h[29] << 8, high = std::abs(rows), compression = word(30);
    if (w < 4 || high < 4 || w > 65535 || high > 65535 || (bits != 24 && bits != 32) || (compression && compression != 3)) throw fail(name + ": only BMP of 24 or 32 bits without compression");
    std::shared_ptr<uint8_t> b = Buffers(size_t(w) * size_t(high) * 3).take();
    std::vector<uint8_t> row((size_t(w) * size_t(bits / 8) + 3) / 4 * 4);
    if (fseek(f.get(), word(10), SEEK_SET)) throw fail("cannot read " + name);
    for (int r = 0; r < high; r++) {
        if (fread(row.data(), 1, row.size(), f.get()) != row.size()) throw fail(name + " ends too early");
        uint8_t* d = b.get() + size_t(rows > 0 ? high - 1 - r : r) * size_t(w) * 3;
        for (int x = 0; x < w; x++) memcpy(d + 3 * x, &row[size_t(x) * size_t(bits / 8)], 3);
    }
    Frame o;
    o.picture = {b.get(), nullptr, w, high, size_t(w) * 3, 0, false, true, Picture::BGR}, o.hold = std::move(b);
    return o;
}
static bool ends(const std::string& s, const char* e) {
    const size_t n = strlen(e);
    return s.size() >= n && !strcasecmp(s.c_str() + s.size() - n, e);
}
Still::Still(const std::string& name) : name_(name) {
    if (!ends(name, ".ppm") && !ends(name, ".bmp")) p_ = std::make_unique<Program>(std::vector<std::string>{"ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", input(name), "-map", "0:v:0", "-frames:v", "1", "-pix_fmt", "rgb24", "-c:v", "ppm", "-f", "image2pipe", "-"}, Program::READ);
}
Still::~Still() = default;
Still::Still(Still&&) noexcept = default;
Frame Still::get() {
    if (p_) return ppm([&](void* to, size_t n) { return p_->read(to, n); }, name_);
    if (ends(name_, ".bmp")) return bmp(name_);
    struct Close { void operator()(FILE* f) const { fclose(f); } };
    std::unique_ptr<FILE, Close> f(fopen(name_.c_str(), "rb"));
    if (!f) throw fail_errno(name_);
    return ppm([&](void* to, size_t n) { return fread(to, 1, n, f.get()); }, name_);
}

static std::vector<std::string> raw(const Picture& p, double fps) {     // describes our frames to ffmpeg
    const char* const kinds[] = {"nv12", "yuv420p", "yuyv422", "rgb24", "bgr24"};
    char rate[32];
    snprintf(rate, sizeof rate, "%.6g", fps > 0 ? fps : 30);
    std::vector<std::string> v = {"-f", "rawvideo", "-pixel_format", kinds[p.kind], "-video_size", to_string(p.w) + "x" + to_string(p.h), "-framerate", rate};
    return v;
}
static std::vector<std::string> encoder(const std::string& name, const Picture& p, double fps) {
    std::vector<std::string> v = {"ffmpeg", "-nostdin", "-v", "error", "-y"};
    const auto r = raw(p, fps);
    v.insert(v.end(), r.begin(), r.end());
    const bool rgb = p.kind >= Picture::RGB;
    const std::string range = p.full ? "pc" : "tv", matrix = p.bt601 ? "smpte170m" : "bt709";
    if (!rgb) v.insert(v.end(), {"-color_range", range, "-colorspace", matrix});
    v.insert(v.end(), {"-i", "pipe:0"});
    const bool pictures = ends(name, ".jpg") || ends(name, ".jpeg") || ends(name, ".png") || ends(name, ".ppm") || ends(name, ".bmp") || ends(name, ".webp");
    if (ends(name, ".jpg") || ends(name, ".jpeg")) v.insert(v.end(), {"-q:v", "2"});
    if (pictures && name.find('%') == name.npos) v.insert(v.end(), {"-frames:v", "1", "-update", "1"});
    // the board has no encoder: the fastest setting leaves most of the processor to the network
    if (!pictures) {
        v.insert(v.end(), {"-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", p.full && !rgb ? "yuvj420p" : "yuv420p"});
        if (rgb) v.insert(v.end(), {"-vf", "scale=out_color_matrix=bt709:out_range=tv"});
        v.insert(v.end(), {"-colorspace", rgb ? "bt709" : matrix, "-color_range", rgb ? "tv" : range});
    }
    v.push_back(exact(name));
    return v;
}
Writer::Writer(const std::string& name, const Picture& like, double fps) : p_(name == "window" ? window(like, fps) : encoder(name, like, fps), Program::WRITE), bytes_(like.bytes()), name_(name) {}
void Writer::put(const Picture& p) {
    if (p.bytes() != bytes_ || p.line != size_t(p.wide()) || p.column) throw fail("a frame of another size or with gaps");
    p_.write(p.y, bytes_);
}
void Writer::finish() { if (const int s = p_.finish()) throw fail("cannot write " + name_ + " (" + p_.name() + " ended with status " + to_string(s) + ")"); }
std::vector<std::string> window(const Picture& like, double fps) {
    std::vector<std::string> v = {"ffplay", "-v", "error", "-window_title", "rpinf", "-autoexit", "-fflags", "nobuffer", "-flags", "low_delay", "-framedrop"};
    const auto r = raw(like, fps);
    v.insert(v.end(), r.begin(), r.end()), v.insert(v.end(), {"-i", "pipe:0"});
    return v;
}
}  // namespace rpy
