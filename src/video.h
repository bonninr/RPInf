// Frames from files, streams, cameras and pictures, and back into files. Everything but USB cameras and the H.265 decoder of the
// board (hevc.h) runs in programs of its own, ffmpeg and rpicam-vid, which hand raw frames over through a pipe: nothing is linked
// against them. Failures are thrown as std::runtime_error.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "picture.h"

namespace rpy {
struct Frame {
    Picture picture;                // the decoder may still need it: copy it before drawing
    double time = 0;                // seconds since the first frame
    int64_t number = 0;             // gaps: frames that a camera has lost
    std::shared_ptr<void> hold;     // the memory of the picture; it is used again when the last copy of the frame is gone
};

constexpr int kBehind = 19;         // nice value of everything that works beside the network

// A program that runs beside this one and is connected by a pipe, either to what it prints or to what it reads.
class Program {
public:
    enum Way { READ, WRITE };       // from our side
    Program(const std::vector<std::string>& args, Way way);
    ~Program();                     // stops it if it still runs
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    size_t read(void* to, size_t n);            // less than n only at the end
    void write(const void* from, size_t n);     // the program must live: ignore SIGPIPE to get an exception instead of the signal
    int finish();                   // closes the pipe, waits for the end: exit status, or 128 + signal
    double cpu_ms() const { return cpu_ms_; }   // after finish()
    const std::string& name() const { return name_; }
private:
    std::string name_;
    Way way_;
    int pid_ = -1, fd_ = -1, status_ = 0;
    double cpu_ms_ = 0;
};

class Source {
public:
    virtual ~Source() = default;
    virtual bool next(Frame& f) = 0;            // false at the end
    virtual double cpu_ms() const { return 0; }     // of the program that decodes, after the end
    int width = 0, height = 0;
    double fps = 0;                 // 0: unknown
    bool live = false;              // does not wait: read it all the time and use the newest frame
    std::string how;                // for messages: who decodes
};

// A file or an address (rtsp://...) of a video, anything ffmpeg can read.
class Video : public Source {
public:
    // BEST: H.265 of 8 bits through the decoder of the board without any program, everything else through ffmpeg.
    enum Decoder { BEST, OWN, FFMPEG_HARDWARE, FFMPEG_SOFTWARE };
    explicit Video(const std::string& name, Decoder d = BEST);
    ~Video() override;
    bool next(Frame& f) override;
    double cpu_ms() const override;
private:
    std::unique_ptr<Source> s_;
};

// "/dev/video0": a USB camera through V4L2, in place in its buffers (YUYV or NV12), or through ffmpeg if it only has MJPEG for that
// size. "pi", "pi:1": a camera at the connectors of the board through rpicam-vid; its width has to be a multiple of 64.
class Camera : public Source {
public:
    explicit Camera(const std::string& name, int w = 1280, int h = 720, double rate = 30);
    ~Camera() override;
    bool next(Frame& f) override;
    double cpu_ms() const override;
private:
    std::unique_ptr<Source> s_;
};

// A single picture as RGB or BGR: PPM and BMP are read here, all other formats through ffmpeg, which starts at once and works until
// get(): make several of these at a time to use all cores.
class Still {
public:
    explicit Still(const std::string& name);
    ~Still();
    Still(Still&&) noexcept;
    Frame get();
private:
    std::string name_;
    std::unique_ptr<Program> p_;
};

// Writes pictures through ffmpeg: a video, a single picture, or numbered pictures ("dir/%06d.jpg"), as the name says.
class Writer {
public:
    Writer(const std::string& name, const Picture& like, double fps);
    void put(const Picture& p);     // of the same size and kind; without gaps between rows and planes, as Picture::copy() makes them
    void finish();
    double cpu_ms() const { return p_.cpu_ms(); }
private:
    Program p_;
    size_t bytes_;
    std::string name_;
};
// ... and into a window, through ffplay.
std::vector<std::string> window(const Picture& like, double fps);

// Memory for frames of one size, used again and again: fresh pages cost more than the picture.
class Buffers {
public:
    explicit Buffers(size_t bytes);
    std::shared_ptr<uint8_t> take();
private:
    struct Stock;
    std::shared_ptr<Stock> s_;
};
}  // namespace rpy
