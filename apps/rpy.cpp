// Finds objects in pictures, videos and camera streams and draws, writes or prints them. rpy without arguments explains itself.
#include <dirent.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <stdexcept>

#include "draw.h"
#include "engine.h"
#include "flow.h"
#include "track.h"
#include "video.h"
#include "watch.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;
static double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

static const char* const kUsage =
    "usage: rpy MODEL INPUT [options]\n"
    "INPUT           a picture, a folder of pictures, a video, an address (rtsp://...), /dev/video0 (USB camera) or pi (camera of the board)\n"
    "--out NAME      a video (.mp4, .mkv, .mov), a picture, or a folder that gets one picture per frame\n"
    "--show          open a window\n"
    "--json FILE     one line per frame with all results; - prints them\n"
    "--threshold X   smallest score of an object (0.25; with --track 0.5); of the classes of a whole picture the best one is always shown\n"
    "--iou X         overlap from which on two boxes are the same object (0.7)\n"
    "--track         follow objects from frame to frame and number them\n"
    "--watch [N]     for videos: like --track, but look only at parts of the picture where something moved or an object should be, and at the\n"
    "                whole picture at the latest every N frames (5); boxes only, without masks and points\n"
    "--small FILE    for --watch: the same network with a smaller input, for the parts\n"
    "--fast          for --watch: where much moves, look at the most urgent parts only and move the other objects on; may miss some\n"
    "--predict       for --watch without --small: move known objects on without a look while that is safe\n"
    "--epsilon X     for videos: compute only what changed, up to X steps of 8 bits count as unchanged (0: exact, 8: faster)\n"
    "--labels FILE   names of the classes, one per line (without it: those of COCO if there are 80)\n"
    "--size WxH      size of the pictures of a camera (1280x720)\n"
    "--fps N         pictures per second of a camera (30)\n"
    "--live          treat a video like a camera: frames come at their time, those that are too late are left out\n"
    "--frames N      stop after so many\n"
    "--threads N     threads of the network (4)\n"
    "--decoder X     own, hardware or software (the last two through ffmpeg); without it the best one is chosen\n";

static const char* const kCoco =
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,"
    "spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,"
    "microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush";

struct Options {
    std::string model, small, input, out, json, labels;
    float threshold = -1, iou = 0.7f, epsilon = -1;
    int watch = 0;
    bool fast = false, predict = false, track = false, show = false, live = false;
    int w = 1280, h = 720, threads = 4;
    double fps = 30;
    int64_t frames = INT64_MAX;
    Video::Decoder decoder = Video::BEST;
};
static Options parse(int argc, char** argv) {
    Options o;
    if (argc < 3) throw std::invalid_argument("");
    o.model = argv[1], o.input = argv[2];
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string { if (i + 1 == argc) throw std::invalid_argument(a + " needs a value"); return argv[++i]; };
        auto number = [&](double least, double most) {
            const std::string v = value();
            char* end = nullptr;
            const double x = strtod(v.c_str(), &end);
            if (v.empty() || *end || !(x >= least && x <= most)) { char t[80]; snprintf(t, sizeof t, " needs a number from %g to %g", least, most); throw std::invalid_argument(a + t); }
            return x;
        };
        if (a == "--out") o.out = value();
        else if (a == "--json") o.json = value();
        else if (a == "--labels") o.labels = value();
        else if (a == "--threshold") o.threshold = float(number(0, 1));
        else if (a == "--iou") o.iou = float(number(0, 1));
        else if (a == "--epsilon") o.epsilon = float(number(0, 255));
        else if (a == "--track") o.track = true;
        else if (a == "--watch") {
            o.track = true, o.watch = 5;
            if (i + 1 < argc && isdigit(uint8_t(argv[i + 1][0])) && (o.watch = std::stoi(argv[++i])) < 1) throw std::invalid_argument("--watch needs at least 1");
        }
        else if (a == "--small") o.small = value();
        else if (a == "--fast") o.fast = true;
        else if (a == "--predict") o.predict = true;
        else if (a == "--show") o.show = true;
        else if (a == "--live") o.live = true;
        else if (a == "--fps") o.fps = number(1, 1000);
        else if (a == "--frames") o.frames = int64_t(number(1, 1e15));
        else if (a == "--threads") o.threads = int(number(1, 16));
        else if (a == "--size") { char rest; if (sscanf(value().c_str(), "%dx%d%c", &o.w, &o.h, &rest) != 2 || o.w < 4 || o.h < 4) throw std::invalid_argument("--size needs WIDTHxHEIGHT"); }
        else if (a == "--decoder") {
            const std::string v = value();
            if (v != "own" && v != "hardware" && v != "software") throw std::invalid_argument("--decoder own, hardware or software");
            o.decoder = v == "own" ? Video::OWN : v == "hardware" ? Video::FFMPEG_HARDWARE : Video::FFMPEG_SOFTWARE;
        } else throw std::invalid_argument("unknown option " + a);
    }
    if (!o.watch && (o.fast || o.predict || !o.small.empty())) throw std::invalid_argument("--small, --fast and --predict belong to --watch");
    if (o.watch && o.epsilon >= 0) throw std::invalid_argument("--epsilon and --watch exclude each other");
    if (o.threshold < 0) o.threshold = o.track ? 0.5f : 0.25f;
    return o;
}

static bool is_folder(const std::string& s) { struct stat t; return !stat(s.c_str(), &t) && S_ISDIR(t.st_mode); }
static bool same_file(const std::string& a, const std::string& b) { struct stat s, t; return !stat(a.c_str(), &s) && !stat(b.c_str(), &t) && s.st_dev == t.st_dev && s.st_ino == t.st_ino; }
static std::string ending(const std::string& s) {
    const size_t dot = s.rfind('.'), slash = s.rfind('/');
    std::string e = dot == s.npos || (slash != s.npos && dot < slash) ? "" : s.substr(dot + 1);
    for (char& c : e) c = char(tolower(c));
    return e;
}
static bool is_picture(const std::string& s) {
    const std::string e = ending(s);
    for (const char* k : {"jpg", "jpeg", "png", "bmp", "ppm", "webp", "tif", "tiff"}) if (e == k) return true;
    return false;
}
static std::vector<std::string> list(const std::string& folder) {
    std::vector<std::string> v;
    if (DIR* d = opendir(folder.c_str())) {
        while (const dirent* e = readdir(d)) if (is_picture(e->d_name)) v.push_back(folder + (folder.back() == '/' ? "" : "/") + e->d_name);
        closedir(d);
    }
    std::sort(v.begin(), v.end());
    return v;
}

static volatile sig_atomic_t stop = 0;
struct Work { Frame frame; std::string file; std::vector<Shown> objects; std::vector<std::string> lines; };

static std::string in_quotes(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) if (c == '"' || c == '\\') r += '\\', r += c; else if (uint8_t(c) < 32) r += ' '; else r += c;
    return r + "\"";
}

// Draws into a copy of the frame and hands it to the programs that write or show it. Works on a thread of its own.
class Drawing {
public:
    explicit Drawing(const Options& o, double fps) : o_(o), fps_(fps) {
        std::string e = ending(o.out);
        folder_ = !o.out.empty() && (e.empty() || is_folder(o.out));
        if (folder_) mkdir(o.out.c_str(), 0777);
    }
    bool wanted() const { return !o_.out.empty() || o_.show; }
    double draw_ms = 0, write_ms = 0;       // of all frames
    void put(Work& w) {
        const auto a = Clock::now();
        paint(w);
        const auto b = Clock::now();
        write(w);
        draw_ms += ms(b - a), write_ms += ms(Clock::now() - b);
    }
    double finish() {       // CPU time of the encoder in ms
        while (!singles_.empty()) end_one();
        if (video_) video_->finish(), cpu_ += video_->cpu_ms();
        if (window_) window_->finish();
        return cpu_;
    }
private:
    void paint(Work& w) {
        const Picture& p = w.frame.picture;
        if (p.bytes() > size_) pool_ = Buffers(size_ = p.bytes());
        memory_ = pool_.take(), mine_ = p.copy(memory_.get());
        Painter painter{PictureTarget(mine_)};
        draw(painter, w.objects, w.lines, look(mine_.h));
    }
    void write(const Work& w) {
        const Picture& mine = mine_;
        if (o_.show) { if (!window_) window_ = std::make_unique<Writer>("window", mine, fps_); window_->put(mine); }
        if (o_.out.empty()) return;
        if (!w.file.empty() && (folder_ || is_picture(o_.out))) {       // pictures: a program each, four at a time
            const size_t slash = w.file.rfind('/') + 1;                 // npos + 1 = 0
            const std::string e = ending(w.file);
            const std::string to = folder_ ? o_.out + "/" + (e == "jpg" || e == "jpeg" || e == "png" ? w.file.substr(slash) : w.file.substr(slash) + ".png") : o_.out;
            if (same_file(to, w.file)) throw std::runtime_error("the result would replace " + w.file + ": choose another --out");
            singles_.push_back(std::make_unique<Writer>(to, mine, 1));
            singles_.back()->put(mine);
            if (singles_.size() == 4) end_one();
            return;
        }
        if (!video_) video_ = std::make_unique<Writer>(folder_ ? o_.out + "/%06d.jpg" : o_.out, mine, fps_), w_ = mine.w, h_ = mine.h;
        if (mine.w != w_ || mine.h != h_)
            throw std::runtime_error("the pictures change from " + std::to_string(w_) + "x" + std::to_string(h_) + " to " + std::to_string(mine.w) + "x" + std::to_string(mine.h) + ", but " + o_.out + " needs one size: " +
                (w.file.empty() ? "--decoder software scales them all to the first" : "write them into a folder"));
        video_->put(mine);
    }
    void end_one() { singles_.front()->finish(), cpu_ += singles_.front()->cpu_ms(), singles_.pop_front(); }
    Options o_;
    double fps_, cpu_ = 0;
    bool folder_;
    int w_ = 0, h_ = 0;     // of the video
    size_t size_ = 0;
    Buffers pool_{0};
    std::shared_ptr<uint8_t> memory_;
    Picture mine_;          // in it: the frame with the results
    std::unique_ptr<Writer> video_, window_;
    std::deque<std::unique_ptr<Writer>> singles_;
};

static int run(const Options& o) {
    if (!o.out.empty() && same_file(o.out, o.input)) throw std::runtime_error("the result would replace " + o.input + ": choose another --out");
    Engine net(o.model, o.threads, true, true, o.epsilon >= 0);
    if (o.epsilon >= 0) net.lazy(o.epsilon);
    std::vector<std::string> names;
    int classes = 0, prototypes = 0;
    for (size_t i = 0; i < net.outputs(); i++) if (net.role(i) == CLASSES || net.role(i) == SCORES) classes = int(net.output(i).c); else if (net.role(i) == PROTOTYPES) prototypes = net.output(i).w;
    if (!o.labels.empty()) {
        std::ifstream f(o.labels);
        if (!f) throw std::runtime_error("cannot read " + o.labels);
        for (std::string l; std::getline(f, l);) { while (!l.empty() && isspace(uint8_t(l.back()))) l.pop_back(); names.push_back(l); }
    } else if (classes == 80) for (const char* p = kCoco; p;) { const char* q = strchr(p, ','); names.emplace_back(p, q ? size_t(q - p) : strlen(p)), p = q ? q + 1 : nullptr; }
    else if (classes == 1 && net.points() == 17) names = {"person"};
    const bool whole = net.has(SCORES);     // the network says what the whole picture shows
    if (o.watch && (whole || net.turns())) throw std::runtime_error("--watch needs a network that gives upright boxes");
    std::unique_ptr<Engine> small;
    if (!o.small.empty()) small = std::make_unique<Engine>(o.small, o.threads, true, true);
    auto name = [&](int c) { return size_t(c) < names.size() ? names[size_t(c)] : "class " + std::to_string(c); };

    // the input: something that gives frames, on a thread of its own
    std::vector<std::string> files;
    std::unique_ptr<Source> source;
    if (is_folder(o.input)) { if ((files = list(o.input)).empty()) throw std::runtime_error("no pictures in " + o.input); }
    else if (is_picture(o.input) && o.input.find("://") == std::string::npos) files = {o.input};
    else if (o.input.rfind("/dev/", 0) == 0 || o.input == "pi" || o.input.rfind("pi:", 0) == 0) source = std::make_unique<Camera>(o.input, o.w, o.h, o.fps);
    else source = std::make_unique<Video>(o.input, o.decoder);
    if (files.size() > 1 && is_picture(o.out) && !is_folder(o.out)) throw std::runtime_error(std::to_string(files.size()) + " pictures do not fit into " + o.out + ": --out needs a folder");
    if (source) fprintf(stderr, "%s: %dx%d, %.2f frames per second, %s\n", o.input.c_str(), source->width, source->height, source->fps, source->how.c_str());
    const bool live = source && (source->live || o.live), paced = live && !source->live;

    std::deque<Still> stills;
    size_t opened = 0, taken = 0;
    int damaged = 0;
    double read_ms = 0;
    Clock::time_point first;
    auto make = [&]() -> std::optional<Work> {
        Work w;
        if (stop) return {};
        const auto t = Clock::now();
        if (source) { if (!source->next(w.frame)) return {}; }
        else {
            for (bool ok = false; !ok; taken++) {
                for (; opened < files.size() && stills.size() < 4; opened++) stills.emplace_back(files[opened]);
                if (stills.empty()) return {};
                Still s = std::move(stills.front());
                stills.pop_front();
                try { w.file = files[taken], w.frame = s.get(), w.frame.number = int64_t(taken), ok = true; }
                catch (const std::runtime_error& e) {       // one of many: the others count
                    if (files.size() == 1) throw;
                    fprintf(stderr, "rpy: %s, left out\n", e.what()), damaged++;
                }
            }
        }
        read_ms += ms(Clock::now() - t);
        if (paced) {
            if (w.frame.number == 0) first = Clock::now();
            std::this_thread::sleep_until(first + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(w.frame.time)));
        }
        return w;
    };

    FILE* json = o.json.empty() ? nullptr : o.json == "-" ? stdout : fopen(o.json.c_str(), "wb");
    if (!o.json.empty() && !json) throw std::runtime_error("cannot write " + o.json);
    TrackerOptions to;
    to.high = o.threshold, to.low = std::min(to.low, o.threshold), to.fresh = std::min(1.f, o.threshold + 0.1f);
    Tracker tracker(to);
    WatchOptions wo;
    wo.every = o.watch, wo.track = to, wo.predict = o.predict;
    if (o.fast) wo.crowd = WatchOptions::TURNS;
    std::unique_ptr<Watch> watch;
    if (o.watch) watch = std::make_unique<Watch>(finder(net, to.low, o.iou), small ? finder(*small, to.low, o.iou) : Finder{}, wo);
    Drawing output(o, source ? source->fps : 0);
    double wait_ms = 0, net_ms = 0, track_ms = 0, encoder = 0;
    int64_t frames = 0, objects = 0, last = -1, lost = 0;
    int dropped = 0;
    std::vector<double> each;
    auto cpu = [] { rusage u; getrusage(RUSAGE_SELF, &u); return double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3; };
    const double cpu0 = cpu();
    const auto start = Clock::now();
    {
        Ahead<Work> in(make, live ? 1 : 3, live);
        Behind<Work> out([&](Work& w) { setpriority(PRIO_PROCESS, 0, kBehind), output.put(w); }, 2);      // 0: this thread
        std::vector<Box> boxes;
        const std::vector<Detection> kNothing;
        const std::vector<Class> kNone;
        while (frames < o.frames && !stop) {
            const auto a = Clock::now();
            auto w = in.next();
            if (!w) break;
            const auto b = Clock::now();
            const Picture& p = w->frame.picture;
            // these networks learnt from the middle of pictures, without grey borders
            const int side = std::min(p.w * net.height(), p.h * net.width()), cw = side / net.height(), ch = side / net.width();
            const Letterbox at = net.picture(whole ? p.cut((p.w - cw) / 2, (p.h - ch) / 2, cw, ch) : p);
            const auto* followed = watch ? &watch->next(p, last < 0 ? 1.f : float(w->frame.number - last)) : nullptr;
            const auto& found = whole || watch ? kNothing : net.detect(o.track ? to.low : o.threshold, o.iou);
            const auto& kinds = whole ? net.classify() : kNone;
            const auto c = Clock::now();
            boxes.clear();
            for (auto& d : found) { const Detection q = d.angle ? at.whole(d) : at.back(d); boxes.push_back({q.x0, q.y0, q.x1, q.y1, q.score, q.cls}); }
            for (auto& k : kinds) if (&k == kinds.data() || k.score >= o.threshold) {      // the best one always
                char score[16];
                snprintf(score, sizeof score, " %.2f", double(k.score));
                w->lines.push_back(name(k.cls) + score);
            }
            // what to draw: everything a network says about a detection comes in here
            auto add = [&](const Box& box, int detection, int id) {
                Shown s;
                s.box = box, s.id = id, s.angle = watch ? 0 : found[size_t(detection)].angle;
                for (int i = 0; !watch && i < net.points(); i++) { const Point& q = net.keypoints(size_t(detection))[i]; s.points.push_back({at.px(q.x), at.py(q.y), q.score}); }
                char score[16];
                snprintf(score, sizeof score, " %.2f", double(box.score));
                s.text = (id ? "#" + std::to_string(id) + " " : "") + name(box.cls) + score;
                if (prototypes && output.wanted() && !watch) {
                    const Mask m = net.mask(size_t(detection));
                    const float cell = float(net.width()) / float(prototypes);
                    s.mask.assign(m.v.begin(), m.v.end()), s.mw = m.w, s.mh = m.h;
                    s.mx = at.px(float(m.x) * cell), s.my = at.py(float(m.y) * cell), s.sx = cell / at.sx, s.sy = cell / at.sy;
                }
                w->objects.push_back(std::move(s));
            };
            if (o.track) {
                for (auto& t : followed ? *followed : tracker.update(boxes.data(), int(boxes.size()), last < 0 ? 1.f : float(w->frame.number - last))) {
                    Box k = t.box;      // the filter may lead it over the edge
                    if (watch || !found[size_t(t.detection)].angle) k.x0 = std::clamp(k.x0, 0.f, float(p.w)), k.x1 = std::clamp(k.x1, 0.f, float(p.w)), k.y0 = std::clamp(k.y0, 0.f, float(p.h)), k.y1 = std::clamp(k.y1, 0.f, float(p.h));
                    add(k, t.detection, t.id);
                }
            } else for (size_t i = 0; i < boxes.size(); i++) add(boxes[i], int(i), 0);
            if (last >= 0) lost += w->frame.number - last - 1;
            last = w->frame.number;
            if (json) {
                fprintf(json, "{\"frame\":%lld,\"time\":%.4f,", static_cast<long long>(w->frame.number), w->frame.time);
                if (!w->file.empty()) fprintf(json, "\"file\":%s,", in_quotes(w->file).c_str());
                fprintf(json, "\"width\":%d,\"height\":%d,\"objects\":[", p.w, p.h);
                for (auto& s : w->objects) {
                    fprintf(json, "%s{", &s == w->objects.data() ? "" : ",");
                    if (s.id) fprintf(json, "\"track\":%d,", s.id);
                    fprintf(json, "\"class\":%d,\"name\":%s,\"score\":%.5f,\"box\":[%.2f,%.2f,%.2f,%.2f]", s.box.cls, in_quotes(name(s.box.cls)).c_str(), double(s.box.score), double(s.box.x0), double(s.box.y0), double(s.box.x1), double(s.box.y1));
                    if (net.turns()) fprintf(json, ",\"angle\":%.4f", double(s.angle));
                    if (!s.points.empty()) {
                        fputs(",\"points\":[", json);
                        for (auto& q : s.points) fprintf(json, "%s[%.2f,%.2f,%.3f]", &q == s.points.data() ? "" : ",", double(q.x), double(q.y), double(q.score));
                        fputs("]", json);
                    }
                    fputs("}", json);
                }
                fputs("]", json);
                if (whole) {
                    fputs(",\"classes\":[", json);
                    for (auto& k : kinds) fprintf(json, "%s{\"class\":%d,\"name\":%s,\"score\":%.5f}", &k == kinds.data() ? "" : ",", k.cls, in_quotes(name(k.cls)).c_str(), double(k.score));
                    fputs("]", json);
                }
                fputs("}\n", json);
                if (fflush(json)) throw std::runtime_error("cannot write " + (json == stdout ? "the results" : o.json) + ": " + strerror(errno));     // who reads them wants every line at once
            }
            objects += int64_t(w->objects.size()), frames++;
            const auto d = Clock::now();
            wait_ms += ms(b - a), net_ms += ms(c - b), track_ms += ms(d - c), each.push_back(ms(c - b));
            if (output.wanted()) out.put(std::move(*w));
        }
        out.finish();
        dropped = in.dropped();
        encoder = output.finish();
        stop = 1;       // a live source would go on
    }
    const double total = ms(Clock::now() - start), mine = cpu() - cpu0;
    if (json && json != stdout) fclose(json);
    if (!frames) throw std::runtime_error("no frames in " + o.input);
    const double n = double(frames);
    std::sort(each.begin(), each.end());
    fprintf(stderr, "%lld frames in %.2f s: %.1f frames per second, %.1f objects per frame", static_cast<long long>(frames), total / 1e3, n / total * 1e3, double(objects) / n);
    if (live) fprintf(stderr, ", %lld frames left out", static_cast<long long>(std::max<int64_t>(lost, dropped)));
    fprintf(stderr, "\nms per frame, one after the other: wait for a picture %.2f, network %.2f (median %.2f), %s %.2f\n", wait_ms / n, net_ms / n, each[each.size() / 2], o.track ? "tracking" : "results", track_ms / n);
    if (watch) fprintf(stderr, "frames without a look: %lld, looks at parts: %lld, at the whole picture: %lld; finding out where to look took %.2f ms per frame\n",
        static_cast<long long>(watch->count[0]), static_cast<long long>(watch->count[1]), static_cast<long long>(watch->count[2]), watch->own_ms / n);
    fprintf(stderr, "ms per frame, at the same time: reading %.2f", read_ms / n);
    if (output.wanted()) fprintf(stderr, ", drawing %.2f, writing %.2f", output.draw_ms / n, output.write_ms / n);
    fprintf(stderr, "\nms of one core per frame: this program %.2f", mine / n);
    if (source && source->cpu_ms() > 0) fprintf(stderr, ", decoder %.2f", source->cpu_ms() / n);
    if (encoder > 0) fprintf(stderr, ", encoder %.2f", encoder / n);
    fputs("\n", stderr);
    return damaged ? 1 : 0;
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction s{};
    s.sa_handler = [](int) { if (stop) _exit(130); stop = 1; };     // the second Ctrl-C does not wait for files to be completed
    sigaction(SIGINT, &s, nullptr);
    try { return run(parse(argc, argv)); }
    catch (const std::invalid_argument& e) { return fprintf(stderr, "%s%s%s", e.what(), *e.what() ? "\n" : "", kUsage), 2; }
    catch (const std::exception& e) { return fprintf(stderr, "rpy: %s\n", e.what()), 1; }
}
