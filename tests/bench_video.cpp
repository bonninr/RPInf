// What decoding costs: every way to read a video, as fast as it goes and at its own speed. Usage: bench_video video [paced]
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

#include "video.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 2) return fputs("usage: bench_video video [paced]\n", stderr), 2;
    auto cpu = [] { rusage u; getrusage(RUSAGE_SELF, &u); return double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3; };
    const char* const names[] = {"own reader, decoder of the board", "ffmpeg, decoder of the board", "ffmpeg, software"};
    const Video::Decoder ways[] = {Video::OWN, Video::FFMPEG_HARDWARE, Video::FFMPEG_SOFTWARE};
    for (int k = 0; k < 3; k++) try {
        const double c0 = cpu();
        const auto t0 = Clock::now();
        Video v(argv[1], ways[k]);
        Frame f;
        int n = 0;
        double first = 0;
        auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
        for (; v.next(f); n++) {
            if (!n) first = ms();
            if (argc > 2) std::this_thread::sleep_until(t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(first + f.time * 1e3)));
        }
        const double wall = ms(), mine = cpu() - c0, theirs = v.cpu_ms();
        printf("%-34s %4d frames, %6.1f per second, first after %4.0f ms, CPU ms per frame: here %.2f, program %.2f; %.0f %% of a core\n", names[k], n, n / wall * 1e3, first, mine / n, theirs / n, (mine + theirs) / wall * 100), fflush(stdout);
    } catch (const std::exception& e) { printf("%-34s %s\n", names[k], e.what()); }
}
