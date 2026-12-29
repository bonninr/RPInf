// Stages that only wait stand in for decoder, network and display: throughput is that of the slowest, order is kept, a live
// source hands over its newest frame.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "flow.h"
using namespace rpy;
using Clock = std::chrono::steady_clock;
struct F { int i; Clock::time_point born; };
static void wait(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }
static double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

static bool run(const char* name, double read, double net, double show, bool live, int frames) {
    std::vector<int> seen;
    std::vector<double> age;
    const auto t0 = Clock::now();
    double total;
    int dropped;
    {
        int i = 0;
        Ahead<F> in([&]() -> std::optional<F> { if (i == frames) return {}; wait(read); return F{i++, Clock::now()}; }, live ? 1 : 3, live);
        Behind<F> out([&](F& f) { wait(show); seen.push_back(f.i), age.push_back(ms(Clock::now() - f.born)); }, 2);
        while (auto f = in.next()) wait(net), out.put(*f);
        dropped = in.dropped();
    }
    total = ms(Clock::now() - t0);
    std::sort(age.begin(), age.end());
    const bool order = std::is_sorted(seen.begin(), seen.end()) && seen.back() == frames - 1 && int(seen.size()) + dropped == frames && (live || !dropped);
    printf("%-22s read %4.0f net %4.0f show %4.0f ms: %5.1f ms per shown frame, sum of stages %3.0f, dropped %3d of %d, age when shown %.0f ms  %s\n", name, read, net, show, total / double(seen.size()), read + net + show, dropped, frames,
           age[age.size() / 2], order ? "PASS" : "FAIL");
    return order;
}
// What a stage throws comes out on the thread of the caller, after everything that was finished before.
static bool errors() {
    int i = 0, got = 0, used = 0;
    bool first = false, second = false;
    Ahead<int> in([&]() -> std::optional<int> { if (i == 5) throw std::runtime_error("reading"); return i++; }, 2, false);
    try { while (in.next()) got++; } catch (const std::runtime_error&) { first = got == 5; }
    Behind<int> out([&](int& v) { if (v == 3) throw std::runtime_error("showing"); used++; }, 2);
    try { for (int k = 0; k < 9; k++) out.put(k); out.finish(); } catch (const std::runtime_error&) { second = used == 3; }
    printf("errors of a stage reach the caller: %s\n", first && second ? "PASS" : "FAIL");
    return first && second;
}
int main() {
    bool ok = run("file", 40, 90, 30, false, 60);
    ok &= run("file, slow reading", 90, 40, 30, false, 60);
    ok &= run("camera, fast network", 160, 90, 30, true, 40);
    ok &= run("camera, slow network", 40, 90, 30, true, 100);
    ok &= errors();
    return !ok;
}
