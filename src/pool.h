// Fixed thread pool; the caller takes part. Workers spin briefly, then sleep.
#pragma once
#include <atomic>
#include <functional>
#include <thread>
#include <vector>
#ifndef __aarch64__
#include <immintrin.h>
#endif

namespace rpy {
inline void relax() {       // tells the core that this thread only waits
#ifdef __aarch64__
    asm volatile("yield");
#else
    _mm_pause();
#endif
}
class Pool {
public:
    explicit Pool(int n) { for (int i = 1; i < n; i++) t_.emplace_back([this] { loop(); }); }
    ~Pool() { stop_ = true; gen_++; gen_.notify_all(); for (auto& t : t_) t.join(); }
    int size() const { return int(t_.size()) + 1; }
    void run(int jobs, const std::function<void(int)>& f) {
        f_ = &f; jobs_ = jobs; next_ = 0; busy_ = int(t_.size());
        gen_++; gen_.notify_all();
        work();
        while (busy_.load()) relax();
    }
private:
    void work() { for (int i; (i = next_++) < jobs_;) (*f_)(i); }
    void loop() {
        for (unsigned seen = 0;;) {
            for (int s = 0; s < 20000 && gen_.load() == seen; s++) relax();
            gen_.wait(seen);
            seen = gen_.load();
            if (stop_) return;
            work();
            busy_--;
        }
    }
    std::vector<std::thread> t_;
    const std::function<void(int)>* f_ = nullptr;
    int jobs_ = 0;
    std::atomic<int> next_{0}, busy_{0};
    std::atomic<unsigned> gen_{0};
    std::atomic<bool> stop_{false};
};
}  // namespace rpy
