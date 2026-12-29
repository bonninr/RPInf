// Two small queues that let reading, network and showing overlap. The hardware (decoder, image processor, display) does the work of
// the outer two; their threads sleep in the kernel, so the four cores stay with the network.
#pragma once
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace rpy {
// Calls make() ahead of time on its own thread, at most `depth` results in stock. A live source never waits: the oldest result
// in stock is dropped, so next() gives the newest. make() returns nothing at the end; what it throws comes out of next().
template <class T> class Ahead {
public:
    Ahead(std::function<std::optional<T>()> make, size_t depth, bool live) : depth_(depth), live_(live), t_([this, make] {
        for (;;) {
            if (!live_) { std::unique_lock l(m_); room_.wait(l, [&] { return stop_ || q_.size() < depth_; }); if (stop_) return; }
            std::optional<T> v;
            std::exception_ptr e;
            try { v = make(); } catch (...) { e = std::current_exception(); }
            std::lock_guard l(m_);
            error_ = e;
            if (v && live_ && q_.size() >= depth_) q_.pop_front(), dropped_++;
            if (v) q_.push_back(std::move(*v)); else end_ = true;
            some_.notify_one();
            if (end_ || stop_) return;
        }
    }) {}
    ~Ahead() { { std::lock_guard l(m_); stop_ = true; } room_.notify_all(); t_.join(); }
    std::optional<T> next() {
        std::unique_lock l(m_);
        some_.wait(l, [&] { return end_ || !q_.empty(); });
        if (live_) while (q_.size() > 1) q_.pop_front(), dropped_++;
        if (q_.empty()) { if (error_) std::rethrow_exception(std::exchange(error_, nullptr)); return {}; }
        T v = std::move(q_.front());
        q_.pop_front(), room_.notify_one();
        return v;
    }
    int dropped() { std::lock_guard l(m_); return dropped_; }

private:
    size_t depth_;
    bool live_, end_ = false, stop_ = false;
    int dropped_ = 0;
    std::exception_ptr error_;
    std::mutex m_;
    std::condition_variable some_, room_;
    std::deque<T> q_;
    std::thread t_;     // last: starts when the rest exists
};

// Calls use() for each value in order on its own thread. put() waits when `depth` values are under way. What use() throws comes
// out of the next put() or finish(); nothing is used after that.
template <class T> class Behind {
public:
    Behind(std::function<void(T&)> use, size_t depth) : depth_(depth), t_([this, use] {
        for (;;) {
            std::unique_lock l(m_);
            some_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;     // the rest is still used after the end
            T& v = q_.front();      // stays where it is while others are put behind it
            const bool skip = error_ != nullptr;
            l.unlock();
            std::exception_ptr e;
            if (!skip) try { use(v); } catch (...) { e = std::current_exception(); }
            l.lock();
            if (e) error_ = e;
            q_.pop_front(), room_.notify_all();
        }
    }) {}
    ~Behind() { { std::lock_guard l(m_); stop_ = true; } some_.notify_all(); t_.join(); }
    void put(T v) {
        std::unique_lock l(m_);
        room_.wait(l, [&] { return q_.size() < depth_; });
        if (error_) std::rethrow_exception(error_);
        q_.push_back(std::move(v)), some_.notify_one();
    }
    void finish() {     // waits until everything is used
        std::unique_lock l(m_);
        room_.wait(l, [&] { return q_.empty(); });
        if (error_) std::rethrow_exception(error_);
    }

private:
    size_t depth_;
    bool stop_ = false;
    std::exception_ptr error_;
    std::mutex m_;
    std::condition_variable some_, room_;
    std::deque<T> q_;
    std::thread t_;
};
}  // namespace rpy
