// Minimal VideoCore VII compute runtime: DRM memory + raw QPU dispatch.
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

namespace rpy {

struct Buf {            // slice of the arena, visible to CPU and QPU
    void* cpu = nullptr;
    uint32_t gpu = 0;
    size_t size = 0;
    template <class T> T* as() const { return static_cast<T*>(cpu); }
};

class V3D {
public:
    explicit V3D(size_t arena_bytes);
    ~V3D();
    V3D(const V3D&) = delete;
    V3D& operator=(const V3D&) = delete;

    Buf alloc(size_t bytes, size_t align = 256);
    Buf program(const uint64_t* code, size_t words);
    // per_group: batches per supergroup; exit barriers synchronise within one, so keep it <= qpus().
    // Queue wx*wy independent 16-lane batches; the hardware spreads them over the 12 QPUs.
    void submit(const Buf& code, const Buf& uniforms, uint32_t wx, uint32_t wy = 1, uint32_t per_group = 16);
    bool cached() const { return cached_; }  // CPU mapping is cacheable: use clean()/invalidate()
    int qpus() const { return qpus_; }  // slices x QPUs per slice, from CORE0_IDENT1
    void wait(int64_t timeout_ns = 5'000'000'000);

private:
    int fd_ = -1, qpus_ = 0;
    bool cached_ = false;
    uint32_t handle_ = 0, base_ = 0;
    uint8_t* map_ = nullptr;
    size_t size_ = 0, pos_ = 0;
};

// Cache maintenance for memory shared with the QPUs.
void clean(const void* p, size_t n);       // CPU wrote, QPU will read
void invalidate(const void* p, size_t n);  // before QPU writes, and again before the CPU reads

inline uint32_t f2u(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }

}  // namespace rpy
