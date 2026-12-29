#include "v3d.h"

#include <cerrno>
#include <cstring>
#include <drm/v3d_drm.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rpy {
namespace {
constexpr size_t kTail = 1 << 20;  // kernels prefetch past the end of their inputs

int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do r = ioctl(fd, req, arg); while (r == -1 && errno == EINTR);
    return r;
}
[[noreturn]] void fail(const char* what) {
    throw std::runtime_error(std::string(what) + ": " + strerror(errno));
}
// Cacheable system memory importable by the GPU; -1 if the heap is unavailable.
int heap_alloc(size_t bytes) {
    int h = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    if (h < 0) return -1;
    dma_heap_allocation_data a{};
    a.len = bytes;
    a.fd_flags = O_RDWR | O_CLOEXEC;
    int r = xioctl(h, DMA_HEAP_IOCTL_ALLOC, &a);
    close(h);
    return r ? -1 : int(a.fd);
}
int open_v3d() {
    for (int i = 128; i < 136; i++) {
        int fd = open(("/dev/dri/renderD" + std::to_string(i)).c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        char name[16] = {};
        drm_version v{};
        v.name = name;
        v.name_len = sizeof name - 1;
        if (!xioctl(fd, DRM_IOCTL_VERSION, &v) && !strcmp(name, "v3d")) {
            drm_v3d_get_param p{};
            p.param = DRM_V3D_PARAM_V3D_CORE0_IDENT1;
            drm_v3d_get_param h{};
            h.param = DRM_V3D_PARAM_V3D_CORE0_IDENT0;
            if (!xioctl(fd, DRM_IOCTL_V3D_GET_PARAM, &p) && !xioctl(fd, DRM_IOCTL_V3D_GET_PARAM, &h) &&
                (h.value >> 24) == 7)
                return fd;
        }
        close(fd);
    }
    errno = ENODEV;
    fail("no VideoCore VII render node");
}
}  // namespace

void clean(const void* p, size_t n) {
    for (auto a = uintptr_t(p) & ~uintptr_t(63), e = uintptr_t(p) + n; a < e; a += 64) asm volatile("dc cvac, %0" ::"r"(a));
    asm volatile("dsb sy");
}
void invalidate(const void* p, size_t n) {  // EL0 has no plain invalidate; clean+invalidate is safe on clean lines
    for (auto a = uintptr_t(p) & ~uintptr_t(63), e = uintptr_t(p) + n; a < e; a += 64) asm volatile("dc civac, %0" ::"r"(a));
    asm volatile("dsb sy");
}

V3D::V3D(size_t bytes) : fd_(open_v3d()), size_((bytes + kTail + 0xffff) & ~size_t(0xffff)) {
    void* p = MAP_FAILED;
    if (int dfd = heap_alloc(size_); dfd >= 0) {
        drm_prime_handle ph{};
        ph.fd = dfd;
        if (!xioctl(fd_, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph)) {
            handle_ = ph.handle;
            drm_v3d_get_bo_offset o{};
            o.handle = handle_;
            if (xioctl(fd_, DRM_IOCTL_V3D_GET_BO_OFFSET, &o)) { close(dfd); close(fd_); fail("GET_BO_OFFSET"); }
            base_ = o.offset;
            p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
            cached_ = p != MAP_FAILED;
        }
        close(dfd);
    }
    if (!cached_) {  // write-combined fallback
        drm_v3d_create_bo c{};
        c.size = size_;
        if (xioctl(fd_, DRM_IOCTL_V3D_CREATE_BO, &c)) { close(fd_); fail("CREATE_BO"); }
        handle_ = c.handle;
        base_ = c.offset;
        drm_v3d_mmap_bo m{};
        m.handle = handle_;
        if (xioctl(fd_, DRM_IOCTL_V3D_MMAP_BO, &m)) { close(fd_); fail("MMAP_BO"); }
        p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, m.offset);
        if (p == MAP_FAILED) { close(fd_); fail("mmap"); }
    }
    map_ = static_cast<uint8_t*>(p);
    drm_v3d_get_param id{};
    id.param = DRM_V3D_PARAM_V3D_CORE0_IDENT1;
    if (!xioctl(fd_, DRM_IOCTL_V3D_GET_PARAM, &id)) qpus_ = int((id.value >> 4 & 15) * (id.value >> 8 & 15));
}

V3D::~V3D() {
    munmap(map_, size_);
    drm_gem_close g{};
    g.handle = handle_;
    xioctl(fd_, DRM_IOCTL_GEM_CLOSE, &g);
    close(fd_);
}

Buf V3D::alloc(size_t bytes, size_t align) {
    size_t at = (pos_ + align - 1) & ~(align - 1);
    if (at + bytes + kTail > size_) throw std::runtime_error("V3D arena full");
    pos_ = at + bytes;
    return {map_ + at, uint32_t(base_ + at), bytes};
}

Buf V3D::program(const uint64_t* code, size_t words) {
    Buf b = alloc(words * 8);
    memcpy(b.cpu, code, words * 8);
    clean(b.cpu, b.size);
    return b;
}

void V3D::submit(const Buf& code, const Buf& uniforms, uint32_t wx, uint32_t wy, uint32_t per_group) {
    constexpr uint32_t kWgSize = 16;
    drm_v3d_submit_csd s{};
    s.cfg[0] = wx << 16;
    s.cfg[1] = wy << 16;
    s.cfg[2] = 1 << 16;
    s.cfg[3] = (per_group - 1) << 12 | (per_group & 15) << 8 | kWgSize;
    s.cfg[4] = wx * wy;  // V3D 7.1.6+ takes the batch count itself, not count-1
    s.cfg[5] = code.gpu;
    s.cfg[6] = uniforms.gpu;
    s.bo_handles = reinterpret_cast<uintptr_t>(&handle_);
    s.bo_handle_count = 1;
    if (xioctl(fd_, DRM_IOCTL_V3D_SUBMIT_CSD, &s)) fail("SUBMIT_CSD");
}

void V3D::wait(int64_t timeout_ns) {
    drm_v3d_wait_bo w{};
    w.handle = handle_;
    w.timeout_ns = timeout_ns;
    if (xioctl(fd_, DRM_IOCTL_V3D_WAIT_BO, &w)) fail("WAIT_BO");
}
}  // namespace rpy
