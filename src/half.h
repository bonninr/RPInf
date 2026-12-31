// Numbers of 16 bits as memory holds them (masks behind src/capi.h, weights in files) for engines that compute in 32 bits, on any processor.
#pragma once
#include <cstdint>
#include <cstring>

namespace rpy {
inline float from_half(uint16_t h) {
    uint32_t v = uint32_t(h & 0x7fff) << 13;
    float f;
    if (v >= 0x7c00u << 13) v += 112u << 23, v |= 0x7f800000u, memcpy(&f, &v, 4);    // infinite or not a number
    else if (v < 0x400u << 13) f = float(h & 0x3ff) * (1.f / (1 << 24));
    else v += 112u << 23, memcpy(&f, &v, 4);
    return h >> 15 ? -f : f;
}
// Rounds to the nearest, to the even one in the middle; what is too large becomes infinite.
inline uint16_t to_half(float f) {
    uint32_t v;
    memcpy(&v, &f, 4);
    const uint32_t sign = v >> 16 & 0x8000;
    v &= 0x7fffffff;
    if (v > 0x7f800000) return uint16_t(sign | 0x7e00);
    if (v >= 0x477ff000) return uint16_t(sign | 0x7c00);
    if (v < 0x38800000) {                                   // below 2^-14 a step is 2^-24: adding 1/2 rounds to it
        float a;
        memcpy(&a, &v, 4), a += 0.5f, memcpy(&v, &a, 4);
        return uint16_t(sign | (v - 0x3f000000));
    }
    const uint32_t rest = v & 0x1fff, h = (v - (112u << 23)) >> 13;
    return uint16_t(sign | (h + (rest > 0x1000 || (rest == 0x1000 && h & 1))));
}
}  // namespace rpy
