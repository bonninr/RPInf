// NEON, or the same operations with SSE4.1.
#pragma once
#ifdef __aarch64__
#include <arm_neon.h>
#ifndef __ARM_FEATURE_DOTPROD
namespace rpy {
// Sums of 4 products each, for processors that have no instruction for it.
inline uint32x4_t vdotq_u32(uint32x4_t s, uint8x16_t a, uint8x16_t b) {
    return vaddq_u32(s, vpaddq_u32(vpaddlq_u16(vmull_u8(vget_low_u8(a), vget_low_u8(b))), vpaddlq_u16(vmull_high_u8(a, b))));
}
}  // namespace rpy
#endif
#else
#include "x86_bytes.h"
#endif
