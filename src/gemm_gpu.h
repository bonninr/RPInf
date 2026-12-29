// Uniform block of the gemm QPU kernels; see kernels/build.py.
#pragma once
#include <cstdint>

namespace rpy {
struct GemmUniforms {
    uint32_t in, in_k, in_x, w, w_x, w_y, out, out_o, out_x, half_k;
    float neg_log2e = -1.442695041f;
};
}  // namespace rpy
