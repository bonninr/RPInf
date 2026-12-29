// NEON on the board; the same intrinsics emulated (SIMDe, MIT) to run the tests on a PC.
#pragma once
#ifdef __aarch64__
#include <arm_neon.h>
#else
#define SIMDE_ENABLE_NATIVE_ALIASES
#include "arm/neon.h"
#endif
