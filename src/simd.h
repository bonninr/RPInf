// NEON, or the same operations with SSE4.1.
#pragma once
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include "x86_bytes.h"
#endif
