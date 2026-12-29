#!/usr/bin/env bash
# Generate the kernels here, build and test on the Pi. Usage: PI=user@host tools/pi.sh [ssh options]
# RUN overrides the command executed in ~/rpinf after the build, all tests that need no files; WITH_MODELS=1 also copies models/ and tests YOLO9-t.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PI:?set PI=user@host}"
RUN=${RUN:-'for t in test_kernels test_wino test_dot test_layers test_tokens test_engine test_picture test_track test_watch test_draw test_flow; do
    build/$t > build/$t.txt 2>&1 && echo "$t: passed" || { echo "$t: FAILED, see build/$t.txt"; bad=1; }; done
  [ ! -d models ] || for s in 320 416 640; do build/test_model models/yolo9t-$s.rpy models/ref-$s.bin 4 -p || bad=1; done; exit ${bad:-0}'}
mkdir -p build
python kernels/neon.py build/neon_kernels.S
python kernels/build.py build/kernels.h
if grep -lrI $'\r' src apps kernels/*.py tests tools build/kernels.h build/neon_kernels.S; then echo "CRLF found"; exit 1; fi
tar -cf - src apps tests tools build/kernels.h build/neon_kernels.S ${WITH_MODELS:+models} | ssh "$@" "$PI" "mkdir -p ~/rpinf && cd ~/rpinf && tar -xmf - && set -e
  F='-std=c++20 -O3 -Wall -Wextra -mcpu=cortex-a76 -pthread -Isrc -Ibuild'
  for f in src/model.cpp src/exact.cpp src/engine.cpp src/lazy.cpp src/detect.cpp src/gate.cpp src/tokens.cpp src/v3d.cpp src/video.cpp src/hevc.cpp build/neon_kernels.S; do echo \$f; done | xargs -P3 -I{} sh -c 'g++ '\"\$F\"' -c {} -o build/\$(basename {}).o'
  E='build/model.cpp.o build/exact.cpp.o build/engine.cpp.o build/lazy.cpp.o build/detect.cpp.o build/gate.cpp.o build/tokens.cpp.o build/v3d.cpp.o build/neon_kernels.S.o' V='build/video.cpp.o build/hevc.cpp.o'
  g++ \$F apps/rpy.cpp \$E \$V -o build/rpy
  for t in test_kernels test_wino test_dot test_layers test_tokens test_engine test_lazy test_model test_detect precision run_exact test_picture test_track test_watch test_draw test_flow test_video run_images test_gemm bench_kernel bench_dot bench_dotparts bench_ops bench_parts bench_tokens bench_picture bench_video bench_watch bench_lazy; do echo \$t; done |
    xargs -P3 -I{} sh -c 'g++ '\"\$F\"' tests/{}.cpp '\"\$E \$V\"' -o build/{}'
  set +e; ( $RUN ); echo \"exit \$?\"; vcgencmd get_throttled; vcgencmd measure_temp"
