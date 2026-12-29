"""Assemble every QPU kernel into a C++ header. Usage: build.py OUT.h (needs Python 3.12+)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party"))
from videocore7.assembler import *  # noqa: F403,E402
from videocore7.assembler import Assembly, assemble, qpu  # noqa: E402


@qpu
def finish(asm: Assembly) -> None:
    nop(sig=thrsw)
    nop(sig=thrsw)
    nop()
    nop()
    nop(sig=thrsw)
    nop()
    nop()
    nop()


@qpu
def peak_fma(asm: Assembly) -> None:
    """64 fp32 multiply-adds per lane per iteration, no memory traffic. Uniform: iterations."""
    nop(sig=ldunifrf(rf4))
    for i in range(32, 48):
        mov(rf[i], 0)
    mov(rf5, 0)
    with loop as lk:
        for i in range(61):
            if i == 40:
                sub(rf4, rf4, 1, cond="pushz")
            fadd(rf[32 + i % 16], rf[32 + i % 16], rf5).fmul(rf5, rf6, rf7)
        lk.b(cond="anyna")
        for i in range(61, 64):
            fadd(rf[32 + i % 16], rf[32 + i % 16], rf5).fmul(rf5, rf6, rf7)
    finish(asm)


@qpu
def gemm_f16(asm: Assembly, bias: bool, silu: bool, depth: int = 4) -> None:
    """32 pixels x 16 outputs per batch: out = W^T A, fp16 in memory, fp32 accumulation.

    Workgroup x picks the input panel, y the group of 16 outputs. Weights stream through ldunifa,
    so broadcasting a weight to all lanes costs no ALU slot; two fp16 values share each word.
    Strides (bytes) let the same code run 1x1 convolutions on planar images, packed panels
    of larger convolutions, and Winograd products.
    Uniforms: in, in per k, in per x, weights, weights per x, weights per y,
              out, out per output, out per x, K/2, [-log2(e) if silu]
    """
    tx, ty, lane, t, t2 = rf4, rf5, rf6, rf16, rf17
    ra, cs, ax, wa, wx, wy, ro, os, ox, cnt, lg = (rf[i] for i in (7, 8, 18, 19, 20, 21, 10, 11, 22, 9, 23))
    a = [rf12, rf13]
    w = [rf14, rf15]
    acc = [[rf[32 + 2 * j + h] for h in range(2)] for j in range(16)]
    half = ("l", "h")

    mov(tx, rf3.unpack("ul"))
    mov(ty, rf3.unpack("uh"))
    for r in (ra, cs, ax, wa, wx, wy, ro, os, ox, cnt) + ((lg,) if silu else ()):
        nop(sig=ldunifrf(r))
    nop(sig=thrsw)  # lets later TMU reads run without a thread switch each
    nop()
    nop()
    eidx(lane)
    shl(lane, lane, 2)
    umul24(t, tx, ax)
    add(ra, ra, t).umul24(t, tx, wx)
    add(wa, wa, t).umul24(t, ty, wy)
    add(wa, wa, t).umul24(t, tx, ox)
    add(ro, ro, t)
    shl(t2, ty, 4)
    umul24(t2, t2, os)
    add(ro, ro, t2)
    add(ro, ro, lane)
    add(ra, ra, lane)
    mov(unifa, wa)
    for j in range(16):
        bxor(acc[j][0], t, t).sub(acc[j][1], t, t)
    for _ in range(depth):
        mov(tmua, ra).add(ra, ra, cs)
    bxor(t, t, t, sig=ldunifarf(w[0]))
    nop(sig=ldtmu(a[0]))
    nop()
    nop()

    def fma(n: int) -> None:
        k, j, h = n // 32, n % 32 // 2, n % 2
        pj, ph = (n - 1) % 32 // 2, (n - 1) % 2
        sig = None
        if n % 4 == 0:
            sig = ldunifarf(w[(n // 4 + 1) % 2])
        elif n == 18:
            sig = ldtmu(a[1])
        elif n == 50:
            sig = ldtmu(a[0])
        fadd(acc[pj][ph], acc[pj][ph], t, sig=sig).fmul(t, a[k].unpack(half[h]), w[n // 4 % 2].unpack(half[j % 2]))

    with loop as lk:
        for n in range(61):
            if n in (10, 42):
                mov(tmua, ra).add(ra, ra, cs)
            if n == 30:
                sub(cnt, cnt, 1, cond="pushz")
            fma(n)
        lk.b(cond="anyna")
        for n in range(61, 64):
            fma(n)
    fadd(acc[15][1], acc[15][1], t)

    for _ in range(depth - 1):            # a[0] already took one of the prefetched reads
        nop(sig=ldtmu(t2))
    if bias:
        for j in range(16):
            b = w[j // 2 % 2].unpack(half[j % 2])
            fadd(acc[j][0], acc[j][0], b)
            fadd(acc[j][1], acc[j][1], b, sig=ldunifarf(w[(j // 2) % 2]) if j % 2 and j < 15 else None)
            if j == 0:
                nop(sig=ldunifarf(w[1]))
    if silu:                              # x / (1 + 2^(-x log2 e)), four registers at a time around SFU latency
        flat = [r for pair in acc for r in pair]
        s = [rf24, rf25, rf26, rf27]
        for i in range(0, 32, 4):
            x = flat[i:i + 4]
            for q in range(4):
                fmul(s[q], x[q], lg)
            for q in range(4):
                exp(s[q], s[q])
            nop()
            for q in range(4):
                fadd(s[q], s[q], 1.0)
            for q in range(4):
                recip(s[q], s[q])
            nop()
            for q in range(4):
                fmul(x[q], x[q], s[q])
    for j in range(16):
        vfpack(tmud, acc[j][0], acc[j][1])
        mov(tmua, ro).add(ro, ro, os)
    tmuwt()
    barrierid(syncb, sig=thrsw)           # required before exit after an early thread switch
    nop()
    nop()
    finish(asm)


KERNELS = {
    "peak_fma": (peak_fma, ()),
    "gemm": (gemm_f16, (False, False)),
    "gemm_bias": (gemm_f16, (True, False)),
    "gemm_bias_silu": (gemm_f16, (True, True)),
}


def main() -> None:
    out = ["// Generated by kernels/build.py", "#pragma once", "#include <cstdint>", "namespace rpy::qpu {"]
    for name, (fn, args) in KERNELS.items():
        code = assemble(fn, *args)
        out.append(f"inline constexpr uint64_t {name}[] = {{  // {len(code)} instructions")
        out += [f"    {c:#018x}," for c in code]
        out.append("};")
    out.append("}")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
