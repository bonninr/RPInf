"""Generate the Cortex-A76 fp16 micro-kernels as assembly. Usage: neon.py OUT.S

rpy_gemm_{b,n,p}{T}x{O}{,_silu,_relu}: T pixels x O outputs, T = 1..8, O = 8 or 16.

    void f(const f16* const* rows, size_t ks, size_t k8, const f16* w, f16* out, size_t os, f16 floor);

rows: ks x T pointers, each to 8 * k8 consecutive input channels of one pixel; for p kernels T more, to the O values to add
w:    [O biases (b kernels only)] [ks * 8 * k8] [O]
out:  O consecutive channels per pixel, pixels os bytes apart
floor: here and in the other kernels with ReLU: the smallest output, max(x, floor)

Written as assembly because GCC turns by-element multiplies of the intrinsics into dup + fmla and loses half the speed.
"""
import bisect
import random
import re
import struct
import sys

# SiLU(x) = max(x, 0) - r(|x|), r(a) = a / (1 + e^a) = c0 + a (c1 + a c2) on 16 segments chosen by the high byte of
# (a + 1): four per octave, r = 0 from a = 15 on. Coefficients (fp16 bits) minimise the worst error over all fp16 inputs.
# From a = 15 on the lookup gives subnormal numbers, which count as zero (FlushSubnormals in src/neon.h).
SILU = [
    0x0000, 0x1481, 0x2022, 0x2731, 0x2dc1, 0x3371, 0x3646, 0x381a, 0x388f, 0x37ca, 0x356a, 0x32ac, 0x2de6, 0x264d, 0x13fb, 0x0400,
    0x37ff, 0x37de, 0x376d, 0x3694, 0x34af, 0x2e7d, 0xabb1, 0xb10e, 0xb24b, 0xb0fe, 0xae2b, 0xaac0, 0xa512, 0x9c7d, 0x84d2, 0x80c6,
    0xb3ef, 0xb373, 0xb293, 0xb173, 0xaf45, 0xaa4e, 0xa047, 0x21e3, 0x249f, 0x22b2, 0x1f3f, 0x1afb, 0x146a, 0x0a72, 0x0000, 0x0000,
]
SILU = [[int(v) for v in row] for row in (SILU[:16], SILU[16:32], SILU[32:])]


def silu(regs):
    """In place, constants in v0-v8 (see silu_constants), clobbers v9-v12."""
    o = []
    for x in regs:
        o += [f"fabs v9.8h, v{x}.8h", "fadd v10.8h, v9.8h, v6.8h", "trn2 v10.16b, v10.16b, v10.16b", "add v10.16b, v10.16b, v7.16b",
              "tbl v12.16b, {v4.16b, v5.16b}, v10.16b", "tbl v11.16b, {v2.16b, v3.16b}, v10.16b", "tbl v10.16b, {v0.16b, v1.16b}, v10.16b",
              "fmla v11.8h, v12.8h, v9.8h", f"fmax v{x}.8h, v{x}.8h, v8.8h", "fmla v10.8h, v11.8h, v9.8h", f"fsub v{x}.8h, v{x}.8h, v10.8h"]
    return o


# The core looks only about 50 vector operations ahead, less than the latency of a few chains such as SiLU needs. So
# independent chains are interleaved here, in the order in which an ideal core would start their instructions.
LATENCY = {"fmla": 4, "fmls": 4, "fmul": 3, "ldr": 5, "ldp": 5}
UPDATES = {"fmla", "fmls", "sdot", "sqxtn2"}    # instructions that also read their first operand


def instruction(line, chain):
    """Operation, vector and memory slots, registers written and read, places in memory that other chains may use."""
    op, rest = line.split(None, 1)
    r = [x if x[:2] == "@@" else f"{x}/{chain}" if x[0] == "@" else f"#{x}" for x in re.findall(r"\b[vqd](\d+|@+\w+)", rest)]
    n = {"str": 0, "stp": 0, "ldp": 2}.get(op, 1)
    v, m = {"ldr": (0, 1), "ldp": (0, 2), "str": (1, 1), "stp": (2, 2)}.get(op, (1, 0))
    return op, v, m, set(r[:n]), set(r[n:] + (r[:n] if op in UPDATES else [])), re.findall(r"\[(?:sp|x16|x17)[^\]]*\]", rest)


class Schedule:
    def __init__(self, chains, free, dying):
        self.free, self.dying, self.count = sorted(free), set(dying), {}
        self.items, self.after = [], []         # (line, vector slots, memory slots, chain, registers, registers new here); [(later one, cycles between)]
        self.before, writer, readers = [], {}, {}
        for k, line in ((k, l) for k, c in enumerate(chains) for l in c):
            op, v, m, d, u, places = instruction(line, k)
            i, wait, stored = len(self.items), {}, op in ("str", "stp")
            for r in u | set([] if stored else places):
                if r in writer:
                    j, latency, by = writer[r]
                    wait[j] = max(wait.get(j, 0), 5 if r[0] == "[" else 2 if r in d and by in ("fmla", "fmls") else latency)    # sums are passed on early
                readers.setdefault(r, []).append(i)
            for r in d | set(places if stored else []):
                for j in readers.get(r, []) + ([writer[r][0]] if r in writer else []):
                    wait.setdefault(j, 0)
                writer[r], readers[r] = (i, LATENCY.get(op, 2), op), []
            wait.pop(i, None)
            for j, cycles in wait.items():
                self.after[j].append((i, cycles))
            self.items.append((line, v, m, k, list(d | u), [r for r in d if r[0] == "@" and r not in self.count]))
            self.after.append([])
            self.before.append(len(wait))
            for r in d | u:
                self.count[r] = self.count.get(r, 0) + 1
        self.height = [0] * len(self.items)     # cycles from here to the end
        for i in reversed(range(len(self.items))):
            self.height[i] = max([c + self.height[j] for j, c in self.after[i]], default=0)

    def attempt(self, order, weight, noise, spare, ahead, limit):
        """order: of the chains, the first `ahead` unfinished ones take part and all but the first leave `spare` registers free; weight: of that order."""
        rank = {k: i for i, k in enumerate(order)}
        value = [weight * rank[item[3]] - h + x for item, h, x in zip(self.items, self.height, noise)]
        before, start, free, count, place, out, cycle = self.before[:], [0] * len(value), self.free[:], dict(self.count), {}, [], 0
        ready, left = sorted((value[i], i) for i, n in enumerate(before) if not n), [0] * len(order)
        for item in self.items:
            left[item[3]] += 1
        while len(out) < len(value):
            vector, memory, width, active = 2, 2, 4, [k for k in order if left[k]][:ahead]
            q = 0
            while q < len(ready) and width:
                i = ready[q][1]
                line, v, m, k, regs, new = self.items[i]
                last = [r for r in regs if count[r] == 1 and (r[0] == "@" or int(r[1:]) in self.dying)]
                if start[i] > cycle or k not in active or v > vector or m > memory or max(1, v, m) > width or new and len(new) > len(free) + len(last) - (spare if k != active[0] else 0):
                    q += 1
                    continue
                vector, memory, width = vector - v, memory - m, width - max(1, v, m)
                names = {r.split("/")[0]: place[r] for r in regs if r in place}
                free = sorted(free + [place.pop(r) if r[0] == "@" else int(r[1:]) for r in last])     # a result may take the place of a source
                for r in new:
                    place[r] = names[r.split("/")[0]] = free.pop(0)
                for r in regs:
                    count[r] -= 1
                out.append(re.sub(r"@+\w+", lambda t: str(names[t.group(0)]), line))
                left[k] -= 1
                del ready[q]
                for j, cycles in self.after[i]:
                    start[j] = max(start[j], cycle + cycles)
                    before[j] -= 1
                    if not before[j]:
                        bisect.insort(ready, (value[j], j))
                q = 0
            cycle += 1
            if cycle >= limit:
                return None
        return cycle, out


def schedule(chains, free, dying=(), rounds=100, seed=1):
    """Merge chains of instructions. v@name is a register to choose from free, or from dying once those are no longer used.
    v@@name is one that several chains use. The result is that of one chain after the other. The shortest of some random orders."""
    s, rng, best = Schedule(chains, free, dying), random.Random(seed), None
    for _ in range(rounds):
        spread, noise = rng.choice((0, 0.5, 1, 2)), rng.choice((0, 0, 1, 2))
        order = sorted(range(len(chains)), key=lambda k: k + rng.gauss(0, spread))
        best = s.attempt(order, rng.choice((0, 1, 2, 3, 5, 8, 12)), [rng.gauss(0, noise) for _ in s.items], rng.randrange(8), rng.randrange(1, len(chains) + 1), best[0] if best else 1000) or best
    return best[1]


def silu_chain(x):
    """silu for schedule: x is the register's name, the other registers are chosen there."""
    return [f"fabs v@a.8h, v{x}.8h", "fadd v@i.8h, v@a.8h, v6.8h", "trn2 v@i.16b, v@i.16b, v@i.16b", "add v@i.16b, v@i.16b, v7.16b",
            "tbl v@s.16b, {v4.16b, v5.16b}, v@i.16b", "tbl v@r.16b, {v2.16b, v3.16b}, v@i.16b", "tbl v@i.16b, {v0.16b, v1.16b}, v@i.16b",
            "fmla v@r.8h, v@s.8h, v@a.8h", f"fmax v{x}.8h, v{x}.8h, v8.8h", "fmla v@i.8h, v@r.8h, v@a.8h", f"fsub v{x}.8h, v{x}.8h, v@i.8h"]


def tables(rows):               # low bytes, then high bytes, for tbl
    return [".byte " + ", ".join(f"0x{v >> s & 255:02x}" for v in row) for row in rows for s in (0, 8)]


def silu_constants():
    return tables(SILU) + [".hword " + ", ".join(["0x3c00"] * 8), ".byte " + ", ".join(["0xc4, 0xd4"] * 8)]


SAVE = ["stp d8, d9, [sp, #-64]!", "stp d10, d11, [sp, #16]", "stp d12, d13, [sp, #32]", "stp d14, d15, [sp, #48]"]
RESTORE = ["ldp d10, d11, [sp, #16]", "ldp d12, d13, [sp, #32]", "ldp d14, d15, [sp, #48]", "ldp d8, d9, [sp], #64"]
NONE, SILU_ACT, RELU, GELU = range(4)   # as in the model file
SUFFIX = "", "_silu", "_relu", "_gelu"
SILU_LOAD = ["adrp x9, rpy_silu_constants", "add x9, x9, :lo12:rpy_silu_constants", "ldp q0, q1, [x9]", "ldp q2, q3, [x9, #32]",
             "ldp q4, q5, [x9, #64]", "ldp q6, q7, [x9, #96]", "movi v8.2d, #0"]


def function(name, body):
    return [f".global {name}", f".type {name}, %function", ".p2align 6", f"{name}:"] + body + [f".size {name}, .-{name}"]


def gemm(T, O, kind, act):
    n = O // 8
    name = f"rpy_gemm_{kind}{T}x{O}{SUFFIX[act]}"
    acc = [[16 + t * n + j for j in range(n)] for t in range(T)]
    w = [T + j for j in range(n)]
    save = act == SILU_ACT or max(w) > 7
    o = (SAVE[:] if save else []) + ["fmov w16, h0"] * (act == RELU)
    if kind == "b":             # added at the end: starting from register copies of it slows the first hundred cycles
        o += ["mov x15, x3", f"add x3, x3, #{16 * n}"]
    o += [f"movi v{r}.2d, #0" for a in acc for r in a]
    o.append("1:")
    for t in range(0, T - 1, 2):
        o.append(f"ldp x{6 + t}, x{7 + t}, [x0], #16")
    if T % 2:
        o.append(f"ldr x{5 + T}, [x0], #8")
    o += ["mov x14, x2", ".p2align 4", "2:"]
    o += [f"ldr q{t}, [x{6 + t}], #16" for t in range(T)]
    for lane in range(8):
        o.append(f"ldp q{w[0]}, q{w[1]}, [x3], #32" if n == 2 else f"ldr q{w[0]}, [x3], #16")
        o += [f"fmla v{acc[t][j]}.8h, v{w[j]}.8h, v{t}.h[{lane}]" for t in range(T) for j in range(n)]
    o += ["subs x14, x14, #1", "b.ne 2b", "subs x1, x1, #1", "b.ne 1b"]
    if kind == "b":
        o.append(f"ldp q{w[0]}, q{w[1]}, [x15]" if n == 2 else f"ldr q{w[0]}, [x15]")
        o += [f"fadd v{acc[t][j]}.8h, v{acc[t][j]}.8h, v{w[j]}.8h" for t in range(T) for j in range(n)]
    if kind == "p":
        for t in range(T):
            o += ["ldr x15, [x0], #8", f"ldp q{w[0]}, q{w[1]}, [x15]" if n == 2 else f"ldr q{w[0]}, [x15]"]
            o += [f"fadd v{acc[t][j]}.8h, v{acc[t][j]}.8h, v{w[j]}.8h" for j in range(n)]
    if act == SILU_ACT:
        o += SILU_LOAD
        o += silu([r for a in acc for r in a])
    if act == RELU:
        o += ["dup v0.8h, w16"] + [f"fmax v{r}.8h, v{r}.8h, v0.8h" for a in acc for r in a]
    for a in acc:
        o.append(f"stp q{a[0]}, q{a[1]}, [x4]" if n == 2 else f"str q{a[0]}, [x4]")
        o.append("add x4, x4, x5")
    return function(name, o + (RESTORE if save else []) + ["ret"])


# ---- Winograd F(4x4, 3x3) at points 0, +-a, +-b, infinity with a, b = 3/4, 3/2 ----
# 1, 2 would save a few additions, but make the rounding errors three times as large and those of 8-bit products half as large again.
WINO = [2.25, 0.5625, 2.8125, 1.265625, 0.75, 1.5, 1.6875, 0.84375]     # b2, a2, a2 + b2, a2 b2, a, b, a b2, a2 b
WINO_OUT = [4] + [0.75 ** i for i in range(1, 6)] + [2, 8]              # powers of a; the last one follows
WINO_TILES = 10                                                         # multiplied at once: 20 accumulators, 10 inputs, 2 weights
# SiLU as above, but r(a) = c0 + a c1 on 16 segments chosen by the high byte of a + 0.625: at most 0.0022 off, a sixth less work.
QUICK_SILU = [
    [0x0ff9, 0x2034, 0x25f4, 0x2b3b, 0x2fb5, 0x3237, 0x344c, 0x35b6, 0x36d4, 0x36ec, 0x364c, 0x34d9, 0x31da, 0x2e57, 0x2a6f, 0x24b4],
    [0x3780, 0x3683, 0x358c, 0x342e, 0x3111, 0x2cb6, 0x1f5d, 0xab35, 0xae0a, 0xae38, 0xad5b, 0xab56, 0xa798, 0xa324, 0x9e62, 0x97db]]


def halves(v):
    return ".hword " + ", ".join(f"0x{struct.unpack('<H', struct.pack('<e', x))[0]:04x}" for x in v)


def wino_address(first, step):
    """36 frequencies, step bytes apart: registers for the first of each row and for 1 to 5 steps; code to set them up."""
    rows, steps = [first] + [f"x{i}" for i in range(6, 11)], [step] + [f"x{i}" for i in range(11, 15)]
    o = [f"add {steps[1]}, {step}, {step}", f"add {steps[2]}, {steps[1]}, {step}", f"lsl {steps[3]}, {step}, #2", f"add {steps[4]}, {steps[3]}, {step}"]
    o += [l for a, b in zip(rows, rows[1:]) for l in (f"add {b}, {a}, {steps[4]}", f"add {b}, {b}, {step}")]
    return o, rows, lambda f: f"[{rows[f // 6]}" + (f", {steps[f % 6 - 1]}]" if f % 6 else "]")


def with_pointers(lines, table, index, pool):
    """Replace [P<i>] by the address table[i] + index; pointers are loaded into registers of pool for as long as they are used."""
    o, held, pool = [], {}, list(pool)
    number = [int(m.group(1)) if (m := re.search(r"\[P(\d+)\]", l)) else None for l in lines]
    for i, (l, n) in enumerate(zip(lines, number)):
        if n is not None:
            if n not in held:
                held[n] = pool.pop(0)
                o.append(f"ldr {held[n]}, [{table}, #{8 * n}]")
            l = l.replace(f"[P{n}]", f"[{held[n]}, {index}]")
            if n not in number[i + 1:]:
                pool.append(held.pop(n))
        o.append(l)
    return o


def wino_six(x, names):
    """Input transform of one row or column. x: addresses or registers of the inputs, for 4 two of them, registers of 4 and 5 are overwritten; names: registers of the results.
    f0 = x4 - (a2 + b2) x2 + a2 b2 x0, f1 and f2 = (x4 - b2 x2) +- a (x3 - b2 x1), f3 and f4 = (x4 - a2 x2) +- b (x3 - a2 x1), f5 = x5 - (a2 + b2) x3 + a2 b2 x1"""
    o, f = [], list(names)

    def get(v, name):
        if v[0] == "@":
            return v
        o.append(f"ldr q{name}, {v}")
        return name
    f[0], x2, x0 = get(x[4][0], f[0]), get(x[2], "@x2"), get(x[0], "@x0")
    o += [f"fmls v{f[0]}.8h, v{x2}.8h, v0.h[2]", f"fmla v{f[0]}.8h, v{x0}.8h, v0.h[3]"]
    x1, x3 = get(x[1], "@x1"), get(x[3], "@x3")
    for p in (1, 3):
        f[p + 1] = get(x[4][1], f[p + 1])
        o += [f"fmls v{f[p + 1]}.8h, v{x2}.8h, v0.h[{p // 2}]", f"fmul v@o{p}.8h, v{x3}.8h, v0.h[{4 + p // 2}]", f"fmls v@o{p}.8h, v{x1}.8h, v0.h[{6 + p // 2}]"]
        o += [f"fadd v{f[p]}.8h, v{f[p + 1]}.8h, v@o{p}.8h", f"fsub v{f[p + 1]}.8h, v{f[p + 1]}.8h, v@o{p}.8h"]
    f[5] = get(x[5], f[5])
    return o + [f"fmls v{f[5]}.8h, v{x3}.8h, v0.h[2]", f"fmla v{f[5]}.8h, v{x1}.8h, v0.h[3]"], f


def stores(lines, regs, place):
    """Store each register right after the last instruction that writes it."""
    o = list(lines)
    for i, r in enumerate(regs):
        last = max(k for k, l in enumerate(o) if re.match(rf"\w+ [vq]{re.escape(r)}\b", l))
        o.insert(last + 1, f"str q{r}, {place(i)}")
    return o


def plain_stores(lines, temporary):
    """Compute the addresses of stores first: a store to [register, register] costs more than an additional cycle of the vector units."""
    return [x for l in lines for m in [re.match(r"(str q\d+), \[(\w+), (x\d+)\]", l)] for x in ([f"add {temporary}, {m[2]}, {m[3]}", f"{m[1]}, [{temporary}]"] if m else [l])]


def wino_start():
    """void rpy_wino_start(const f16* const* pixels, f16* carry, size_t vectors)

    What rpy_wino_in finds in carry: the vertical transforms of the first two columns of a tile. pixels: 6 for each column."""
    chains = []
    for c in range(2):
        x = [f"[P{6 * c + r}]" for r in range(6)]
        chains.append(stores(*wino_six([*x[:4], [x[4], x[4]], x[5]], [f"@f{f}" for f in range(6)]), lambda f: f"[x1, #{16 * f + 96 * c}]"))
    o = ["adrp x15, rpy_wino_constants", "ldr q0, [x15, :lo12:rpy_wino_constants]", "mov x15, #0", "1:"]
    o += with_pointers(schedule(chains, [*range(1, 8), *range(16, 32)]), "x0", "x15", [f"x{i}" for i in range(3, 15)])
    return function("rpy_wino_start", o + ["add x15, x15, #16", "add x1, x1, #384", "subs x2, x2, #1", "b.ne 1b", "ret"])


def wino_in():
    """void rpy_wino_in(const WinoIn* s, f16* out)      see src/nhwc.h

    out[f * step + t * tile_step + vector]. carry: 24 vectors per vector of channels. The last two columns of a tile are the first two of the
    next one: their vertical transforms stay there. Two halves, read and written in turn."""
    def place(column, f):                # of the vertical transform of a tile's column
        return f"[x{16 + column // 4}, #{16 * f + 96 * (column % 4)}]"
    column = ["x15", "x26", "x27", "x28"]

    def vertical(c):                     # the results also stay in registers
        x = [f"[x{20 + r}, {column[c - 2]}]" for r in range(6)]
        lines, regs = wino_six([*x[:4], [x[4], x[4]], x[5]], [f"@@c{c}{f}" for f in range(6)])
        return stores(lines, regs, lambda f: place(c, f)) if c > 3 else lines

    def horizontal(r):
        x = [place(0, r), place(1, r), f"@@c2{r}", f"@@c3{r}", [f"@@c4{r}", place(4, r)], f"@@c5{r}"]
        return stores(*wino_six(x, [f"@f{f}" for f in range(6)]), lambda i: at(6 * r + i))
    address, rows, at = wino_address("x1", "x3")
    saved = [f"d{8 + i}, d{9 + i}, [sp, #{8 * i}]" for i in range(0, 8, 2)] + [f"x{19 + i}, x{20 + i}, [sp, #{64 + 8 * i}]" for i in range(0, 10, 2)]
    o = ["sub sp, sp, #144"] + [f"stp {l}" for l in saved]
    o += ["ldp x20, x21, [x0]", "ldp x22, x23, [x0, #16]", "ldp x24, x25, [x0, #32]", "ldp x26, x2, [x0, #48]", "ldp x3, x4, [x0, #64]", "ldp x5, x16, [x0, #80]", "ldr x17, [x0, #96]"]
    o += address + ["adrp x15, rpy_wino_constants", "ldr q0, [x15, :lo12:rpy_wino_constants]", "add x17, x16, x17", "lsl x2, x2, #4", "sub x5, x5, x2", "mov x15, #0", "lsl x27, x26, #1", "add x28, x27, x26"]
    o += [".p2align 4", "2:"] + plain_stores(schedule([vertical(c) for c in (4, 5, 3, 2)] + [horizontal(r) for r in range(6)], list(range(1, 32))), "x19")
    o += [f"add {r}, {r}, #16" for r in column + rows] + ["add x16, x16, #384", "add x17, x17, #384", "cmp x15, x2", "b.ne 2b"]
    o += [f"sub {r}, {r}, x2" for r in column] + ["sub x16, x16, x2, lsl #4", "sub x17, x17, x2, lsl #4", "sub x19, x16, x2, lsl #3", "sub x16, x17, x2, lsl #3", "mov x17, x19"]
    o += [f"add {r}, {r}, x5" for r in rows] + [f"add x{r}, x{r}, x26, lsl #2" for r in range(20, 26)] + ["subs x4, x4, #1", "b.ne 2b"]
    return function("rpy_wino_in", o + [f"ldp {l}" for l in saved] + ["add sp, sp, #144", "ret"])


def quick_silu(x):
    """silu for schedule with straight lines between the 16 points: at most 0.0022 off. Constants in v1-v7."""
    return [f"fabs v@a.8h, v{x}.8h", "fadd v@i.8h, v@a.8h, v5.8h", "trn2 v@i.16b, v@i.16b, v@i.16b", "add v@i.16b, v@i.16b, v6.16b", "tbl v@s.16b, {v3.16b, v4.16b}, v@i.16b",
            "tbl v@i.16b, {v1.16b, v2.16b}, v@i.16b", "fmla v@i.8h, v@s.8h, v@a.8h", f"fmax v{x}.8h, v{x}.8h, v7.8h", f"fsub v{x}.8h, v{x}.8h, v@i.8h"]


def wino_out(kind, plus):
    """void rpy_wino_out(const f16* in, const WinoOut* s, const f16* bias, f16 floor)      see src/nhwc.h

    With b = 2 a: y0 = m0 + s + t, y1 / a = d + 2 e, y2 / a2 = s + 4 t, y3 / a3 = m5 / a3 + d + 8 e where s, d = m1 +- m2 and t, e = m3 +- m4.
    The powers of a follow at the end, together with the bias; the weights contain 1 / a3 of m5.
    The last column waits in memory for the second half, to leave registers for SiLU."""
    act = kind == SILU_ACT
    address, rows, at = wino_address("x0", "x1")
    column, more = ["", ", x24", ", x25", ", x26"], ["", ", x16", ", x17", ", x19"]
    wait = lambda r: f"[sp, #{16 * r + 160}]"

    def four(m, y):                      # m, y: names; the last result is made in m5
        return [f"fadd v{y[2]}.8h, v{m[1]}.8h, v{m[2]}.8h", f"fsub v{y[1]}.8h, v{m[1]}.8h, v{m[2]}.8h", f"fadd v@t.8h, v{m[3]}.8h, v{m[4]}.8h", f"fsub v@e.8h, v{m[3]}.8h, v{m[4]}.8h",
                f"fadd v{y[0]}.8h, v{m[0]}.8h, v{y[2]}.8h", f"fadd v{m[5]}.8h, v{m[5]}.8h, v{y[1]}.8h", f"fmla v{y[2]}.8h, v@t.8h, v0.h[0]", f"fmla v{y[1]}.8h, v@e.8h, v0.h[6]",
                f"fadd v{y[0]}.8h, v{y[0]}.8h, v@t.8h", f"fmla v{m[5]}.8h, v@e.8h, v0.h[7]"]

    def finish(y, r, c):
        power = ["", "v0.h[1]", "v0.h[2]", "v0.h[3]", "v0.h[4]", "v0.h[5]", "v8.h[0]"][r + c]
        o = ["ldr q@v, [x2]", f"fmla v@v.8h, v{y}.8h, {power}" if power else f"fadd v@v.8h, v@v.8h, v{y}.8h"] + (quick_silu("@v") if act else ["fmax v@v.8h, v@v.8h, v7.8h"] if kind == RELU else [])
        return o + ([f"ldr q@p, [x{27 + r}{more[c]}]", "fadd v@v.8h, v@v.8h, v@p.8h"] if plus else []) + [f"str q@v, [x{20 + r}{column[c]}]"]
    chains = []
    for r in range(6):                   # the results of a row are named after their place
        m = [f"@m{i}" for i in range(5)] + [f"@@r{r}c3"]
        chains.append([f"ldr q{m[i]}, {at(6 * r + i)}" for i in range(6)] + stores(four(m, [f"@@r{r}c{c}" for c in range(3)]), m[5:] if act else [], lambda _: wait(r)))
    for c in range(4):
        apart = act and c == 3
        m = [f"@m{r}" if apart else f"@@r{r}c{c}" for r in range(5)] + [f"@@y3{c}" if apart else f"@@r5c{c}"]
        chains.append(([f"ldr q{m[r]}, {wait(r)}" for r in range(6)] if apart else []) + four(m, [f"@@y{r}{c}" for r in range(3)]))
        chains += [finish(y, r, c) for r, y in enumerate([f"@@y{r}{c}" for r in range(3)] + m[5:])]
    saved = [f"d{8 + i}, d{9 + i}, [sp, #{8 * i}]" for i in range(0, 8, 2)] + [f"x{19 + i}, x{20 + i}, [sp, #{64 + 8 * i}]" for i in range(0, 10, 2)] + ["x29, x30, [sp, #144]"]
    o = ["sub sp, sp, #256"] + [f"stp {l}" for l in saved] + (["dup v7.8h, v0.h[0]"] if kind == RELU else ["movi v7.2d, #0"] if kind else [])
    o += ["adrp x9, rpy_wino_constants", "add x9, x9, :lo12:rpy_wino_constants", "ldr q0, [x9, #16]", "ldr h8, [x9, #32]"]
    o += ["ldp q1, q2, [x9, #48]", "ldp q3, q4, [x9, #80]", "ldp q5, q6, [x9, #112]"] if act else []
    o += ["mov x5, x1", "ldp x1, x20, [x5]", "ldp x15, x24, [x5, #16]", "ldp x3, x4, [x5, #56]"] + (["ldp x27, x16, [x5, #32]", "ldr x19, [x5, #48]"] if plus else [])
    o += ["lsl x3, x3, #4"] + [f"add x{21 + r}, x{20 + r}, x15" for r in range(3)] + ([f"add x{28 + r}, x{27 + r}, x16" for r in range(3)] if plus else [])
    o += ["mov x15, #0", "lsl x25, x24, #1", "add x26, x25, x24"] + (["mov x16, x19", "lsl x17, x16, #1", "add x19, x17, x16"] if plus else []) + address
    pixels = [(f"x{20 + r}", "x24") for r in range(4)] + [(f"x{27 + r}", "x16") for r in range(4) if plus]
    o += [".p2align 4", "1:"] + plain_stores(schedule(chains, list(range(9, 32)) + ([] if act else list(range(1, 7 if kind else 8)))), "x5") + [f"add {r}, {r}, #16" for r in rows + ["x2", "x15"] + [p for p, _ in pixels]] + ["cmp x15, x3", "b.ne 1b"]
    o += ["mov x15, #0", "sub x2, x2, x3"] + [l for p, step in pixels for l in (f"sub {p}, {p}, x3", f"add {p}, {p}, {step}, lsl #2")]
    return function(f"rpy_wino_out{SUFFIX[kind]}{'_plus' if plus else ''}", o + ["subs x4, x4, #1", "b.ne 1b"] + [f"ldp {l}" for l in saved] + ["add sp, sp, #256", "ret"])


def wino_multiply(T, O):
    """void rpy_wino_mul{T}x{O}(const f16* x, const f16* w, f16* y, size_t k, size_t step, size_t n), sizes in bytes

    y[n][T][O] = x[n][T][k] w[n][k][O] for n frequencies; tiles of x are k apart, frequencies step apart.
    One routine without calls and tables of pointers: with 16 channels these cost half as much as the multiplications.
    Inputs are loaded one step ahead, each right after its last use: a row of loads would leave the vector units idle.
    The last of these loads reads the frequency after the last one and is not used."""
    n, tile = O // 8, [f"x{8 + t}" for t in range(T)]
    w = [T + j for j in range(n)]
    acc = [[32 - (T - t) * n + j for j in range(n)] for t in range(T)]
    at, end, ahead = "x6", "x7", "x0"

    def eight_inputs(first):
        o = [f"add {at}, {at}, #16", f"cmp {at}, {end}", f"csel {at}, {at}, {ahead}, ne"]
        for lane in range(8):
            o.append(f"ldp q{w[0]}, q{w[1]}, [x1], #32" if n == 2 else f"ldr q{w[0]}, [x1], #16")
            for t in range(T):
                o += [f"{'fmla' if lane or not first else 'fmul'} v{r}.8h, v{v}.8h, v{t}.h[{lane}]" for r, v in zip(acc[t], w)]
                o += [f"ldr q{t}, [{tile[t]}, {at}]"] if lane == 7 else []
        return o

    o = SAVE + [f"mov {tile[0]}, x0"] + [f"add {b}, {a}, x3" for a, b in zip(tile, tile[1:])]
    o += [f"ldr q{t}, [{tile[t]}]" for t in range(T)] + [f"mov {at}, #0"]
    o += ["1:", f"add {end}, {at}, x3", f"add {ahead}, {at}, x4"] + eight_inputs(True)
    o += ["b.eq 3f", ".p2align 4", "2:"] + eight_inputs(False) + ["b.ne 2b", "3:"]
    o += [f"stp q{a[0]}, q{a[1]}, [x2], #32" if n == 2 else f"str q{a[0]}, [x2], #16" for a in acc]
    return function(f"rpy_wino_mul{T}x{O}", o + ["subs x5, x5, #1", "b.ne 1b"] + RESTORE + ["ret"])


def depthwise_start(act):
    return SAVE + (SILU_LOAD if act == SILU_ACT else ["dup v8.8h, v0.h[0]"])


def depthwise_finish(act, regs):
    return (silu(regs) if act == SILU_ACT else [f"fmax v{r}.8h, v{r}.8h, v8.8h" for r in regs] if act else []) + [l for r in regs for l in (f"str q{r}, [x2]", "add x2, x2, x4")]


def advance(p, s, steps):
    """Pointer p moves by so many steps of s bytes, 2 or 4 are one instruction."""
    n, o = abs(steps), []
    for k in (4, 2, 1):
        o += [f"{'add' if steps > 0 else 'sub'} {p}, {p}, {s}" + (f", lsl #{k // 2}" if k > 1 else "")] * (n // k)
        n %= k
    return o


def depthwise(stride, act):
    """void rpy_dw3s{stride}(const f16* const* rows /* 3 */, const f16* w, f16* out, size_t step_bytes, size_t out_step_bytes, size_t n, const size_t* row_step, f16 floor)
    n pixels along a row of one vector of channels; rows point at the first input of each row of the filter.
    The sums of two pixels are mixed with the activation of the two before them: one after the other the core would mostly wait."""
    o = depthwise_start(act) + ["ldp x7, x8, [x0]", "ldr x9, [x0, #16]", "ldp x10, x11, [x6]", "ldr x12, [x6, #16]"]
    o += [f"ldp q{16 + 2 * i}, q{17 + 2 * i}, [x1, #{32 * i}]" for i in range(5)]

    def sums(n):                         # accumulators v26-v28 and v29-v31, inputs v15; the results go to v13 and v14
        out, last, columns = [], [], (n - 1) * stride + 3
        for r in range(3):
            p, s, w = f"x{7 + r}", f"x{10 + r}", 16 + 3 * r
            for col in range(columns):
                out += [f"ldr q15, [{p}]"] + ([f"add {p}, {p}, {s}"] if col < columns - 1 else [])
                for i in range(n):
                    tap = col - i * stride
                    if 0 <= tap < 3:
                        v = 26 + 3 * i + tap
                        if not r and not tap:
                            out.append(f"ldr q{v}, [x1, #144]")
                        out.append(f"{'fmla' if r or not tap else 'fmul'} v{v}.8h, v15.8h, v{w + tap}.8h")
            out += advance(p, s, n * stride - columns + 1)
        for i in range(n):
            out.append(f"fadd v{26 + 3 * i}.8h, v{26 + 3 * i}.8h, v{27 + 3 * i}.8h")
            last.append(f"fadd v{13 + i}.8h, v{26 + 3 * i}.8h, v{28 + 3 * i}.8h")
        return out, last

    def finish(n):
        return depthwise_finish(act, range(13, 13 + n))

    def mixed(a, b):
        out, k = [], 0
        for i, l in enumerate(a):
            out.append(l)
            while k < len(b) and k * len(a) <= i * len(b):
                out.append(b[k])
                k += 1
        return out + b[k:]
    two, last = sums(2)
    one, last1 = sums(1)
    o += ["subs x5, x5, #2", "b.lt 3f"] + two + last + ["subs x5, x5, #2", "b.lt 2f", ".p2align 4", "1:"] + mixed(two, finish(2)) + last
    o += ["subs x5, x5, #2", "b.ge 1b", "2:"] + finish(2) + ["3:", "tbz x5, #0, 4f"] + one + last1 + finish(1) + ["4:"]
    return function(f"rpy_dw3s{stride}{SUFFIX[act]}", o + RESTORE + ["ret"])


def depthwise5(stride, act):
    """The same for 5 x 5: rpy_dw5s{stride}. The weights of one row at a time are in registers, for four pixels: 100 products need 90 loads.
    Two sums per pixel, neighbouring inputs go to different ones: v19-v26. Inputs v13, weights v14-v18."""
    o = depthwise_start(act) + ["ldp x7, x8, [x0]", "ldp x9, x10, [x0, #16]", "ldr x11, [x0, #32]", "ldp x12, x13, [x6]", "ldp x14, x15, [x6, #16]", "ldr x16, [x6, #32]"]

    def pixels(n):
        out, columns = [f"ldr q{19 + 2 * i}, [x1, #400]" for i in range(n)], (n - 1) * stride + 5
        for r in range(5):
            p, s = f"x{7 + r}", f"x{12 + r}"
            out += [f"ldp q14, q15, [x1, #{80 * r}]", f"ldp q16, q17, [x1, #{80 * r + 32}]", f"ldr q18, [x1, #{80 * r + 64}]"]
            for col in range(columns):
                out += [f"ldr q13, [{p}]"] + ([f"add {p}, {p}, {s}"] if col < columns - 1 else [])
                for i in range(n):
                    tap = col - i * stride
                    if 0 <= tap < 5:
                        out.append(f"{'fmul' if (r, tap) == (0, 1) else 'fmla'} v{19 + 2 * i + (r + tap) % 2}.8h, v13.8h, v{14 + tap}.8h")
            out += advance(p, s, n * stride - columns + 1)
        out += [f"fadd v{19 + 2 * i}.8h, v{19 + 2 * i}.8h, v{20 + 2 * i}.8h" for i in range(n)]
        return out + depthwise_finish(act, range(19, 19 + 2 * n, 2))
    o += ["subs x5, x5, #4", "b.lt 2f", ".p2align 4", "1:"] + pixels(4) + ["subs x5, x5, #4", "b.ge 1b"]
    o += ["2:", "tbz x5, #1, 3f"] + pixels(2) + ["3:", "tbz x5, #0, 4f"] + pixels(1) + ["4:"]
    return function(f"rpy_dw5s{stride}{SUFFIX[act]}", o + RESTORE + ["ret"])


# ---- 8-bit integer convolution ----
# Inputs are quantized per channel, q = round(x / s) + z; s is part of the weights. The 32-bit sums are kept in the range 0..2^18
# above the start value 0x44640000. Their bytes 1 and 2 are then the bits of the fp16 number 1024 + sum / 256, and bytes 0 and
# 3 those of 4 + sum % 256 / 256, so that both have the same scale: two table lookups instead of slow conversions.
# SiLU for the outputs of 8-bit convolutions: c0, then c1 on 32 segments, x belongs to number round(LINES_SCALE x) + LINES_AT.
LINES_SCALE, LINES_AT = 2.25, 16
LINES = [
    [0xa94e, 0xab43, 0xaced, 0xae9b, 0xb060, 0xb1b3, 0xb347, 0xb489, 0xb578, 0xb659, 0xb6e5, 0xb6f7, 0xb630, 0xb49b, 0xb104, 0xa935,
     0x1e4c, 0xa935, 0xb104, 0xb499, 0xb62d, 0xb6f2, 0xb6e7, 0xb650, 0xb57a, 0xb488, 0xb338, 0xb1c3, 0xb054, 0xae91, 0xad13, 0x9d3c],
    [0x9d20, 0x9f67, 0xa14f, 0xa38e, 0xa552, 0xa766, 0xa90e, 0xaac1, 0xac5e, 0xad6c, 0xae2e, 0xae4a, 0xacb6, 0xa0b1, 0x2f0f, 0x3496,
     0x3800, 0x39b5, 0x3b1e, 0x3c09, 0x3c4b, 0x3c64, 0x3c63, 0x3c56, 0x3c46, 0x3c36, 0x3c28, 0x3c1e, 0x3c15, 0x3c0f, 0x3c0b, 0x3c00],
]
# The same for fp16 outputs, of |x| and without the half of x: segment round(HALF_SCALE |x|)
HALF_SCALE = 3.75
HALF_LINES = [
    [0x908b, 0xa3c9, 0xac19, 0xb04e, 0xb2de, 0xb4aa, 0xb5b4, 0xb66e, 0xb6e1, 0xb705, 0xb6e6, 0xb69d, 0xb62f, 0xb5a3, 0xb51a, 0xb487,
     0xb3f6, 0xb2ee, 0xb1fb, 0xb137, 0xb068, 0xaf73, 0xae32, 0xad43, 0xac48, 0xab57, 0xaa11, 0xa931, 0xa7a2, 0xa6ac, 0xa5b1, 0x8000],
    [0x2843, 0x3034, 0x3410, 0x35c3, 0x3724, 0x3816, 0x3871, 0x38a7, 0x38c4, 0x38cc, 0x38c6, 0x38b9, 0x38a7, 0x3892, 0x387f, 0x386c,
     0x385b, 0x384c, 0x383f, 0x3835, 0x382b, 0x3823, 0x381c, 0x3817, 0x3812, 0x380f, 0x380c, 0x380a, 0x3807, 0x3806, 0x3805, 0x3800],
]
# GELU for the 8-bit inputs of the next product, as LINES: at most 0.0025 off. The first segment has no end either.
GELU_SCALE = 4.5
GELU_LINES = [
    [0x0000, 0xa477, 0xa7f2, 0xaaa4, 0xad3a, 0xafbd, 0xb15c, 0xb2ed, 0xb427, 0xb498, 0xb4a4, 0xb438, 0xb2b8, 0xb076, 0xac67, 0xa448,
     0x1906, 0xa448, 0xac67, 0xb076, 0xb2b8, 0xb438, 0xb4a4, 0xb498, 0xb427, 0xb2ed, 0xb15c, 0xafbd, 0xad3a, 0xaaa4, 0xa7f2, 0x0000],
    [0x0000, 0x9ce8, 0xa09e, 0xa418, 0xa6d8, 0xa964, 0xabf3, 0xad75, 0xaeeb, 0xaff9, 0xb00c, 0xaeb1, 0xaa70, 0x2945, 0x3169, 0x3538,
     0x3800, 0x3964, 0x3aa6, 0x3bac, 0x3c33, 0x3c6b, 0x3c82, 0x3c80, 0x3c6f, 0x3c57, 0x3c40, 0x3c2b, 0x3c1b, 0x3c10, 0x3c09, 0x3c00],
]
DOT = [i for v in range(8) for i in (4 * v + 1, 4 * v + 2)] + [i for v in range(8) for i in (4 * v, 4 * v + 3)]


def quantize(pooled=False):
    """void rpy_quantize(const f16* x, int8_t* q, size_t pixels, size_t vectors, size_t skip_bytes, const f16* scales, size_t skip_out)
    skip: from the end of one pixel to the next, in x and in q; scales: per vector 8 x (1536 + z), where fp16 numbers are 1 apart, and 8 x 1 / s.

    void rpy_quantize_pooled(..., const f16* scales, const f16* below) quantizes the mean of 2 x 2 pixels, below: the next row. Same order of
    the additions as avgpool2 in src/layers.h."""
    def load(first, n):
        def at(r, x):
            return f"ldp q{r}, q{r + 1}, [{x}], #32" if n == 2 else f"ldr q{r}, [{x}], #16"
        if not pooled:
            return [at(first, "x0")]
        o = [at(first + r, x) for r, x in ((0, "x0"), (16, "x6"), (18, "x11"), (20, "x12"))]
        for v in range(first, first + n):
            o += [f"fadd v{v}.8h, v{v}.8h, v{v + 16}.8h", f"fadd v{v + 18}.8h, v{v + 18}.8h, v{v + 20}.8h"]
            o += [f"fadd v{v}.8h, v{v}.8h, v{v + 18}.8h", f"fmul v{v}.8h, v{v}.8h, v30.8h"]
        return o

    def step(x, magic, scale):
        return [f"fmla v{magic}.8h, v{x}.8h, v{scale}.8h", f"sqsub v{magic}.8h, v{magic}.8h, v31.8h"]
    pixel = ["add x11, x4, x3, lsl #4", "add x12, x6, x11", "add x11, x0, x11"] if pooled else []
    return function("rpy_quantize" + "_pooled" * pooled, [
        "mov w9, #0x6600", "dup v31.8h, w9"] + ["fmov v30.8h, #0.25"] * pooled + ["1:", "mov x9, x5", "lsr x10, x3, #1", *pixel, "cbz x10, 3f",
        "2:", *load(0, 2), "ldp q2, q3, [x9]", "ldp q4, q5, [x9, #32]", "add x9, x9, #64", *step(0, 2, 3), *step(1, 4, 5),
        "sqxtn v2.8b, v2.8h", "sqxtn2 v2.16b, v4.8h", "str q2, [x1], #16", "subs x10, x10, #1", "b.ne 2b",
        "3:", "tbz x3, #0, 4f", *load(0, 1), "ldp q2, q3, [x9]", *step(0, 2, 3), "sqxtn v2.8b, v2.8h", "str d2, [x1], #8",
        "4:", "add x0, x0, x4", "add x6, x6, x4" if pooled else "add x1, x1, x6", "subs x2, x2, #1", "b.ne 1b", "ret"])


def finish(O, kind, to8, low):
    """void rpy_dot_finish{O}{,_silu,_relu,_gelu}{_8}{_low}(const f16* halves, const f16* scales, void* out, size_t step_bytes, size_t blocks, f16 floor)

    Outputs of 4 pixels per block from what the kernels of dot() leave: per pixel O high halves of the sums, with low O low ones more.
    scales: see dot(). In a loop of its own because of the long chain from the sums to the outputs: behind the products of a block it
    would keep the next ones waiting. For the same reason a block begins with the first steps of the next one, which reads up to a
    block behind the end.
    SiLU for 8 bits: c0 + x c1 on 32 segments, at most 0.0062 off: 0 below -7.3, the last segment has no end.
    For fp16: x / 2 + c0 + |x| c1, at most 0.0024 off, relative above 1. Two vectors share the table lookups."""
    n, act = O // 8, kind in (SILU_ACT, GELU)
    size = 16 * n * (1 + low)
    pairs, constants, a = 2 * n, (16 if kind == GELU else 15) if to8 else 12, "x" if to8 else "a"

    def pair(k, begin, end):               # the two halves of a pixel, or two pixels of 8 channels: x and segments; from there to the outputs
        first, last = [], []
        for i, v in enumerate("ab"):
            at, sc = (size * k + 16 * i, i) if n == 2 else (size * (2 * k + i), 0)
            first += [f"ldr q@h{v}, [x0, #{at}]", f"ldr q@x{v}, [x1, #{64 * sc}]", f"fmla v@x{v}.8h, v@h{v}.8h, v{10 + sc}.8h"]
            first += [f"ldr q@l{v}, [x0, #{at + 16 * n}]", f"fmla v@x{v}.8h, v@l{v}.8h, v{10 + sc}.8h"] if low else []
            first += [f"fabs v@a{v}.8h, v@x{v}.8h"] if act and not to8 else []
            first += [f"ldr q@t{v}, [x9, #128]", f"fmla v@t{v}.8h, v@{a}{v}.8h, v8.h[0]", f"fmin v@t{v}.8h, v@t{v}.8h, v9.8h"] if act else []
            first += [f"fmax v@t{v}.8h, v@t{v}.8h, v15.8h"] if kind == GELU else []
        if act:
            first += ["uzp1 v@i.16b, v@ta.16b, v@tb.16b"]
            last += [f"tbl v@{t}.16b, {{v{2 * j}.16b, v{2 * j + 1}.16b}}, v@i.16b" for j, t in enumerate(("cl", "ch", "dl", "dh"))]
            last += [f"zip{i + 1} v@{y}{v}.16b, v@{z}l.16b, v@{z}h.16b" for i, v in enumerate("ab") for y, z in (("y", "c"), ("d", "d"))]
            last += [f"fmla v@y{v}.8h, v@d{v}.8h, v@{a}{v}.8h" for v in "ab"] + [f"fmla v@y{v}.8h, v@x{v}.8h, v8.h[1]" for v in "ab" if not to8]
        y = "y" if act else "x"
        last += [f"fmax v@x{v}.8h, v@x{v}.8h, v8.8h" for v in "ab"] if kind == RELU else []
        if to8:
            for i, v in enumerate("ab"):
                sc = i if n == 2 else 0
                last += [f"ldr q@q{v}, [x1, #{64 * sc + 32}]", f"fmla v@q{v}.8h, v@{y}{v}.8h, v{12 + sc}.8h", f"sqsub v@q{v}.8h, v@q{v}.8h, v14.8h"]
            last += ["sqxtn v@qa.8b, v@qa.8h", "sqxtn2 v@qa.16b, v@qb.8h"]
            last += [f"str q@qa, [x{5 + k}]"] if n == 2 else [f"str d@qa, [x{5 + 2 * k}]", f"st1 {{v@qa.d}}[1], [x{6 + 2 * k}]"]
        else:
            last += [f"stp q@{y}a, q@{y}b, [x{5 + k}]"] if n == 2 else [f"str q@{y}{v}, [x{5 + 2 * k + i}]" for i, v in enumerate("ab")]
        return first * begin + last * end
    o = SAVE + ["adrp x9, rpy_dot_constants", "add x9, x9, :lo12:rpy_dot_constants"] + ([] if to8 else ["add x9, x9, #192"]) + ["add x9, x9, #368"] * (kind == GELU) + ["ldr q10, [x1, #16]"] + (["ldr q11, [x1, #80]"] if n == 2 else [])
    if act:
        o += [f"ldp q{2 * i}, q{2 * i + 1}, [x9, #{32 * i}]" for i in range(4)] + ["ldp q8, q9, [x9, #144]"]
    if kind == RELU:
        o += ["dup v8.8h, v0.h[0]"]
    if to8:
        o += ["ldr q15, [x9, #176]"] * (kind == GELU) + ["ldr q12, [x1, #48]", "ldr q14, [x9, #176]"] + (["ldr q13, [x1, #112]"] if n == 2 else [])
    o += ["mov x5, x2", "add x6, x5, x3", "add x7, x6, x3", "add x8, x7, x3"]
    keep = ["xa", "xb", "i"] + ([] if to8 else ["aa", "ab"])
    held = [{f"@{v}": str(constants + len(keep) * k + i) for i, v in enumerate(keep)} for k in range(act)]

    def fixed(k, lines, ahead=0):
        lines = [re.sub(r"\[x0, #(\d+)\]", lambda m: f"[x0, #{int(m.group(1)) + ahead}]", l) for l in lines]
        return [re.sub(r"@\w+", lambda m: held[k].get(m.group(0), m.group(0)), l) for l in lines]
    free = [r for r in range(constants, 32) if str(r) not in {v for h in held for v in h.values()}]
    if held:
        o += schedule([fixed(k, pair(k, True, False)) for k in range(len(held))], list(free))
    o += [".p2align 4", "1:"]
    o += schedule([fixed(k, pair(k, False, True)) + fixed(k, pair(k, True, False), size * 4) if k < len(held) else pair(k, True, True) for k in range(pairs)], free)
    o += [f"add x0, x0, #{size * 4}"] + [f"add x{r}, x{r}, x3, lsl #2" for r in range(5, 9)] + ["subs x4, x4, #1", "b.ne 1b"]
    return function(finish_name(O, kind, to8, low), o + RESTORE + ["ret"])


def finish_name(O, kind, to8, low):
    return f"rpy_dot_finish{O}{SUFFIX[kind]}{'_8' if to8 else ''}{'_low' if low else ''}"


def dot(T, O, kind, tail):
    """rpy_dot_{b,u,p,rgb,rgb6}{T}x{O}{,_h,_l}: T pixels x O outputs per block, T = 1..4, O = 8 or 16.

    void f(const int8_t* const* runs, const DotShape* shape, const void* w, void* out, size_t blocks, const int32_t* sums);

    runs: the first pixel's inputs, as shape->runs pieces of consecutive bytes (rows of the filter)
    w:    [O first sums, i32], per 8 outputs [8 offsets] [8 scales] [8 x (1536 + z)] [8 x 1 / s] in fp16, the last two as for rpy_quantize
          if the outputs have 8 bits, [inputs / 4] [O] [4 inputs]
    out:  per pixel the O sums, with h their high halves, with l these and then the low halves: see finish()
    sums: p: what to start from, one set for two neighbouring pixels
    u:    like b, inputs and weights without sign
    t:    like b, sums is the distance in bytes from w to the weights that will be used next: every pixel fetches a part of them into the L1 cache"""
    n = O // 4
    acc = [[16 + t * n + j for j in range(n)] for t in range(T)]

    def first(t):                   # what the sums of a pixel start from
        return [f"ldp q{acc[t][j]}, q{acc[t][j + 1]}, [{'x5' if kind == 'p' else 'x2'}, #{16 * j}]" for j in range(0, n, 2)] + (["add x5, x5, x16"] if kind == "p" and t % 2 else [])

    def step(reg, lanes):
        p = [f"ldr {reg}{t}, [x{6 + t}], #{dict(q=16, d=8, s=4)[reg]}" for t in range(T)]
        for lane in range(lanes):
            p += [f"ldp q{4 + j}, q{5 + j}, [x11, #{(lane * n + j) * 16}]" for j in range(0, n, 2)]
            p += [f"{'udot' if kind == 'u' else 'sdot'} v{acc[t][j]}.4s, v{4 + j}.16b, v{t}.4b[{lane}]" for t in range(T) for j in range(n)]
        return p + ["prfm pldl1keep, [x11, x5]"] * (kind == "t") + [f"add x11, x11, #{lanes * n * 16}"]
    pointers = ["add x6, x6, x10"] + [f"add x{6 + t}, x{5 + t}, x15" for t in range(1, T)]
    begin = ["ldr x6, [x0]"] + pointers + ["add x17, x0, #8", f"add x11, x2, #{12 * O}"]
    o = SAVE + ["adrp x9, rpy_dot_bytes", "add x9, x9, :lo12:rpy_dot_bytes", "ldp q13, q14, [x9]", "ldp x12, x13, [x1]", "ldp x15, x16, [x1, #16]"]
    o += (["ldr x16, [x1, #32]"] if kind == "p" else []) + ["add x12, x0, x12, lsl #3", "mov x10, #0"] + begin + [l for t in range(T) for l in first(t)] + ["1:"]
    if kind == "rgb":               # 3 pixels, 9 bytes, and 3 more with zero weights
        o += step("q", 3)
    elif kind == "rgb6":            # 6 pixels, 18 bytes, and 2 more
        o += step("q", 4) + step("s", 1)
    else:
        o += ["lsr x14, x13, #1", "cbz x14, 4f", ".p2align 4", "3:"] + step("q", 4) + ["subs x14, x14, #1", "b.ne 3b"]
        o += ["4:", "tbz x13, #0, 5f"] + step("d", 2) + ["5:"]
    o += ["cmp x17, x12", "b.eq 6f", "ldr x6, [x17], #8"] + pointers + ["b 1b", "6:"]
    # Instructions without use of the vector units are mixed into the others here: a row of them would leave these units idle. So
    # the next block begins before this one ends.
    other = ["subs x4, x4, #1"] + ["add x5, x5, #64"] * (kind == "t") + {1: ["add x10, x10, x15"], 2: ["add x10, x10, x15, lsl #1"], 3: ["add x10, x10, x15", "add x10, x10, x15, lsl #1"], 4: ["add x10, x10, x15, lsl #2"]}[T] + begin
    for t, a in enumerate(acc):
        if tail:
            half = [(index, j) for index in (13, 14)[:1 + (tail == "l")] for j in range(0, n, 2)]
            size = 16 * len(half)
            use = [f"tbl v{i}.16b, {{v{a[j]}.16b, v{a[j + 1]}.16b}}, v{index}.16b" for i, (index, j) in enumerate(half)]
            store = [f"str q{i}, [x3, #{size * t + 16 * i}]" for i in range(len(half))] + ([f"add x3, x3, #{size * T}"] if t == T - 1 else [])
        else:
            use, store = [f"stp q{a[j]}, q{a[j + 1]}, [x3, #{16 * j}]" for j in range(0, n, 2)], ["add x3, x3, x16"]
        while use:
            o += use[:2] + other[:2]
            use, other = use[2:], other[2:]
        store, other = store, first(t) + other
        while store:
            o += store[:2] + other[:2]
            store, other = store[2:], other[2:]
    return function(dot_name(T, O, kind, tail), o + other + ["b.ne 1b"] + RESTORE + ["ret"])


def dot_name(T, O, kind, tail):
    return f"rpy_dot_{kind}{T}x{O}{'_' if tail else ''}{tail}"


# ---- Winograd products of 8-bit integers ----
# The transformed inputs are quantized symmetrically with one scale per frequency and batch of tiles, the weights with one per frequency
# and output. Sums and their conversion are those of the 8-bit convolution above; the first sum stands for 0.
WINO_DOT_TILES = 5                                                      # multiplied at once: 20 accumulators, 5 inputs, 4 weights


def wino_quantize():
    """void rpy_wino_quantize(const f16* x, int8_t* q, size_t vectors, size_t frequencies /* at most 40 */, f16* scales /* 40 */)

    For each frequency: scale = the largest absolute value / 127, but at least the smallest normal number of fp16, others count as 0; q = round(x / scale).
    1536 + x / scale is rounded to an integer, whose lowest byte is q. Four vectors at a time, at least four; the last ones overlap.
    All the largest values first: the next frequency fills the time in which the last one is reduced to one number."""
    def blocks(label, body, pointers):          # x7: input, x8: output
        o = ["mov x7, x0", "mov x8, x1", "sub x9, x2, #4", f"{label}:"] + body
        o += [f"add {p}, {p}, #{n}" for p, n in pointers] + ["subs x9, x9, #4", f"b.gt {label}b"]
        o += [f"add {p}, {p}, x9, lsl #{4 if n == 64 else 3}" for p, n in pointers]      # x9 <= 0: back to the last four
        return o + body
    most = ["ldp q0, q1, [x7]", "ldp q2, q3, [x7, #32]"] + [f"fabs v{i}.8h, v{i}.8h" for i in range(4)] + [f"fmax v{4 + i}.8h, v{4 + i}.8h, v{i}.8h" for i in range(4)]
    scale = ["ldp q0, q1, [x7]", "ldp q2, q3, [x7, #32]", "ldp q4, q5, [x10]", "ldp q6, q7, [x10]"]
    scale += [f"fmla v{4 + i}.8h, v{i}.8h, v16.8h" for i in range(4)] + ["uzp1 v4.16b, v4.16b, v5.16b", "uzp1 v6.16b, v6.16b, v7.16b", "stp q4, q6, [x8]"]
    o = ["adrp x10, rpy_wino_dot_constants", "add x10, x10, :lo12:rpy_wino_dot_constants", "mov x11, x0", "mov x12, x3", "mov x13, x4", ".p2align 4", "1:"]
    o += [f"movi v{4 + i}.2d, #0" for i in range(4)] + blocks("2", most, [("x7", 64)])
    o += ["fmax v4.8h, v4.8h, v5.8h", "fmax v6.8h, v6.8h, v7.8h", "fmax v4.8h, v4.8h, v6.8h", "fmaxv h4, v4.8h", "str h4, [x13], #2", "add x0, x0, x2, lsl #4", "subs x12, x12, #1", "b.ne 1b"]
    o += ["mov x0, x11", "ldr q7, [x10, #64]", "dup v18.8h, v7.h[0]", "dup v19.8h, v7.h[1]", "sub sp, sp, #80", "mov x13, x4", "mov x14, sp", "mov x12, #5"]
    o += ["4:", "ldr q0, [x13]", "fmax v0.8h, v0.8h, v18.8h", "fdiv v1.8h, v19.8h, v0.8h", "fmul v0.8h, v0.8h, v7.h[2]", "str q0, [x13], #16", "str q1, [x14], #16", "subs x12, x12, #1", "b.ne 4b"]
    o += ["mov x14, sp", ".p2align 4", "1:", "ld1r {v16.8h}, [x14], #2"] + blocks("3", scale, [("x7", 64), ("x8", 32)])
    o += ["add x0, x0, x2, lsl #4", "add x1, x1, x2, lsl #3", "subs x3, x3, #1", "b.ne 1b", "add sp, sp, #80", "ret"]
    return function("rpy_wino_quantize", o)


def wino_dot(T, O):
    """void rpy_wino_dot{T}x{O}(const int8_t* x, const void* w, f16* y, size_t k, size_t step, size_t n, const f16* scales, size_t y_step)

    y[n][T][O] = x[n][T][k] w[n][k][O] for n frequencies; tiles of x are k bytes apart, frequencies step bytes in x and y_step bytes in y.
    w: per frequency [O scales, fp16] [k / 4] [O] [4 inputs]
    The first sums of the next frequency are loaded among the conversions: 20 loads in a row would leave the vector units idle."""
    n = O // 4
    acc = [[32 - (T - t) * n + j for j in range(n)] for t in range(T)]
    w = [T + j for j in range(n)]
    first = lambda a, j: f"ldp q{a[j]}, q{a[j + 1]}, [x9, #32]"
    pointers = ["mov x15, x1", f"add x1, x1, #{2 * O}", "mov x10, x0"] + [f"add x{10 + t}, x{9 + t}, x3" for t in range(1, T)] + ["add x0, x0, x4"]
    o = SAVE + ["adrp x9, rpy_wino_dot_constants", "add x9, x9, :lo12:rpy_wino_dot_constants"] + [first(a, j) for a in acc for j in range(0, n, 2)] + pointers + ["1:"]

    def inputs(reg, lanes):
        p = [f"ldr {reg}{t}, [x{10 + t}], #{16 if reg == 'q' else 8}" for t in range(T)]
        for lane in range(lanes):
            p += [f"ldp q{w[j]}, q{w[j + 1]}, [x1], #32" for j in range(0, n, 2)]
            p += [f"sdot v{acc[t][j]}.4s, v{w[j]}.16b, v{t}.4b[{lane}]" for t in range(T) for j in range(n)]
        return p
    o += ["lsr x16, x3, #4", "cbz x16, 3f", ".p2align 4", "2:"] + inputs("q", 4) + ["subs x16, x16, #1", "b.ne 2b", "3:", "tbz x3, #3, 4f"] + inputs("d", 2) + ["4:"]
    free = [r for r in range(32) if r not in sum(acc, [])]
    high, low, zero, *scale = [free.pop() for _ in range(3 + O // 8)]
    o += ["mov x17, x15"] + pointers + [f"ldp q{high}, q{low}, [x9, #80]", f"ldr q{zero}, [x9, #112]", "ldr h0, [x6], #2"]
    o += [f"ldr q1, [x17, #{16 * i}]\n    fmul v{s}.8h, v1.8h, v0.h[0]" for i, s in enumerate(scale)]
    chains = []
    for t in range(T):
        for j in range(0, n, 2):
            pair = f"{{v{acc[t][j]}.16b, v{acc[t][j + 1]}.16b}}"
            chains.append([f"tbl v@h.16b, {pair}, v{high}.16b", f"tbl v@l.16b, {pair}, v{low}.16b", first(acc[t], j), f"fadd v@h.8h, v@h.8h, v{zero}.8h", "fadd v@h.8h, v@h.8h, v@l.8h",
                           f"fmul v@h.8h, v@h.8h, v{scale[j // 2]}.8h", f"str q@h, [x2, #{16 * (t * n + j) // 2}]"])
    return function(f"rpy_wino_dot{T}x{O}", o + schedule(chains, free) + ["add x2, x2, x7", "subs x5, x5, #1", "b.ne 1b"] + RESTORE + ["ret"])


def main():
    o = ["// Generated by kernels/neon.py", ".arch armv8.2-a+fp16+dotprod", ".section .rodata", ".p2align 6", ".global rpy_silu_constants", "rpy_silu_constants:"]
    o += silu_constants() + [".global rpy_wino_constants", "rpy_wino_constants:", halves(WINO), halves(WINO_OUT), halves([0.75 ** 6] * 8), *tables(QUICK_SILU), halves([0.625] * 8), ".byte " + ", ".join(["0xc7, 0xd7"] * 8), "rpy_dot_bytes:", ".byte " + ", ".join(map(str, DOT))]
    o += ["rpy_dot_constants:"] + tables(LINES) + [halves([v] * 8) for v in (LINES_AT + 1536, LINES_SCALE, 1536 + 31, 1536)] + tables(HALF_LINES) + [halves([1536] * 8), halves([HALF_SCALE, 0.5] * 4), halves([1536 + 31] * 8)]
    o += tables(GELU_LINES) + [halves([v] * 8) for v in (LINES_AT + 1536, GELU_SCALE, 1536 + 31, 1536)]
    o += ["rpy_wino_dot_constants:", ".hword " + ", ".join(["0x6600"] * 16), ".word " + ", ".join(["0x44660000"] * 8)]      # 1536; the first sums
    o += [halves([2 ** -7, 127, 1 / 127, 0, 0, 0, 0, 0]), ".byte " + ", ".join(map(str, DOT)), halves([-1540] * 8)]
    o.append(".text")
    table = []  # indexed by nhwc.h
    for kind, act in (("b", NONE), ("b", SILU_ACT), ("n", NONE), ("p", NONE), ("p", SILU_ACT), ("b", RELU), ("p", RELU)):
        for O in (16, 8):
            for T in range(1, 9):
                o += gemm(T, O, kind, act)
            table.append(f"rpy_gemm_{kind}%dx{O}{SUFFIX[act]}")
    o += [l for O in (16, 8) for T in range(1, WINO_TILES + 1) for l in wino_multiply(T, O)]
    o += [l for f in (depthwise, depthwise5) for stride in (1, 2) for a in range(3) for l in f(stride, a)]
    o += wino_start() + wino_in() + [l for a in range(3) for p in (False, True) for l in wino_out(a, p)]
    o += wino_quantize() + [l for O in (16, 8) for T in range(1, WINO_DOT_TILES + 1) for l in wino_dot(T, O)]
    dots = []
    o += quantize() + quantize(True)
    for kind, tail in (("b", ""), *((k, t) for k in ("b", "p", "rgb") for t in ("h", "l")), ("u", ""), ("rgb6", "h"), ("rgb6", "l")):
        for O in (16, 8):
            pixels = (2, 4) if kind == "p" else (1, 2, 3, 4)
            o += [l for T in pixels for l in dot(T, O, kind, tail)]
            dots.append(", ".join(dot_name(T, O, kind, tail) if T in pixels else "0" for T in range(1, 5)))
    o += dot(4, 16, "t", "l")
    finishes = [(O, *f) for f in ((0, 0, 1), (1, 0, 1), (1, 1, 1), (1, 1, 0), (RELU, 0, 1), (RELU, 1, 1), (RELU, 1, 0)) for O in (16, 8)]
    o += [l for f in finishes + [(16, GELU, 1, 1)] for l in finish(*f)]
    o += [".section .data.rel.ro,\"aw\"", ".p2align 3", ".global rpy_gemm_table", "rpy_gemm_table:"]  # [kind][O == 8][T - 1]
    o += [".quad " + ", ".join(t % T for T in range(1, 9)) for t in table]
    o += [".global rpy_wino_mul_table", "rpy_wino_mul_table:"]                                              # [O == 8][T - 1]
    o += [".quad " + ", ".join(f"rpy_wino_mul{T}x{O}" for T in range(1, WINO_TILES + 1)) for O in (16, 8)]
    o += [".global rpy_wino_dot_table", "rpy_wino_dot_table:"]                                              # [O == 8][T - 1]
    o += [".quad " + ", ".join(f"rpy_wino_dot{T}x{O}" for T in range(1, WINO_DOT_TILES + 1)) for O in (16, 8)]
    o += [".global rpy_dot_table", "rpy_dot_table:"] + [".quad " + t for t in dots]  # [kind][O == 8][T - 1]
    o += [".global rpy_dot_finish_table", "rpy_dot_finish_table:", ".quad " + ", ".join(finish_name(*f) for f in finishes)]     # [output][O == 8]
    o += ['.section .note.GNU-stack,"",%progbits']
    with open(sys.argv[1], "w", newline="\n") as f:
        f.write("\n".join(l if l.endswith(":") or l.startswith(".") else "    " + l for l in o) + "\n")


if __name__ == "__main__":
    main()
