"""Write bitmap fonts as a C++ header: the 95 printable ASCII characters, 16 bits a row, the leftmost pixel in the top bit.

Usage: font.py src/font.h spleen-8x16.bdf spleen-12x24.bdf spleen-16x32.bdf      (from https://github.com/fcambus/spleen)
"""
import re
import sys

HEAD = """// Spleen, Copyright (c) 2018-2026 Frederic Cambus, BSD-2-Clause: see third_party/spleen/LICENSE. Made by tools/font.py.
#pragma once
#include <cstdint>
namespace rpy {
struct Font { int w, h; const uint16_t* rows; };    // of the characters 32..126"""


def main():
    out, names = [HEAD], []
    for path in sys.argv[2:]:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        w, h, _, base = map(int, re.search(r"FONTBOUNDINGBOX (\S+) (\S+) (\S+) (\S+)", text).groups())
        glyph = {int(m[1]): m for m in re.finditer(r"ENCODING (\d+)\n.*?BBX (\d+) (\d+) (-?\d+) (-?\d+)\nBITMAP\n(.*?)ENDCHAR", text, re.S)}
        rows = []
        for c in range(32, 127):
            m = glyph[c]
            high, left, low = int(m[3]), int(m[4]), int(m[5])
            a = [0] * h
            for i, v in enumerate(m[6].split()):
                a[h + base - low - high + i] = int(v, 16) << (16 - 4 * len(v)) >> left
            rows += a
        name = f"kFont{w}x{h}"
        names.append(f"inline constexpr Font {name}{{{w}, {h}, {name}Rows}};")
        out += [f"inline constexpr uint16_t {name}Rows[95 * {h}] = {{", *("    " + ", ".join(map(str, rows[i:i + 24])) + "," for i in range(0, len(rows), 24)), "};"]
    with open(sys.argv[1], "w", newline="\n") as f:
        f.write("\n".join(out + names + ["}  // namespace rpy", ""]))


if __name__ == "__main__":
    main()
