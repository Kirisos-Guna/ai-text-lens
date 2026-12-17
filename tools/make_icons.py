"""Generates the extension icons (a magnifying lens over text lines) with no dependencies."""

import os
import struct
import zlib

OUT = os.path.join(os.path.dirname(__file__), "..", "extension", "icons")


def png(path, size, pixels):
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in pixels)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def draw(size):
    ss = 4  # supersampling for smooth edges
    n = size * ss
    blue, red, white = (26, 115, 232), (217, 48, 37), (255, 255, 255)
    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            acc = [0, 0, 0, 0]
            for sy in range(ss):
                for sx in range(ss):
                    px, py = (x * ss + sx + 0.5) / n, (y * ss + sy + 0.5) / n
                    c = None
                    # rounded square background
                    r = 0.2
                    dx, dy = max(abs(px - 0.5) - (0.5 - r), 0), max(abs(py - 0.5) - (0.5 - r), 0)
                    if dx * dx + dy * dy <= r * r:
                        c = blue
                        # text lines
                        if 0.18 < px < 0.62 and any(abs(py - ly) < 0.035 for ly in (0.28, 0.4, 0.52)):
                            c = white
                        # lens ring
                        d = ((px - 0.58) ** 2 + (py - 0.56) ** 2) ** 0.5
                        if 0.17 < d < 0.24:
                            c = white
                        if d <= 0.17 and 0.43 < px < 0.73 and abs(py - 0.56) < 0.04:
                            c = red
                        # handle
                        t = (px - 0.58 + py - 0.56) / 2
                        if 0.17 < t * 1.414 < 0.36 and abs((px - 0.58) - (py - 0.56)) < 0.08:
                            c = white
                    if c:
                        acc[0] += c[0]; acc[1] += c[1]; acc[2] += c[2]; acc[3] += 255
            k = ss * ss
            a = acc[3] // k
            row.append((acc[0] // max(1, acc[3] // 255), acc[1] // max(1, acc[3] // 255), acc[2] // max(1, acc[3] // 255), a) if a else (0, 0, 0, 0))
        rows.append(row)
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for s in (16, 48, 128):
        png(os.path.join(OUT, f"icon{s}.png"), s, draw(s))
    print("icons written to", os.path.abspath(OUT))
