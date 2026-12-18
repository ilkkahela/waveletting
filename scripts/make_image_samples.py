#!/usr/bin/env python3
"""Writes the synthetic test images in samples/ for the image side of
--cwtdump. Each is an 8-bit grayscale PNG whose
content is defined in linear light, then sRGB-encoded, because that is what
the dump undoes before analyzing (linear-light luminance, 0 to 1):

  grating16.png  256 x 256  vertical stripes 16 px apart, 0.5 +- 0.4.
                            The phase makes the mirror at the edges continue
                            it exactly, so it reads its contrast everywhere.
  blobs.png      384 x 256  bright Gaussian blobs of sigma 3, 8 and 20 px
                            on a dark ground: each peaks at its own scale
  edge.png       256 x 128  a vertical step from 0.1 to 0.8
  line30.png     256 x 256  a thin bright line at 30 degrees
  dirac.png      257 x 257  one white pixel in the middle of black: every
                            scale shows the wavelet itself, centered there

Needs only numpy. Run from anywhere: python3 scripts/make_image_samples.py
"""

import pathlib
import struct
import zlib

import numpy as np

SAMPLES = pathlib.Path(__file__).resolve().parent.parent / "samples"


def srgb_encode(linear):
    """Linear light 0..1 to 8-bit sRGB, the exact piecewise curve."""
    c = np.clip(linear, 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.round(s * 255).astype(np.uint8)


def write_png(path, gray8):
    """An 8-bit grayscale PNG, every row filtered with 'none'."""
    h, w = gray8.shape
    raw = b"".join(b"\0" + gray8[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def grating16():
    x = np.arange(256)
    row = 0.5 + 0.4 * np.cos(2 * np.pi * (x + 0.5) / 16)
    return np.tile(row, (256, 1))


def blobs():
    y, x = np.mgrid[0:256, 0:384]
    img = np.full((256, 384), 0.05)
    for cx, sigma in ((48, 3.0), (128, 8.0), (272, 20.0)):
        img += 0.9 * np.exp(-((x - cx) ** 2 + (y - 128) ** 2) / (2 * sigma**2))
    return img


def edge():
    img = np.full((128, 256), 0.1)
    img[:, 128:] = 0.8
    return img


def line30():
    # Distance from each pixel to a line through the center at 30 degrees,
    # turned into a 1.5 px wide line with soft (Gaussian) sides.
    y, x = np.mgrid[0:256, 0:256]
    a = np.radians(30)
    d = np.abs(-(x - 127.5) * np.sin(a) + (y - 127.5) * np.cos(a))
    return 0.05 + 0.85 * np.exp(-(d**2) / (2 * 0.75**2))


def dirac():
    img = np.zeros((257, 257))
    img[128, 128] = 1.0
    return img


def main():
    for name, make in (("grating16", grating16), ("blobs", blobs), ("edge", edge), ("line30", line30), ("dirac", dirac)):
        path = SAMPLES / f"{name}.png"
        write_png(path, srgb_encode(make()))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
