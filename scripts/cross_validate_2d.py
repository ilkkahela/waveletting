#!/usr/bin/env python3
"""Checks an image .cwt from `waveletting --cwtdump image -o x.cwt` against
two independent computations:

1. A float64 numpy implementation of the same transform, written from the
   formulas rather than from the C++: the image mirrored at its edges,
   np.fft, the Mexican hat response nu^2 exp(1 - nu^2) cut at |f| = 0.5,
   and the Riesz multipliers -i f / |f|. Every value of every checked scale
   is compared; the error is reported relative to that scale's largest
   amplitude, or to a thousandth of the image's range (max - min) if that
   is larger: a scale where the image has next to nothing (a 16 px grating
   at 100 px) reads ~1e-15, and rounding relative to that means nothing.

2. With --scipy: the dump's e against scipy.ndimage.gaussian_laplace, a spatial-domain
   Laplacian of Gaussian with the same half-sample mirror ('reflect'):
       e = (e_const / 2) * -sigma^2 * gaussian_laplace(image, sigma)
   (e_const = 2.718...). scipy samples its kernels, which is inexact below
   sigma ~ 1 px, so only scales with sigma >= 2 px are compared.

Both start from image.npy, the luminance the dump analyzed, so they check
the transform, not the decoding (tests/image_reader_test.cpp does that).

    python3 scripts/cross_validate_2d.py x.cwt [--every N] [--scipy] [--tolerance T]

--every N checks every Nth scale (plus the finest and the coarsest), for big
images where the float64 reference is slow. Reads the dump one scale at a
time. Exits 1 if any relative error is over the tolerance (default 1e-5).
Needs Python 3.14 or later (tarfile reads zstd), numpy, and scipy for
--scipy.
"""

import argparse
import io
import json
import sys
import tarfile

import numpy as np


def read_npy_header(f):
    version = np.lib.format.read_magic(f)
    read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = read(f)
    assert not fortran
    return shape, dtype


def mirrored_spectrum(image):
    """rfft2 of the image reflected at its edges: 2H x 2W, half-sample symmetric."""
    m = np.concatenate([image, image[:, ::-1]], axis=1)
    m = np.concatenate([m, m[::-1, :]], axis=0)
    return np.fft.rfft2(m)


def reference_scale(X, H, W, wavelength):
    """float64 (e, o1, o2) of one scale, each H x W."""
    fy = np.fft.fftfreq(2 * H)[:, None]
    fx = np.fft.rfftfreq(2 * W)[None, :]
    f = np.hypot(fx, fy)
    nu = f * wavelength
    R = nu**2 * np.exp(1.0 - nu**2)
    R[f >= 0.5] = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rx = np.where(f > 0, -1j * fx / f, 0.0)
        ry = np.where(f > 0, -1j * fy / f, 0.0)
    B = X * R
    shape = (2 * H, 2 * W)
    e = np.fft.irfft2(B, s=shape)[:H, :W]
    o1 = np.fft.irfft2(B * rx, s=shape)[:H, :W]
    o2 = np.fft.irfft2(B * ry, s=shape)[:H, :W]
    return e, o1, o2


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cwt")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--scipy", action="store_true")
    p.add_argument("--tolerance", type=float, default=1e-5)
    a = p.parse_args()
    if a.scipy:
        from scipy import ndimage

    with tarfile.open(a.cwt, "r:zst") as t:
        meta = json.load(t.extractfile("scalogram.json"))
        if meta.get("format") != "waveletting image scalogram":
            sys.exit(f"{a.cwt} is not an image dump")
        image = np.load(io.BytesIO(t.extractfile("image.npy").read())).astype(np.float64)
        H, W = image.shape
        wavelengths = meta["wavelengths_px"]
        S = len(wavelengths)
        check = set(range(0, S, a.every)) | {0, S - 1}
        X = mirrored_spectrum(image)
        floor = 1e-3 * (image.max() - image.min())

        f = t.extractfile("scalogram.npy")
        shape, dtype = read_npy_header(f)
        assert tuple(shape) == (S, H, W, 3), shape
        assert dtype == np.dtype("<f4"), dtype
        per_scale = H * W * 3 * 4

        print(f"{meta['source']}: {W} x {H}, {S} scales; checking {len(check)}")
        head = f"{'scale':>5} {'px':>8} {'max amp':>10} {'max error':>10} {'relative':>9}"
        print(head + (f" {'scipy e':>9}" if a.scipy else ""))
        worst = 0.0
        for s in range(S):
            data = f.read(per_scale)
            assert len(data) == per_scale
            if s not in check:
                continue
            got = np.frombuffer(data, dtype="<f4").reshape(H, W, 3).astype(np.float64)
            e, o1, o2 = reference_scale(X, H, W, wavelengths[s])
            amp = np.sqrt(e**2 + o1**2 + o2**2).max()
            err = max(np.abs(got[..., 0] - e).max(), np.abs(got[..., 1] - o1).max(), np.abs(got[..., 2] - o2).max())
            rel = err / max(amp, floor) if max(amp, floor) > 0 else 0.0
            worst = max(worst, rel)
            line = f"{s:5d} {wavelengths[s]:8.3f} {amp:10.4g} {err:10.3g} {rel:9.2e}"
            if a.scipy:
                sigma = meta["sigmas_px"][s]
                if sigma >= 2.0:
                    log = ndimage.gaussian_laplace(image, sigma, mode="reflect", truncate=8.0)
                    e_scipy = np.e / 2.0 * -(sigma**2) * log
                    line += f" {np.abs(e_scipy - got[..., 0]).max() / max(amp, floor):9.2e}"
                else:
                    line += f" {'-':>9}"
            print(line, flush=True)
        print(f"largest relative error: {worst:.2e} (tolerance {a.tolerance:g})")
        return 0 if worst <= a.tolerance else 1


if __name__ == "__main__":
    sys.exit(main())
