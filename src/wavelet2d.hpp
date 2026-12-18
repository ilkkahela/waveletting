#pragma once

// The 2D monogenic Mexican hat transform behind --cwtdump of an image and the
// image window.
//
// For every scale, given as its peak wavelength L in pixels, three real
// values per pixel:
//   e    the image convolved with the isotropic 2D Mexican hat: positive on
//        bright blobs and lines, negative on dark ones, crossing zero on
//        edges (Marr-Hildreth)
//   o1   the Riesz transform of e along x (columns, to the right)
//   o2   the Riesz transform of e along y (rows, down)
// sqrt(e^2 + o1^2 + o2^2) is the amplitude, atan2(|o|, e) the local phase
// (0 bright, pi dark, pi/2 an edge) and atan2(o2, o1) the orientation.
//
// Everything is a Fourier multiplier. With f the spatial frequency in cycles
// per pixel and nu = |f| L:
//   Mexican hat  R(nu) = nu^2 exp(1 - nu^2)     peak 1 at nu = 1, |f| = 1/L
//   Riesz        -i f / |f|                    (o1 + i o2 in one transform)
// R peaks at 1, so a grating of contrast C at a scale's own wavelength reads
// C, and a blob reads the same height at whichever scale matches its size
// (Lindeberg's scale-normalized LoG). R is cut to 0 at |f| >= 0.5 cycles/px,
// a circle, so even the finest scales stay isotropic; they ring instead, as
// the 1D scalogram's top rows do at Nyquist.
//
// The image is mirrored at its edges (half-sample symmetric, the way
// scipy.ndimage's 'reflect' mode does it) and transformed on the 2W x 2H
// mirrored image. Its periodic continuation is the mirror's own, so the
// FFT's wraparound needs no padding. imageReachPixels gives, per scale, how
// far from a border the reflection still shows.
//
// Single precision like wavelet.hpp. Parallelism is TBB, with PocketFFT run
// one thread per call, the same arrangement wavelet.hpp uses.
//
// No SDL in here: wavelet2d_test.cpp tests it headless.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <format>
#include <thread>
#include <vector>

#include <pocketfft_hdronly.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>

#include "concurrency_limits.hpp"
#include "ranges.hpp"

namespace wavelet2d {

using Cf = std::complex<float>;

// The round cut, in cycles per pixel: the grid holds nothing finer along
// its axes, so every scale's response is 0 at and past this radius.
inline constexpr double kGridLimit = 0.5;

// Past this nu the response is below 3e-14 of its peak, far under float
// precision, and is treated as 0. It lets coarse scales skip most of the
// spectrum.
inline constexpr double kResponseNuMax = 6.0;

// The peak-normalized response at nu = |f| x wavelength (uncut).
inline double mexicanHatResponse(double nu) {
    const double n2 = nu * nu;
    return n2 * std::exp(1.0 - n2);
}

// The cut response at spatial frequency `f` (cycles/px) for a scale of
// `wavelength` px.
inline double scaleResponse(double f, double wavelength) {
    if (!(f < kGridLimit)) return 0.0;
    const double nu = f * wavelength;
    return nu < kResponseNuMax ? mexicanHatResponse(nu) : 0.0;
}

// The Mexican hat's sigma, (2 - r^2/sigma^2) exp(-r^2 / (2 sigma^2)), for a
// peak wavelength: the spectrum (sigma k)^2 exp(-(sigma k)^2 / 2) peaks at
// sigma k = sqrt 2, k = 2 pi / wavelength.
inline double sigmaOfWavelength(double wavelength) {
    return wavelength / (std::numbers::pi * std::numbers::sqrt2);
}

// Diameter of the blob a scale matches (2 sqrt(2) sigma): the scale-space
// convention, and also where the wavelet itself crosses zero.
inline double blobDiameterOfWavelength(double wavelength) {
    return 2.0 * std::numbers::sqrt2 * sigmaOfWavelength(wavelength);
}

// The finest scale: its peak at kMaxNyquistFraction of the grid's limit, the
// rule the 1D scalogram's top row follows.
inline constexpr double kFinestWavelength = 2.0 / kMaxNyquistFraction;

// Every scale's wavelength for a width x height image, finest first: evenly
// spaced in log wavelength from kFinestWavelength up to
// kImageMaxWavelengthFraction of the shorter side, with neighbors at most
// 1/perOctave octave apart. Throws std::invalid_argument for an image whose
// shorter side is under kImageMinSide.
inline std::vector<double> imageWavelengths(int width, int height, int perOctave) {
    const int side = std::min(width, height);
    if (side < kImageMinSide)
        throw std::invalid_argument(std::format("a {} x {} image is too small: the shorter side needs at least {} pixels",
                                                width, height, kImageMinSide));
    if (perOctave < 1) throw std::invalid_argument("at least one scale per octave");
    const double lo = kFinestWavelength, hi = kImageMaxWavelengthFraction * side;
    // The small tolerance keeps an exact number of octaves from gaining an
    // extra scale to rounding.
    const int steps = std::max(1, (int)std::ceil(perOctave * std::log2(hi / lo) - 1e-9));
    std::vector<double> w((size_t)steps + 1);
    for (int i = 0; i <= steps; ++i) w[(size_t)i] = lo * std::pow(hi / lo, (double)i / steps);
    w.back() = hi; // exactly, not to rounding
    return w;
}

// Multiplying a scale's values by this gives what a Mexican hat of unit L2
// norm would read (energy normalization: white noise reads the same at
// every scale), instead of the peak-normalized one this transform uses. The
// norm is that of the cut response, in closed form:
//   ||psi||^2 = 2 pi / L^2 * integral_0^{nu_c} R(nu)^2 nu dnu
//             = 2 pi / L^2 * e^2 / 2 * (1/4 - exp(-2U) (U^2/2 + U/2 + 1/4)),  U = nu_c^2
// with nu_c = 0.5 L, the cut. Uncut it is 2 L / (e sqrt(pi)).
inline double energyFactor(double wavelength) {
    const double nuC = kGridLimit * wavelength, U = nuC * nuC;
    const double integral = 0.25 - std::exp(-2.0 * U) * (U * U / 2.0 + U / 2.0 + 0.25);
    const double e2 = std::exp(2.0);
    const double norm2 = 2.0 * std::numbers::pi / (wavelength * wavelength) * e2 / 2.0 * integral;
    return 1.0 / std::sqrt(norm2);
}

// How far a scale's wavelet reaches, in pixels: past this distance from a
// point, the point reads less than `level` of the amplitude it reads at its
// own position. Measured on the actual, cut response; nullopt if `level`
// isn't in (0, 1) or the reach couldn't be pinned down.
//
// This is wavelet.hpp's waveletReachSeconds in 2D. The response is isotropic,
// so the profile along the x axis is enough, and along that axis o2 = 0:
// the amplitude there is |e + i o1|, whose spectrum is R(nu) (1 + fx/|f|),
// real and never negative, so its peak is at the point itself. The profile
// comes from one 1D inverse FFT of that spectrum summed over fy (a slice in
// space is a projection in frequency). Summing on a lattice of spacing
// 1/span makes the result exactly the wavelet wrapped onto a span x span
// torus, so, as in 1D, the span doubles until the wrapped-in part is well
// below `level`. Double precision, so a low `level` isn't lost in rounding.
inline std::optional<double> imageReachPixels(double wavelength, double level) {
    if (!(level > 0.0 && level < 1.0) || !(wavelength > 0.0) || !std::isfinite(wavelength)) return std::nullopt;
    using Plan = pocketfft::detail::pocketfft_c<double>;
    constexpr size_t kMinPoints = 1024;
    constexpr double kOuterMargin = 0.25;
    constexpr long kMaxK = 2047; // gives up widening past a (2K+1)^2 lattice of 16 M points
    const double fHi = std::min(kGridLimit, kResponseNuMax / wavelength);
    std::vector<std::complex<double>> env;
    for (double span = 16.0 * sigmaOfWavelength(wavelength);; span *= 2.0) {
        const long K = (long)std::ceil(fHi * span);
        if (K > kMaxK) return std::nullopt;
        const size_t M = pocketfft::detail::util::good_size_cmplx(std::max((size_t)(2 * K + 1), kMinPoints));
        env.assign(M, 0.0);
        for (long kx = -K; kx <= K; ++kx) {
            const double fx = (double)kx / span;
            double sum = 0.0;
            for (long ky = -K; ky <= K; ++ky) {
                const double fy = (double)ky / span, f = std::hypot(fx, fy);
                if (f > 0.0) sum += scaleResponse(f, wavelength) * (1.0 + fx / f);
            }
            env[(size_t)((kx + (long)M) % (long)M)] = sum;
        }
        pocketfft::detail::get_plan<Plan>(M)->exec(reinterpret_cast<pocketfft::detail::cmplx<double>*>(env.data()),
                                                   1.0, /*forward=*/false);

        // |e + i o1| is even in x: x >= 0 (q from 0 to M/2) is enough.
        const size_t half = M / 2;
        double peak = 0.0, outer = 0.0;
        for (size_t q = 0; q <= half; ++q) {
            const double a = std::abs(env[q]);
            peak = std::max(peak, a);
            if (q >= half / 2) outer = std::max(outer, a);
        }
        if (!(peak > 0.0)) return std::nullopt;
        const double threshold = level * peak;
        if (outer >= kOuterMargin * threshold) continue;

        // The last sample at or above the threshold, then the crossing to the
        // next one, interpolated in log magnitude as in 1D.
        size_t last = 0;
        for (size_t q = 0; q <= half; ++q)
            if (std::abs(env[q]) >= threshold) last = q;
        const double a = std::abs(env[last]), b = std::abs(env[last + 1]);
        const double frac = b > 0.0 && a > b ? std::clamp(std::log(a / threshold) / std::log(a / b), 0.0, 1.0) : 0.0;
        return ((double)last + frac) * span / (double)M;
    }
}

// Every scale's cone of influence in pixels: imageReachPixels at
// kCwtDumpCoiLevel (1%). Values closer than this to an edge are partly made
// of the mirror there. Throws std::runtime_error if a reach can't be pinned
// down.
inline std::vector<double> coneOfInfluencePixels(const std::vector<double>& wavelengths) {
    std::vector<double> coi(wavelengths.size());
    for (size_t s = 0; s < wavelengths.size(); ++s) {
        const std::optional<double> r = imageReachPixels(wavelengths[s], kCwtDumpCoiLevel);
        if (!r) throw std::runtime_error(std::format("cannot tell how far the {:g} px scale reaches", wavelengths[s]));
        coi[s] = *r;
    }
    return coi;
}

// The transform of one image, a scale at a time. The constructor mirrors the
// image and computes its spectrum once; computeScale() then costs two
// inverse 2D FFTs per scale (one complex-to-real for e, one complex for
// o1 + i o2), on 2W x 2H, of which only the W x H quarter is kept.
//
// Memory: the spectrum and two scratch spectra, 16 x W x H bytes each for
// the half spectra and 32 x W x H for the full one: about 64 bytes per
// pixel, 770 MB for a 12 MP photo, whatever the number of scales.
class MonogenicTransform {
public:
    // `luminance` is height rows of width values. Throws
    // std::invalid_argument if a value isn't finite (one NaN would spread
    // through the FFT to every value) or the image is empty.
    MonogenicTransform(const float* luminance, int width, int height,
                       int maxThreads = maxParallelConvolutions(std::thread::hardware_concurrency()))
        : W_((size_t)width), H_((size_t)height), arena_(std::max(1, maxThreads)) {
        if (width < 1 || height < 1) throw std::invalid_argument("the image has no pixels");
        for (size_t i = 0; i < W_ * H_; ++i)
            if (!std::isfinite(luminance[i]))
                throw std::invalid_argument(std::format("pixel ({}, {}) is not a finite number", i % W_, i / W_));
        HC_ = W_ + 1;
        spectrum_.resize(2 * H_ * HC_);
        half_.resize(2 * H_ * HC_);
        full_.resize(4 * H_ * W_);

        // Rows first: a mirrored row is the row then the row reversed, and
        // row 2H-1-y of the mirrored image is row y again, so only the first
        // H rows need transforming.
        arena_.execute([&] {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, H_, kRowBlock), [&](const tbb::blocked_range<size_t>& r) {
                thread_local std::vector<float> rows;
                const size_t n = r.size(), w2 = 2 * W_;
                rows.resize(n * w2);
                for (size_t i = 0; i < n; ++i) {
                    const float* src = luminance + (r.begin() + i) * W_;
                    float* dst = &rows[i * w2];
                    for (size_t x = 0; x < W_; ++x) dst[x] = dst[w2 - 1 - x] = src[x];
                }
                pocketfft::r2c<float>({n, w2}, {(ptrdiff_t)(w2 * sizeof(float)), (ptrdiff_t)sizeof(float)},
                                      {(ptrdiff_t)(HC_ * sizeof(Cf)), (ptrdiff_t)sizeof(Cf)}, 1, /*forward=*/true,
                                      rows.data(), &spectrum_[r.begin() * HC_], 1.0f, 1);
                for (size_t y = r.begin(); y < r.end(); ++y)
                    std::copy_n(&spectrum_[y * HC_], HC_, &spectrum_[(2 * H_ - 1 - y) * HC_]);
            });
        });
        columnPass(spectrum_.data(), HC_, 0, HC_, /*forward=*/true);
    }

    int width() const { return (int)W_; }
    int height() const { return (int)H_; }

    // One scale, written to `out` as height x width x 3 floats: e, o1, o2
    // for each pixel, row by row.
    void computeScale(double wavelength, float* out) {
        if (!(wavelength > 0.0) || !std::isfinite(wavelength))
            throw std::invalid_argument("a scale's wavelength has to be a positive number");
        const size_t H2 = 2 * H_, W2 = 2 * W_;
        // The band: frequencies with |f| < fLimit. A column or row of the
        // spectrum lies in it when its own frequency does; the rest is 0.
        const double fLimit = std::min(kGridLimit, kResponseNuMax / wavelength);
        const long bandX = std::min((long)W_, (long)std::ceil(fLimit * (double)W2)); // |kx| < bandX
        const long bandY = std::min((long)H_, (long)std::ceil(fLimit * (double)H2)); // |ky| < bandY
        const float norm = 1.0f / (float)(H2 * W2); // the inverse FFTs don't scale
        const auto fxOf = [&](long kx) { return (double)kx / (double)W2; };
        const auto fyOf = [&](size_t ky) { return (double)signedIndex(ky, H2) / (double)H2; };

        arena_.execute([&] {
            // e's spectrum: the image's, times the response.
            tbb::parallel_for(tbb::blocked_range<size_t>(0, H2, kRowBlock), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t ky = r.begin(); ky < r.end(); ++ky) {
                    Cf* dst = &half_[ky * HC_];
                    std::fill_n(dst, HC_, Cf(0.0f, 0.0f));
                    if (std::abs(signedIndex(ky, H2)) >= bandY) continue;
                    const double fy = fyOf(ky);
                    const Cf* src = &spectrum_[ky * HC_];
                    for (long kx = 0; kx < bandX; ++kx) {
                        const double gain = scaleResponse(std::hypot(fxOf(kx), fy), wavelength);
                        if (gain > 0.0) dst[kx] = src[kx] * ((float)gain * norm);
                    }
                }
            });
            // o1 + i o2's spectrum, over the full 2W columns: e's times the
            // Riesz multiplier -i (fx + i fy) / |f| = (fy - i fx) / |f|. The
            // columns past W are the conjugates of the mirrored half's.
            tbb::parallel_for(tbb::blocked_range<size_t>(0, H2, kRowBlock), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t ky = r.begin(); ky < r.end(); ++ky) {
                    Cf* dst = &full_[ky * W2];
                    std::fill_n(dst, W2, Cf(0.0f, 0.0f));
                    if (std::abs(signedIndex(ky, H2)) >= bandY) continue;
                    const double fy = fyOf(ky);
                    const Cf* row = &half_[ky * HC_];
                    const Cf* mirror = &half_[((H2 - ky) % H2) * HC_];
                    for (long kx = -(bandX - 1); kx < bandX; ++kx) {
                        const double fx = fxOf(kx), f = std::hypot(fx, fy);
                        if (!(f > 0.0)) continue;
                        const Cf v = kx >= 0 ? row[kx] : std::conj(mirror[-kx]);
                        dst[(size_t)((kx + (long)W2) % (long)W2)] = v * Cf((float)(fy / f), (float)(-fx / f));
                    }
                }
            });
        });

        // e: columns in the band back along y, then the first H rows back
        // along x to real values.
        columnPass(half_.data(), HC_, 0, (size_t)bandX, /*forward=*/false);
        arena_.execute([&] {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, H_, kRowBlock), [&](const tbb::blocked_range<size_t>& r) {
                thread_local std::vector<float> rows;
                const size_t n = r.size();
                rows.resize(n * W2);
                pocketfft::c2r<float>({n, W2}, {(ptrdiff_t)(HC_ * sizeof(Cf)), (ptrdiff_t)sizeof(Cf)},
                                      {(ptrdiff_t)(W2 * sizeof(float)), (ptrdiff_t)sizeof(float)}, 1, /*forward=*/false,
                                      &half_[r.begin() * HC_], rows.data(), 1.0f, 1);
                for (size_t i = 0; i < n; ++i) {
                    float* dst = out + (r.begin() + i) * W_ * 3;
                    for (size_t x = 0; x < W_; ++x) dst[3 * x] = rows[i * W2 + x];
                }
            });
        });

        // o1 + i o2: the band's columns on both sides of 0, then the first H
        // rows.
        columnPass(full_.data(), W2, 0, (size_t)bandX, /*forward=*/false);
        if (bandX > 1) columnPass(full_.data(), W2, W2 - (size_t)(bandX - 1), W2, /*forward=*/false);
        arena_.execute([&] {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, H_, kRowBlock), [&](const tbb::blocked_range<size_t>& r) {
                Cf* rows = &full_[r.begin() * W2];
                pocketfft::c2c<float>({r.size(), W2}, {(ptrdiff_t)(W2 * sizeof(Cf)), (ptrdiff_t)sizeof(Cf)},
                                      {(ptrdiff_t)(W2 * sizeof(Cf)), (ptrdiff_t)sizeof(Cf)}, {1}, /*forward=*/false,
                                      rows, rows, 1.0f, 1);
                for (size_t y = r.begin(); y < r.end(); ++y) {
                    const Cf* src = &full_[y * W2];
                    float* dst = out + y * W_ * 3;
                    for (size_t x = 0; x < W_; ++x) {
                        dst[3 * x + 1] = src[x].real();
                        dst[3 * x + 2] = src[x].imag();
                    }
                }
            });
        });
    }

private:
    static constexpr size_t kRowBlock = 8, kColumnBlock = 16;

    // Index k of an n-point FFT as a signed frequency index, in (-n/2, n/2].
    static long signedIndex(size_t k, size_t n) { return k <= n / 2 ? (long)k : (long)k - (long)n; }

    // In-place FFTs down columns [c0, c1) of a 2H-row array `stride`
    // elements wide.
    void columnPass(Cf* data, size_t stride, size_t c0, size_t c1, bool forward) {
        if (c0 >= c1) return;
        const size_t H2 = 2 * H_;
        arena_.execute([&] {
            tbb::parallel_for(tbb::blocked_range<size_t>(c0, c1, kColumnBlock), [&](const tbb::blocked_range<size_t>& r) {
                Cf* p = data + r.begin();
                pocketfft::c2c<float>({H2, r.size()}, {(ptrdiff_t)(stride * sizeof(Cf)), (ptrdiff_t)sizeof(Cf)},
                                      {(ptrdiff_t)(stride * sizeof(Cf)), (ptrdiff_t)sizeof(Cf)}, {0}, forward, p, p, 1.0f,
                                      1);
            });
        });
    }

    size_t W_, H_, HC_ = 0;
    std::vector<Cf> spectrum_; // 2H x (W+1): the mirrored image's half spectrum
    std::vector<Cf> half_;     // 2H x (W+1): scratch for e
    std::vector<Cf> full_;     // 2H x 2W: scratch for o1 + i o2
    tbb::task_arena arena_;
};

} // namespace wavelet2d
