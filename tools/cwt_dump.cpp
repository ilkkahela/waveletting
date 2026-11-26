// cwt_dump: headless CLI that computes exactly one row of this app's own
// CWT scalogram -- the same energy-normalized Morlet kernel, analytic
// extension, and FFT convolution computeHeatmapRow (wavelet.hpp) uses --
// and dumps the raw complex coefficients to CSV.
//
// Why this exists: the cross-validation harness (../cross_validate.py) needs
// to compare this app's own CWT math against the pywavelet-based reference
// scripts (../*.py, mirrored from the pyttis project) without dragging SDL,
// a window, or any UI state into the comparison. Every function this tool
// calls is the identical header-only free function wav_main.cpp's live
// scalogram calls -- this is not a reimplementation, just a non-interactive
// front end onto the same code path, so a match here means the *app* is
// verified, not a parallel copy of it.
//
// Deliberately dumps the dense per-sample complex coefficients rather than
// going through computeHeatmapRow's own column-binned/residual-phase output:
// the harness wants the raw arg()/abs() at every sample so it can compute
// its own carrier-relative residual (mirroring computeHeatmapRow's formula
// exactly, see wavelet.hpp around line 886) at whatever comparison points it
// chooses, without also inheriting computeHeatmapRow's max-pooling-per-
// column downsampling (fine for a screen-sized heatmap row, but a lossy
// input for numerical comparison against pywt's own dense per-sample CWT).
//
// Usage:
//   cwt_dump <wav> <f0Hz> <out.csv> [cyclesPerSigma=5.0] [sigmaMultiple=3.0]
//
// cyclesPerSigma and sigmaMultiple default to this app's own scalogram
// constants (wav_main.cpp's kMorletCycles and kAmplitudeKernelSigma) so the
// default invocation reproduces exactly what the live scalogram computes
// for a row dialed to f0Hz (fScale == 1, i.e. the scalogram's own hScale-only
// sweep -- see wav_main.cpp's heatmapBuildJob).
#include <cstdio>
#include <string>
#include <vector>

#include "wav_reader.hpp"
#include "wavelet.hpp"
#include "mother_wavelet.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "usage: %s <wav> <f0Hz> <out.csv> [cyclesPerSigma=5.0] [sigmaMultiple=3.0]\n",
            argv[0]);
        return 1;
    }
    const std::string wavPath  = argv[1];
    const double f0Hz          = std::atof(argv[2]);
    const std::string outPath  = argv[3];
    const double cyclesPerSigma = argc > 4 ? std::atof(argv[4]) : 5.0;
    const double sigmaMultiple  = argc > 5 ? std::atof(argv[5]) : 3.0;

    if (f0Hz <= 0.0) { std::fprintf(stderr, "f0Hz must be > 0\n"); return 1; }

    wav::WavData wd;
    try {
        wav::WavReader reader;
        wd = reader.read(wavPath);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "WAV error: %s\n", e.what());
        return 1;
    }
    if (wd.frameCount() == 0) { std::fprintf(stderr, "no samples\n"); return 1; }

    // Downmix to mono -- identical to wav_main.cpp's own mono/monoRaw setup.
    std::vector<float> mono(wd.frameCount());
    for (size_t i = 0; i < mono.size(); ++i) {
        float sum = 0.0f;
        for (uint16_t c = 0; c < wd.numChannels; ++c) sum += wd.channels[c][i];
        mono[i] = sum / (float)wd.numChannels;
    }
    const double sampleRate = wd.sampleRate;

    // sigma = cyclesPerSigma / f0Hz is exactly the scalogram's own per-row
    // relationship: with fScale held at 1 (the scalogram sweeps hScale only,
    // never fScale), dilatedOscillatorF0 == kMorletF0Hz/hScale and sigmaT ==
    // kBaseSigmaSeconds*hScale == (kMorletCycles/kMorletF0Hz)*hScale, so
    // f0*sigmaT == kMorletCycles regardless of hScale -- a genuine constant-Q
    // Morlet family, same as pywt's cmor at a fixed (bandwidth, center).
    // Passing f0Hz and cyclesPerSigma directly (rather than kMorletF0Hz/
    // hScale/fScale) sidesteps reproducing wav_main.cpp's own kScaleMin/Max
    // plumbing for a tool that only ever needs one row at a time.
    const double sigmaSeconds = cyclesPerSigma / f0Hz;

    // WaveletFamilyParams with baseF0Hz == baseSigmaSeconds == 1.0: with
    // hScale == sigmaSeconds and fScale == f0Hz * sigmaSeconds, dilated
    // OscillatorF0 == baseF0Hz*fScale/hScale == f0Hz exactly, and sigmaT ==
    // baseSigmaSeconds*hScale == sigmaSeconds exactly -- i.e. this is just a
    // convenient unit choice for the two knobs, not a different wavelet.
    WaveletFamilyParams params{sampleRate, /*baseF0Hz=*/1.0, /*baseSigmaSeconds=*/1.0};
    const double hScale = sigmaSeconds;
    const double fScale = f0Hz * sigmaSeconds;

    const MotherWavelet* morlet = nullptr;
    for (const MotherWavelet* w : motherWavelets()) {
        if (std::string(w->name()) == "MORLET") { morlet = w; break; }
    }
    if (!morlet) { std::fprintf(stderr, "MORLET wavelet not registered\n"); return 1; }

    // Edge-taper + prepare the shared spectrum exactly as wav_main.cpp does
    // before any kernel is ever convolved against monoRaw (see its own
    // comment on why taper-before-prepare order matters).
    const long half = (long)std::llround(sigmaMultiple * sigmaSeconds * sampleRate);
    const long taperCap = (long)(mono.size() / 10);
    applyHannEdgeTaper(mono, (size_t)std::min<long>(half, taperCap));

    SharedSignalSpectrum spectrum;
    spectrum.prepare(mono, (size_t)(2 * half + 1));

    std::vector<float> kernel = buildEnergyNormalizedKernel(*morlet, hScale, fScale, params, sigmaMultiple);
    std::vector<Complex> analyticKernel = makeAnalyticWavelet(kernel);
    std::vector<Complex> c = convolveSharedComplex(spectrum, analyticKernel);
    const double carrierHz = morlet->referenceCarrierHz(hScale, fScale, params);

    FILE* f = std::fopen(outPath.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot open %s for writing\n", outPath.c_str()); return 1; }
    std::fprintf(f, "# sampleRate=%.10g f0Hz=%.10g sigmaSeconds=%.10g carrierHz=%.10g kernelLen=%zu\n",
                 sampleRate, f0Hz, sigmaSeconds, carrierHz, kernel.size());
    std::fprintf(f, "index,re,im\n");
    for (size_t i = 0; i < c.size(); ++i) {
        std::fprintf(f, "%zu,%.9g,%.9g\n", i, (double)c[i].real(), (double)c[i].imag());
    }
    std::fclose(f);
    std::fprintf(stderr, "wrote %s (%zu samples, carrierHz=%.6g)\n", outPath.c_str(), c.size(), carrierHz);
    return 0;
}
