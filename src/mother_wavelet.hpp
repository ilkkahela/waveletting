#pragma once

// The pluggable mother-wavelet interface: implement MotherWavelet to add a
// brand-new wavelet family to this app without editing any existing file.
// See mother_wavelets.cpp for two worked examples (Morlet, Mexican Hat) --
// copy one as a starting point for your own.
//
// To add a family:
//   1. Write a new .cpp (anywhere in the project) with a class that derives
//      from MotherWavelet and implements its pure-virtual methods.
//   2. At file scope in that same .cpp, write
//          MOTHER_WAVELET_REGISTER(YourClassName)
//      This registers one instance of your class into the shared registry
//      (motherWavelets() below) at static-init time -- no other file needs
//      editing for it to take effect.
//   3. Add your .cpp to the relevant CMakeLists.txt executable's sources.
//      This is the one unavoidable build-system touch -- C++ has no
//      runtime plugin loading without a separate dynamic-linking layer,
//      which is out of scope here.
// That's the whole integration surface: wav_main.cpp's Space key cycles
// through every registered wavelet generically (see its familyIndexByName/
// waveletFamily), and Z/X (reference frequency, if
// hasFrequencyParam() is true), the CWT scalogram, the CONVOLUTION BAND
// panel, and the 'O' search all drive any registered wavelet through this
// same interface -- whether it's one of the two built-ins or your own.

#include <vector>

// The handful of app-level constants every wavelet's build()/
// referenceCarrierHz() needs -- the recording's real sample rate, and the
// family-shape constants wav_main.cpp derives from its own kMorletF0Hz/
// kBaseSigmaSeconds. Bundled into one
// struct rather than threaded through as individual arguments, so adding a
// new shared constant later doesn't change every implementation's call
// signature.
struct WaveletFamilyParams {
    double sampleRate;             // the recording's real sample rate (Hz)
    double baseF0Hz;                // oscillator frequency at freqScale == horizScale == 1 (wav_main.cpp's kMorletF0Hz)
    double baseSigmaSeconds;        // envelope width (Morlet/Mexican Hat) at horizScale == 1.0 (kBaseSigmaSeconds)
};

// One mother-wavelet family. Every method is a pure function of its
// explicit arguments -- no captured or mutable state, no I/O -- so a
// conforming implementation is trivially unit-testable in isolation, the
// same discipline wavelet.hpp's own free kernel-builder functions already
// follow.
class MotherWavelet {
public:
    virtual ~MotherWavelet() = default;

    // Display name shown in the WAVELET/CONVOLUTION BAND panel titles and
    // the scalogram readout (e.g. "MORLET", "MEXICAN HAT"). Returns a
    // pointer with static storage duration (a string literal, typically).
    virtual const char* name() const = 0;

    // Whether this family has a reference-frequency shape parameter for
    // Z/X to sweep -- a "carrier" riding on the envelope, e.g. Morlet's
    // inner cosine. False for a fixed shape with nothing to tune that way
    // (e.g. Mexican Hat); Z/X then does nothing while it's active,
    // and the scalogram/search/readouts don't show a frequency for it.
    virtual bool hasFrequencyParam() const = 0;

    // Builds this family's kernel at the given (hScale, fScale): hScale
    // dilates the envelope/period; fScale is the reference-frequency
    // multiplier (Z/X), meaningful only when hasFrequencyParam() is true.
    // `sigmaMultiple` truncates an unbounded envelope at that many standard
    // deviations (a smaller value for the heatmap/search's amplitude-only
    // kernels, a larger one for the display kernel's visual fidelity);
    // `sampleRateOverride` (0 => use p.sampleRate) lets a caller ask for a
    // denser *display-only* kernel -- never pass anything else for a
    // kernel that's actually going to be convolved against real signal
    // data, since that one has to stay at the recording's real rate to
    // mean anything as an FFT kernel.
    virtual std::vector<float> build(double hScale, double fScale, const WaveletFamilyParams& p,
                                      double sigmaMultiple = 4.0,
                                      double sampleRateOverride = 0.0) const = 0;

    // The reference oscillator frequency (Hz) a caller measures phase
    // deviation against (see wavelet.hpp's computeHeatmapRow) -- this
    // family's actual carrier if it has one (hasFrequencyParam() == true),
    // or a meaningful stand-in "expected phase ramp" otherwise (e.g.
    // Mexican Hat's spectral peak frequency).
    virtual double referenceCarrierHz(double hScale, double fScale, const WaveletFamilyParams& p) const = 0;

    // ── Optional: closed-form frequency response ──────────────────────────
    // Lets computeHeatmapRow (wavelet.hpp) skip building, Hilbert-
    // transforming and FFT-ing a time-domain kernel for every scalogram row,
    // and evaluate only the narrow band of frequencies the row actually
    // responds to -- see computeHeatmapRowBandLimited. A family without a
    // closed form keeps the defaults below and takes the time-domain kernel
    // path, unchanged; nothing else needs implementing.
    //
    // Returns false (the default) when this family has no closed form.
    // Otherwise fills:
    //   loHz, hiHz           -- the band (0 <= loHz < hiHz) outside which the
    //                           response below is negligible (well under
    //                           float precision relative to its peak); hiHz
    //                           may lie above Nyquist, the caller cuts there;
    //   halfSupportSeconds   -- the half-length build() would truncate the
    //                           kernel to at this `sigmaMultiple`, so the
    //                           caller can apply the same zero-padding
    //                           requirement the time-domain path has.
    virtual bool analyticBand(double /*hScale*/, double /*fScale*/, const WaveletFamilyParams& /*p*/,
                              double /*sigmaMultiple*/,
                              double& /*loHz*/, double& /*hiHz*/, double& /*halfSupportSeconds*/) const {
        return false;
    }

    // Frequency response, at `count` frequencies startHz + i*stepHz (all
    // >= 0), of the kernel computeHeatmapRow's time-domain path would use:
    // build() at p.sampleRate, energy-normalized (sum of squares == 1), made
    // analytic (positive frequencies doubled, negative ones zeroed), and
    // centered on its middle sample. Only valid for zero-phase (symmetric)
    // kernels, whose response is real. Untruncated, i.e. the limit of
    // build() as sigmaMultiple grows. Only called when analyticBand()
    // returned true.
    virtual void sampleAnalyticResponse(double /*hScale*/, double /*fScale*/, const WaveletFamilyParams& /*p*/,
                                         double /*startHz*/, double /*stepHz*/, size_t /*count*/,
                                         float* /*out*/) const {}
};

// The shared registry every registered wavelet lands in, in registration
// order -- stable within one .cpp's own static-init order, but unspecified
// *across* translation units, the same as C++ static-init order generally.
// A caller that needs a specific built-in should look it up by name()
// rather than assume an index (see wav_main.cpp's familyIndexByName).
inline std::vector<const MotherWavelet*>& motherWaveletRegistryMutable() {
    static std::vector<const MotherWavelet*> registry;
    return registry;
}
inline const std::vector<const MotherWavelet*>& motherWavelets() {
    return motherWaveletRegistryMutable();
}

// Registers one default-constructed, function-local-static instance of T
// (which must derive from MotherWavelet) into motherWavelets() the first
// time this registrar itself is constructed -- see MOTHER_WAVELET_REGISTER
// below, which is the only intended way to use this.
template <typename T>
struct MotherWaveletRegistrar {
    MotherWaveletRegistrar() {
        static const T instance{};
        motherWaveletRegistryMutable().push_back(&instance);
    }
};

// The entire integration surface for adding a new wavelet family: write a
// class deriving from MotherWavelet, then add this macro at file scope in
// the same .cpp (see this header's own top-of-file comment for the full
// three-step recipe).
#define MOTHER_WAVELET_REGISTER(ClassName) \
    static const ::MotherWaveletRegistrar<ClassName> kMotherWaveletRegistrar_##ClassName
