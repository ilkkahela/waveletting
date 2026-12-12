// The two built-in mother-wavelet families -- Morlet and Mexican Hat --
// each a small class implementing mother_wavelet.hpp's MotherWavelet
// interface and self-registering via MOTHER_WAVELET_REGISTER.
// The actual kernel-generation math lives in wavelet.hpp as plain,
// independently unit-tested free functions (makeMorletMotherWavelet et
// al.) -- these classes are thin adapters from that math onto the
// interface, not a reimplementation of it.
//
// Use this file as the template for your own wavelet: copy one class,
// rename it, replace build()'s (and, if it has no real carrier,
// referenceCarrierHz()'s) body with your own math, and add your own
// MOTHER_WAVELET_REGISTER line. See mother_wavelet.hpp's own top-of-file
// comment for the full recipe.

#include "mother_wavelet.hpp"
#include "wavelet.hpp"

namespace {

// A Gaussian-enveloped cosine, tuned with Z/X over its reference frequency.
class MorletWavelet : public MotherWavelet {
public:
    const char* name() const override { return "MORLET"; }
    bool hasFrequencyParam() const override { return true; }

    std::vector<float> build(double hScale, double fScale, const WaveletFamilyParams& p,
                              double sigmaMultiple, double sampleRateOverride) const override {
        const double sr = sampleRateOverride > 0.0 ? sampleRateOverride : p.sampleRate;
        double sigmaT       = p.baseSigmaSeconds * hScale;
        double oscillatorF0 = dilatedOscillatorF0(hScale, fScale, p);
        return makeMorletMotherWavelet(sr, oscillatorF0, sigmaT, sigmaMultiple);
    }

    double referenceCarrierHz(double hScale, double fScale, const WaveletFamilyParams& p) const override {
        return dilatedOscillatorF0(hScale, fScale, p);
    }

    bool analyticBand(double hScale, double fScale, const WaveletFamilyParams& p, double sigmaMultiple,
                      double& loHz, double& hiHz, double& halfSupportSeconds) const override {
        response(hScale, fScale, p).band(loHz, hiHz);
        halfSupportSeconds = sigmaMultiple * p.baseSigmaSeconds * hScale; // same support build() truncates to
        return true;
    }

    void sampleAnalyticResponse(double hScale, double fScale, const WaveletFamilyParams& p,
                                double startHz, double stepHz, size_t count, float* out) const override {
        const MorletAnalyticResponse r = response(hScale, fScale, p);
        for (size_t i = 0; i < count; ++i) out[i] = (float)r.at(startHz + (double)i * stepHz);
    }

private:
    static MorletAnalyticResponse response(double hScale, double fScale, const WaveletFamilyParams& p) {
        return MorletAnalyticResponse(p.sampleRate, dilatedOscillatorF0(hScale, fScale, p),
                                       p.baseSigmaSeconds * hScale);
    }
};
MOTHER_WAVELET_REGISTER(MorletWavelet);

// The Mexican hat (Ricker) wavelet -- the negative normalized second
// derivative of a Gaussian, a single central hump flanked by two smaller
// negative side lobes. A fixed shape -- nothing for Z/X to sweep.
class MexicanHatWavelet : public MotherWavelet {
public:
    const char* name() const override { return "MEXICAN HAT"; }
    bool hasFrequencyParam() const override { return false; }

    std::vector<float> build(double hScale, double /*fScale*/, const WaveletFamilyParams& p,
                              double sigmaMultiple, double sampleRateOverride) const override {
        const double sr = sampleRateOverride > 0.0 ? sampleRateOverride : p.sampleRate;
        double sigmaT = p.baseSigmaSeconds * hScale; // same envelope-width scaling as Morlet's own sigmaT
        return makeMexicanHatMotherWavelet(sr, sigmaT, sigmaMultiple);
    }

    // No oscillator of its own -- the Ricker wavelet's well-known spectral
    // peak frequency, f_peak = sqrt(2) / (2*pi*sigma) (where the magnitude
    // of its Fourier transform, proportional to
    // omega^2 * exp(-sigma^2*omega^2/2), is maximized -- found by setting
    // d/domega of that exponent's log to zero), stands in as a meaningful
    // "expected phase ramp" instead.
    double referenceCarrierHz(double hScale, double /*fScale*/, const WaveletFamilyParams& p) const override {
        double sigmaT = p.baseSigmaSeconds * hScale;
        return std::numbers::sqrt2 / (2.0 * kPi * sigmaT);
    }

    bool analyticBand(double hScale, double /*fScale*/, const WaveletFamilyParams& p, double sigmaMultiple,
                      double& loHz, double& hiHz, double& halfSupportSeconds) const override {
        const double sigmaT = p.baseSigmaSeconds * hScale;
        MexicanHatAnalyticResponse(p.sampleRate, sigmaT).band(loHz, hiHz);
        halfSupportSeconds = sigmaMultiple * sigmaT;
        return true;
    }

    void sampleAnalyticResponse(double hScale, double /*fScale*/, const WaveletFamilyParams& p,
                                double startHz, double stepHz, size_t count, float* out) const override {
        const MexicanHatAnalyticResponse r(p.sampleRate, p.baseSigmaSeconds * hScale);
        for (size_t i = 0; i < count; ++i) out[i] = (float)r.at(startHz + (double)i * stepHz);
    }
};
MOTHER_WAVELET_REGISTER(MexicanHatWavelet);

} // namespace
