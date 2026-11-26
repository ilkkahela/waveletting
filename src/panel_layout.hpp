#pragma once

// GRID-mode panel geometry (the left-side panel stack: WAVELET/INPUT/
// CONVOLUTION BAND/AMPLITUDE/PHASE): each panel gets a proportional slice of
// the available height, with kConvBandPanelIndex getting a smaller custom
// weight than the rest (see PanelLayout's constructor comment). Pulled out
// of wav_main.cpp's render loop into its own header, like heat_color.hpp and
// waveform_render.hpp before it, because topY/heightPx/indexAtY all have to
// agree with each other -- if any one of them drifts from the others,
// panels silently gap, overlap, or mouse hits route to the wrong panel --
// and that kind of layout regression is exactly what an independently
// testable class catches that inline lambdas closing over main()'s local
// state cannot.

#include <algorithm>
#include <vector>

class PanelLayout {
public:
    // Every panel gets weight 1.0 except convBandIndex (pass -1 for "no
    // special-cased panel"), which gets (n-1)/(2n-1) -- exactly half the
    // equal 1/n share every other panel would get. That value comes from
    // solving weight_conv/(weight_conv + (n-1)*1) == 1/(2n) for weight_conv
    // with every other panel kept at weight 1.
    PanelLayout(int numPanels, int convBandIndex) {
        weight_.assign((size_t)std::max(numPanels, 0), 1.0f);
        if (convBandIndex >= 0 && convBandIndex < numPanels) {
            weight_[(size_t)convBandIndex] =
                (float)(numPanels - 1) / (float)(2 * numPanels - 1);
        }
        weightSum_ = 0.0f;
        for (float w : weight_) weightSum_ += w;
        prefix_.assign(weight_.size() + 1, 0.0f);
        for (size_t i = 0; i < weight_.size(); ++i) prefix_[i + 1] = prefix_[i] + weight_[i];
    }

    int numPanels() const { return (int)weight_.size(); }
    float weight(int si) const { return weight_[(size_t)si]; }

    float topY(int si, float winH) const {
        return winH * prefix_[(size_t)si] / weightSum_;
    }
    float heightPx(int si, float winH) const {
        return winH * weight_[(size_t)si] / weightSum_;
    }
    // Inverse of topY/heightPx: which panel a given screen Y falls in.
    int indexAtY(float y, float winH) const {
        int n = numPanels();
        float frac = std::clamp(y / std::max(winH, 1e-6f), 0.0f, 0.999999f) * weightSum_;
        int si = 0;
        while (si + 1 < n && frac >= prefix_[(size_t)si + 1]) ++si;
        return si;
    }

private:
    std::vector<float> weight_;
    std::vector<float> prefix_; // size numPanels()+1; prefix_[i] = sum of weight_[0..i)
    float weightSum_ = 0.0f;
};
