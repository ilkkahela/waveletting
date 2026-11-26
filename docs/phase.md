# Carrier-relative phase residual vs. pywavelet's raw phase

## Why the rainbow orientation differs
Both the pywavelet reference scripts (wavelet_image.py, morlet_chirp_image.py,
util.py) and this project's scalogram lay pixels out the same way: rows
stacked by frequency/scale (top = high frequency), columns = time. The
difference in rainbow orientation comes from what phase value is turned
into hue, not from axis layout.

pywavelet colors every pixel with hue = angle(c) -- the raw, absolute phase
of the CWT coefficient (util.py render_phase_magnitude_image). For a genuine
resonance, that phase advances continuously at `~2*pi*f*t`, so within a single
frequency row it wraps through the full rainbow many times over a short span
of time. That's a fast cycle along the time axis, so the resonant ridge
(which runs horizontally -- constant frequency over time) gets tiled with
many thin, fast-cycling color bands that read as VERTICAL rainbow stripes
crossing it.

This project avoids that. heat_color.hpp and wavelet.hpp's
computeHeatmapRow compute a carrier-relative phase residual: they subtract
each row's own expected linear carrier-phase ramp (carrierPhase =
`2*pi*carrierHz*t`) before wrapping. For a row whose dialed frequency
genuinely matches the signal, that residual sits still over time (a
phase-locked match gives a *stable* hue instead of cycling through the
rainbow). But each row references its own carrier frequency, so moving
VERTICALLY across adjacent frequency rows near (but not exactly on) the
true resonance, the mismatch between that row's reference and the signal's
actual instantaneous frequency grows, and the residual -- and hence hue --
drifts row to row. The result is roughly constant-hue horizontal bands that
change color as you step through frequency rows: rainbows that cross the
resonant area HORIZONTALLY.

So: pywt shows raw phase, which cycles fastest along time -> vertical
rainbow stripes. This project shows carrier-relative residual phase, which
is stabilized along time but varies across frequency rows -> horizontal
rainbow stripes. This is an intentional design choice (matching pywt's hue
convention but not its raw-phase noisiness) -- see the block comment above
`heatColor` in `src/heat_color.hpp` and the `computeHeatmapRow` comment in
`src/wavelet.hpp`.

## Literature on the carrier-relative phase residual technique
**Core reference**

N. Delprat, B. Escudie, P. Guillemain, R. Kronland-Martinet,
P. Tchamitchian, B. Torresani, "Asymptotic wavelet and Gabor analysis:
Extraction of instantaneous frequencies," IEEE Transactions on
Information Theory, vol. 38, no. 2, pp. 644-664, 1992.

Using a stationary-phase approximation, this paper shows that for a CWT
coefficient W(a,b) computed with a wavelet of center frequency w0, at a
"ridge" point where the analyzing scale a matches the signal's true local
instantaneous frequency:

      d/db [arg W(a,b)]  ~=  w0 / a

i.e. the raw phase grows linearly at exactly the analyzing wavelet's own
carrier rate. This is the theoretical justification for subtracting
`2*pi*carrierHz*t` before wrapping: at a genuine match, that linear term is
the whole story, so the residual is stationary; away from a match, the
residual's drift rate is literally the instantaneous-frequency mismatch.
The "stable hue = phase-locked, drifting hue = mismatch" behavior in this
project's heatColor/computeHeatmapRow is a direct visualization of the
Delprat et al. ridge condition.

**Modern descendant**

I. Daubechies, S. Maes, "A nonlinear squeezing of the continuous wavelet
transform based on auditory nerve models," 1996.

I. Daubechies, J. Lu, H.-T. Wu, "Synchrosqueezed wavelet transforms: An
empirical mode decomposition-like tool," Applied and Computational
Harmonic Analysis, vol. 30, no. 2, pp. 243-261, 2011.

Synchrosqueezing formalizes and extends the same phase-derivative idea
algorithmically: it computes the instantaneous frequency estimate
`w(a,b) = -i * d/db[log W(a,b)]` at every point and reassigns (squeezes)
each coefficient from its nominal scale onto the frequency axis at
w(a,b) instead. Where this project's carrier-relative residual is a
diagnostic (color-code how far off the dialed frequency is from the true
one), synchrosqueezing takes the same phase-derivative-vs-analyzing-
frequency discrepancy and uses it to actively relocate energy, producing
a sharper time-frequency image. Same underlying quantity, different use.

**Broader framing**

What the code calls "carrier-relative phase residual" is the CWT-domain
version of coherent/synchronous demodulation from classical
communications theory (heterodyne against a local reference oscillator,
then read the residual phase) -- the same operation shows up under that
name in wavelet-ridge fringe-pattern/interferometry demodulation work,
applying the identical "subtract a reference phase ramp, then unwrap"
step per-scale to optical fringe patterns rather than audio.

If a single citation is needed (e.g. for a code comment or README),
Delprat et al. 1992 is the right one -- it specifically proves the
stationary-phase-at-the-ridge property this residual is built to expose.

## Sources
- Asymptotic Wavelet and Gabor Analysis: Extraction of instantaneous
frequencies (IEEE Xplore):
https://ieeexplore.ieee.org/abstract/document/119728
- Asymptotic Wavelet and Gabor Analysis (ResearchGate PDF):
https://www.researchgate.net/publication/3077966_Asymptotic_Wavelet_and_Gabor_Analysis_Extraction_of_instantaneous_frequencies
- Synchrosqueezed wavelet transforms: An empirical mode decomposition-like
tool (ScienceDirect):
https://www.sciencedirect.com/science/article/pii/S1063520310001016
- On the extraction of instantaneous frequencies from ridges in
time-frequency representations of signals (arXiv):
https://arxiv.org/html/1310.7276
- Spatial and temporal carrier fringe pattern demodulation using the 1D
CWT (fringe-pattern phase demodulation via reference-phase subtraction):
https://www.academia.edu/11591204/Spatial_and_temporal_carrier_fringe_pattern_demodulation_using_the_one_dimensional_continuous_wavelet_transform_Recent_progress_challenges_and_suggested_developments
</content>
