#pragma once

// Every fixed (non-computed) color used to draw the waveform panels and
// their overlays -- the WAVELET/INPUT/CONVOLUTION BAND/AMPLITUDE/PHASE
// series, the Hilbert/quadrature overlay, the hover-wavelet overlay, and
// the shared mouse/scale crosshair lines -- pulled out into its own header
// for the same reason heat_color.hpp exists: a single, independently
// tweakable place to retune the palette rather than magic SDL_Color
// literals scattered through wav_main.cpp's render loop. This header is
// pure data (no logic) -- heat_color.hpp's computed heatmap/convolution-
// band colorway is a separate concern and stays where it is.

#include <SDL3/SDL.h>

// MORLET MOTHER WAVELET panel trace (real part). ~193 deg hue, chosen to
// sit far from the Hilbert overlay's hue below so the two visibly read as
// distinct even where they cross.
inline constexpr SDL_Color kMorletColor{0, 200, 255, 255};

// Hilbert/quadrature overlay on the WAVELET panel (morletHilbert):
// deliberately far from kMorletColor's hue (~328 deg vs ~193 deg) -- see
// its call site's own comment.
inline constexpr SDL_Color kHilbertColor{255, 20, 147, 255};

// INPUT panel trace.
inline constexpr SDL_Color kInputColor{255, 255, 255, 230};

// CONVOLUTION BAND and AMPLITUDE panel traces, and the scalogram hover
// crosshair's horizontal (scale) line, which reuses this same color so the
// crosshair visibly ties back to the panel it's reading from. A warm
// amber/mustard, kept a shade lighter than a fully saturated orange so it
// reads clearly against the dark background without looking dull.
inline constexpr SDL_Color kMustardColor{255, 195, 110, 230};

// PHASE panel trace.
inline constexpr SDL_Color kPhaseColor{200, 120, 255, 230};

// The mother wavelet overlaid on the WAVELET panel at the scalogram's
// hovered (scale, shape-parameter) pair -- a warm gold, distinct from both
// kMorletColor (the panel's own resting trace) and kMustardColor (so it
// doesn't read as "the same thing" as the convolution/amplitude traces).
inline constexpr SDL_Color kHoverWaveletColor{255, 190, 60, 220};

// Shared mouse-position / scalogram vertical crosshair line: bright white,
// used unconditionally at the raw mouseX and reprojected onto the
// convolution-band-aligned panels -- see its call sites' own comments for
// why it's deliberately the same color/line in both places.
inline constexpr SDL_Color kCursorColor{255, 255, 255, 210};
