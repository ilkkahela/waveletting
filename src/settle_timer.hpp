#pragma once

// Shared debounce check pulled out of wav_main.cpp's main loop -- both the
// A/D/Z/X wavelet-shape settle (kHorizSettleSeconds) and the scalogram-hover
// settle (kHoverSettleSeconds) reduce to the same question: has it been at
// least `settleSeconds` since the tracked value last changed? Pure function
// of its four arguments (no I/O, no SDL dependency -- `now`/`changeTick`/
// `perfFreq` are plain SDL_GetPerformanceCounter()/SDL_GetPerformanceFrequency()
// values the caller already has), so it's unit-testable without a window.

#include <cstdint>

inline bool hasSettledFor(uint64_t now, uint64_t changeTick, uint64_t perfFreq, double settleSeconds) {
    return (double)(now - changeTick) / (double)perfFreq > settleSeconds;
}
