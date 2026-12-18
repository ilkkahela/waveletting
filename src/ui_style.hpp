#pragma once

// What every window of the app draws alike: its background and its text.
// Shared by the WAV window (wav_main.cpp) and the image window
// (image_viewer.hpp), so the two look like one program.

#include <SDL3/SDL.h>

// Behind every panel.
inline constexpr SDL_Color kBackgroundColor{10, 10, 16, 255};

// Single color for all on-screen text (labels, readouts, HUD panels, help
// screen) so nothing clashes with the cursor time readout's color.
inline constexpr SDL_Color kTextColor{210, 210, 230, 255};

// Single shared size for every on-screen text element (labels, readouts,
// HUD panels, help screen, hint, legend) -- twice SDL_RenderDebugText's
// native SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE -- so nothing on screen reads
// at a different scale from anything else.
inline constexpr float kUiTextScale = 2.0f;
