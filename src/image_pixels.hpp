#pragma once

// What the 2D transform analyzes: one value per pixel, the linear-light
// luminance of the stored sRGB color, from 0 (black) to 1 (white) whatever
// the file's bit depth, the way WAV samples are scaled to +-1. Alpha is
// ignored; ImageData says whether there was any.
//
// No SDL in here: image_reader.hpp does the decoding, this file the
// arithmetic, so the arithmetic is testable on its own.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace img {

struct ImageData {
    int width = 0, height = 0;
    std::vector<float> luminance; // height rows of width values, top row first
    std::string format;           // "PNG", "JPEG", ... from the file's first bytes; "" if not recognized
    int storedBits = 0;           // bits per channel in the file, 0 if the format doesn't say
    int analyzedBits = 8;         // bits per channel the decoder delivered
    bool hadTransparency = false; // any pixel not fully opaque
    bool grayscale = true;        // every pixel had R = G = B
    std::vector<uint8_t> rgba;    // the colors, R G B A bytes, width x height, if the reader was asked to keep them
};

// The sRGB transfer function undone: a stored value in 0..1 to linear light.
// The exact piecewise curve (IEC 61966-2-1), not a 2.2 power.
inline double srgbToLinear(double c) {
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

// srgbToLinear for every 8-bit value.
inline const std::array<float, 256>& srgb8ToLinear() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) t[(size_t)i] = (float)srgbToLinear(i / 255.0);
        return t;
    }();
    return table;
}

// Rec. 709 / sRGB luminance weights; they sum to exactly 1.
inline constexpr double kLumaR = 0.2126, kLumaG = 0.7152, kLumaB = 0.0722;

// Fills out.luminance (and width, height, hadTransparency, grayscale) from
// 8-bit RGBA pixels, R G B A in byte order, `pitch` bytes per row. A gray
// pixel (R = G = B) is its own channel linearized, not a sum of three
// rounded products.
inline void luminanceFromRgba8(const uint8_t* pixels, int width, int height, size_t pitch, ImageData& out) {
    const std::array<float, 256>& lin = srgb8ToLinear();
    out.width = width;
    out.height = height;
    out.luminance.resize((size_t)width * (size_t)height);
    out.hadTransparency = false;
    out.grayscale = true;
    for (int y = 0; y < height; ++y) {
        const uint8_t* p = pixels + (size_t)y * pitch;
        float* dst = &out.luminance[(size_t)y * (size_t)width];
        for (int x = 0; x < width; ++x, p += 4) {
            if (p[3] != 255) out.hadTransparency = true;
            if (p[0] == p[1] && p[1] == p[2]) {
                dst[x] = lin[p[0]];
            } else {
                out.grayscale = false;
                dst[x] = (float)(kLumaR * lin[p[0]] + kLumaG * lin[p[1]] + kLumaB * lin[p[2]]);
            }
        }
    }
}

// The format a file's first bytes announce, for the metadata; "" if none of
// these.
inline std::string sniffImageFormat(std::span<const uint8_t> head) {
    const auto starts = [&](std::initializer_list<uint8_t> magic) {
        if (head.size() < magic.size()) return false;
        size_t i = 0;
        for (const uint8_t m : magic)
            if (head[i++] != m) return false;
        return true;
    };
    if (starts({0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'})) return "PNG";
    if (starts({0xFF, 0xD8, 0xFF})) return "JPEG";
    if (starts({'G', 'I', 'F', '8'})) return "GIF";
    if (starts({'B', 'M'})) return "BMP";
    if (starts({'q', 'o', 'i', 'f'})) return "QOI";
    if (head.size() >= 2 && head[0] == 'P' && head[1] >= '1' && head[1] <= '6') return "PNM";
    return "";
}

// Bits per channel a PNG's IHDR declares (1, 2, 4, 8 or 16); 0 if `head`
// isn't the start of a PNG. Palette images report their index depth, but
// their palette is 8-bit color: 8 is returned for them.
inline int pngBitDepth(std::span<const uint8_t> head) {
    if (sniffImageFormat(head) != "PNG" || head.size() < 26) return 0;
    if (!(head[12] == 'I' && head[13] == 'H' && head[14] == 'D' && head[15] == 'R')) return 0;
    const int depth = head[24], colorType = head[25];
    return colorType == 3 ? 8 : depth;
}

} // namespace img
