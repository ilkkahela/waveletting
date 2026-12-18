#pragma once

// Decodes an image file into what the 2D transform analyzes (see
// image_pixels.hpp), through SDL3_image. Works without SDL_Init: it only
// touches files and software surfaces, so --cwtdump stays headless.
//
// Every format arrives at 8 bits per channel: SDL3_image's stb backend
// decodes 8-bit, and its libpng path strips 16-bit PNGs to 8 bits. ImageData
// keeps the file's own depth beside it (storedBits), read from the PNG
// header where there is one.

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <SDL3/SDL.h>
#include <SDL3_image/SDL_image.h>

#include "image_pixels.hpp"

namespace img {

// Throws std::runtime_error if the file can't be read or decoded. With
// keepRgba, ImageData::rgba also holds the decoded colors, for the image
// window to show.
inline ImageData readImage(const std::string& path, bool keepRgba = false) {
    std::vector<uint8_t> head(64);
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        f.read(reinterpret_cast<char*>(head.data()), (std::streamsize)head.size());
        head.resize((size_t)f.gcount());
    }

    SDL_Surface* loaded = IMG_Load(path.c_str());
    if (!loaded) throw std::runtime_error(std::string("cannot decode ") + path + ": " + SDL_GetError());
    // RGBA32 is R, G, B, A in byte order on any machine. Palette, color-key
    // and grayscale surfaces all come out as plain RGBA.
    SDL_Surface* rgba = SDL_ConvertSurface(loaded, SDL_PIXELFORMAT_RGBA32);
    SDL_DestroySurface(loaded);
    if (!rgba) throw std::runtime_error(std::string("cannot convert ") + path + ": " + SDL_GetError());

    ImageData out;
    try {
        if (!SDL_LockSurface(rgba)) throw std::runtime_error(SDL_GetError());
        const auto* pixels = static_cast<const uint8_t*>(rgba->pixels);
        luminanceFromRgba8(pixels, rgba->w, rgba->h, (size_t)rgba->pitch, out);
        if (keepRgba) {
            out.rgba.resize((size_t)rgba->w * rgba->h * 4);
            for (int y = 0; y < rgba->h; ++y)
                std::copy_n(pixels + (size_t)y * rgba->pitch, (size_t)rgba->w * 4, out.rgba.data() + (size_t)y * rgba->w * 4);
        }
        SDL_UnlockSurface(rgba);
    } catch (...) {
        SDL_DestroySurface(rgba);
        throw;
    }
    SDL_DestroySurface(rgba);

    out.format = sniffImageFormat(head);
    out.analyzedBits = 8;
    out.storedBits = out.format == "PNG" ? pngBitDepth(head) : out.format == "JPEG" ? 8 : 0;
    if (out.width < 1 || out.height < 1) throw std::runtime_error(path + " has no pixels");
    return out;
}

} // namespace img
