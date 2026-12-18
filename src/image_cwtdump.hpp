#pragma once

// `waveletting --cwtdump image.png -o out.cwt [--per-octave N]`: the 2D
// monogenic Mexican hat transform of an image (wavelet2d.hpp), as numbers.
//
// out.cwt (cwt_file.hpp) holds three files:
//   scalogram.json  the transform, every scale's wavelength and cone of
//                   influence, and how the pixels were read
//   image.npy       the values analyzed: float32 (height, width),
//                   linear-light luminance, 0 black to 1 white
//   scalogram.npy   float32 (scales, height, width, 3): e, o1, o2 for every
//                   scale and pixel, finest scale first, raw and linear
//
// No SDL in here: the decoding is passed in (cwtdump_command.hpp passes
// image_reader.hpp's), so image_cwtdump_test.cpp can test the rest headless.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cwt_file.hpp"
#include "cwtdump.hpp"
#include "image_pixels.hpp"
#include "ranges.hpp"
#include "wavelet2d.hpp"

// Refuses the options that are for recordings only. Throws
// std::invalid_argument saying which.
inline void checkImageDumpArgs(const CwtDumpArgs& a) {
    const auto refuse = [](std::string_view option, std::string_view why) {
        throw std::invalid_argument(std::format("{} is for recordings; {}", option, why));
    };
    if (a.widthGiven) refuse("--width", "an image's scales keep the image's own size");
    if (a.heightGiven) refuse("--height", "an image's scales are set by --per-octave");
    if (a.waveletGiven) refuse("--wavelet", "images use the monogenic Mexican hat");
    if (a.cyclesGiven) refuse("--cycles", "images use the monogenic Mexican hat");
}

// Size in bytes of image.npy and of scalogram.npy.
inline uint64_t imageDumpImageSize(int width, int height) {
    const size_t shape[] = {(size_t)height, (size_t)width};
    return npyHeader("<f4", shape).size() + (uint64_t)width * (uint64_t)height * sizeof(float);
}
inline uint64_t imageDumpArraySize(int width, int height, size_t scales) {
    const size_t shape[] = {scales, (size_t)height, (size_t)width, 3};
    return npyHeader("<f4", shape).size() + (uint64_t)scales * (uint64_t)width * (uint64_t)height * 3 * sizeof(float);
}

// Every scale's cone of influence in pixels, finest first: within this
// distance of an edge, a point just past the edge would still read more than
// kCwtDumpCoiLevel of its peak.
inline std::vector<double> imageDumpCoiPixels(const std::vector<double>& wavelengths) {
    return wavelet2d::coneOfInfluencePixels(wavelengths);
}

// Everything needed to read the arrays without the image or this source.
inline std::string imageDumpMetadata(const img::ImageData& im, std::string_view source,
                                     const std::vector<double>& wavelengths, int perOctave) {
    const size_t S = wavelengths.size();
    const auto list = [&](const char* key, const auto& value, bool last = false) {
        std::string j = std::format("  \"{}\": [", key);
        for (size_t s = 0; s < S; ++s) j += std::format("{}{:.9g}", s ? ", " : "", value(wavelengths[s], s));
        return j + (last ? "]\n" : "],\n");
    };
    const std::vector<double> coi = imageDumpCoiPixels(wavelengths);

    std::string j = "{\n  \"format\": \"waveletting image scalogram\",\n  \"version\": 1,\n";
    j += std::format("  \"source\": {},\n", jsonString(source));
    j += std::format("  \"width\": {},\n  \"height\": {},\n", im.width, im.height);
    j += std::format("  \"image_format\": {},\n", im.format.empty() ? "null" : jsonString(im.format));
    j += std::format("  \"stored_bits_per_channel\": {},\n",
                     im.storedBits > 0 ? std::to_string(im.storedBits) : std::string("null"));
    j += std::format("  \"analyzed_bits_per_channel\": {},\n", im.analyzedBits);
    j += std::format("  \"had_transparency\": {},\n  \"grayscale\": {},\n", im.hadTransparency, im.grayscale);
    j += "  \"pixel_values\": \"image.npy, float32 (height, width): linear-light luminance, the sRGB transfer function "
         "undone and then 0.2126 R + 0.7152 G + 0.0722 B; 0 is black, 1 white. Alpha is ignored\",\n";
    j += std::format("  \"dtype\": \"float32\",\n  \"shape\": [{}, {}, {}, 3],\n", S, im.height, im.width);
    j += "  \"axes\": [\"scale\", \"y\", \"x\", \"component\"],\n";
    j += "  \"components\": [\"e\", \"o1\", \"o2\"],\n";
    j += "  \"e\": \"the image convolved with the scale's Mexican hat: positive on bright blobs and lines, negative on "
         "dark ones, crossing zero on edges\",\n";
    j += "  \"o1\": \"the Riesz transform of e along x, the columns, to the right\",\n";
    j += "  \"o2\": \"the Riesz transform of e along y, the rows, down\",\n";
    j += "  \"amplitude\": \"sqrt(e^2 + o1^2 + o2^2): a grating of contrast C at a scale's own wavelength reads C\",\n";
    j += "  \"phase\": \"atan2(sqrt(o1^2 + o2^2), e), 0 to pi: 0 on a bright line or blob, pi on a dark one, pi/2 on "
         "an edge\",\n";
    j += "  \"orientation\": \"atan2(o2, o1): radians from +x toward +y (clockwise on screen), across the edge or "
         "line; on an edge it points from the bright side to the dark side\",\n";
    j += "  \"wavelet\": {\n"
         "    \"name\": \"monogenic mexican hat\",\n"
         "    \"formula\": \"(2 - r^2 / sigma^2) * exp(-r^2 / (2 sigma^2))\",\n"
         "    \"spectrum\": \"nu^2 * exp(1 - nu^2), nu = |f| * wavelength_px, f in cycles per pixel; 0 where |f| >= "
         "0.5\",\n"
         "    \"riesz\": \"o1 + i o2 has spectrum -i (fx + i fy) / |f| times e's\",\n"
         "    \"normalization\": \"amplitude: the spectrum peaks at 1 at every scale. Multiply a scale's values by "
         "its energy_factors entry for a Mexican hat of unit L2 norm, where white noise reads the same at every "
         "scale\"\n"
         "  },\n";
    j += "  \"edges\": \"mirrored: the image is reflected at each edge (half-sample symmetric, as scipy.ndimage's "
         "mode 'reflect')\",\n";
    j += std::format("  \"scale_spacing\": \"logarithmic\",\n  \"scales_per_octave\": {},\n", perOctave);
    j += std::format("  \"cone_of_influence\": \"coi_px, one per scale: values closer than this to an edge are "
                     "partly made of the reflection, where a point just past the edge would still read over {:g}% "
                     "of its peak\",\n",
                     100.0 * kCwtDumpCoiLevel);
    j += list("wavelengths_px", [](double w, size_t) { return w; });
    j += list("sigmas_px", [](double w, size_t) { return wavelet2d::sigmaOfWavelength(w); });
    j += list("blob_diameters_px", [](double w, size_t) { return wavelet2d::blobDiameterOfWavelength(w); });
    j += list("cycles_per_px", [](double w, size_t) { return 1.0 / w; });
    j += list("coi_px", [&](double, size_t s) { return coi[s]; });
    j += list("energy_factors", [](double w, size_t) { return wavelet2d::energyFactor(w); }, /*last=*/true);
    return j + "}\n";
}

// Sends image.npy and then scalogram.npy to `out`, reporting progress on
// `progress` (may be null). Scales go out one at a time, so the whole array
// is never in memory.
inline void writeImageDumpArrays(const img::ImageData& im, const std::vector<double>& wavelengths, const ByteSink& out,
                                 std::FILE* progress) {
    const size_t W = (size_t)im.width, H = (size_t)im.height, S = wavelengths.size();
    if (im.luminance.size() != W * H) throw std::runtime_error("the image's pixels don't match its size");

    const size_t imageShape[] = {H, W};
    const std::string imageHeader = npyHeader("<f4", imageShape);
    out(imageHeader.data(), imageHeader.size());
    out(im.luminance.data(), im.luminance.size() * sizeof(float));

    if (progress) { std::fprintf(progress, "Transforming %zu x %zu pixels...\n", W, H); std::fflush(progress); }
    wavelet2d::MonogenicTransform transform(im.luminance.data(), im.width, im.height);

    const size_t shape[] = {S, H, W, 3};
    const std::string header = npyHeader("<f4", shape);
    out(header.data(), header.size());
    std::vector<float> scale(H * W * 3);
    RowProgress bar(progress, (int)S, "scale");
    for (size_t s = 0; s < S; ++s) {
        transform.computeScale(wavelengths[s], scale.data());
        out(scale.data(), scale.size() * sizeof(float));
        bar.tick();
    }
}

// The command for an image, once its arguments are parsed and checked
// (cwtdump_command.hpp). `load` decodes the input. Returns the process's
// exit code.
inline int runImageCwtDump(const CwtDumpArgs& args, const std::function<img::ImageData(const std::string&)>& load) {
    std::FILE* out = nullptr;
    try {
        std::fprintf(stderr, "Reading %s...\n", args.in.c_str());
        const img::ImageData im = load(args.in);
        const std::vector<double> wavelengths = wavelet2d::imageWavelengths(im.width, im.height, args.perOctave);
        std::error_code ec;
        if (std::filesystem::equivalent(args.in, args.out, ec))
            throw std::runtime_error("the output would overwrite the input");

        const uint64_t imageBytes = imageDumpImageSize(im.width, im.height);
        const uint64_t arrayBytes = imageDumpArraySize(im.width, im.height, wavelengths.size());
        // wavelet2d.hpp's three spectra (64 bytes a pixel) and one scale (12).
        const double memoryBytes = 76.0 * im.width * im.height;
        std::fprintf(stderr,
                     "%d x %d %s image: %zu scales from %.3g to %.4g px, %d per octave.\n"
                     "That is %s to write before compression, and about %s of memory.\n",
                     im.width, im.height, im.format.empty() ? "unrecognized" : im.format.c_str(), wavelengths.size(),
                     wavelengths.front(), wavelengths.back(), args.perOctave,
                     byteSizeText((double)(imageBytes + arrayBytes)).c_str(), byteSizeText(memoryBytes).c_str());

        out = std::fopen(args.out.c_str(), "wb");
        if (!out) throw std::runtime_error("cannot open " + args.out + " for writing");
        const std::string meta = imageDumpMetadata(im, std::filesystem::path(args.in).filename().string(), wavelengths,
                                                   args.perOctave);
        {
            CwtWriter cwt(out, meta, {CwtMember{"image.npy", imageBytes}, CwtMember{"scalogram.npy", arrayBytes}});
            writeImageDumpArrays(im, wavelengths, [&](const void* data, size_t size) { cwt.write(data, size); },
                                 stderr);
            cwt.finish();
        }
        std::FILE* closing = out;
        out = nullptr;
        if (std::fclose(closing) != 0) throw std::runtime_error("write failed");

        std::fprintf(stderr, "Wrote %s%s: scalogram.json, image.npy and scalogram.npy; unpack with tar --zstd -xf\n",
                     args.out.c_str(), writtenSizeText(args.out).c_str());
        return 0;
    } catch (const std::exception& e) {
        const bool partial = out != nullptr;
        if (out) std::fclose(out);
        std::fprintf(stderr, "%scwtdump: %s%s\n", partial ? "\n" : "", e.what(),
                     partial ? " (the output file is incomplete)" : "");
        return 1;
    }
}
