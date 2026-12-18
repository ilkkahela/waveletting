#include "image_reader.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

// None of these tests calls SDL_Init: decoding has to work without it, for
// the headless --cwtdump.

namespace {

// ── A minimal PNG writer: uncompressed (stored) deflate blocks, so the test
// needs no zlib, and any bit depth and color type PNG allows. ──

uint32_t Crc32(const uint8_t* p, size_t n, uint32_t crc = 0xFFFFFFFFu) {
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return crc;
}

void PutBE32(std::string& s, uint32_t v) {
    for (int sh = 24; sh >= 0; sh -= 8) s += (char)((v >> sh) & 0xFF);
}

void Chunk(std::string& png, const char* type, const std::string& data) {
    PutBE32(png, (uint32_t)data.size());
    const std::string typed = std::string(type, 4) + data;
    png += typed;
    PutBE32(png, Crc32((const uint8_t*)typed.data(), typed.size()) ^ 0xFFFFFFFFu);
}

// `rows`: each row's raw bytes (without the filter byte), big-endian samples.
std::string Png(int w, int h, int bitDepth, int colorType, const std::vector<std::string>& rows) {
    std::string raw;
    for (const std::string& r : rows) raw += '\0' + r; // filter type 0 on every row
    std::string z = "\x78\x01";
    uint32_t a = 1, b = 0; // Adler-32
    for (const char c : raw) a = (a + (uint8_t)c) % 65521, b = (b + a) % 65521;
    size_t at = 0;
    do { // stored blocks of at most 65535 bytes, the last one flagged final
        const size_t n = std::min<size_t>(65535, raw.size() - at);
        const uint16_t len = (uint16_t)n, nlen = (uint16_t)~len;
        z += (char)(at + n >= raw.size() ? 1 : 0);
        z += (char)(len & 0xFF), z += (char)(len >> 8), z += (char)(nlen & 0xFF), z += (char)(nlen >> 8);
        z += raw.substr(at, n);
        at += n;
    } while (at < raw.size());
    PutBE32(z, (b << 16) | a);

    std::string ihdr;
    PutBE32(ihdr, (uint32_t)w);
    PutBE32(ihdr, (uint32_t)h);
    ihdr += (char)bitDepth, ihdr += (char)colorType, ihdr += '\0', ihdr += '\0', ihdr += '\0';
    std::string png = "\x89PNG\r\n\x1A\n";
    Chunk(png, "IHDR", ihdr);
    Chunk(png, "IDAT", z);
    Chunk(png, "IEND", "");
    return png;
}

// A file in the temp directory, removed when the test ends.
struct TempFile {
    std::filesystem::path path;
    TempFile(const char* name, const std::string& bytes)
        : path(std::filesystem::temp_directory_path() / std::format("waveletting_{}_{}", std::rand(), name)) {
        std::ofstream(path, std::ios::binary) << bytes;
    }
    explicit TempFile(const char* name)
        : path(std::filesystem::temp_directory_path() / std::format("waveletting_{}_{}", std::rand(), name)) {}
    ~TempFile() { std::filesystem::remove(path); }
};

} // namespace

// ── The arithmetic ──────────────────────────────────────────────────────────

TEST(SrgbToLinear, IsTheExactPiecewiseCurve) {
    EXPECT_EQ(img::srgbToLinear(0.0), 0.0);
    EXPECT_DOUBLE_EQ(img::srgbToLinear(1.0), 1.0);
    EXPECT_NEAR(img::srgbToLinear(0.5), 0.21404114, 1e-8);
    EXPECT_NEAR(img::srgbToLinear(0.04045), 0.04045 / 12.92, 1e-12);
    EXPECT_NEAR(img::srgbToLinear(0.04045 + 1e-9), 0.04045 / 12.92, 1e-7); // the two pieces meet
    EXPECT_FLOAT_EQ(img::srgb8ToLinear()[128], (float)img::srgbToLinear(128.0 / 255.0));
}

TEST(LuminanceFromRgba8, MixesColorAndKeepsGrayExact) {
    const std::array<uint8_t, 16> px = {255, 0, 0, 255, /**/ 0, 255, 0, 255, /**/ 0, 0, 255, 255, /**/ 77, 77, 77, 255};
    img::ImageData im;
    img::luminanceFromRgba8(px.data(), 2, 2, 8, im);
    ASSERT_EQ(im.luminance.size(), 4u);
    EXPECT_NEAR(im.luminance[0], img::kLumaR, 1e-7);
    EXPECT_NEAR(im.luminance[1], img::kLumaG, 1e-7);
    EXPECT_NEAR(im.luminance[2], img::kLumaB, 1e-7);
    EXPECT_EQ(im.luminance[3], img::srgb8ToLinear()[77]);
    EXPECT_FALSE(im.grayscale);
    EXPECT_FALSE(im.hadTransparency);
    EXPECT_DOUBLE_EQ(img::kLumaR + img::kLumaG + img::kLumaB, 1.0);

    const std::array<uint8_t, 4> seeThrough = {10, 10, 10, 254};
    img::luminanceFromRgba8(seeThrough.data(), 1, 1, 4, im);
    EXPECT_TRUE(im.hadTransparency);
    EXPECT_TRUE(im.grayscale);
}

TEST(SniffImageFormat, KnowsTheCommonMagic) {
    const auto sniff = [](std::string_view s) {
        return img::sniffImageFormat({(const uint8_t*)s.data(), s.size()});
    };
    EXPECT_EQ(sniff("\x89PNG\r\n\x1A\nrest"), "PNG");
    EXPECT_EQ(sniff("\xFF\xD8\xFF\xE0"), "JPEG");
    EXPECT_EQ(sniff("GIF89a"), "GIF");
    EXPECT_EQ(sniff("BM...."), "BMP");
    EXPECT_EQ(sniff("qoif"), "QOI");
    EXPECT_EQ(sniff("P5\n"), "PNM");
    EXPECT_EQ(sniff("RIFF"), "");
    EXPECT_EQ(sniff(""), "");
}

// ── Decoding files ──────────────────────────────────────────────────────────

TEST(ReadImage, ReadsAn8BitGrayPng) {
    const TempFile f("gray8.png", Png(3, 2, 8, 0, {std::string("\x00\x80\xFF", 3), std::string("\x40\x40\x40", 3)}));
    const img::ImageData im = img::readImage(f.path.string());
    EXPECT_EQ(im.width, 3);
    EXPECT_EQ(im.height, 2);
    EXPECT_EQ(im.format, "PNG");
    EXPECT_EQ(im.storedBits, 8);
    EXPECT_EQ(im.analyzedBits, 8);
    EXPECT_TRUE(im.grayscale);
    EXPECT_FALSE(im.hadTransparency);
    const auto& lin = img::srgb8ToLinear();
    const std::vector<float> expected = {lin[0], lin[128], lin[255], lin[64], lin[64], lin[64]};
    EXPECT_EQ(im.luminance, expected);
}

TEST(ReadImage, ReadsA16BitPngAsItsHighByte) {
    // SDL3_image delivers 8 bits per channel; the file's own 16 is recorded.
    const std::string row = std::string("\x12\x34\xAB\xCD\xFF\xFF", 6);
    const TempFile f("gray16.png", Png(3, 1, 16, 0, {row}));
    const img::ImageData im = img::readImage(f.path.string());
    EXPECT_EQ(im.storedBits, 16);
    EXPECT_EQ(im.analyzedBits, 8);
    const auto& lin = img::srgb8ToLinear();
    const std::vector<float> expected = {lin[0x12], lin[0xAB], lin[0xFF]};
    EXPECT_EQ(im.luminance, expected);
}

TEST(ReadImage, ReadsColorAndNotesTransparency) {
    // RGBA: a red pixel, then a half-transparent gray one.
    const TempFile f("rgba.png", Png(2, 1, 8, 6, {std::string("\xFF\x00\x00\xFF\x40\x40\x40\x80", 8)}));
    const img::ImageData im = img::readImage(f.path.string());
    EXPECT_TRUE(im.hadTransparency);
    EXPECT_FALSE(im.grayscale);
    EXPECT_NEAR(im.luminance[0], img::kLumaR, 1e-7);
    EXPECT_EQ(im.luminance[1], img::srgb8ToLinear()[0x40]); // alpha ignored

    const TempFile rgb("rgb.png", Png(1, 1, 8, 2, {std::string("\x00\xFF\x00", 3)}));
    const img::ImageData g = img::readImage(rgb.path.string());
    EXPECT_FALSE(g.hadTransparency);
    EXPECT_NEAR(g.luminance[0], img::kLumaG, 1e-7);
}

TEST(ReadImage, ReadsBmpAndJpegToo) {
    SDL_Surface* s = SDL_CreateSurface(4, 4, SDL_PIXELFORMAT_RGBA32);
    ASSERT_NE(s, nullptr);
    ASSERT_TRUE(SDL_FillSurfaceRect(s, nullptr, SDL_MapSurfaceRGBA(s, 200, 200, 200, 255)));
    const TempFile bmp("flat.bmp"), jpg("flat.jpg");
    ASSERT_TRUE(SDL_SaveBMP(s, bmp.path.c_str())) << SDL_GetError();
    ASSERT_TRUE(IMG_SaveJPG(s, jpg.path.c_str(), 100)) << SDL_GetError();
    SDL_DestroySurface(s);

    const img::ImageData b = img::readImage(bmp.path.string());
    EXPECT_EQ(b.format, "BMP");
    EXPECT_EQ(b.storedBits, 0);
    for (const float v : b.luminance) EXPECT_EQ(v, img::srgb8ToLinear()[200]);

    const img::ImageData j = img::readImage(jpg.path.string());
    EXPECT_EQ(j.format, "JPEG");
    EXPECT_EQ(j.storedBits, 8);
    ASSERT_EQ(j.luminance.size(), 16u);
    for (const float v : j.luminance) EXPECT_NEAR(v, img::srgb8ToLinear()[200], 0.01); // lossy, but flat
}

TEST(ReadImage, RefusesWhatItCannotDecode) {
    const TempFile junk("junk.png", "this is not an image");
    EXPECT_THROW(img::readImage(junk.path.string()), std::runtime_error);
    EXPECT_THROW(img::readImage("/nonexistent/waveletting/picture.png"), std::runtime_error);
}
