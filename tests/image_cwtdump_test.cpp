#include "image_cwtdump.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

#include <zstd.h>

namespace {


CwtDumpArgs Parse(std::vector<const char*> args) {
    args.insert(args.begin(), "waveletting");
    return parseCwtDumpArgs((int)args.size(), args.data());
}

// A grating the mirror continues exactly (see wavelet2d_test.cpp), as an
// image of `w` x `h` with `n` periods over 2w.
img::ImageData Grating(int w, int h, int n, double contrast) {
    img::ImageData im;
    im.width = w;
    im.height = h;
    im.format = "PNG";
    im.storedBits = 8;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            im.luminance.push_back((float)(0.5 + contrast * std::cos(2.0 * kPi * n * (x + 0.5) / (2.0 * w))));
    return im;
}

// The numbers in the metadata's array `key`.
std::vector<double> JsonArray(const std::string& json, std::string_view key) {
    const std::string start = std::format("\"{}\": [", key);
    size_t at = json.find(start);
    if (at == std::string::npos) return {};
    at += start.size();
    std::vector<double> values;
    const char* p = json.c_str() + at;
    while (*p != ']') {
        char* end = nullptr;
        values.push_back(std::strtod(p, &end));
        if (end == p) return {};
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    return values;
}

// A temporary file name, removed when the test ends.
struct TempPath {
    std::filesystem::path path;
    explicit TempPath(const char* name)
        : path(std::filesystem::temp_directory_path() / std::format("waveletting_{}_{}", std::rand(), name)) {}
    ~TempPath() { std::filesystem::remove(path); }
};

} // namespace

TEST(ImageDumpArgs, TakesPerOctave) {
    EXPECT_EQ(Parse({"--cwtdump", "a.png", "-o", "a.cwt"}).perOctave, kImageScalesPerOctave);
    const CwtDumpArgs a = Parse({"--per-octave", "12", "--cwtdump", "a.png", "-o", "a.cwt"});
    EXPECT_EQ(a.perOctave, 12);
    EXPECT_TRUE(a.perOctaveGiven);
    EXPECT_NO_THROW(checkImageDumpArgs(a));
    for (const char* bad : {"0", "65", "-1", "", "x", "8.5"})
        EXPECT_THROW(Parse({"--cwtdump", "a.png", "-o", "a.cwt", "--per-octave", bad}), std::invalid_argument) << bad;
    EXPECT_THROW(Parse({"--cwtdump", "a.png", "-o", "a.cwt", "--per-octave"}), std::invalid_argument);
}

TEST(ImageDumpArgs, RefusesTheOptionsForRecordings) {
    for (const auto& extra : std::vector<std::vector<const char*>>{
             {"--width", "100"}, {"--height", "100"}, {"--wavelet", "morlet"}, {"--cycles", "3"}}) {
        std::vector<const char*> args = {"--cwtdump", "a.png", "-o", "a.cwt"};
        args.insert(args.end(), extra.begin(), extra.end());
        try {
            checkImageDumpArgs(Parse(args));
            ADD_FAILURE() << extra[0] << " was accepted";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(extra[0]), std::string::npos) << e.what();
        }
    }
}

TEST(ImageDumpArrays, HoldTheImageThenEveryScaleInOrder) {
    constexpr int W = 40, H = 24, n = 5; // a 16 px grating
    const img::ImageData im = Grating(W, H, n, 0.25);
    const std::vector<double> wavelengths = {8.0, 16.0, 32.0};
    std::string bytes;
    writeImageDumpArrays(im, wavelengths, [&](const void* d, size_t s) { bytes.append((const char*)d, s); }, nullptr);
    const uint64_t imageSize = imageDumpImageSize(W, H), arraySize = imageDumpArraySize(W, H, wavelengths.size());
    ASSERT_EQ(bytes.size(), imageSize + arraySize);

    const size_t imageShape[] = {H, W};
    const std::string imageHeader = npyHeader("<f4", imageShape);
    EXPECT_EQ(bytes.substr(0, imageHeader.size()), imageHeader);
    EXPECT_EQ(std::memcmp(bytes.data() + imageHeader.size(), im.luminance.data(), im.luminance.size() * 4), 0);

    const size_t shape[] = {3, H, W, 3};
    const std::string header = npyHeader("<f4", shape);
    EXPECT_NE(header.find("'shape': (3, 24, 40, 3)"), std::string::npos) << header;
    EXPECT_EQ(bytes.substr(imageSize, header.size()), header);
    std::vector<float> v((arraySize - header.size()) / 4);
    std::memcpy(v.data(), bytes.data() + imageSize + header.size(), v.size() * 4);
    for (size_t s = 0; s < wavelengths.size(); ++s) {
        const double gain = wavelet2d::mexicanHatResponse(wavelengths[s] / 16.0);
        for (int y = 0; y < H; y += 5)
            for (int x = 0; x < W; ++x) {
                const float* p = &v[(((s * H) + (size_t)y) * W + (size_t)x) * 3];
                const double t = 2.0 * kPi * n * (x + 0.5) / (2.0 * W);
                EXPECT_NEAR(p[0], 0.25 * gain * std::cos(t), 1e-5);
                EXPECT_NEAR(p[1], 0.25 * gain * std::sin(t), 1e-5);
                EXPECT_NEAR(p[2], 0.0, 1e-5);
            }
    }
}

TEST(ImageDumpMetadata, ListsEveryScale) {
    img::ImageData im = Grating(100, 60, 3, 0.1);
    im.storedBits = 0;
    im.hadTransparency = true;
    const std::vector<double> wavelengths = wavelet2d::imageWavelengths(100, 60, 8);
    const std::string j = imageDumpMetadata(im, "pic\"ture.png", wavelengths, 8);
    EXPECT_NE(j.find("\"source\": \"pic\\\"ture.png\""), std::string::npos);
    EXPECT_NE(j.find(std::format("\"shape\": [{}, 60, 100, 3]", wavelengths.size())), std::string::npos);
    EXPECT_NE(j.find("\"stored_bits_per_channel\": null"), std::string::npos);
    EXPECT_NE(j.find("\"had_transparency\": true"), std::string::npos);
    EXPECT_NE(j.find("\"scales_per_octave\": 8"), std::string::npos);
    for (const char* key : {"wavelengths_px", "sigmas_px", "blob_diameters_px", "cycles_per_px", "coi_px", "energy_factors"})
        EXPECT_EQ(JsonArray(j, key).size(), wavelengths.size()) << key;
    const std::vector<double> l = JsonArray(j, "wavelengths_px"), coi = JsonArray(j, "coi_px");
    EXPECT_NEAR(l.front(), wavelet2d::kFinestWavelength, 1e-6);
    EXPECT_NEAR(l.back(), 30.0, 1e-6);
    EXPECT_NEAR(coi.back(), *wavelet2d::imageReachPixels(30.0, kCwtDumpCoiLevel), 1e-6 * coi.back());
    EXPECT_GT(coi.back(), coi[coi.size() / 2]);
    EXPECT_NEAR(JsonArray(j, "sigmas_px")[3], wavelet2d::sigmaOfWavelength(l[3]), 1e-6);
    EXPECT_NEAR(JsonArray(j, "cycles_per_px")[3], 1.0 / l[3], 1e-9);
}

TEST(RunImageCwtDump, WritesAllThreeFilesAndRefusesTinyImages) {
    TempPath out("dump.cwt");
    CwtDumpArgs args = Parse({"--cwtdump", "grating.png", "-o", out.path.c_str(), "--per-octave", "2"});
    const img::ImageData im = Grating(20, 12, 2, 0.3);
    ASSERT_EQ(runImageCwtDump(args, [&](const std::string&) { return im; }), 0);

    std::FILE* f = std::fopen(out.path.c_str(), "rb");
    ASSERT_NE(f, nullptr);
    std::string packed(std::filesystem::file_size(out.path), '\0');
    ASSERT_EQ(std::fread(packed.data(), 1, packed.size(), f), packed.size());
    std::fclose(f);
    std::string tar(ZSTD_getFrameContentSize(packed.data(), packed.size()), '\0');
    ASSERT_EQ(ZSTD_decompress(tar.data(), tar.size(), packed.data(), packed.size()), tar.size());

    // The three members in order, each with its announced size.
    const size_t S = wavelet2d::imageWavelengths(20, 12, 2).size();
    const std::vector<std::pair<std::string, uint64_t>> expected = {
        {"scalogram.json", 0}, {"image.npy", imageDumpImageSize(20, 12)}, {"scalogram.npy", imageDumpArraySize(20, 12, S)}};
    size_t at = 0;
    for (const auto& [name, size] : expected) {
        EXPECT_STREQ(tar.c_str() + at, name.c_str());
        const uint64_t got = std::stoull(tar.substr(at + 124, 11), nullptr, 8);
        if (size) EXPECT_EQ(got, size) << name;
        at += 512 + tarPadded(got);
    }
    EXPECT_EQ(at + 1024, tar.size());

    // Too small for an octave: refused before anything is written.
    TempPath tiny("tiny.cwt");
    args.out = tiny.path.string();
    EXPECT_EQ(runImageCwtDump(args, [](const std::string&) { return Grating(8, 30, 1, 0.1); }), 1);
    EXPECT_FALSE(std::filesystem::exists(tiny.path));
}
