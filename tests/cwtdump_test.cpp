#include "cwtdump.hpp"

#include <gtest/gtest.h>

#include <cstring>

namespace {

constexpr int kRows = 200, kCols = 300;

wav::WavData Recording(double fs, std::vector<float> samples) {
    wav::WavData wd;
    wd.sampleRate = (uint32_t)fs;
    wd.numChannels = 1;
    wd.channels = {std::move(samples)};
    return wd;
}

struct Dump {
    std::string header;
    std::vector<Complex> values;
    float amplitude(int r, int c) const { return std::abs(values[(size_t)r * kCols + (size_t)c]); }
    float phase(int r, int c) const { return std::arg(values[(size_t)r * kCols + (size_t)c]); }
};

Dump DumpOf(const wav::WavData& wd) {
    std::string bytes;
    writeCwtDumpArray(wd, [&](const void* data, size_t size) { bytes.append((const char*)data, size); }, nullptr, kRows, kCols);
    EXPECT_EQ(bytes.size(), cwtDumpArraySize(kRows, kCols));
    Dump d;
    d.header = npyComplex64Header(kRows, kCols);
    EXPECT_EQ(bytes.size(), d.header.size() + sizeof(Complex) * kRows * kCols);
    EXPECT_EQ(bytes.substr(0, d.header.size()), d.header);
    d.values.resize((bytes.size() - d.header.size()) / sizeof(Complex));
    std::memcpy((void*)d.values.data(), bytes.data() + d.header.size(), bytes.size() - d.header.size());
    return d;
}

CwtDumpArgs Parse(std::vector<const char*> args) {
    args.insert(args.begin(), "waveletting");
    return parseCwtDumpArgs((int)args.size(), args.data());
}

} // namespace

TEST(CwtDumpArgs, AcceptsAnyOrder) {
    for (const auto& args : std::vector<std::vector<const char*>>{{"--cwtdump", "in.wav", "-o", "out.cwt"},
                                                                  {"-o", "out.cwt", "--cwtdump", "in.wav"},
                                                                  {"in.wav", "-o", "out.cwt", "--cwtdump"}}) {
        const CwtDumpArgs a = Parse(args);
        EXPECT_EQ(a.in, "in.wav");
        EXPECT_EQ(a.out, "out.cwt");
    }
}

TEST(CwtDumpArgs, SizeDefaultsTo8K) {
    const CwtDumpArgs a = Parse({"--cwtdump", "in.wav", "-o", "out.cwt"});
    EXPECT_EQ(a.width, kCwtDumpCols);
    EXPECT_EQ(a.height, kCwtDumpRows);
}

TEST(CwtDumpArgs, TakesWidthAndHeightAnywhere) {
    const CwtDumpArgs a = Parse({"--height", "8640", "--cwtdump", "in.wav", "--width", "15360", "-o", "out.cwt"});
    EXPECT_EQ(a.in, "in.wav");
    EXPECT_EQ(a.out, "out.cwt");
    EXPECT_EQ(a.width, 15360);
    EXPECT_EQ(a.height, 8640);
    EXPECT_EQ(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--width", "1", "--height", "2"}).width, 1);
    EXPECT_EQ(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--height", "2"}).height, 2);
}

TEST(CwtDumpArgs, RejectsSizesItCannotWrite) {
    const auto parseSize = [](const char* option, const char* value) {
        return Parse({"--cwtdump", "in.wav", "-o", "out.cwt", option, value});
    };
    for (const char* bad : {"0", "-5", "", "abc", "12abc", " 12", "1.5", "1e4", "99999999999"}) {
        EXPECT_THROW(parseSize("--width", bad), std::invalid_argument) << bad;
        EXPECT_THROW(parseSize("--height", bad), std::invalid_argument) << bad;
    }
    EXPECT_NO_THROW(parseSize("--width", "1"));
    EXPECT_THROW(parseSize("--height", "1"), std::invalid_argument); // rows span lo..hi: at least two
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--width"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--height"}), std::invalid_argument);

    // The .npy has to fit in one tar member: under 2^33 bytes, header included.
    const auto parseShape = [](const char* w, const char* h) {
        return Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--width", w, "--height", h});
    };
    EXPECT_NO_THROW(parseShape("32768", "32767"));
    EXPECT_THROW(parseShape("32768", "32768"), std::invalid_argument); // 2^30 values: 8 GiB before the header
    EXPECT_THROW(parseShape("2147483647", "2147483647"), std::invalid_argument);
}

TEST(CwtDumpArgs, RejectsIncompleteOrUnknown) {
    EXPECT_THROW(Parse({"--cwtdump", "in.wav"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "-o", "out.cwt"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "a.wav", "b.wav", "-o", "out.cwt"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "--out", "out.cwt"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.npy"}), std::invalid_argument); // .cwt only
}

TEST(NpyComplex64Header, FollowsTheFormat) {
    for (size_t rows : {1, 99, 4320, 1000000}) {
        const std::string h = npyComplex64Header(rows, 7680);
        EXPECT_EQ(h.substr(0, 8), std::string("\x93NUMPY\x01\x00", 8));
        EXPECT_EQ((size_t)(unsigned char)h[8] + 256 * (size_t)(unsigned char)h[9], h.size() - 10);
        EXPECT_EQ(h.size() % 64, 0u);
        EXPECT_EQ(h.back(), '\n');
        EXPECT_NE(h.find(std::format("'shape': ({}, 7680)", rows)), std::string::npos);
        EXPECT_NE(h.find("'descr': '<c8'"), std::string::npos);
    }
}

TEST(WriteCwtDumpArray, AToneReadsItsAmplitudeAndPhaseOnItsOwnRow) {
    const double fs = 44100.0;
    const int toneRow = 80;
    const double hz = cwtDumpRowHz(scalogramHzRange(fs), toneRow, kRows);
    std::vector<float> s((size_t)fs);
    for (size_t i = 0; i < s.size(); ++i) s[i] = (float)(0.3 * std::cos(2.0 * kPi * hz * (double)i / fs));
    const Dump d = DumpOf(Recording(fs, std::move(s)));

    int best = 0;
    for (int r = 0; r < kRows; ++r)
        if (d.amplitude(r, kCols / 2) > d.amplitude(best, kCols / 2)) best = r;
    EXPECT_NEAR(best, toneRow, 1);
    for (int c = kCols / 4; c < kCols * 3 / 4; ++c) {
        EXPECT_NEAR(d.amplitude(toneRow, c), 0.3f, 0.003f) << c;
        // At ~4 cycles per column, this only holds if phase is taken at a
        // fixed place in each column: its middle.
        const double middle = (c + 0.5) / kCols; // seconds; the recording is 1 s
        EXPECT_NEAR(wrapToPi(d.phase(toneRow, c) - 2.0 * kPi * hz * middle), 0.0, 0.02) << c;
    }
}

TEST(WriteCwtDumpArray, ClicksAreSharpInTime) {
    // 40 ms apart: at 200 Hz that is 8 periods, and the wavelet is ~2.4 wide.
    const double fs = 44100.0;
    std::vector<float> s((size_t)fs / 2, 0.0f);
    const size_t a = s.size() / 2, b = a + (size_t)(0.04 * fs);
    s[a] = s[b] = 1.0f;
    const size_t n = s.size();
    const Dump d = DumpOf(Recording(fs, std::move(s)));
    const HzRange range = scalogramHzRange(fs);
    const int row = (int)std::lround(std::log(200.0 / range.hi) / std::log(range.lo / range.hi) * (kRows - 1));
    const auto col = [&](size_t i) { return (int)(i * kCols / n); };
    EXPECT_LT(d.amplitude(row, col((a + b) / 2)), 0.01f * d.amplitude(row, col(a)));
    EXPECT_NEAR(d.amplitude(row, col(a)), d.amplitude(row, col(b)), 0.02f * d.amplitude(row, col(a)));
}

TEST(WriteCwtDumpArray, ARecordingShorterThanTheColumnCountLeavesNoHoles) {
    const double fs = 8000.0;
    std::vector<float> s(100);
    for (size_t i = 0; i < s.size(); ++i) s[i] = (float)std::sin(2.0 * kPi * 1000.0 * (double)i / fs);
    const Dump d = DumpOf(Recording(fs, std::move(s)));
    const HzRange range = scalogramHzRange(fs);
    const int row = (int)std::lround(std::log(1000.0 / range.hi) / std::log(range.lo / range.hi) * (kRows - 1));
    for (int c = kCols / 4; c < kCols * 3 / 4; ++c) EXPECT_NEAR(d.amplitude(row, c), 1.0f, 0.05f) << c;
}

TEST(WriteCwtDumpArray, RefusesWhatItCannotUse) {
    const ByteSink none = [](const void*, size_t) { ADD_FAILURE() << "wrote something"; };
    EXPECT_THROW(writeCwtDumpArray(Recording(44100.0, {}), none, nullptr, kRows, kCols), std::runtime_error);
    EXPECT_THROW(writeCwtDumpArray(Recording(44100.0, {0.0f, NAN, 0.0f}), none, nullptr, kRows, kCols), std::runtime_error);
}

TEST(CwtDumpMetadata, ListsEveryRowAndColumn) {
    const std::string j = cwtDumpMetadata(Recording(8000.0, std::vector<float>(16000)), "a \"b\"\\c.wav", 3, 4);
    const auto has = [&](std::string_view s) { return j.find(s) != std::string::npos; };
    EXPECT_TRUE(has(R"("source": "a \"b\"\\c.wav")")) << j;
    EXPECT_TRUE(has(R"("sample_rate_hz": 8000)")) << j;
    EXPECT_TRUE(has(R"("samples": 16000)")) << j;
    EXPECT_TRUE(has(R"("duration_s": 2)")) << j;
    EXPECT_TRUE(has(R"("shape": [3, 4])")) << j;
    EXPECT_TRUE(has(R"("dtype": "complex64")")) << j;
    EXPECT_TRUE(has(R"("name": "morlet")")) << j;
    EXPECT_TRUE(has(std::format("\"cycles_per_sigma\": {}", kCwtDumpCyclesPerSigma))) << j;
    EXPECT_TRUE(has(R"("frequencies_hz": [3800, 275.680975, 20])")) << j; // the middle one is sqrt(3800 * 20)
    EXPECT_TRUE(has(R"("times_s": [0.25, 0.75, 1.25, 1.75])")) << j;
}

TEST(CwtWriter, HoldsBothFilesUnchanged) {
    const std::string json = "{\"hello\": 1}";
    std::string npy(100001, '\0'); // not a multiple of tar's 512
    for (size_t i = 0; i < npy.size(); ++i) npy[i] = (char)(i * i >> 3);

    std::FILE* f = std::tmpfile();
    {
        CwtWriter w(f, json, npy.size());
        w.write(npy.data(), 7);
        w.write(npy.data() + 7, npy.size() - 7);
        w.finish();
    }
    std::string packed((size_t)std::ftell(f), '\0');
    std::rewind(f);
    ASSERT_EQ(std::fread(packed.data(), 1, packed.size(), f), packed.size());
    std::fclose(f);

    std::string tar(ZSTD_getFrameContentSize(packed.data(), packed.size()), '\0');
    ASSERT_EQ(ZSTD_decompress(tar.data(), tar.size(), packed.data(), packed.size()), tar.size());
    ASSERT_EQ(tar.size() % 512, 0u);
    EXPECT_STREQ(tar.c_str(), "scalogram.json");
    EXPECT_EQ(tar.substr(512, json.size()), json);
    EXPECT_STREQ(tar.c_str() + 1024, "scalogram.npy");
    EXPECT_EQ(std::stoull(tar.substr(1024 + 124, 11), nullptr, 8), npy.size());
    EXPECT_EQ(tar.substr(1536, npy.size()), npy);
    EXPECT_EQ(tar.substr(tar.size() - 1024), std::string(1024, '\0'));
}

TEST(CwtWriter, RefusesAnArrayOfTheWrongSize) {
    std::FILE* f = std::tmpfile();
    CwtWriter w(f, "{}", 10);
    w.write("12345", 5);
    EXPECT_THROW(w.finish(), std::runtime_error);
    std::fclose(f);
}
