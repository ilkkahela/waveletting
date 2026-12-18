#include "cwtdump.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <string_view>
#include <vector>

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

Dump DumpOf(const wav::WavData& wd, const CwtDumpWavelet& w = {}, int rows = kRows) {
    std::string bytes;
    writeCwtDumpArray(wd, [&](const void* data, size_t size) { bytes.append((const char*)data, size); }, nullptr, rows, kCols, w);
    EXPECT_EQ(bytes.size(), cwtDumpArraySize(rows, kCols));
    Dump d;
    d.header = npyComplex64Header((size_t)rows, kCols);
    EXPECT_EQ(bytes.size(), d.header.size() + sizeof(Complex) * (size_t)rows * kCols);
    EXPECT_EQ(bytes.substr(0, d.header.size()), d.header);
    d.values.resize((bytes.size() - d.header.size()) / sizeof(Complex));
    std::memcpy((void*)d.values.data(), bytes.data() + d.header.size(), bytes.size() - d.header.size());
    return d;
}

CwtDumpArgs Parse(std::vector<const char*> args) {
    args.insert(args.begin(), "waveletting");
    return parseCwtDumpArgs((int)args.size(), args.data());
}

// The wavelets the dump tests run with, and a name for each in failures.
struct NamedWavelet {
    const char* name;
    CwtDumpWavelet wavelet;
};
const std::vector<NamedWavelet> kWavelets = {
    {"morlet 1", {false, 1.0}}, {"morlet 5", {false, 5.0}}, {"morlet 20", {false, 20.0}}, {"mexican hat", {true, 1.0}}};

// A cosine of `amplitude` at `hz`, `seconds` long.
std::vector<float> Tone(double fs, double hz, double seconds, double amplitude) {
    std::vector<float> s((size_t)std::llround(seconds * fs));
    for (size_t i = 0; i < s.size(); ++i) s[i] = (float)(amplitude * std::cos(2.0 * kPi * hz * (double)i / fs));
    return s;
}

// The row closest to `hz`.
int RowOf(double fs, double hz, int rows = kRows) {
    const HzRange range = scalogramHzRange(fs);
    return (int)std::lround(std::log(hz / range.hi) / std::log(range.lo / range.hi) * (rows - 1));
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

    // Past 8 GiB the .npy gets a pax header (cwt_file.hpp), so only sizes
    // whose byte count would run away are refused.
    const auto checkShape = [](const char* w, const char* h) {
        checkWavDumpArgs(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--width", w, "--height", h}));
    };
    EXPECT_NO_THROW(checkShape("32768", "32768")); // 8 GiB of complex64
    EXPECT_NO_THROW(checkShape("1000000", "100000"));
    EXPECT_THROW(checkShape("2147483647", "2147483647"), std::invalid_argument);
}

TEST(CwtDumpArgs, RecordsWhichOptionsWereGiven) {
    const CwtDumpArgs plain = Parse({"--cwtdump", "in.wav", "-o", "out.cwt"});
    EXPECT_FALSE(plain.widthGiven || plain.heightGiven || plain.waveletGiven || plain.cyclesGiven || plain.perOctaveGiven);
    const CwtDumpArgs all = Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--width", "9", "--height", "9", "--wavelet",
                                   "morlet", "--cycles", "2", "--per-octave", "4"});
    EXPECT_TRUE(all.widthGiven && all.heightGiven && all.waveletGiven && all.cyclesGiven && all.perOctaveGiven);
    EXPECT_EQ(all.perOctave, 4);
}

TEST(CwtDumpArgs, ARecordingRefusesPerOctave) {
    EXPECT_NO_THROW(checkWavDumpArgs(Parse({"--cwtdump", "in.wav", "-o", "out.cwt"})));
    EXPECT_THROW(checkWavDumpArgs(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--per-octave", "8"})),
                 std::invalid_argument);
}

TEST(LooksLikeWav, GoesByTheFirstBytes) {
    const auto file = [](const char* name, const std::string& bytes) {
        const std::string path = (std::filesystem::temp_directory_path() / std::format("waveletting_{}", name)).string();
        std::FILE* f = std::fopen(path.c_str(), "wb");
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
        return path;
    };
    const std::string wav = file("sniff.wav", std::string("RIFF\x24\0\0\0WAVEfmt ", 16));
    const std::string png = file("sniff.png", "\x89PNG\r\n\x1A\n0000");
    const std::string riff = file("sniff.avi", "RIFF\x24\0\0\0AVI LIST");
    const std::string tiny = file("sniff.bin", "RIFF");
    EXPECT_TRUE(looksLikeWav(wav));
    EXPECT_FALSE(looksLikeWav(png));
    EXPECT_FALSE(looksLikeWav(riff));
    EXPECT_FALSE(looksLikeWav(tiny));
    for (const std::string& p : {wav, png, riff, tiny}) std::filesystem::remove(p);
    EXPECT_THROW(looksLikeWav("/nonexistent/waveletting.wav"), std::runtime_error);
}

TEST(CwtDumpArgs, RejectsIncompleteOrUnknown) {
    EXPECT_THROW(Parse({"--cwtdump", "in.wav"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "-o", "out.cwt"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "a.wav", "b.wav", "-o", "out.cwt"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "--out", "out.cwt"}), std::invalid_argument);
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.npy"}), std::invalid_argument); // .cwt only
}

TEST(CwtDumpArgs, WaveletDefaultsToTheSharpestMorlet) {
    const CwtDumpArgs a = Parse({"--cwtdump", "in.wav", "-o", "out.cwt"});
    EXPECT_FALSE(a.wavelet.mexicanHat);
    EXPECT_EQ(a.wavelet.cyclesPerSigma, kCwtDumpCyclesPerSigma);
}

TEST(CwtDumpArgs, TakesWaveletAndCyclesAnywhere) {
    EXPECT_TRUE(Parse({"--wavelet", "mexican-hat", "--cwtdump", "in.wav", "-o", "out.cwt"}).wavelet.mexicanHat);
    EXPECT_FALSE(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--wavelet", "morlet"}).wavelet.mexicanHat);
    const CwtDumpArgs a = Parse({"--cycles", "5", "--cwtdump", "in.wav", "-o", "out.cwt"});
    EXPECT_FALSE(a.wavelet.mexicanHat);
    EXPECT_EQ(a.wavelet.cyclesPerSigma, 5.0);
    EXPECT_EQ(Parse({"--cwtdump", "in.wav", "--cycles", "2.5", "-o", "out.cwt", "--wavelet", "morlet"}).wavelet.cyclesPerSigma, 2.5);
    EXPECT_EQ(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--cycles", "1"}).wavelet.cyclesPerSigma, kMinCyclesPerSigma);
    EXPECT_EQ(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--cycles", "100"}).wavelet.cyclesPerSigma, kMaxCyclesPerSigma);
}

TEST(CwtDumpArgs, RejectsCyclesItCannotUse) {
    for (const char* bad : {"0.5", "0", "-5", "101", "abc", "", "nan", "inf", "5x", " 5", "+5"})
        EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--cycles", bad}), std::invalid_argument) << bad;
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--cycles"}), std::invalid_argument);
}

TEST(CwtDumpArgs, RejectsUnknownWavelets) {
    for (const char* bad : {"Morlet", "mexican hat", "mexican_hat", "ricker", ""})
        EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--wavelet", bad}), std::invalid_argument) << bad;
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--wavelet"}), std::invalid_argument);
}

TEST(CwtDumpArgs, RejectsCyclesForTheMexicanHat) {
    EXPECT_THROW(Parse({"--cwtdump", "in.wav", "-o", "out.cwt", "--wavelet", "mexican-hat", "--cycles", "5"}),
                 std::invalid_argument);
    EXPECT_THROW(Parse({"--cycles", "5", "--wavelet", "mexican-hat", "--cwtdump", "in.wav", "-o", "out.cwt"}),
                 std::invalid_argument);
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
    for (const NamedWavelet& w : kWavelets) {
        const Dump d = DumpOf(Recording(fs, Tone(fs, hz, 1.0, 0.3)), w.wavelet);

        int best = 0;
        for (int r = 0; r < kRows; ++r)
            if (d.amplitude(r, kCols / 2) > d.amplitude(best, kCols / 2)) best = r;
        EXPECT_NEAR(best, toneRow, 1) << w.name;
        for (int c = kCols / 4; c < kCols * 3 / 4; ++c) {
            EXPECT_NEAR(d.amplitude(toneRow, c), 0.3f, 0.003f) << w.name << " column " << c;
            // At ~4 cycles per column, this only holds if phase is taken at a
            // fixed place in each column: its middle.
            const double middle = (c + 0.5) / kCols; // seconds; the recording is 1 s
            EXPECT_NEAR(wrapToPi(d.phase(toneRow, c) - 2.0 * kPi * hz * middle), 0.0, 0.02) << w.name << " column " << c;
        }
    }
}

TEST(WriteCwtDumpArray, AToneReadsItsAmplitudeRightUpToTheConeOfInfluence) {
    // The tone runs the whole recording, so both ends cut it off. Only the
    // cone may show it: nothing is faded in or out.
    const double fs = 44100.0;
    const int toneRow = 80;
    const double hz = cwtDumpRowHz(scalogramHzRange(fs), toneRow, kRows);
    for (const NamedWavelet& w : kWavelets) {
        const Dump d = DumpOf(Recording(fs, Tone(fs, hz, 1.0, 0.3)), w.wavelet);
        const double coi = cwtDumpCoiSeconds(fs, w.wavelet, kRows)[toneRow];
        const double column = 1.0 / kCols; // seconds
        int firstChecked = -1, lastChecked = -1;
        for (int c = 0; c < kCols; ++c) {
            if (c * column < coi || (c + 1) * column > 1.0 - coi) continue;
            if (firstChecked < 0) firstChecked = c;
            lastChecked = c;
            EXPECT_NEAR(d.amplitude(toneRow, c), 0.3f, 0.003f) << w.name << " column " << c;
        }
        // The cone is the only margin: the checks reach each end to within it.
        EXPECT_LE(firstChecked * column, coi + column) << w.name;
        EXPECT_GE((lastChecked + 1) * column, 1.0 - coi - column) << w.name;
    }
}

TEST(WriteCwtDumpArray, TheEndDoesNotLeakIntoTheStart) {
    // A click on the very last sample, silence before it. The transform is
    // circular: with too little zero padding the wavelet's tail would carry
    // the click round to the start. (Before waveletReachSeconds the padding
    // was 8 sigma of the lowest row, where a Mexican hat is still at ~3e-3.)
    const double fs = 44100.0;
    std::vector<float> s((size_t)fs, 0.0f);
    s.back() = 1.0f;
    for (const NamedWavelet& w : {kWavelets[0], kWavelets[3]}) {
        const Dump d = DumpOf(Recording(fs, s), w.wavelet);
        const std::vector<double> coi = cwtDumpCoiSeconds(fs, w.wavelet, kRows);
        for (int r = kRows - 10; r < kRows; ++r) {
            const float peak = d.amplitude(r, kCols - 1); // the click's own
            const int firstOutside = (int)std::ceil(coi[(size_t)r] * kCols); // the recording is 1 s
            for (int c = firstOutside; c < firstOutside + 10; ++c)
                EXPECT_LT(d.amplitude(r, c), (float)kCwtDumpPadLevel * peak) << w.name << " row " << r << " column " << c;
        }
    }
}

TEST(WriteCwtDumpArray, MoreCyclesSeparateASemitone) {
    // Two tones 1.05 semitones apart, on rows of their own. At 10 cycles per
    // sigma the rows between them dip; at 1 they blur into one band.
    const double fs = 44100.0;
    const int rows = 800, lowRow = 400, highRow = lowRow - 7, midRow = lowRow - 4;
    const HzRange range = scalogramHzRange(fs);
    std::vector<float> s = Tone(fs, cwtDumpRowHz(range, lowRow, rows), 1.0, 0.3);
    const std::vector<float> high = Tone(fs, cwtDumpRowHz(range, highRow, rows), 1.0, 0.3);
    for (size_t i = 0; i < s.size(); ++i) s[i] += high[i];
    const auto loudest = [&](const Dump& d, int r) { // over the middle half: the tones beat
        float m = 0.0f;
        for (int c = kCols / 4; c < kCols * 3 / 4; ++c) m = std::max(m, d.amplitude(r, c));
        return m;
    };
    const Dump sharp = DumpOf(Recording(fs, s), {false, 10.0}, rows);
    EXPECT_LT(loudest(sharp, midRow), 0.5f * std::min(loudest(sharp, lowRow), loudest(sharp, highRow)));
    const Dump blurred = DumpOf(Recording(fs, s), {false, 1.0}, rows);
    EXPECT_GT(loudest(blurred, midRow), 0.95f * std::min(loudest(blurred, lowRow), loudest(blurred, highRow)));
}

TEST(WriteCwtDumpArray, TheMexicanHatIsSharperInTime) {
    // A click in the middle of 0.1 s, seen on the 500 Hz row.
    const double fs = 44100.0;
    std::vector<float> s((size_t)(0.1 * fs), 0.0f);
    s[s.size() / 2] = 1.0f;
    const int row = RowOf(fs, 500.0);
    const auto halfMaxColumns = [&](const CwtDumpWavelet& w) {
        const Dump d = DumpOf(Recording(fs, s), w);
        float peak = 0.0f;
        for (int c = 0; c < kCols; ++c) peak = std::max(peak, d.amplitude(row, c));
        int count = 0;
        for (int c = 0; c < kCols; ++c) count += d.amplitude(row, c) >= 0.5f * peak;
        return count;
    };
    const int morlet = halfMaxColumns({false, 1.0}), mexicanHat = halfMaxColumns({true, 1.0});
    EXPECT_LT(2 * mexicanHat, morlet) << "morlet " << morlet << ", mexican hat " << mexicanHat;
}

TEST(WriteCwtDumpArray, ClicksAreSharpInTime) {
    // 40 ms apart: at 200 Hz that is 8 periods, and the wavelet is ~2.4 wide.
    const double fs = 44100.0;
    std::vector<float> s((size_t)fs / 2, 0.0f);
    const size_t a = s.size() / 2, b = a + (size_t)(0.04 * fs);
    s[a] = s[b] = 1.0f;
    const size_t n = s.size();
    const Dump d = DumpOf(Recording(fs, std::move(s)));
    const int row = RowOf(fs, 200.0);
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
    // A WAV header can say 0 Hz. The metadata comes first, and its cone of
    // influence needs a sample rate too.
    EXPECT_THROW(writeCwtDumpArray(Recording(0.0, {0.0f, 1.0f, 0.0f}), none, nullptr, kRows, kCols), std::runtime_error);
    EXPECT_THROW(cwtDumpMetadata(Recording(0.0, {0.0f, 1.0f, 0.0f}), "a.wav", 3, 4), std::runtime_error);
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

TEST(CwtDumpMetadata, NamesTheWaveletItWasGiven) {
    const wav::WavData wd = Recording(8000.0, std::vector<float>(16000));
    const std::string morlet = cwtDumpMetadata(wd, "a.wav", 3, 4, {false, 7.5});
    EXPECT_NE(morlet.find(R"("name": "morlet")"), std::string::npos) << morlet;
    EXPECT_NE(morlet.find(R"("cycles_per_sigma": 7.5)"), std::string::npos) << morlet;
    const std::string hat = cwtDumpMetadata(wd, "a.wav", 3, 4, {true, 1.0});
    EXPECT_NE(hat.find(R"("name": "mexican hat")"), std::string::npos) << hat;
    EXPECT_EQ(hat.find("cycles_per_sigma"), std::string::npos) << hat;
}

TEST(CwtDumpMetadata, GivesEveryRowItsConeOfInfluence) {
    const double fs = 44100.0;
    const wav::WavData wd = Recording(fs, std::vector<float>(44100));
    for (const NamedWavelet& w : kWavelets) {
        const std::string j = cwtDumpMetadata(wd, "a.wav", 5, 4, w.wavelet);
        EXPECT_NE(j.find(R"("cone_of_influence": )"), std::string::npos) << j;
        const std::vector<double> coi = JsonArray(j, "coi_s");
        ASSERT_EQ(coi.size(), 5u) << w.name << "\n" << j;
        for (double s : coi) EXPECT_GT(s, 0.0) << w.name;
        // Widest on the lowest row (20 Hz). The top row's band is cut at
        // Nyquist, which makes it ring on: the cone isn't narrowest there.
        EXPECT_EQ(std::max_element(coi.begin(), coi.end()) - coi.begin(), 4) << w.name;
        EXPECT_LT(coi[3], coi[4]) << w.name;
    }
    // A 1-cycle Morlet's lowest row: 1% of a Gaussian envelope of sigma 1/20 s.
    const std::vector<double> coi = JsonArray(cwtDumpMetadata(wd, "a.wav", 5, 4), "coi_s");
    ASSERT_EQ(coi.size(), 5u);
    EXPECT_NEAR(coi[4], std::sqrt(2.0 * std::log(100.0)) / 20.0, 0.01 * coi[4]);
}

TEST(NpyHeader, SpellsAnyShapeAsPythonDoes) {
    const size_t one[] = {7}, four[] = {65, 1024, 1024, 3};
    const std::string a = npyHeader("<f4", one), b = npyHeader("<f4", four);
    EXPECT_NE(a.find("{'descr': '<f4', 'fortran_order': False, 'shape': (7,), }"), std::string::npos) << a;
    EXPECT_NE(b.find("'shape': (65, 1024, 1024, 3), }"), std::string::npos) << b;
    for (const std::string& h : {a, b}) {
        EXPECT_EQ(h.size() % 64, 0u);
        EXPECT_EQ(h.back(), '\n');
    }
    const size_t two[] = {3, 5};
    EXPECT_EQ(npyHeader("<c8", two), npyComplex64Header(3, 5));
}

TEST(CwtDumpMessages, GiveSizesInMegabytesOrGigabytes) {
    EXPECT_EQ(byteSizeText(52e3), "52 kB");
    EXPECT_EQ(byteSizeText(43.7e6), "44 MB");
    EXPECT_EQ(byteSizeText(7.4e9), "7.40 GB");
    const std::filesystem::path path = std::filesystem::path(::testing::TempDir()) / "written_size.cwt";
    {
        std::FILE* f = std::fopen(path.string().c_str(), "wb");
        ASSERT_NE(f, nullptr);
        const std::string bytes(2'500'000, 'x');
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    }
    EXPECT_EQ(writtenSizeText(path.string()), " (2 MB)");
    std::filesystem::remove(path);
    // Not an ordinary file, or gone: no size rather than a nonsense one.
    EXPECT_EQ(writtenSizeText(path.string()), "");
#ifndef _WIN32
    EXPECT_EQ(writtenSizeText("/dev/null"), "");
#endif
}

// Unpacks a .cwt written to `f`, returning its tar.
std::string Unpacked(std::FILE* f) {
    std::string packed((size_t)std::ftell(f), '\0');
    std::rewind(f);
    EXPECT_EQ(std::fread(packed.data(), 1, packed.size(), f), packed.size());
    std::string tar(ZSTD_getFrameContentSize(packed.data(), packed.size()), '\0');
    EXPECT_EQ(ZSTD_decompress(tar.data(), tar.size(), packed.data(), packed.size()), tar.size());
    return tar;
}

TEST(CwtWriter, HoldsSeveralArraysInOrder) {
    const std::string json = "{}", a(1000, 'a'), b(10, 'b'), c(513, 'c');
    std::FILE* f = std::tmpfile();
    {
        CwtWriter w(f, json, {CwtMember{"a.npy", a.size()}, CwtMember{"empty.npy", 0}, CwtMember{"b.npy", b.size()},
                              CwtMember{"c.npy", c.size()}});
        const std::string all = a + b + c;
        w.write(all.data(), 995);              // across the empty member and into b...
        w.write(all.data() + 995, 20);          // ...and past it
        w.write(all.data() + 1015, all.size() - 1015);
        w.finish();
    }
    const std::string tar = Unpacked(f);
    std::fclose(f);
    size_t at = 1024; // after the json's header and block
    for (const auto& [name, data] : std::vector<std::pair<std::string, std::string>>{
             {"a.npy", a}, {"empty.npy", ""}, {"b.npy", b}, {"c.npy", c}}) {
        EXPECT_STREQ(tar.c_str() + at, name.c_str());
        EXPECT_EQ(std::stoull(tar.substr(at + 124, 11), nullptr, 8), data.size());
        EXPECT_EQ(tar.substr(at + 512, data.size()), data) << name;
        at += 512 + tarPadded(data.size());
    }
    EXPECT_EQ(at + 1024, tar.size());
}

TEST(CwtWriter, AnnouncesBigArraysWithAPaxHeader) {
    // The real threshold is 8 GiB; forced down to 100 bytes here.
    const std::string npy(1234, 'x');
    std::FILE* f = std::tmpfile();
    {
        CwtWriter w(f, "{}", {CwtMember{"scalogram.npy", npy.size()}}, /*paxAbove=*/100);
        w.write(npy.data(), npy.size());
        w.finish();
    }
    const std::string tar = Unpacked(f);
    std::fclose(f);
    const size_t pax = 1024;
    EXPECT_STREQ(tar.c_str() + pax, "PaxHeaders/scalogram.npy");
    EXPECT_EQ(tar[pax + 156], 'x');
    EXPECT_EQ(tar.substr(pax + 512, 15), std::string("13 size=1234\n\0\0", 15)); // "13" counts the record's own length
    const size_t member = pax + 1024;
    EXPECT_STREQ(tar.c_str() + member, "scalogram.npy");
    EXPECT_EQ(tar[member + 156], '0');
    EXPECT_EQ(std::stoull(tar.substr(member + 124, 11), nullptr, 8), 0u); // the pax record holds the size
    EXPECT_EQ(tar.substr(member + 512, npy.size()), npy);
    EXPECT_EQ(member + 512 + tarPadded(npy.size()) + 1024, tar.size());

    // The record's length counts its own digits, also across a digit boundary.
    for (const uint64_t size : {uint64_t{8} << 30, uint64_t{1} << 40, uint64_t{99999}, uint64_t{999999999}}) {
        const std::string h = tarMemberHeaders("x.npy", size, 0, 0);
        const std::string record = h.substr(512, h.find('\n', 512) - 512 + 1);
        EXPECT_EQ(std::stoul(record), record.size()) << record;
        EXPECT_EQ(record.substr(record.find(' ')), std::format(" size={}\n", size));
    }
    EXPECT_EQ(tarMemberHeaders("x.npy", kTarMaxMemberSize, 0).size(), 512u);
    EXPECT_GT(tarMemberHeaders("x.npy", kTarMaxMemberSize + 1, 0).size(), 512u);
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
