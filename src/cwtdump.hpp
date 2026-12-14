#pragma once

// `waveletting --cwtdump in.wav -o out.cwt [--width W] [--height H]`: the
// scalogram as numbers rather than as a picture, at 8K unless --width and
// --height say otherwise, without opening a window. Unlike a screenshot it
// keeps the real values: nothing is normalized to the recording's peak,
// gamma-darkened, or squeezed into 8-bit color.
//
// out.cwt (see cwt_file.hpp) holds the metadata and one C-order complex64
// array of shape (rows, columns). For z = array[r, c]:
//   abs(z)    amplitude: the loudest moment within column c, scaled so a tone
//             reads its own amplitude on its own row
//   angle(z)  the wave's phase at the middle of the column, 0 at a crest
// Row 0 is the top frequency; rows are evenly spaced in log frequency.
//
// The phase is the wave's own, not the window's default of measuring it
// against the row's frequency: that reference drifts apart between rows as
// time goes on, which draws moire streaks over any picture of the phase.
//
// Not to be confused with tools/cwt_dump.cpp, the cross-validation tool.
//
// No SDL in here, so it runs headless and cwtdump_test.cpp can test it.
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>

#include "concurrency_limits.hpp"
#include "cwt_file.hpp"
#include "mother_wavelet.hpp"
#include "ranges.hpp"
#include "wav_reader.hpp"
#include "wavelet.hpp"

static_assert(std::endian::native == std::endian::little, "the .npy header below says little-endian");

struct CwtDumpArgs {
    std::string in, out;
    int width = kCwtDumpCols, height = kCwtDumpRows;
};

inline bool wantsCwtDump(int argc, const char* const* argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--cwtdump") return true;
    return false;
}

// .npy format 1.0: magic, version, header length, then a Python dict literal
// padded with spaces so the data starts on a 64-byte boundary.
inline std::string npyComplex64Header(size_t rows, size_t cols) {
    std::string dict = std::format("{{'descr': '<c8', 'fortran_order': False, 'shape': ({}, {}), }}", rows, cols);
    constexpr size_t kPrefix = 10; // 6 magic + 2 version + 2 length
    dict.append(63 - (kPrefix + dict.size()) % 64, ' ');
    dict += '\n';
    std::string h("\x93NUMPY\x01\x00", 8);
    h += (char)(dict.size() & 0xFF);
    h += (char)(dict.size() >> 8);
    return h + dict;
}

// The value of --width or --height: a whole number, at least `min`.
inline int parseCwtDumpSize(std::string_view option, std::string_view value, int min) {
    int v = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), v);
    if (ec != std::errc{} || end != value.data() + value.size() || v < min)
        throw std::invalid_argument(std::format("{} needs a whole number from {} up, not \"{}\"", option, min, value));
    return v;
}

// Options and the input file may come in any order. Throws
// std::invalid_argument saying what's wrong.
inline CwtDumpArgs parseCwtDumpArgs(int argc, const char* const* argv) {
    CwtDumpArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--cwtdump") continue;
        if (arg == "-o") {
            if (++i >= argc) throw std::invalid_argument("-o needs a file name");
            a.out = argv[i];
        } else if (arg == "--width" || arg == "--height") {
            if (++i >= argc) throw std::invalid_argument(std::format("{} needs a number", arg));
            // Rows are spaced from the top frequency to the bottom one, so
            // there have to be at least two of them.
            if (arg == "--width") a.width = parseCwtDumpSize(arg, argv[i], 1);
            else a.height = parseCwtDumpSize(arg, argv[i], 2);
        } else if (arg.starts_with("-")) {
            throw std::invalid_argument(std::format("unknown option {}", arg));
        } else if (!a.in.empty()) {
            throw std::invalid_argument(std::format("more than one input file: {} and {}", a.in, arg));
        } else {
            a.in = arg;
        }
    }
    if (a.in.empty()) throw std::invalid_argument("no input .wav given");
    if (a.out.empty()) throw std::invalid_argument("no output given: add -o file.cwt");
    if (!a.out.ends_with(".cwt")) throw std::invalid_argument(std::format("the output has to be a .cwt file, not {}", a.out));
    // The .npy is one tar member (cwt_file.hpp). Checked here so a dump too
    // big to write fails at once, not after reading the recording.
    const uint64_t values = (uint64_t)a.width * (uint64_t)a.height; // can't overflow: both fit in an int
    const uint64_t maxValues =
        (kTarMaxMemberSize - npyComplex64Header((size_t)a.height, (size_t)a.width).size()) / sizeof(Complex);
    if (values > maxValues)
        throw std::invalid_argument(std::format("{} x {} is {} values, but a .cwt holds at most {} ({:.1f} GB of complex64)",
                                                a.width, a.height, values, maxValues,
                                                (double)(maxValues * sizeof(Complex)) / 1e9));
    return a;
}

// Frequency of dump row `r`.
inline double cwtDumpRowHz(const HzRange& range, int r, int rows) {
    return range.hi * std::pow(range.lo / range.hi, (double)r / (double)(rows - 1));
}

// Longest envelope sigma any row uses, in seconds. Only matters if
// kCwtDumpCyclesPerSigma is raised past ~10: low rows then get fewer cycles.
inline constexpr double kCwtDumpMaxSigmaSeconds = kMaxWaveletSeconds / (2.0 * kWaveletHalfWidthSigmas);

inline std::string jsonString(std::string_view s) {
    std::string out = "\"";
    for (const char ch : s) {
        if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
        else if ((unsigned char)ch < 0x20) out += std::format("\\u{:04x}", (unsigned)(unsigned char)ch);
        else out += ch;
    }
    return out + '"';
}

// Everything needed to read the array without the recording or this source.
// `source` is the recording's name, for reference only.
inline std::string cwtDumpMetadata(const wav::WavData& wd, std::string_view source,
                                   int rows = kCwtDumpRows, int cols = kCwtDumpCols) {
    const HzRange range = scalogramHzRange(wd.sampleRate);
    const double duration = wd.durationSeconds();
    std::string j = "{\n  \"format\": \"waveletting scalogram\",\n  \"version\": 1,\n";
    j += std::format("  \"source\": {},\n", jsonString(source));
    j += std::format("  \"sample_rate_hz\": {},\n  \"samples\": {},\n  \"duration_s\": {},\n",
                     wd.sampleRate, wd.frameCount(), duration);
    j += std::format("  \"dtype\": \"complex64\",\n  \"shape\": [{}, {}],\n  \"axes\": [\"frequency\", \"time\"],\n", rows, cols);
    j += "  \"amplitude\": \"abs(z): loudest moment within the column; a tone of amplitude A reads A on its own row\",\n";
    j += "  \"phase\": \"angle(z): radians, the wave's phase at the middle of the column, 0 at a crest\",\n";
    j += std::format("  \"wavelet\": {{\n"
                     "    \"name\": \"morlet\",\n"
                     "    \"formula\": \"exp(-t^2 / (2 sigma^2)) * exp(2 pi i f t)\",\n"
                     "    \"sigma_s\": \"min(cycles_per_sigma / f, max_sigma_s)\",\n"
                     "    \"cycles_per_sigma\": {},\n"
                     "    \"max_sigma_s\": {}\n"
                     "  }},\n",
                     kCwtDumpCyclesPerSigma, kCwtDumpMaxSigmaSeconds);
    j += std::format("  \"frequency_spacing\": \"logarithmic\",\n  \"time_spacing\": \"linear\",\n"
                     "  \"column_s\": {:.9g},\n", duration / cols);
    j += "  \"frequencies_hz\": [";
    for (int r = 0; r < rows; ++r) j += std::format("{}{:.9g}", r ? ", " : "", cwtDumpRowHz(range, r, rows));
    j += "],\n  \"times_s\": ["; // the middle of each column
    for (int c = 0; c < cols; ++c) j += std::format("{}{:.9g}", c ? ", " : "", (c + 0.5) * duration / cols);
    return j + "]\n}\n";
}

// Progress bar, redrawn in place on a terminal; one line per 10% when the
// stream is a file or a pipe. tick() may be called from any thread.
class RowProgress {
public:
    RowProgress(std::FILE* stream, int total) : stream_(stream), total_(total) {
#ifdef _WIN32
        tty_ = stream && _isatty(_fileno(stream));
#else
        tty_ = stream && isatty(fileno(stream));
#endif
        draw(0);
    }
    void tick() {
        const int done = ++done_;
        std::unique_lock lock(mutex_, std::defer_lock);
        // Only the last row has to be drawn; any other can skip its turn.
        if (done == total_) lock.lock();
        else if (!lock.try_lock()) return;
        draw(done);
    }

private:
    using Clock = std::chrono::steady_clock;
    static double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

    void draw(int done) {
        if (!stream_ || done < drawn_) return;
        const auto now = Clock::now();
        const bool last = done == total_;
        if (tty_) {
            if (done > 0 && !last && seconds(now - drawnAt_) < 0.05) return;
            constexpr int kWidth = 40;
            const int filled = (int)((long long)kWidth * done / total_);
            std::fprintf(stream_, "\r[%s%s] %5.1f%%  row %d/%d  %.1f s%s", std::string((size_t)filled, '#').c_str(),
                         std::string((size_t)(kWidth - filled), '.').c_str(), 100.0 * done / total_, done, total_,
                         seconds(now - start_), last ? "\n" : "");
        } else {
            if (!last && (long long)done * 10 / total_ <= (long long)drawn_ * 10 / total_) return;
            std::fprintf(stream_, "%3.0f%%  row %d/%d  %.1f s\n", 100.0 * done / total_, done, total_,
                         seconds(now - start_));
        }
        std::fflush(stream_);
        drawn_ = done;
        drawnAt_ = now;
    }

    std::FILE* stream_;
    int total_;
    bool tty_ = false;
    std::atomic<int> done_{0};
    std::mutex mutex_; // guards the three below and the stream
    int drawn_ = 0;
    Clock::time_point start_ = Clock::now(), drawnAt_{};
};

// Takes the next bytes of the .npy; throws if it can't.
using ByteSink = std::function<void(const void* data, size_t size)>;

// Size in bytes of the .npy that writeCwtDumpArray produces.
inline uint64_t cwtDumpArraySize(int rows = kCwtDumpRows, int cols = kCwtDumpCols) {
    return npyComplex64Header((size_t)rows, (size_t)cols).size() + (uint64_t)rows * (uint64_t)cols * sizeof(Complex);
}

// Sends the .npy to `out`, reporting progress on `progress` (may be null).
// Rows go out in small batches, so the whole array is never in memory.
// Throws std::runtime_error if the recording can't be used.
inline void writeCwtDumpArray(const wav::WavData& wd, const ByteSink& out, std::FILE* progress,
                         int rows = kCwtDumpRows, int cols = kCwtDumpCols) {
    const size_t n = wd.frameCount();
    if (n == 0) throw std::runtime_error("the recording has no samples");
    const double fs = wd.sampleRate;
    if (!(fs > 0.0)) throw std::runtime_error("the recording has no sample rate");

    // Downmixed and edge-faded like the window's own signal (wav_main.cpp).
    std::vector<float> mono(n);
    for (size_t i = 0; i < n; ++i) {
        float sum = 0.0f;
        for (const std::vector<float>& ch : wd.channels) sum += ch[i];
        mono[i] = sum / (float)wd.numChannels;
        // One NaN would spread through the FFT to every value in the file.
        if (!std::isfinite(mono[i])) throw std::runtime_error(std::format("sample {} is not a finite number", i));
    }

    const MotherWavelet* morlet = nullptr;
    for (const MotherWavelet* w : motherWavelets())
        if (std::string_view(w->name()) == "MORLET") morlet = w;
    if (!morlet) throw std::runtime_error("the Morlet wavelet is not registered");

    // With both reference values at 1, hScale is the envelope's sigma in
    // seconds and fScale the cycles per sigma.
    const WaveletFamilyParams params{fs, /*baseF0Hz=*/1.0, /*baseSigmaSeconds=*/1.0};
    const HzRange range = scalogramHzRange(fs);
    std::vector<WaveletTuning> tunings((size_t)rows);
    for (int r = 0; r < rows; ++r)
        tunings[(size_t)r] = tuneWaveletToHz(*morlet, cwtDumpRowHz(range, r, rows), kCwtDumpCyclesPerSigma,
                                             kCwtDumpMaxSigmaSeconds, params);

    if (progress) { std::fprintf(progress, "Transforming %zu samples...\n", n); std::fflush(progress); }
    const size_t longestHalf = (size_t)std::llround(kWaveletHalfWidthSigmas * tunings.back().hScale * fs);
    applyHannEdgeTaper(mono, std::min(longestHalf, n / 10));
    SharedSignalSpectrum spectrum;
    spectrum.prepare(mono, 2 * longestHalf + 1);

    const std::string header = npyComplex64Header((size_t)rows, (size_t)cols);
    out(header.data(), header.size());

    // A recording with fewer samples than columns has nothing to put in some
    // of them: compute one column per sample and repeat those.
    const int computedCols = (int)std::min(n, (size_t)cols);
    constexpr double kKernelSigmas = 3.0; // the scalogram's own (kAmplitudeKernelSigma in wav_main.cpp)
    constexpr int kBatchRows = 64;
    std::vector<Complex> batch((size_t)kBatchRows * (size_t)cols);
    RowProgress bar(progress, rows);
    tbb::task_arena arena(maxParallelConvolutions(std::thread::hardware_concurrency()));
    for (int first = 0; first < rows; first += kBatchRows) {
        const int count = std::min(kBatchRows, rows - first);
        arena.execute([&] {
            tbb::parallel_for(0, count, [&](int b) {
                const WaveletTuning& t = tunings[(size_t)(first + b)];
                std::vector<float> mag, phase;
                computeHeatmapRow(spectrum, *morlet, t.hScale, t.fScale, computedCols, params, kKernelSigmas, mag, phase,
                                  /*rawPhase=*/false, CwtNorm::Amplitude);
                Complex* dst = &batch[(size_t)b * (size_t)cols];
                // `phase` is relative to the row's frequency and belongs to the
                // column's loudest moment, which can fall anywhere in it.
                // Adding the row's own turns up to the middle of the column
                // makes it the wave's phase there, with no jitter from where
                // the loudest moment happened to be.
                const double turnsPerColumn = cwtDumpRowHz(range, first + b, rows) * wd.durationSeconds() / cols;
                for (int c = 0; c < cols; ++c) {
                    const size_t src = (size_t)((long long)c * computedCols / cols);
                    const double turns = turnsPerColumn * (c + 0.5);
                    *dst++ = std::polar(mag[src], (float)(phase[src] + 2.0 * kPi * (turns - std::floor(turns))));
                }
                bar.tick();
            });
        });
        out(batch.data(), (size_t)count * (size_t)cols * sizeof(Complex));
    }
}

// The whole command. Returns the process's exit code.
inline int runCwtDump(int argc, const char* const* argv) {
    CwtDumpArgs args;
    try {
        args = parseCwtDumpArgs(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\nusage: %s --cwtdump in.wav -o out.cwt [--width %d] [--height %d]\n", e.what(),
                     argv[0], kCwtDumpCols, kCwtDumpRows);
        return 2;
    }

    std::FILE* out = nullptr;
    try {
        std::fprintf(stderr, "Reading %s for a %d x %d scalogram...\n", args.in.c_str(), args.width, args.height);
        const wav::WavData wd = wav::WavReader().read(args.in);
        std::error_code ec;
        if (std::filesystem::equivalent(args.in, args.out, ec))
            throw std::runtime_error("the output would overwrite the input");
        out = std::fopen(args.out.c_str(), "wb");
        if (!out) throw std::runtime_error("cannot open " + args.out + " for writing");
        const std::string meta =
            cwtDumpMetadata(wd, std::filesystem::path(args.in).filename().string(), args.height, args.width);
        {
            CwtWriter cwt(out, meta, cwtDumpArraySize(args.height, args.width));
            writeCwtDumpArray(wd, [&](const void* data, size_t size) { cwt.write(data, size); }, stderr,
                              args.height, args.width);
            cwt.finish();
        }
        std::FILE* closing = out;
        out = nullptr;
        if (std::fclose(closing) != 0) throw std::runtime_error("write failed");

        std::fprintf(stderr, "Wrote %s (%.0f MB): scalogram.json and scalogram.npy; unpack with tar --zstd -xf\n",
                     args.out.c_str(), (double)std::filesystem::file_size(args.out, ec) / 1e6);
        return 0;
    } catch (const std::exception& e) {
        const bool partial = out != nullptr;
        if (out) std::fclose(out);
        std::fprintf(stderr, "%scwtdump: %s%s\n", partial ? "\n" : "", e.what(),
                     partial ? " (the output file is incomplete)" : "");
        return 1;
    }
}
