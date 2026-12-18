#pragma once

// `waveletting --cwtdump in.wav -o out.cwt [--width W] [--height H]
//  [--wavelet morlet|mexican-hat] [--cycles C]`: the scalogram as numbers
// rather than as a picture, at 8K unless --width and --height say otherwise,
// without opening a window. Unlike a screenshot it keeps the real values:
// nothing is normalized to the recording's peak, gamma-darkened, or squeezed
// into 8-bit color. Nor is the recording faded in and out: the metadata says
// instead how far each row's values near the ends are shaped by them (its
// cone of influence, "coi_s").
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
// The same command takes an image instead (image_cwtdump.hpp);
// cwtdump_command.hpp tells the two apart by the file's content. The
// arguments are parsed here for both.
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
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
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

// Which wavelet the dump uses: --wavelet and --cycles.
struct CwtDumpWavelet {
    bool mexicanHat = false;
    double cyclesPerSigma = kCwtDumpCyclesPerSigma; // Morlet only: the Mexican hat has a fixed shape
};

struct CwtDumpArgs {
    std::string in, out;
    int width = kCwtDumpCols, height = kCwtDumpRows;
    CwtDumpWavelet wavelet;
    int perOctave = kImageScalesPerOctave; // images only
    // Which options were given, so the kind of input can refuse those that
    // aren't for it (checkWavDumpArgs, checkImageDumpArgs).
    bool widthGiven = false, heightGiven = false, waveletGiven = false, cyclesGiven = false, perOctaveGiven = false;
};

inline bool wantsCwtDump(int argc, const char* const* argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--cwtdump") return true;
    return false;
}

// .npy format 1.0: magic, version, header length, then a Python dict literal
// padded with spaces so the data starts on a 64-byte boundary. `descr` is
// the NumPy dtype string, e.g. '<c8' or '<f4'; the array is C order.
inline std::string npyHeader(std::string_view descr, std::span<const size_t> shape) {
    std::string dims;
    for (const size_t d : shape) dims += std::format("{}, ", d);
    // Python's own spelling: (3,) for one axis, (2, 3) for more.
    if (!dims.empty()) dims.resize(dims.size() - (shape.size() == 1 ? 1 : 2));
    std::string dict = std::format("{{'descr': '{}', 'fortran_order': False, 'shape': ({}), }}", descr, dims);
    constexpr size_t kPrefix = 10; // 6 magic + 2 version + 2 length
    dict.append(63 - (kPrefix + dict.size()) % 64, ' ');
    dict += '\n';
    std::string h("\x93NUMPY\x01\x00", 8);
    h += (char)(dict.size() & 0xFF);
    h += (char)(dict.size() >> 8);
    return h + dict;
}

// A size for messages: "52 kB", "44 MB", "7.40 GB".
inline std::string byteSizeText(double bytes) {
    if (bytes < 1e6) return std::format("{:.0f} kB", bytes / 1e3);
    return bytes < 1e9 ? std::format("{:.0f} MB", bytes / 1e6) : std::format("{:.2f} GB", bytes / 1e9);
}

// " (44 MB)" after the output's name, or nothing when it is not an ordinary
// file (/dev/null, a pipe) and has no size of its own.
inline std::string writtenSizeText(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return "";
    const uintmax_t size = std::filesystem::file_size(path, ec);
    return ec ? "" : " (" + byteSizeText((double)size) + ")";
}

inline std::string npyComplex64Header(size_t rows, size_t cols) {
    const size_t shape[] = {rows, cols};
    return npyHeader("<c8", shape);
}

// The value of --width or --height: a whole number, at least `min`.
inline int parseCwtDumpSize(std::string_view option, std::string_view value, int min) {
    int v = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), v);
    if (ec != std::errc{} || end != value.data() + value.size() || v < min)
        throw std::invalid_argument(std::format("{} needs a whole number from {} up, not \"{}\"", option, min, value));
    return v;
}

// The value of --per-octave: a whole number of scales per octave the app
// allows.
inline int parseCwtDumpPerOctave(std::string_view value) {
    int v = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), v);
    if (ec != std::errc{} || end != value.data() + value.size() || v < kMinImageScalesPerOctave
        || v > kMaxImageScalesPerOctave)
        throw std::invalid_argument(std::format("--per-octave needs a whole number from {} to {}, not \"{}\"",
                                                kMinImageScalesPerOctave, kMaxImageScalesPerOctave, value));
    return v;
}

// The value of --cycles: a number of Morlet cycles per sigma the app allows.
inline double parseCwtDumpCycles(std::string_view value) {
    double v = 0.0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), v);
    if (ec != std::errc{} || end != value.data() + value.size() || !(v >= kMinCyclesPerSigma && v <= kMaxCyclesPerSigma))
        throw std::invalid_argument(std::format("--cycles needs a number from {} to {}, not \"{}\"", kMinCyclesPerSigma,
                                                kMaxCyclesPerSigma, value));
    return v;
}

// Options and the input file may come in any order. Throws
// std::invalid_argument saying what's wrong. Whether the options suit the
// kind of input is checked later, once the input has been looked at.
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
            if (arg == "--width") a.width = parseCwtDumpSize(arg, argv[i], 1), a.widthGiven = true;
            else a.height = parseCwtDumpSize(arg, argv[i], 2), a.heightGiven = true;
        } else if (arg == "--per-octave") {
            if (++i >= argc) throw std::invalid_argument("--per-octave needs a number");
            a.perOctave = parseCwtDumpPerOctave(argv[i]);
            a.perOctaveGiven = true;
        } else if (arg == "--wavelet") {
            a.waveletGiven = true;
            const std::string_view name = ++i < argc ? std::string_view(argv[i]) : std::string_view();
            if (name == "morlet") a.wavelet.mexicanHat = false;
            else if (name == "mexican-hat") a.wavelet.mexicanHat = true;
            else throw std::invalid_argument(std::format("--wavelet needs morlet or mexican-hat, not \"{}\"", name));
        } else if (arg == "--cycles") {
            if (++i >= argc) throw std::invalid_argument("--cycles needs a number");
            a.wavelet.cyclesPerSigma = parseCwtDumpCycles(argv[i]);
            a.cyclesGiven = true;
        } else if (arg.starts_with("-")) {
            throw std::invalid_argument(std::format("unknown option {}", arg));
        } else if (!a.in.empty()) {
            throw std::invalid_argument(std::format("more than one input file: {} and {}", a.in, arg));
        } else {
            a.in = arg;
        }
    }
    if (a.in.empty()) throw std::invalid_argument("no input file given");
    if (a.out.empty()) throw std::invalid_argument("no output given: add -o file.cwt");
    if (!a.out.ends_with(".cwt")) throw std::invalid_argument(std::format("the output has to be a .cwt file, not {}", a.out));
    if (a.cyclesGiven && a.wavelet.mexicanHat)
        throw std::invalid_argument("the Mexican hat has a fixed shape; --cycles is for morlet");
    return a;
}

// The largest array a .cwt is allowed to announce: far past any disk, but
// it keeps byte counts well inside 64 bits.
inline constexpr uint64_t kCwtMaxArrayBytes = uint64_t{1} << 50;

// Refuses the options that aren't for a recording, and a scalogram too big
// to write. Throws std::invalid_argument saying which.
inline void checkWavDumpArgs(const CwtDumpArgs& a) {
    if (a.perOctaveGiven)
        throw std::invalid_argument("--per-octave is for images; a recording's rows are set by --height");
    const uint64_t values = (uint64_t)a.width * (uint64_t)a.height; // can't overflow: both fit in an int
    if (values > kCwtMaxArrayBytes / sizeof(Complex))
        throw std::invalid_argument(std::format("{} x {} is {} values, more than a .cwt can hold", a.width, a.height,
                                                values));
}

// Whether `path` starts like a WAV file (RIFF ... WAVE). Throws
// std::runtime_error if it can't be opened.
inline bool looksLikeWav(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    unsigned char head[12] = {};
    const size_t got = std::fread(head, 1, sizeof head, f);
    std::fclose(f);
    return got == sizeof head && std::memcmp(head, "RIFF", 4) == 0 && std::memcmp(head + 8, "WAVE", 4) == 0;
}

// The usage text both kinds of --cwtdump share.
inline std::string cwtDumpUsage(const char* argv0) {
    return std::format("usage: {0} --cwtdump in.wav -o out.cwt [--width {1}] [--height {2}]\n"
                       "       [--wavelet morlet|mexican-hat] [--cycles C (morlet only, {3:g} to {4:g}, default {5:g})]\n"
                       "   or: {0} --cwtdump image.png -o out.cwt [--per-octave N ({6} to {7}, default {8})]\n",
                       argv0, kCwtDumpCols, kCwtDumpRows, kMinCyclesPerSigma, kMaxCyclesPerSigma,
                       kCwtDumpCyclesPerSigma, kMinImageScalesPerOctave, kMaxImageScalesPerOctave,
                       kImageScalesPerOctave);
}

// Frequency of dump row `r`.
inline double cwtDumpRowHz(const HzRange& range, int r, int rows) {
    return range.hi * std::pow(range.lo / range.hi, (double)r / (double)(rows - 1));
}

// Longest envelope sigma any row uses, in seconds. Only matters for a
// Morlet of more than 10 cycles (--cycles): rows below 2 Hz x cycles then
// get fewer cycles, as many as fit.
inline constexpr double kCwtDumpMaxSigmaSeconds = kMaxWaveletSeconds / (2.0 * kWaveletHalfWidthSigmas);

// The registered wavelet the dump uses.
inline const MotherWavelet& cwtDumpMotherWavelet(const CwtDumpWavelet& w) {
    const std::string_view name = w.mexicanHat ? "MEXICAN HAT" : "MORLET";
    for (const MotherWavelet* m : motherWavelets())
        if (name == m->name()) return *m;
    throw std::runtime_error(std::format("the {} wavelet is not registered", name));
}

// With both reference values at 1, hScale is the envelope's sigma in
// seconds and fScale the Morlet's cycles per sigma.
inline WaveletFamilyParams cwtDumpFamilyParams(double fs) {
    return WaveletFamilyParams{fs, /*baseF0Hz=*/1.0, /*baseSigmaSeconds=*/1.0};
}

// Every row's (hScale, fScale), top row first.
inline std::vector<WaveletTuning> cwtDumpTunings(double fs, const CwtDumpWavelet& w, int rows) {
    const MotherWavelet& mother = cwtDumpMotherWavelet(w);
    const WaveletFamilyParams params = cwtDumpFamilyParams(fs);
    const HzRange range = scalogramHzRange(fs);
    std::vector<WaveletTuning> tunings((size_t)rows);
    for (int r = 0; r < rows; ++r)
        tunings[(size_t)r] =
            tuneWaveletToHz(mother, cwtDumpRowHz(range, r, rows), w.cyclesPerSigma, kCwtDumpMaxSigmaSeconds, params);
    return tunings;
}

// Every row's waveletReachSeconds at `level`, top row first.
inline std::vector<double> cwtDumpReachSeconds(double fs, const CwtDumpWavelet& w, int rows, double level) {
    if (!(fs > 0.0)) throw std::runtime_error("the recording has no sample rate");
    const MotherWavelet& mother = cwtDumpMotherWavelet(w);
    const WaveletFamilyParams params = cwtDumpFamilyParams(fs);
    const std::vector<WaveletTuning> tunings = cwtDumpTunings(fs, w, rows);
    std::vector<double> reach((size_t)rows, 0.0);
    std::atomic<bool> failed{false};
    tbb::task_arena arena(maxParallelConvolutions(std::thread::hardware_concurrency()));
    arena.execute([&] {
        tbb::parallel_for(0, rows, [&](int r) {
            const WaveletTuning& t = tunings[(size_t)r];
            const std::optional<double> s = waveletReachSeconds(mother, t.hScale, t.fScale, params, level);
            if (s) reach[(size_t)r] = *s;
            else failed = true;
        });
    });
    // Every row lies below Nyquist (scalogramHzRange), so only a family
    // without a closed-form response gets here.
    if (failed) throw std::runtime_error(std::format("cannot tell how far the {} wavelet reaches", mother.name()));
    return reach;
}

// The cone of influence, one width per row, top row first: within this many
// seconds of either end of the recording, a click at that end would still
// read more than kCwtDumpCoiLevel of its peak.
inline std::vector<double> cwtDumpCoiSeconds(double fs, const CwtDumpWavelet& w = {}, int rows = kCwtDumpRows) {
    return cwtDumpReachSeconds(fs, w, rows, kCwtDumpCoiLevel);
}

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
                                   int rows = kCwtDumpRows, int cols = kCwtDumpCols, const CwtDumpWavelet& w = {}) {
    const HzRange range = scalogramHzRange(wd.sampleRate);
    const double duration = wd.durationSeconds();
    std::string j = "{\n  \"format\": \"waveletting scalogram\",\n  \"version\": 1,\n";
    j += std::format("  \"source\": {},\n", jsonString(source));
    j += std::format("  \"sample_rate_hz\": {},\n  \"samples\": {},\n  \"duration_s\": {},\n",
                     wd.sampleRate, wd.frameCount(), duration);
    j += std::format("  \"dtype\": \"complex64\",\n  \"shape\": [{}, {}],\n  \"axes\": [\"frequency\", \"time\"],\n", rows, cols);
    j += "  \"amplitude\": \"abs(z): loudest moment within the column; a tone of amplitude A reads A on its own row\",\n";
    j += "  \"phase\": \"angle(z): radians, the wave's phase at the middle of the column, 0 at a crest\",\n";
    if (w.mexicanHat)
        j += "  \"wavelet\": {\n"
             "    \"name\": \"mexican hat\",\n"
             "    \"formula\": \"(1 - t^2 / sigma^2) * exp(-t^2 / (2 sigma^2))\",\n"
             "    \"sigma_s\": \"sqrt(2) / (2 pi f)\",\n"
             "    \"note\": \"f, the row's frequency, is where the wavelet's spectrum peaks. Used in its analytic form "
             "(positive frequencies only), so z is complex\"\n"
             "  },\n";
    else
        j += std::format("  \"wavelet\": {{\n"
                         "    \"name\": \"morlet\",\n"
                         "    \"formula\": \"exp(-t^2 / (2 sigma^2)) * exp(2 pi i f t)\",\n"
                         "    \"sigma_s\": \"min(cycles_per_sigma / f, max_sigma_s)\",\n"
                         "    \"cycles_per_sigma\": {},\n"
                         "    \"max_sigma_s\": {}\n"
                         "  }},\n",
                         w.cyclesPerSigma, kCwtDumpMaxSigmaSeconds);
    j += std::format("  \"frequency_spacing\": \"logarithmic\",\n  \"time_spacing\": \"linear\",\n"
                     "  \"column_s\": {:.9g},\n", duration / cols);
    j += std::format("  \"cone_of_influence\": \"coi_s, one per row: values closer than this to either end of the "
                     "recording are shaped by that end, where a click at it would still read over {:g}% of its peak. "
                     "The recording is not faded in or out\",\n",
                     100.0 * kCwtDumpCoiLevel);
    j += "  \"frequencies_hz\": [";
    for (int r = 0; r < rows; ++r) j += std::format("{}{:.9g}", r ? ", " : "", cwtDumpRowHz(range, r, rows));
    j += "],\n  \"coi_s\": [";
    const std::vector<double> coi = cwtDumpCoiSeconds(wd.sampleRate, w, rows);
    for (int r = 0; r < rows; ++r) j += std::format("{}{:.9g}", r ? ", " : "", coi[(size_t)r]);
    j += "],\n  \"times_s\": ["; // the middle of each column
    for (int c = 0; c < cols; ++c) j += std::format("{}{:.9g}", c ? ", " : "", (c + 0.5) * duration / cols);
    return j + "]\n}\n";
}

// Progress bar, redrawn in place on a terminal; one line per 10% when the
// stream is a file or a pipe. tick() may be called from any thread.
class RowProgress {
public:
    // `unit` names what is counted: "row 3/200".
    RowProgress(std::FILE* stream, int total, const char* unit = "row") : stream_(stream), total_(total), unit_(unit) {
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
            std::fprintf(stream_, "\r[%s%s] %5.1f%%  %s %d/%d  %.1f s%s", std::string((size_t)filled, '#').c_str(),
                         std::string((size_t)(kWidth - filled), '.').c_str(), 100.0 * done / total_, unit_, done, total_,
                         seconds(now - start_), last ? "\n" : "");
        } else {
            if (!last && (long long)done * 10 / total_ <= (long long)drawn_ * 10 / total_) return;
            std::fprintf(stream_, "%3.0f%%  %s %d/%d  %.1f s\n", 100.0 * done / total_, unit_, done, total_,
                         seconds(now - start_));
        }
        std::fflush(stream_);
        drawn_ = done;
        drawnAt_ = now;
    }

    std::FILE* stream_;
    int total_;
    const char* unit_;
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
                         int rows = kCwtDumpRows, int cols = kCwtDumpCols, const CwtDumpWavelet& w = {}) {
    const size_t n = wd.frameCount();
    if (n == 0) throw std::runtime_error("the recording has no samples");
    const double fs = wd.sampleRate;
    if (!(fs > 0.0)) throw std::runtime_error("the recording has no sample rate");

    // Downmixed like the window's own signal (wav_main.cpp), but not faded in
    // and out the way the window fades it: that would lower every row's
    // values near the ends, however short its wavelet. The metadata's coi_s
    // says instead which values the ends shape.
    std::vector<float> mono(n);
    for (size_t i = 0; i < n; ++i) {
        float sum = 0.0f;
        for (const std::vector<float>& ch : wd.channels) sum += ch[i];
        mono[i] = sum / (float)wd.numChannels;
        // One NaN would spread through the FFT to every value in the file.
        if (!std::isfinite(mono[i])) throw std::runtime_error(std::format("sample {} is not a finite number", i));
    }

    const MotherWavelet& mother = cwtDumpMotherWavelet(w);
    const WaveletFamilyParams params = cwtDumpFamilyParams(fs);
    const std::vector<WaveletTuning> tunings = cwtDumpTunings(fs, w, rows);
    const HzRange range = scalogramHzRange(fs);

    if (progress) { std::fprintf(progress, "Transforming %zu samples...\n", n); std::fflush(progress); }
    // Zeros past each end, as far as any row reaches at kCwtDumpPadLevel: the
    // transform is circular, and this keeps the recording's end from leaking
    // into its start. The longest reach isn't always the lowest row's: a
    // band cut at Nyquist rings on at the top.
    const std::vector<double> reach = cwtDumpReachSeconds(fs, w, rows, kCwtDumpPadLevel);
    const size_t padSamples = (size_t)std::ceil(*std::max_element(reach.begin(), reach.end()) * fs);
    SharedSignalSpectrum spectrum;
    spectrum.prepare(mono, 2 * padSamples + 1);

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
                computeHeatmapRow(spectrum, mother, t.hScale, t.fScale, computedCols, params, kKernelSigmas, mag, phase,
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

// The command for a recording, once its arguments are parsed and checked
// (cwtdump_command.hpp). Returns the process's exit code.
inline int runWavCwtDump(const CwtDumpArgs& args) {
    std::FILE* out = nullptr;
    try {
        const std::string wavelet = args.wavelet.mexicanHat
                                        ? std::string("Mexican hat")
                                        : std::format("Morlet of {:g} cycles per sigma", args.wavelet.cyclesPerSigma);
        std::fprintf(stderr, "Reading %s for a %d x %d scalogram, %s...\n", args.in.c_str(), args.width, args.height,
                     wavelet.c_str());
        const wav::WavData wd = wav::WavReader().read(args.in);
        std::error_code ec;
        if (std::filesystem::equivalent(args.in, args.out, ec))
            throw std::runtime_error("the output would overwrite the input");
        out = std::fopen(args.out.c_str(), "wb");
        if (!out) throw std::runtime_error("cannot open " + args.out + " for writing");
        const std::string meta =
            cwtDumpMetadata(wd, std::filesystem::path(args.in).filename().string(), args.height, args.width,
                            args.wavelet);
        {
            CwtWriter cwt(out, meta, cwtDumpArraySize(args.height, args.width));
            writeCwtDumpArray(wd, [&](const void* data, size_t size) { cwt.write(data, size); }, stderr,
                              args.height, args.width, args.wavelet);
            cwt.finish();
        }
        std::FILE* closing = out;
        out = nullptr;
        if (std::fclose(closing) != 0) throw std::runtime_error("write failed");

        std::fprintf(stderr, "Wrote %s%s: scalogram.json and scalogram.npy; unpack with tar --zstd -xf\n",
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
