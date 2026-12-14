# waveletting

**An interactive continuous wavelet transform (CWT) explorer for WAV files.**

Point it at a recording and it shows the mother wavelet, the signal, and a
full-resolution scalogram side by side. Hover over any point in time and
scale, and the exact wavelet that resonates there is drawn over the
original, with its magnitude and phase shown live.

![waveletting analysing saturn.wav: sweeping, chirping emission structures light up the scalogram on the right while the wavelet, input, convolution band, amplitude and phase panels track the hovered scale on the left](docs/saturn.png)

*Above: a recording of Saturn's radio emissions. Bright sweeping tones curl
through the upper scales of the scalogram. The orange crosshair picks out
one scale (726 Hz). The orange trace in the wavelet panel is the Morlet
wavelet at that scale, and the panels below show what it finds in the
recording: where it rings, how loudly, and in what phase.*

It's built for looking closely at short, specific stretches of signal
rather than for producing spectrograms in bulk:

- **Everything is live.** Pan, zoom, retune the wavelet (`Z`/`X`), or
  switch between Morlet and Mexican hat (Space). The scalogram rebuilds on
  background threads while the UI keeps running at full frame rate.
- **Phase you can read.** The convolution band and the scalogram are
  coloured by *carrier-relative* phase. When the wavelet matches a tone,
  the hue holds still. When it is slightly off, the hue drifts at exactly
  the frequency difference.
- **Waveforms drawn the way a DAW draws them.** Supersampled antialiasing
  up to 16× and a layered RMS/peak envelope, so a 70-second file and a
  single sine cycle both stay readable at any zoom.
- **Checked against a reference.** The CWT math is cross-validated against
  an independent pywavelet-based implementation.

![waveletting analysing an 80 Hz tone that abruptly switches to 700 Hz: one bright scalogram ridge for the first second, then a fainter, higher one](docs/80hz_700hz_abrupt.png)

*Above: `samples/80hz_abrupt_700hz.wav`, one second of 80 Hz followed by
an abrupt switch to 700 Hz. The scalogram shows two ridges, one per tone.
The wavelet is tuned to 81 Hz, so during the 80 Hz stretch the convolution
band sweeps once through the hue wheel and the phase panel ramps down
smoothly: that is the 1 Hz mismatch showing up directly. When the 700 Hz
tone starts, the amplitude drops away and the phase turns to noise.*

## Quick start

### Requirements

- CMake 3.25 or newer
- A C++23 compiler (GCC 13+ or Clang 16+)
- Git (dependencies are downloaded at configure time)

SDL3, PocketFFT, TBB, zstd and GoogleTest are fetched and built automatically
with CMake's `FetchContent`, so there is nothing else to install by hand.

On Linux, SDL3 is built from source and needs the windowing-system
development headers, or it will build without any video backend. On
Debian/Ubuntu:

```sh
sudo apt install build-essential git cmake pkg-config \
    libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxfixes-dev \
    libxi-dev libxss-dev libxkbcommon-dev libwayland-dev libdecor-0-dev \
    libegl1-mesa-dev libgl1-mesa-dev libdrm-dev libgbm-dev
```

Other distributions need the equivalent packages; SDL's
[Linux README](https://github.com/libsdl-org/SDL/blob/main/docs/README-linux.md)
has the full list.

The project is developed on Linux. The CMake file also copies the SDL3 and
TBB DLLs next to the executable on Windows, but other platforms haven't
been tested.

### Build

From the repository root:

```sh
cmake -B build
cmake --build build -j
```

The first configure and build take a few minutes while the dependencies
are downloaded and compiled. The build defaults to `Release`: the CWT is
about ten times slower unoptimized.

### Run

```sh
./build/waveletting samples/50to880chirp.wav
```

Any 8/16/24/32-bit PCM or 32-bit float WAV file works, mono or
multi-channel (channels are downmixed to mono). Press **F1** in the window
for the list of controls.

### Save the scalogram as numbers

```sh
./build/waveletting --cwtdump samples/50to880chirp.wav -o chirp.cwt
```

This opens no window. It writes a 7680 × 4320 scalogram with a progress bar on
stderr. `--width` (columns, time) and `--height` (rows, frequency) change the
size, e.g. `--width 15360 --height 8640` for 16K, which makes the file four
times bigger and the run about five times longer. A `.cwt` file is a
zstd-compressed tar of two ordinary files:

- `scalogram.json`: the wavelet used, the frequency of every row, the time of
  every column, and the recording's name, length and sample rate
- `scalogram.npy`: a NumPy array of `complex64`, 8 bytes a value (265 MB
  unpacked at the default size, 1.06 GB at 16K; at most 8.6 GB, a tar limit)

`tar --zstd -xf chirp.cwt` unpacks it. Python 3.14 and later can read it
directly:

```python
import io
import json
import tarfile
import numpy as np

with tarfile.open("chirp.cwt", "r:zst") as t:
    meta = json.load(t.extractfile("scalogram.json"))
    z    = np.load(io.BytesIO(t.extractfile("scalogram.npy").read()))

amplitude, phase = np.abs(z), np.angle(z)   # both (4320, 7680)
hz   = np.array(meta["frequencies_hz"])     # one per row, highest first
time = np.array(meta["times_s"])            # one per column, its middle
```

That holds the array in memory twice while loading. For a big dump, unpack it
with `tar` and open it with `np.load("scalogram.npy", mmap_mode="r")`, which
reads only the parts you use.

The wavelet is the shortest Morlet the app allows (1 cycle per sigma), for
the sharpest timing. Rows are evenly spaced in log frequency, from 20 kHz (or
95% of half the sample rate, if that is lower) down to 20 Hz. Each column
covers an equal share of the recording and holds its loudest moment.
Amplitudes are the real ones: a tone reads its own amplitude. Phase is the
wave's own at the middle of the column: 0 at a crest, ±π in a trough. The
default size and the wavelet are the `kCwtDump…` constants in
`src/ranges.hpp`. A recording with fewer samples than the width has nothing
new to put in the extra columns: they repeat their neighbors.

Nothing is rounded, so a `.cwt` is only slightly smaller than its contents:
the last digits of the numbers are close to random and don't compress.

## Sample files

`samples/` contains small synthetic test signals, all 16-bit mono:

| File | Contents |
|---|---|
| `50to880chirp.wav` | Linear sweep from 50 Hz to 880 Hz over 2 s (192 kHz) |
| `80.wav` | 1 s of an 80 Hz sine (192 kHz) |
| `sine80hz_100cycles.wav` | Exactly 100 cycles of an 80 Hz sine, 1.25 s (192 kHz) |
| `80hz_abrupt_700hz.wav` | 1 s of 80 Hz, then an abrupt switch to 700 Hz (192 kHz) |
| `lofi-square.wav` | 0.8 s of a 220 Hz square wave (8 kHz) |

The Saturn recording from the first screenshot isn't included, but any WAV
file of your own will do.

## Controls

| Input | Effect |
|---|---|
| `F1` | Toggle the help screen |
| `Esc` | Quit |
| Drag | Pan. Over the scalogram, pans time and scale together |
| Scroll | Zoom time and amplitude. Over the scalogram, time and scale |
| Shift+Scroll | Zoom time only |
| Hover | Readout at the bottom-left. Over the scalogram: crosshair, plus that scale's wavelet drawn in orange |
| `Home` | Reset the view, including the wavelet panel's and scalogram's own axes |
| `Tab` | Scalogram fullscreen (hides the left panels and all overlays) |
| `Space` | Switch mother wavelet: Morlet ↔ Mexican hat |
| `Z` / `X` | More / fewer cycles in the wavelet: sharper pitch, or sharper timing (Morlet only) |
| `O` | Search for the scale and frequency with the highest convolution peak, and apply it |
| `W` / `S` | Wavelet panel display gain |
| `1`–`9` | Scalogram gamma: 1 = peaks only, 5 = default, 9 = lights up the darkest parts |
| `L` | Scalogram Y axis: log(scale) or linear frequency (chirps become straight lines) |
| `F6` / `F7` / `F8` | Scalogram row resolution: coarse (16px), medium (4px), pixel-perfect |
| `H` | Phase colours: carrier-relative residual or raw absolute phase (pywavelet style) |
| `N` | Scalogram brightness: equal amplitude (default) or L2 energy (pywavelet style) |
| `G` | Toggle the background grid |
| `M` | Toggle overlay / split-panel view |
| `+` / `-` | Antialiasing quality (4× / 8× / 16×) |

The scalogram always covers 20 Hz to 20 kHz, or up to just below half the
sample rate for low-rate files. To change that or any other limit, edit the
constants at the top of `src/ranges.hpp` and rebuild. `kMaxWaveletSeconds`
there trades memory for frequency detail in the lowest rows.

In the wavelet panel, blue is the real part, pink is the Hilbert
(imaginary) part, and orange is the hovered scale. In the scalogram,
brightness is resonance strength and hue is phase. By default each scale
is scaled so a tone reads its own amplitude, so equally loud tones draw
equally bright ridges at any frequency. `N` switches to pywavelet's L2
energy scaling, where white noise is flat across scales instead and a
tone's ridge grows with the square root of its period.

## Tests

```sh
cmake --build build -j
ctest --test-dir build
```

The GoogleTest suites cover the WAV parser, wavelet kernels and
convolution, waveform rendering (via SDL's software renderer, so no display
is needed), panel layout, colour mapping, and a few smaller helpers.

### Cross-validation against pywavelet

`scripts/cross_validate.py` checks the C++ CWT against an independent
pywavelet implementation, using the shared theoretical property described
in [docs/how-it-works.md](docs/how-it-works.md#cross-validation-against-pywavelet):

```sh
cmake --build build --target cwt_dump
python3 -m venv .venv && . .venv/bin/activate
pip install -r scripts/requirements.txt
python3 scripts/cross_validate.py
```

The `scripts/` folder also has three standalone pywavelet scripts that
render reference scalogram images of the sample files
(`morlet_chirp_image.py`, `morlet_chirp_synchrodemod.py`,
`wavelet_image.py`). They write PNGs to the current directory.

## Project layout

```
src/        the application: wav_main.cpp (UI and main loop) plus headers
            for WAV parsing, wavelet math, rendering and layout
tests/      GoogleTest suites
tools/      cwt_dump, a headless CLI used by the cross-validation
scripts/    Python reference implementation and cross-validation harness
samples/    synthetic test signals
docs/       screenshots, implementation notes, phase-colouring background
```

## Further reading

- [docs/how-it-works.md](docs/how-it-works.md): rendering, the scalogram
  build, threading, and the cross-validation approach
- [docs/phase.md](docs/phase.md): why the phase colouring differs from
  pywavelet's, with references

## Development notes

- `cmake -B build -DSANITIZE=ON` builds the app and tests with
  AddressSanitizer and UndefinedBehaviorSanitizer.
- `cmake -B build -DCMAKE_BUILD_TYPE=Debug` gives an unoptimized build.

## License

MIT; see [LICENSE](LICENSE). The dependencies are downloaded at build time
under their own licenses: SDL3 (zlib), PocketFFT (BSD-3-Clause), oneTBB
(Apache-2.0) and GoogleTest (BSD-3-Clause).

## AI disclaimer

This project was developed with extensive use of AI tools, notably Claude
Opus 5.5.
