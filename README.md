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

![waveletting analysing a photo of bare birches on a lake shore: the photo at the top left, the curve of one pixel's amplitude at every scale below it, and on the right the photo's lines and edges at a wavelength of 13.8 px, coloured by phase](docs/2d_image_screenshot.png)

*Above: the same idea applied to a photo, birches on a lake shore. The large
panel shows what the photo holds at one size, here a wavelength of 13.8 px:
thin branches and leaves light up, thick trunks show only their outlines,
and the smooth sky stays black. Red is a bright line or blob, green an edge,
blue a dark one. The curve at the lower left covers every size at one pixel,
on the grassy bank in the water. It peaks at a wavelength of 180 px, which
matches a feature about 115 px across: the bank itself. See
[Images](#images).*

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
- **Photos too.** Open an image and explore its 2D wavelet transform a scale
  at a time: blobs, lines and edges, with their strength, kind and
  direction. `--cwtdump` writes the same thing as numbers (see
  [Images](#images)).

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

SDL3, SDL3_image, PocketFFT, TBB, zstd and GoogleTest are fetched and built
automatically with CMake's `FetchContent`, so there is nothing else to install
by hand.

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

The project is developed on Linux. The CMake file also copies the SDL3,
SDL3_image and TBB DLLs next to the executable on Windows, but other
platforms haven't been tested.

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
multi-channel (channels are downmixed to mono). An image opens in the
[image window](#the-image-window) instead. Press **F1** in either window for
the list of controls.

### Save the scalogram as numbers

```sh
./build/waveletting --cwtdump samples/50to880chirp.wav -o chirp.cwt
```

This opens no window. It writes a 7680 × 4320 scalogram with a progress bar on
stderr. `--width` (columns, time) and `--height` (rows, frequency) change the
size, e.g. `--width 15360 --height 8640` for 16K, which makes the file four
times bigger and the run about five times longer. A `.cwt` file is a
zstd-compressed tar of two ordinary files:

- `scalogram.json`: the wavelet used, the frequency of every row and its cone
  of influence (see below), the time of every column, and the recording's
  name, length and sample rate
- `scalogram.npy`: a NumPy array of `complex64`, 8 bytes a value (265 MB
  unpacked at the default size, 1.06 GB at 16K)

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

Rows are evenly spaced in log frequency, from 20 kHz (or 95% of half the
sample rate, if that is lower) down to 20 Hz. Each column covers an equal
share of the recording and holds its loudest moment. Amplitudes are the real
ones: a tone reads its own amplitude. Phase is the wave's own at the middle of
the column: 0 at a crest, ±π in a trough. The defaults are the `kCwtDump…`
constants in `src/ranges.hpp`. A recording with fewer samples than the width
has nothing new to put in the extra columns: they repeat their neighbors.

`--wavelet` picks `morlet` (the default) or `mexican-hat`. `--cycles` sets the
Morlet's cycles per sigma, from 1 to 100; the default, 1, is the fewest the
app allows. More cycles make pitch sharper and timing blurrier. The Mexican
hat has a fixed shape, sharper in time than any Morlet and blurrier in pitch:

| | A click spreads over | A steady tone spreads over | Cone at 20 Hz |
|---|---|---|---|
| `--cycles 1` (default) | 2.4 periods | 0.55 octave | 0.15 s |
| `--cycles 5` | 11.8 periods | 0.11 octave (1.3 semitones) | 0.76 s |
| `--wavelet mexican-hat` | 0.8 periods | 1.8 octaves | 0.07 s |

Spreads are widths at half height, in periods of each row's own frequency.
About 5 cycles tells neighboring semitones apart. Past 10 cycles, rows below
2 × cycles Hz get fewer, as many as the longest wavelet the app builds holds.

The recording is used as it is, with silence beyond its ends: nothing is
faded in or out. A value near an end is still shaped by that end, because the
wavelet reaches past the recording there. `coi_s` gives, for every row, how
far from each end that goes: as far as a click at the end would still read
over 1% of its peak. This is the row's *cone of influence*. It is measured
from the wavelet each row actually uses, so the top rows, whose band is cut
at half the sample rate and rings, get the wider cone that needs. Outside it,
a tone that the end cuts off reads within 1% of its amplitude. To leave out
everything inside it:

```python
coi    = np.array(meta["coi_s"])[:, None]   # one per row
half   = meta["column_s"] / 2
inside = (time - half < coi) | (time + half > meta["duration_s"] - coi)
amplitude[inside] = np.nan
```

The cone usual in the literature (Torrence & Compo 1998) is narrower: √2
sigma, where a click is down to 1/e. Just outside that one, a cut-off tone
can still read 8% low.

Nothing is rounded, so a `.cwt` is only slightly smaller than its contents:
the last digits of the numbers are close to random and don't compress.

## Images

waveletting can also analyze a photo or any other raster image, with the 2D
counterpart of its Mexican hat. Give it an image to explore the transform in a
window, or add `--cwtdump` to write it as numbers:

```sh
./build/waveletting samples/blobs.png
./build/waveletting --cwtdump samples/blobs.png -o blobs.cwt
```

Whether the input is a recording or an image is decided by its first bytes,
not its name. The image formats are the ones SDL3_image decodes on its own:
PNG, JPEG, BMP, GIF, TGA, QOI, PNM and a few rarer ones, but not WebP, AVIF,
TIFF or JPEG XL. `--width`, `--height`, `--wavelet` and `--cycles` are for
recordings and are refused with an image.

The image is analyzed as **linear-light luminance**, from 0 (black) to 1
(white): the sRGB curve is undone, then the channels are mixed as
`0.2126 R + 0.7152 G + 0.0722 B`. Amplitudes are then real light contrast,
the way they are real sound pressure for a recording. Shadows carry little
of it, and highlights a lot. Left out:

- 16-bit PNGs are read as 8 bits (their high byte).
- EXIF rotation is ignored, so a phone photo can come out on its side.
- Color profiles are ignored: pixels are taken to be sRGB.
- Transparency is ignored: hidden colors are analyzed as they are, and the
  JSON's `had_transparency` says when there were any.

**Scales.** Each scale is labeled by its **wavelength λ in pixels**: the
stripe spacing it responds to most, the image counterpart of a row's
frequency. The scales run from 2.1 px (95% of the finest detail the pixel
grid holds, as for a recording's top row) to half the image's shorter side.
They are evenly spaced in log λ, finest first. `--per-octave N` sets how
many there are per octave, from 1 to 64. The default is 8. An image needs at
least 9 px on its shorter side.

### The image window

The window is pictured [at the top of this page](#waveletting). The large
panel is the *slice*: the transform at one scale. Brightness is amplitude,
each scale to its own peak. Beside it are the image itself, the *profile*
(the hovered pixel's amplitude at every scale, so its peak tells the size of
what is there) and a readout. The profile's amplitude axis is linear from 0
and fits each pixel's own peak: compare pixels by its numbers, not by the
curve's height. The window opens on the middle scale while the others are
computed in the background.

| Input | Effect |
|---|---|
| `F1` | Toggle the help screen |
| `Esc` | Quit |
| `Up` / `Down` | Next coarser / finer scale |
| `PgUp` / `PgDn` | One octave coarser / finer |
| Click or drag on the profile | Pick a scale |
| `C` | Slice colours: phase, orientation or signed `e` |
| `1`–`9` | Slice gamma: 1 = peaks only, 7 = default, 9 = lights up the darkest parts |
| `G` | Toggle the cone of influence: inside the outline, nothing comes from the mirrored edges |
| Drag | Pan. The slice and the image move together |
| Scroll | Zoom at the cursor |
| Ctrl+Scroll | Make the circle bigger or smaller: next coarser / finer scale |
| Hover | Readout, the scale's size as a circle, and that pixel's profile |
| `Home` | Reset the view to the whole image |
| `Tab` | Slice fullscreen (hides the image, the profile and the readout) |

The three colourings show the values explained [below](#the-image-dump):

- **Phase:** red is a bright line or blob, green an edge, blue a dark line or
  blob.
- **Orientation:** the hue is the direction across the feature. On an edge,
  red means brighter to the left and cyan brighter to the right.
- **Signed `e`:** red is positive (bright), blue negative (dark).

The window always uses 8 scales per octave. On start it prints how much
memory it plans for: about 2.1 GB for a 12 MP photo. An image that would need
more than half of the machine's memory is refused, but `--cwtdump` still takes
it.

### The image dump

The `.cwt` file holds three members:

- `scalogram.json`: the image's name, size and format, the conventions, and
  for every scale its wavelength, σ, blob diameter, cycles per pixel, cone
  of influence and energy factor
- `image.npy`: `float32` (height, width), the luminance that was analyzed
- `scalogram.npy`: `float32` (scales, height, width, 3). Every scale is on
  the image's own pixel grid, so `z[:, y, x]` is one pixel's scale profile.
  The last axis holds three raw, linear values: `e`, `o1` and `o2`.

`e` is the image convolved with the scale's Mexican hat: a Laplacian of
Gaussian, scale-normalized as in Lindeberg (1998). It is positive on bright
blobs and lines, negative on dark ones, and crosses zero on edges. `o1` and
`o2` are its Riesz transform along x and y. That is the 2D counterpart of
the Hilbert transform behind a recording's phase. Together the three make
the *monogenic signal* (Felsberg & Sommer 2001), which gives every point an
amplitude, a phase and an orientation:

```python
import io
import json
import tarfile
import numpy as np

with tarfile.open("blobs.cwt", "r:zst") as t:
    meta  = json.load(t.extractfile("scalogram.json"))
    image = np.load(io.BytesIO(t.extractfile("image.npy").read()))      # (256, 384)
    z     = np.load(io.BytesIO(t.extractfile("scalogram.npy").read()))  # (49, 256, 384, 3)

e, o1, o2   = z[..., 0], z[..., 1], z[..., 2]
amplitude   = np.sqrt(e**2 + o1**2 + o2**2)
phase       = np.arctan2(np.hypot(o1, o2), e)   # 0 bright line or blob, π dark, π/2 edge
orientation = np.arctan2(o2, o1)                # from +x (right) toward +y (down)
wavelength  = np.array(meta["wavelengths_px"])  # one per scale, finest first
```

- **Amplitude.** A grating of contrast C at a scale's own wavelength reads
  C, the way a tone reads its own amplitude. A Gaussian blob reads highest
  at the scale whose `sigmas_px` matches its own σ. At that scale it reads
  e/4 ≈ 0.68 of its height. In `samples/blobs.png`, the three blobs of σ 3, 8
  and 20 px peak at exactly those σ, interpolated between scales. Multiply
  by `energy_factors` (one per scale) for a wavelet of unit energy instead.
  There, white noise reads the same at every scale.
- **Phase** runs from 0 to π and tells the kind of feature: 0 on a bright
  line or blob, π on a dark one, π/2 on an edge.
- **Orientation** is the direction across the feature, in radians from +x
  toward +y (clockwise on screen). On an edge it points from the bright
  side to the dark side. Where the amplitude is near zero, it means nothing.

**Edges.** The image is mirrored at its edges (as in scipy.ndimage's
`mode='reflect'`), so no artificial border shows up. But the reflection is
made up. `coi_px` gives, for every scale, how far the reflection reaches.
Values closer than that to an edge are partly made of it: a point just past
the edge would still read over 1% of its peak there. From λ ≈ 6 px up, this
is about 0.94 λ, so at the coarsest scale it covers nearly the whole image.
The finest scales are cut at the limit of the pixel grid and ring, so
their cone is wider: 11 px at λ = 2.1 px. To leave everything inside it out:

```python
H, W   = image.shape
y, x   = np.mgrid[0:H, 0:W] + 0.5                       # pixel centers; edges at 0, W and H
edge   = np.minimum(np.minimum(x, W - x), np.minimum(y, H - y))
inside = edge < np.array(meta["coi_px"])[:, None, None]  # (scales, H, W)
amplitude[inside] = np.nan
```

**Size and time.** A dump takes 12 bytes a pixel per scale. Like a
recording's, it barely compresses (a photo at 384 × 216: 47 MB of numbers,
44 MB as a `.cwt`). Check free disk space before a big photo, or use
`--per-octave 2` for a quarter of the size. Memory stays at about 76 bytes a
pixel, however many scales there are, since they are computed one at a
time:

| Image | Scales | File, before compression | Memory | Time |
|---|---|---|---|---|
| 1024 × 1024 | 65 | 822 MB | 94 MB | 2.5 s |
| 2000 × 2000 | 73 | 3.5 GB | 0.33 GB | 10 s |
| 2003 × 1999 | 73 | 3.5 GB | 0.33 GB | 15 s |
| 3840 × 2160 (8 MP) | 74 | 7.4 GB | 0.67 GB | 24 s |
| 4000 × 3000 (12 MP) | 77 | 11.1 GB | 0.96 GB | 34 s |

Times are with 12 threads on an i7-8700K, writing to `/dev/null`. That
includes the compression, but not the disk. The FFTs run on the image
mirrored to 2W × 2H, which can't be padded to a faster size, so sides with
large prime factors cost more: 2003 × 1999 (both prime) takes 1.5× as long
as 2000 × 2000. Loading a whole `scalogram.npy` as above needs it in memory
twice. For a big dump, unpack it with `tar --zstd -xf` and open it with
`np.load("scalogram.npy", mmap_mode="r")`: then `z[s]` reads one scale.
Arrays past 8 GiB carry a pax size header, which GNU tar and Python's
`tarfile` read.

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

There are synthetic test images as well, made by
`scripts/make_image_samples.py` (numpy only). Their values are given in
linear light and stored sRGB-encoded, so the dump reads them back as given:

| File | Contents |
|---|---|
| `grating16.png` | 256 × 256: vertical stripes 16 px apart, 0.5 ± 0.4. The mirror at the edges continues them exactly, so they read their contrast everywhere |
| `blobs.png` | 384 × 256: bright Gaussian blobs of σ 3, 8 and 20 px on a dark ground |
| `edge.png` | 256 × 128: a vertical step from 0.1 to 0.8 |
| `line30.png` | 256 × 256: a thin bright line at 30° |
| `dirac.png` | 257 × 257: one white pixel in the middle of black. Every scale shows the wavelet itself |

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
is needed), panel layout, colour mapping, and a few smaller helpers. For
images, they cover loading (sRGB decoding, 16-bit PNGs, alpha, BMP and
JPEG), the `.cwt` container (several members, pax headers), and the 2D
transform against closed forms. Gratings read their contrast at any angle,
and blobs their predicted height. Edges read the right phase and direction,
rotating the image rotates the result, and the cone of influence matches
an impulse. The image window is tested the same way as the waveforms, drawn
into memory: its keys, hover, zoom, pan, colours and scale profile.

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

### Cross-validation of the image transform

`scripts/cross_validate_2d.py` checks an image dump against two independent
computations. The first is a float64 numpy implementation of the same
transform, written from the formulas. The second, with `--scipy`, is
scipy's spatial-domain Laplacian of Gaussian, compared with `e` for
σ ≥ 2 px. It needs Python 3.14 or later, whose `tarfile` reads zstd:

```sh
pip install -r scripts/requirements.txt
./build/waveletting --cwtdump samples/blobs.png -o blobs.cwt
python3 scripts/cross_validate_2d.py blobs.cwt --scipy
```

The float32 dumps agree with the float64 reference within 2 × 10⁻⁶ of each
scale's largest amplitude, and with scipy within 6 × 10⁻⁷. That held on the
five sample images, on a photo at 384 × 216 and 1280 × 720, and on a
1009 × 701 crop (both sides prime). The script fails above 10⁻⁵.
`--every N` checks only every Nth scale, for big dumps.

## Project layout

```
src/        the application: wav_main.cpp (UI and main loop) plus headers
            for WAV and image reading, wavelet math (wavelet2d.hpp for
            images), the image window, the .cwt dumps, rendering and layout
tests/      GoogleTest suites
tools/      cwt_dump, a headless CLI used by the cross-validation
scripts/    Python reference implementations, cross-validation and the
            sample-image generator
samples/    synthetic test signals and images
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
under their own licenses: SDL3 and SDL3_image (zlib), PocketFFT
(BSD-3-Clause), oneTBB (Apache-2.0), Zstandard (BSD-3-Clause) and
GoogleTest (BSD-3-Clause).

## AI disclaimer

This project was developed with extensive use of AI tools, notably Claude
Opus 5.5.
