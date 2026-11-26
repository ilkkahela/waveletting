# How waveletting works

This page covers the implementation details behind the
[README](../README.md): what each part of the window shows, how the
waveforms and the scalogram are rendered, and how the heavy computation
stays off the UI thread.

## Window layout

The window is split in half. The left side holds the three waveform panels
(mother wavelet, input, convolution). The right side is the **CWT
scalogram**: a continuous wavelet transform rendered as a time (X) × scale
(Y) heatmap, white where the wavelet resonates strongly with the recording
at that time and scale.

The scalogram has its own independent, fully zoomable and pannable scale
axis, the same way the wavelet panel has its own independent time axis.
Hovering the scalogram draws a crosshair: a horizontal line across the
scalogram at the hovered scale, and a vertical line across the convolution
panel at the corresponding time. The mother wavelet at that exact scale is
overlaid on the wavelet panel in orange, so you can see what is "ringing"
at that point.

## Mother wavelets

Two mother-wavelet families are built in, toggled with Space:

- **Morlet**: a Gaussian-enveloped cosine. `Z`/`X` tune its reference
  frequency.
- **Mexican hat** (Ricker): the negative second derivative of a Gaussian.
  It is a fixed shape with no parameter of its own, so `Z`/`X` do nothing
  while it is active.

`A`/`D` dilate either one: they widen or narrow the envelope *and*
proportionally lower or raise its pitch, which is a true wavelet dilation.
This is the scalogram's Y axis, so `A`/`D` only move where you are on it
and need no recompute.

The families implement the `MotherWavelet` interface in
`src/mother_wavelet.hpp` and register themselves in
`src/mother_wavelets.cpp`. The kernel math itself lives in
`src/wavelet.hpp` as plain, unit-tested free functions.

## Phase colouring

The convolution band and the scalogram are coloured by
*carrier-relative* phase: each row's expected linear carrier-phase ramp is
subtracted before the phase is turned into a hue. When the wavelet matches
a tone the hue holds still, and when it is slightly off the hue drifts at
exactly the frequency difference. `H` switches to raw absolute phase, the
pywavelet/matplotlib convention. [phase.md](phase.md) explains the
difference and cites the literature behind it (Delprat et al. 1992).

## Waveform rendering

- **Zoomed out** (more than ~1 sample per column): a five-layer nested
  envelope per column. The outer layer is the true peak (dim gray), then
  four bands sized from that column's own local statistics
  (root-mean-4th-power, root-mean-cube, RMS, and mean-square as an additive
  "hot" white core). The result is a volumetric, DAW-style loudness
  silhouette that tracks local dynamics. Each column's sample window
  overlaps its neighbours to avoid moiré against periodic content. The
  `1`–`9` keys reshape how a local statistic maps to brightness (a
  gamma-like curve) without changing the colours themselves.
- **Zoomed in** (fewer than ~1 sample per column): consecutive samples are
  connected with antialiased 2px-wide filled segments, so fine detail such
  as a clean sine cycle stays a smooth, stable curve.
- **Antialiasing**: the waveform is drawn into an offscreen texture at
  4×/8×/16× the window resolution and downsampled with linear filtering. A
  cheap low factor is used while panning or zooming; the configured high
  factor kicks in once the view settles and is cached until the view
  changes again. The offscreen texture size is clamped to the GPU's maximum
  texture size.

## CWT scalogram

- 256 scales, each convolved against the *entire* recording and binned down
  to a fixed-resolution (2048-column) heatmap texture. `L` switches the Y
  axis between log(scale) and linear frequency, and `F6`/`F7`/`F8` change
  the row resolution.
- Every row is an independent computation, built in parallel across up to
  10 cores with TBB (`tbb::parallel_for` inside a bounded
  `tbb::task_arena`). The cap bounds peak memory, since each row's
  convolution briefly needs its own working memory, and leaves a core free
  for the render/input thread so the UI stays responsive during a build.
- Kernels are energy-normalized (unit L2 norm) before scoring rather than
  peak-normalized like the display kernel, so a wider scale doesn't win
  just from having more energy in more samples. What lights up is genuine
  resonance with the signal.
- The FFT convolution (PocketFFT, single precision, real input) transforms
  the whole recording once per file load and reuses that spectrum for every
  row and search candidate. For a kernel much shorter than the recording,
  it can instead transform the signal in small overlap-add blocks sized to
  that kernel, whichever is cheaper for that (recording length, kernel
  length) pair.

## Non-blocking recompute

Both the scalogram build and the convolution/wavelet rebuild triggered by
`A`/`D`/`Z`/`X` run on background threads, not the render/event thread.
Panning, zooming, further key presses and the hover crosshair keep working
at full frame rate while either is in flight. A `[recomputing...]` tag and
the scalogram's `building...` label show which one is active.

Each build writes into its own staging buffers and publishes into the live
data the render loop reads via an atomic flag only once it is fully done,
so no partial state is ever visible. A request that lands while a build is
already running is coalesced into a single follow-up for the latest values
rather than queued.

The `O` search is the exception: it is a deliberate, explicit action, so it
runs as a single blocking (but brief, thanks to TBB) call with a
"searching..." banner.

## Cross-validation against pywavelet

`scripts/cross_validate.py` checks this app's CWT math against an
independent pywavelet-based implementation (`scripts/util.py`). It drives
`tools/cwt_dump.cpp`, a headless CLI that calls the same kernel and
convolution functions the live scalogram uses for one (wav, frequency) row
and dumps the raw complex coefficients to CSV, with no SDL or UI involved.

The two implementations deliberately use different kernel normalization and
wavelet construction (see [phase.md](phase.md)), so the harness doesn't
compare raw coefficients. It checks both against something
implementation-independent instead: per Delprat et al. 1992, a CWT row's
carrier-relative phase residual drifts at exactly
`2*pi*(f_signal - f_row)`, regardless of the analysing wavelet's shape or
normalization. The test cases are:

- a pure 80 Hz tone, on and off resonance (`samples/sine80hz_100cycles.wav`)
- known ridge-crossing points on a linear 50→880 Hz chirp
  (`samples/50to880chirp.wav`)
- optionally, a Dirac impulse (`dirac_impulse_192k.wav`), whose residual
  phase should be flat at any row frequency, and two real recordings
  (`seismic.wav`, `saturn.wav`) on which the two implementations are
  checked against each other. These files aren't shipped with the
  repository; each case is skipped unless you place a file with that name
  in `samples/`.
