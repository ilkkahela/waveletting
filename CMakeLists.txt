cmake_minimum_required(VERSION 3.25)
project(waveletting CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# No build type set otherwise defaults to unoptimized (-O0): fine for the
# rendering path, but the wavelet-scale recompute (a whole-recording FFT
# convolution, see wavelet.hpp) goes from ~350ms to ~3.5s without
# optimization, which is long enough to feel like a hang when Z/X settle.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Opt-in memory-bug instrumentation: `cmake -DSANITIZE=ON ..` (re-configuring
# an existing build dir the same way works too) then rebuild. Off by default
# -- roughly doubles binary size and meaningfully slows the FFT convolution
# path, not something to pay for on every normal build.
#
# Address + Undefined, not Memory/Thread: MSan needs every dependency
# (including libstdc++ itself) rebuilt with its own instrumentation to avoid
# a flood of false positives from the vendored SDL3/TBB/googletest,
# and this app doesn't have a threading-safety question TSan would answer
# that TBB's own semantics don't already cover. Scoped to waveletting/the test
# binaries only (see enable_sanitizers below), not the vendored FetchContent
# targets: ASan's runtime intercepts malloc/free/operator new/delete
# *globally* once linked into the process, so it still catches heap
# corruption in calls made from instrumented code into uninstrumented
# library code -- just not UB fully internal to that library's own logic,
# which isn't what we're hunting here anyway.
option(SANITIZE "Build waveletting and the test binaries with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
function(enable_sanitizers target)
    # Every first-party target includes headers from src/ -- set here since
    # this helper is already called once for each of them.
    target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/src)
    if(SANITIZE)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

include(FetchContent)

FetchContent_Declare(
    SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG        release-3.2.10
    GIT_SHALLOW    TRUE
)

FetchContent_MakeAvailable(SDL3)

# PocketFFT (BSD-3-Clause, Max-Planck-Society) backs the wavelet convolution
# (see wavelet.hpp) -- the same header-only C++ FFT NumPy/SciPy switched to
# for speed over their previous FFTPACK-derived backend, and meaningfully
# faster in practice than this project's own former backend, KissFFT (see
# wavelet.hpp's own comment on why: KissFFT favors code simplicity/
# portability over raw throughput; PocketFFT doesn't trade that away). No
# GIT_TAG pin at a release here since upstream doesn't tag releases -- this
# pins an exact commit instead, the same reproducibility every other
# FetchContent_Declare below gets from its own GIT_TAG.
#
# Header-only with no CMake build of its own (just pocketfft_hdronly.h, no
# root CMakeLists.txt) -- FetchContent_MakeAvailable still works here since
# it only add_subdirectory()s a populated dependency if it actually finds a
# CMakeLists.txt to do that with; here it just populates the source and
# leaves wiring it up as a library to us, immediately below.
#
# No GIT_SHALLOW here, unlike the tag-pinned dependencies: a shallow clone
# only fetches the branch tip, so checking out a commit hash fails as soon
# as upstream pushes anything past it ("unable to read tree"). The repo is
# a few hundred KB, so a full clone costs nothing.
FetchContent_Declare(
    pocketfft
    GIT_REPOSITORY https://github.com/mreineck/pocketfft.git
    GIT_TAG        c90e55b3d529f8efa40ed01a20de22405f45fc65
)
FetchContent_MakeAvailable(pocketfft)
add_library(pocketfft INTERFACE)
target_include_directories(pocketfft INTERFACE ${pocketfft_SOURCE_DIR})

# TBB (oneTBB) parallelizes the CWT scalogram's rows (each an independent
# full-recording FFT convolution, see wavelet.hpp) across cores instead of
# building them one at a time -- see the "CWT scalogram" section in
# wav_main.cpp, and runPeakAmplitudeSearch in wavelet.hpp for the 'O'
# search's own parallel loops. TBB_TEST/TBB_EXAMPLES trim its own test
# suite and examples out of our build; TBB_STRICT (warnings-as-errors in
# TBB's own sources) is turned off since it isn't this project's code to
# keep warning-clean against whatever compiler version happens to build it.
set(TBB_TEST OFF CACHE BOOL "" FORCE)
set(TBB_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TBB_STRICT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    TBB
    GIT_REPOSITORY https://github.com/oneapi-src/oneTBB.git
    GIT_TAG        v2023.1.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(TBB)

# zstd compresses the .cwt files --cwtdump writes (cwt_file.hpp). Only its
# static library is built: no command-line tool, no tests, no threads, no
# support for reading its pre-1.0 formats.
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_MULTITHREAD_SUPPORT OFF CACHE BOOL "" FORCE)
set(ZSTD_LEGACY_SUPPORT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    zstd
    GIT_REPOSITORY https://github.com/facebook/zstd.git
    GIT_TAG        v1.5.7
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  build/cmake
)
FetchContent_MakeAvailable(zstd)

# SDL3_image decodes the images --cwtdump analyzes (image_reader.hpp). Pinned
# to the newest 3.2.x release, which needs SDL 3.2.6 or later (3.2.10 above).
# Only the formats it decodes with no outside library are built: its default
# stb backend covers PNG and JPEG, and BMP, GIF, QOI, PNM, TGA, SVG and the
# rest are its own code. AVIF, TIFF, WebP and JXL would each need a codec
# library of their own, so they're off. Either backend gives 8 bits per
# channel: stb loads 8-bit, and the libpng path strips 16-bit PNGs.
set(SDLIMAGE_VENDORED OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_BACKEND_STB ON CACHE BOOL "" FORCE)
set(SDLIMAGE_AVIF OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_TIF OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_WEBP OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_JXL OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_SAMPLES OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_TESTS OFF CACHE BOOL "" FORCE)
set(SDLIMAGE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    SDL3_image
    GIT_REPOSITORY https://github.com/libsdl-org/SDL_image.git
    GIT_TAG        release-3.2.6
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(SDL3_image)

add_executable(waveletting
    src/wav_main.cpp
    src/mother_wavelets.cpp
)
target_link_libraries(waveletting PRIVATE SDL3::SDL3 SDL3_image::SDL3_image TBB::tbb pocketfft libzstd_static)
enable_sanitizers(waveletting)

# On Windows, copy the SDL3 and TBB DLLs next to the executable -- PocketFFT
# is header-only, so there's no DLL of its own to copy.
if(WIN32)
    add_custom_command(TARGET waveletting POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:SDL3::SDL3>
            $<TARGET_FILE:SDL3_image::SDL3_image>
            $<TARGET_FILE:TBB::tbb>
            $<TARGET_FILE_DIR:waveletting>
    )
endif()

# ── Tests ────────────────────────────────────────────────────────────────────
# wav_reader.hpp is pure logic with no SDL entanglement. drawWaveform lives in
# waveform_render.hpp (pulled out of wav_main.cpp for this reason) and is
# SDL-rendering code, but it's tested too: SDL's software renderer draws into
# an in-memory surface with no window/display needed, so it's still headless
# and CI-safe. panel_layout.hpp (the GRID-mode panel-stack tiling math) is
# pure logic pulled out the same way, specifically so layout regressions
# (panels gapping/overlapping, mouse hits routing to the wrong panel) get
# caught here instead of only by eyeballing a running window. heat_color.hpp
# (magnitude/phase -> RGB) and settle_timer.hpp/concurrency_limits.hpp (the
# debounce check and TBB parallelism cap) are three more small pieces pulled
# out of wav_main.cpp's main loop the same way, purely so they have somewhere
# testable to live. The rest of wav_main.cpp (input handling, HUD, windowing)
# stays best checked by actually running the app.
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(wav_reader_test tests/wav_reader_test.cpp)
target_link_libraries(wav_reader_test PRIVATE GTest::gtest_main)
enable_sanitizers(wav_reader_test)

add_executable(waveform_render_test tests/waveform_render_test.cpp)
target_link_libraries(waveform_render_test PRIVATE GTest::gtest_main SDL3::SDL3)
enable_sanitizers(waveform_render_test)

add_executable(panel_layout_test tests/panel_layout_test.cpp)
target_link_libraries(panel_layout_test PRIVATE GTest::gtest_main)
enable_sanitizers(panel_layout_test)

# heat_color.hpp (the magnitude/phase -> RGB colorway shared by the scalogram
# and CONVOLUTION BAND panel) is pure logic pulled out of wav_main.cpp
# specifically to be independently testable -- see its own header comment.
add_executable(heat_color_test tests/heat_color_test.cpp)
target_link_libraries(heat_color_test PRIVATE GTest::gtest_main)
enable_sanitizers(heat_color_test)

# settle_timer.hpp/concurrency_limits.hpp: two small pure helpers pulled out
# of wav_main.cpp's main loop (the Z/X + hover debounce check, and the
# TBB parallelism cap) so their edge cases are unit-tested directly instead
# of only ever being exercised by hand while running the app.
add_executable(settle_timer_test tests/settle_timer_test.cpp)
target_link_libraries(settle_timer_test PRIVATE GTest::gtest_main)
enable_sanitizers(settle_timer_test)

add_executable(concurrency_limits_test tests/concurrency_limits_test.cpp)
target_link_libraries(concurrency_limits_test PRIVATE GTest::gtest_main)
enable_sanitizers(concurrency_limits_test)

# ranges.hpp: the app's fixed limits (scalogram frequency range and so on) and
# how the top of the scalogram gives way to a low sample rate.
add_executable(ranges_test tests/ranges_test.cpp)
target_link_libraries(ranges_test PRIVATE GTest::gtest_main)
enable_sanitizers(ranges_test)

# wavelet.hpp is pure logic too (mother-wavelet kernel generation + FFT
# convolution) -- no SDL involved, so it's headless/CI-safe the same way
# wav_reader_test is. mother_wavelets.cpp (the two built-in MotherWavelet
# implementations, see mother_wavelet.hpp) is linked in too, since
# wavelet_test.cpp exercises the family-dispatch tests against them.
add_executable(wavelet_test tests/wavelet_test.cpp src/mother_wavelets.cpp)
target_link_libraries(wavelet_test PRIVATE GTest::gtest_main TBB::tbb pocketfft)
enable_sanitizers(wavelet_test)

# cwtdump.hpp: the headless --cwtdump command (argument parsing, .npy header,
# and the array itself at a small size).
add_executable(cwtdump_test tests/cwtdump_test.cpp src/mother_wavelets.cpp)
target_link_libraries(cwtdump_test PRIVATE GTest::gtest_main TBB::tbb pocketfft libzstd_static)
enable_sanitizers(cwtdump_test)

# The image side of --cwtdump. wavelet2d.hpp (the 2D transform) and
# image_cwtdump.hpp (its metadata and array) are pure logic, tested without
# SDL. image_reader.hpp decodes files through SDL3_image, which needs no
# display either: SDL_Init is never called.
add_executable(wavelet2d_test tests/wavelet2d_test.cpp)
target_link_libraries(wavelet2d_test PRIVATE GTest::gtest_main TBB::tbb pocketfft)
enable_sanitizers(wavelet2d_test)

add_executable(image_cwtdump_test tests/image_cwtdump_test.cpp src/mother_wavelets.cpp)
target_link_libraries(image_cwtdump_test PRIVATE GTest::gtest_main TBB::tbb pocketfft libzstd_static)
enable_sanitizers(image_cwtdump_test)

add_executable(image_reader_test tests/image_reader_test.cpp)
target_link_libraries(image_reader_test PRIVATE GTest::gtest_main SDL3::SDL3 SDL3_image::SDL3_image)
enable_sanitizers(image_reader_test)

# The image window. image_view.hpp (its arithmetic) and image_scale_builder.hpp
# (its background thread) are tested without SDL; image_viewer.hpp draws with
# SDL's software renderer into memory, so it needs no display either.
add_executable(image_view_test tests/image_view_test.cpp)
target_link_libraries(image_view_test PRIVATE GTest::gtest_main TBB::tbb pocketfft)
enable_sanitizers(image_view_test)

add_executable(image_viewer_test tests/image_viewer_test.cpp)
target_link_libraries(image_viewer_test PRIVATE GTest::gtest_main SDL3::SDL3 TBB::tbb pocketfft)
enable_sanitizers(image_viewer_test)

# heatmap_fullscreen_hud_test can't call into wav_main.cpp (it's a
# monolithic main(), not extracted testable functions -- see the comment
# block above), so it reads wav_main.cpp's own source text at runtime and
# checks each passive HUD section for its `heatmapFullscreen` guard instead.
# WAV_MAIN_SOURCE_PATH gives it an absolute path so this works regardless of
# ctest's working directory.
add_executable(heatmap_fullscreen_hud_test tests/heatmap_fullscreen_hud_test.cpp)
target_link_libraries(heatmap_fullscreen_hud_test PRIVATE GTest::gtest_main)
target_compile_definitions(heatmap_fullscreen_hud_test PRIVATE
    WAV_MAIN_SOURCE_PATH="${CMAKE_SOURCE_DIR}/src/wav_main.cpp")
enable_sanitizers(heatmap_fullscreen_hud_test)

# ── Cross-validation tooling ────────────────────────────────────────────────
# cwt_dump is a headless CLI (no SDL, no test framework) that calls the exact
# same wavelet.hpp/mother_wavelets.cpp functions the live scalogram does for
# one (wav, frequency) row and dumps its raw complex coefficients to CSV --
# see tools/cwt_dump.cpp's own header comment. Used by scripts/cross_validate.py
# to check this app's CWT against the pywavelet-based reference scripts
# without needing a window or any UI state.
add_executable(cwt_dump tools/cwt_dump.cpp src/mother_wavelets.cpp)
target_link_libraries(cwt_dump PRIVATE TBB::tbb pocketfft)
enable_sanitizers(cwt_dump)

include(GoogleTest)
gtest_discover_tests(wav_reader_test)
gtest_discover_tests(waveform_render_test)
gtest_discover_tests(panel_layout_test)
gtest_discover_tests(heat_color_test)
gtest_discover_tests(settle_timer_test)
gtest_discover_tests(concurrency_limits_test)
gtest_discover_tests(ranges_test)
gtest_discover_tests(wavelet_test)
gtest_discover_tests(cwtdump_test)
gtest_discover_tests(wavelet2d_test)
gtest_discover_tests(image_cwtdump_test)
gtest_discover_tests(image_reader_test)
gtest_discover_tests(image_view_test)
gtest_discover_tests(image_viewer_test)
gtest_discover_tests(heatmap_fullscreen_hud_test)
