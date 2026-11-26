#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

// ─── What this test guards against ──────────────────────────────────────────
//
// Tab (heatmapFullscreen in wav_main.cpp's render loop) is documented and
// intended to send the CWT scalogram fullscreen: every other panel, legend,
// and HUD overlay disappears, leaving only the heatmap on screen (see the F1
// help text: "hides the left panel stack and legends, stretches the whole
// scalogram edge-to-edge"). In practice this is enforced by a separate
// `!heatmapFullscreen` guard at each HUD element's own draw call in the
// render loop -- there's no single switch that turns all of them off
// together, no PanelLayout-style class centralizing the decision. That
// makes "forgot the guard on a new/moved HUD element" an easy mistake with
// no compiler or runtime error to catch it: the (since removed) FPS counter,
// the 'O' search-progress/result banner, and the "Press F1 for help" startup hint all
// shipped at one point or another without it, silently drawing HUD chrome
// on top of what was supposed to be a bare heatmap.
//
// wav_main.cpp isn't unit-testable at the render level (see CMakeLists.txt's
// "── Tests ──" comment -- it's a monolithic main() with no extracted
// per-frame render function, unlike drawWaveform/PanelLayout), so this can't
// assert on actual rendered pixels the way waveform_render_test.cpp does.
// Instead it checks the source text directly: for each known passive HUD
// section (identified by its own stable header comment), the code between
// that section's start and the next section's start must reference
// `heatmapFullscreen` -- i.e. the guard has to actually be there, not just
// documented as an intention in a comment far away. Cheap, coarse, and it
// would have failed on any of the three real bugs above.
//
// The "Help screen" (F1) section is deliberately excluded from the
// requirement: it's an explicit, independent user toggle (see its own
// render-loop comment) that's meant to stay reachable in both modes, not a
// passive/automatic overlay -- it only appears here as the trailing
// boundary for the startup-hint section's search window.

namespace {

std::string readWavMainSource() {
    std::ifstream in(WAV_MAIN_SOURCE_PATH);
    if (!in) {
        ADD_FAILURE() << "could not open " << WAV_MAIN_SOURCE_PATH;
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// (name, exact substring marking the start of that HUD section). Order
// matters -- must match the order these sections actually appear in
// wav_main.cpp's render loop, since each section's search window runs from
// its own anchor to the next one in this list.
struct HudAnchor {
    const char* name;
    const char* marker;
};

const HudAnchor kOrderedAnchors[] = {
    {"Background grid",           "// ── Background grid "},
    {"'O' search progress banner","// ── 'O' search progress / result banner "},
    {"Legend / panel labels",     "// Legend / panel labels: native resolution"},
    {"Cursor time readout",       "// ── Cursor time readout "},
    {"Startup hint",               "// ── Startup hint "},
    {"Help screen (boundary only)","// ── Help screen (F1) "},
};
// Number of leading entries in kOrderedAnchors that must themselves contain
// a heatmapFullscreen guard between their marker and the next one's. "Help
// screen" (the last entry) is excluded -- see the file comment above.
constexpr size_t kNumGuardedSections = std::size(kOrderedAnchors) - 1;

} // namespace

TEST(HeatmapFullscreenHud, EveryPassiveOverlaySectionGuardsOnHeatmapFullscreen) {
    std::string src = readWavMainSource();
    ASSERT_FALSE(src.empty());

    // find(marker, searchFrom) only ever returns a position >= searchFrom,
    // so advancing searchFrom to just past each match as we go is what
    // guarantees these anchors are being matched in the same order they're
    // listed in kOrderedAnchors -- a marker that's actually earlier in the
    // file than the previous one would just fail to be found again here
    // (ASSERT_NE below) rather than silently matching out of order.
    std::vector<size_t> pos(std::size(kOrderedAnchors));
    size_t searchFrom = 0;
    for (size_t i = 0; i < std::size(kOrderedAnchors); ++i) {
        pos[i] = src.find(kOrderedAnchors[i].marker, searchFrom);
        ASSERT_NE(pos[i], std::string::npos)
            << "couldn't find the \"" << kOrderedAnchors[i].name
            << "\" section anchor (\"" << kOrderedAnchors[i].marker
            << "\") in wav_main.cpp at or after the previous section -- did "
               "it get renamed, reworded, or reordered? Update "
               "kOrderedAnchors in this test to match.";
        searchFrom = pos[i] + 1;
    }

    for (size_t i = 0; i < kNumGuardedSections; ++i) {
        std::string section = src.substr(pos[i], pos[i + 1] - pos[i]);
        EXPECT_NE(section.find("heatmapFullscreen"), std::string::npos)
            << "\"" << kOrderedAnchors[i].name << "\" section (between its own "
               "anchor and \"" << kOrderedAnchors[i + 1].name << "\") never "
               "mentions heatmapFullscreen -- this HUD element will keep "
               "drawing even when Tab sends the heatmap fullscreen, which is "
               "supposed to hide every panel/legend/HUD overlay and leave "
               "only the scalogram on screen.";
    }
}

// Sanity check that the mechanism these tests reason about actually exists
// at all: if SDLK_TAB's toggle were ever removed, every check above would
// vacuously keep "passing" for the wrong reason (no heatmapFullscreen
// anywhere means every substring search trivially fails loudly instead, but
// this pins the actual toggle site so a rename shows up here specifically).
TEST(HeatmapFullscreenHud, TabTogglesHeatmapFullscreenFlag) {
    std::string src = readWavMainSource();
    ASSERT_FALSE(src.empty());
    EXPECT_NE(src.find("heatmapFullscreen = !heatmapFullscreen;"), std::string::npos)
        << "expected to find SDLK_TAB's toggle of heatmapFullscreen; if it "
           "was renamed, update this test (and kOrderedAnchors' markers, if "
           "affected) to match";
}
