// The image window (image_viewer.hpp), drawn by SDL's software renderer into
// memory: no display needed. Events are built by hand and handed to the
// viewer, as image_main.hpp's loop does with SDL's.

#include <gtest/gtest.h>

#include <SDL3/SDL.h>

#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

#include "image_viewer.hpp"

namespace {

struct Headless {
    SDL_Surface* surface = nullptr;
    SDL_Renderer* renderer = nullptr;
    Headless(int w, int h) {
        surface = SDL_CreateSurface(w, h, SDL_PIXELFORMAT_RGBA32);
        renderer = surface ? SDL_CreateSoftwareRenderer(surface) : nullptr;
    }
    ~Headless() {
        if (renderer) SDL_DestroyRenderer(renderer);
        if (surface) SDL_DestroySurface(surface);
    }
    struct Px {
        int r, g, b;
    };
    Px at(int x, int y) {
        SDL_FlushRenderer(renderer);
        const uint8_t* p = static_cast<const uint8_t*>(surface->pixels) + (size_t)y * surface->pitch + (size_t)x * 4;
        return {p[0], p[1], p[2]};
    }
};

// Linear-light values to an ImageData with matching sRGB colors.
img::ImageData imageOf(int w, int h, const std::vector<float>& linear) {
    img::ImageData im;
    im.width = w;
    im.height = h;
    im.luminance = linear;
    im.format = "PNG";
    im.rgba.resize((size_t)w * h * 4);
    for (size_t i = 0; i < linear.size(); ++i) {
        const double c = linear[i] <= 0.0031308 ? 12.92 * linear[i] : 1.055 * std::pow(linear[i], 1 / 2.4) - 0.055;
        const auto v = (uint8_t)std::lround(std::clamp(c, 0.0, 1.0) * 255);
        im.rgba[i * 4] = im.rgba[i * 4 + 1] = im.rgba[i * 4 + 2] = v;
        im.rgba[i * 4 + 3] = 255;
    }
    return im;
}

// A bright (or dark) Gaussian blob of sigma sb at the center of a 200 x 160 field.
img::ImageData blob(double sb, bool bright = true) {
    const int w = 200, h = 160;
    std::vector<float> v((size_t)w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const double r2 = (x - 99.5) * (x - 99.5) + (y - 79.5) * (y - 79.5);
            const double g = 0.8 * std::exp(-r2 / (2 * sb * sb));
            v[(size_t)y * w + x] = (float)(bright ? 0.1 + g : 0.9 - g);
        }
    return imageOf(w, h, v);
}

void waitBuilt(const ImageViewer& v) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!v.builder().complete() && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    ASSERT_TRUE(v.builder().complete());
}

SDL_Event keyEvent(SDL_Keycode k) {
    SDL_Event e{};
    e.type = SDL_EVENT_KEY_DOWN;
    e.key.key = k;
    return e;
}
SDL_Event motion(float x, float y, float dx = 0, float dy = 0) {
    SDL_Event e{};
    e.type = SDL_EVENT_MOUSE_MOTION;
    e.motion.x = x;
    e.motion.y = y;
    e.motion.xrel = dx;
    e.motion.yrel = dy;
    return e;
}
SDL_Event button(bool down, float x, float y) {
    SDL_Event e{};
    e.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
    e.button.button = SDL_BUTTON_LEFT;
    e.button.x = x;
    e.button.y = y;
    return e;
}
SDL_Event wheel(float x, float y, float amount) {
    SDL_Event e{};
    e.type = SDL_EVENT_MOUSE_WHEEL;
    e.wheel.mouse_x = x;
    e.wheel.mouse_y = y;
    e.wheel.y = amount;
    return e;
}

// The screen point of image point (ix, iy) in the slice.
std::pair<float, float> onSlice(const ImageViewer& v, double ix, double iy) {
    const imgview::Rect p = v.layout().slice;
    return {(float)imgview::toScreenX(v.view(), p, ix), (float)imgview::toScreenY(v.view(), p, iy)};
}

int scaleNearestSigma(const ImageViewer& v, double sigma) {
    const auto& wl = v.builder().wavelengths();
    int best = 0;
    for (int s = 0; s < (int)wl.size(); ++s)
        if (std::fabs(std::log(wavelet2d::sigmaOfWavelength(wl[s]) / sigma)) <
            std::fabs(std::log(wavelet2d::sigmaOfWavelength(wl[best]) / sigma)))
            best = s;
    return best;
}

} // namespace

TEST(ImageViewer, OpensOnTheMiddleScaleWithTheWholeImageInView) {
    Headless hl(1000, 640);
    ASSERT_NE(hl.renderer, nullptr);
    ImageViewer v(hl.renderer, blob(6), "blob.png");
    EXPECT_EQ(v.scale(), imgview::middleScale(v.builder().scales()));
    v.render();
    const imgview::Rect p = v.layout().slice;
    EXPECT_NEAR(imgview::toScreenX(v.view(), p, 0), p.x + p.w / 2 - 100 * v.view().zoom, 1e-6);
    EXPECT_LE(200 * v.view().zoom, p.w);
    EXPECT_LE(160 * v.view().zoom, p.h);
    EXPECT_EQ(v.builder().poolFactor(), 1); // a small image fits the panel whole
}

TEST(ImageViewer, KeysStepScalesAndSwitchModes) {
    Headless hl(1000, 640);
    ImageViewer v(hl.renderer, blob(6), "blob.png");
    const int n = v.builder().scales(), mid = v.scale();
    v.handleEvent(keyEvent(SDLK_UP));
    EXPECT_EQ(v.scale(), mid + 1);
    v.handleEvent(keyEvent(SDLK_DOWN));
    v.handleEvent(keyEvent(SDLK_DOWN));
    EXPECT_EQ(v.scale(), mid - 1);
    v.handleEvent(keyEvent(SDLK_PAGEUP));
    EXPECT_EQ(v.scale(), std::min(n - 1, mid - 1 + kImageScalesPerOctave));
    for (int i = 0; i < 20; ++i) v.handleEvent(keyEvent(SDLK_PAGEDOWN));
    EXPECT_EQ(v.scale(), 0);

    v.handleEvent(keyEvent(SDLK_C));
    EXPECT_EQ(v.colorMode(), imgview::ColorMode::Orientation);
    v.handleEvent(keyEvent(SDLK_C));
    EXPECT_EQ(v.colorMode(), imgview::ColorMode::Even);
    v.handleEvent(keyEvent(SDLK_8));
    EXPECT_EQ(v.gammaLevel(), 8);
    v.handleEvent(keyEvent(SDLK_F1));
    EXPECT_TRUE(v.helpShown());
    v.handleEvent(keyEvent(SDLK_TAB));
    EXPECT_TRUE(v.sliceOnly());
    EXPECT_FALSE(v.quitRequested());
    v.handleEvent(keyEvent(SDLK_ESCAPE));
    EXPECT_TRUE(v.quitRequested());
}

TEST(ImageViewer, HoverPicksThePixelUnderTheCursorInEitherPanel) {
    Headless hl(1000, 640);
    ImageViewer v(hl.renderer, blob(6), "blob.png");
    v.render();
    auto [sx, sy] = onSlice(v, 31.5, 120.5);
    v.handleEvent(motion(sx, sy));
    EXPECT_EQ(v.hoverX(), 31);
    EXPECT_EQ(v.hoverY(), 120);

    const imgview::Layout l = v.layout();
    const imgview::View iv = imgview::sameRegion(v.view(), l.slice, l.image);
    v.handleEvent(motion((float)imgview::toScreenX(iv, l.image, 150.5), (float)imgview::toScreenY(iv, l.image, 20.5)));
    EXPECT_EQ(v.hoverX(), 150);
    EXPECT_EQ(v.hoverY(), 20);
}

TEST(ImageViewer, ScrollZoomsAboutTheCursorAndDragPans) {
    Headless hl(1000, 640);
    ImageViewer v(hl.renderer, blob(6), "blob.png");
    v.render();
    const imgview::Rect p = v.layout().slice;
    const float sx = p.x + 100, sy = p.y + 150;
    const double ix = imgview::toImageX(v.view(), p, sx), iy = imgview::toImageY(v.view(), p, sy);
    const double z0 = v.view().zoom;
    v.handleEvent(wheel(sx, sy, 3));
    EXPECT_GT(v.view().zoom, z0 * 1.4);
    EXPECT_NEAR(imgview::toImageX(v.view(), p, sx), ix, 1e-6);
    EXPECT_NEAR(imgview::toImageY(v.view(), p, sy), iy, 1e-6);

    v.handleEvent(button(true, sx, sy));
    v.handleEvent(motion(sx + 40, sy - 25, 40, -25));
    v.handleEvent(button(false, sx + 40, sy - 25));
    EXPECT_NEAR(imgview::toImageX(v.view(), p, sx + 40), ix, 1e-6);
    EXPECT_NEAR(imgview::toImageY(v.view(), p, sy - 25), iy, 1e-6);

    v.handleEvent(keyEvent(SDLK_HOME));
    v.render();
    EXPECT_DOUBLE_EQ(v.view().zoom, z0);
}

TEST(ImageViewer, CtrlScrollChangesTheCirclesSizeInsteadOfZooming) {
    Headless hl(1000, 640);
    ImageViewer v(hl.renderer, blob(6), "blob.png");
    v.render();
    const imgview::Rect p = v.layout().slice;
    const float sx = p.x + 100, sy = p.y + 150;
    const double z0 = v.view().zoom;
    const int mid = v.scale();
    const SDL_Keymod before = SDL_GetModState();
    SDL_SetModState(SDL_KMOD_LCTRL);
    v.handleEvent(wheel(sx, sy, 1));
    EXPECT_EQ(v.scale(), mid + 1); // coarser: a bigger circle
    v.handleEvent(wheel(sx, sy, -3));
    EXPECT_EQ(v.scale(), mid - 2);
    // A touchpad's fractions add up, and turning back starts afresh.
    for (int i = 0; i < 4; ++i) v.handleEvent(wheel(sx, sy, 0.25f));
    EXPECT_EQ(v.scale(), mid - 1);
    v.handleEvent(wheel(sx, sy, 0.75f));
    v.handleEvent(wheel(sx, sy, -0.5f));
    v.handleEvent(wheel(sx, sy, -0.5f));
    EXPECT_EQ(v.scale(), mid - 2);
    v.handleEvent(wheel(sx, sy, 1000));
    EXPECT_EQ(v.scale(), v.builder().scales() - 1);
    EXPECT_DOUBLE_EQ(v.view().zoom, z0);
    SDL_SetModState(before);
    v.handleEvent(wheel(sx, sy, 1));
    EXPECT_EQ(v.scale(), v.builder().scales() - 1);
    EXPECT_GT(v.view().zoom, z0);
}

TEST(ImageViewer, ClickingTheProfilePicksThatScale) {
    Headless hl(1000, 640);
    ImageViewer v(hl.renderer, blob(6), "blob.png");
    v.render();
    const imgview::Rect plot = imgview::profilePlot(v.layout().profile);
    const int n = v.builder().scales();
    const float x = (float)imgview::profileX(5, n, plot), y = plot.y + plot.h / 2;
    v.handleEvent(button(true, x, y));
    EXPECT_EQ(v.scale(), 5);
    v.handleEvent(motion((float)imgview::profileX(9, n, plot), y, 1, 0));
    EXPECT_EQ(v.scale(), 9);
    v.handleEvent(button(false, x, y));
    v.handleEvent(motion((float)imgview::profileX(2, n, plot), y, 1, 0));
    EXPECT_EQ(v.scale(), 9);
}

TEST(ImageViewer, ABrightBlobIsRedAtItsOwnScaleAndADarkOneBlue) {
    for (bool bright : {true, false}) {
        Headless hl(1000, 640);
        ImageViewer v(hl.renderer, blob(6, bright), "blob.png");
        waitBuilt(v);
        const int s = scaleNearestSigma(v, 6);
        while (v.scale() < s) v.handleEvent(keyEvent(SDLK_UP));
        while (v.scale() > s) v.handleEvent(keyEvent(SDLK_DOWN));
        for (imgview::ColorMode m : {imgview::ColorMode::Phase, imgview::ColorMode::Even}) {
            while (v.colorMode() != m) v.handleEvent(keyEvent(SDLK_C));
            v.render();
            // The blob's center pixel, away from the hover circle drawn there.
            auto [cx, cy] = onSlice(v, 100, 80);
            const Headless::Px c = hl.at((int)cx, (int)cy);
            if (bright) EXPECT_TRUE(c.r > c.g + 40 && c.r > c.b + 40) << c.r << " " << c.g << " " << c.b;
            else EXPECT_TRUE(c.b > c.g + 40 && c.b > c.r + 40) << c.r << " " << c.g << " " << c.b;
            // Far from the blob, almost nothing.
            auto [fx, fy] = onSlice(v, 20, 20);
            const Headless::Px f = hl.at((int)fx, (int)fy);
            EXPECT_LT(std::max({f.r, f.g, f.b}), 60);
        }
    }
}

TEST(ImageViewer, TheProfilePeaksAtTheBlobsSize) {
    Headless hl(1000, 640);
    ImageViewer v(hl.renderer, blob(8), "blob.png");
    waitBuilt(v);
    // The profile reads the overview: at a pool factor of 1, the pixel itself.
    ASSERT_EQ(v.builder().poolFactor(), 1);
    int best = 0;
    float top = 0;
    for (int s = 0; s < v.builder().scales(); ++s) {
        const float a = v.builder().overview(s)[80 * 200 + 100].amplitude;
        if (a > top) {
            top = a;
            best = s;
        }
    }
    EXPECT_EQ(best, scaleNearestSigma(v, 8));
    EXPECT_NEAR(top, 0.8 * std::exp(1.0) / 4, 0.02); // e/4 of the height, as the README says
}

TEST(ImageViewer, ZoomedInPastTheOverviewItShowsTheFullResolutionScale) {
    // A small window makes the overview pool, so zooming in needs the detail.
    Headless hl(640, 400);
    const int w = 900, h = 700;
    std::vector<float> lum((size_t)w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) lum[(size_t)y * w + x] = (float)(0.5 + 0.4 * std::cos(2 * std::numbers::pi * x / 9.0));
    ImageViewer v(hl.renderer, imageOf(w, h, lum), "grating.png");
    waitBuilt(v);
    ASSERT_GT(v.builder().poolFactor(), 1);
    v.render();
    EXPECT_FALSE(v.showingDetail());
    const imgview::Rect p = v.layout().slice;
    for (int i = 0; i < 12; ++i) v.handleEvent(wheel(p.x + p.w / 2, p.y + p.h / 2, 2));
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    do {
        v.render();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (!v.showingDetail() && std::chrono::steady_clock::now() < end);
    EXPECT_TRUE(v.showingDetail());
    EXPECT_FALSE(v.busy());
}

TEST(ImageViewer, MemoryEstimateCoversTheTransformAndBudgets) {
    // 12 MP: the transform and its buffer, the overview and the detail at
    // their budgets, the textures.
    const double b = imageViewerBytes(4000, 3000, 77);
    EXPECT_GT(b, 76.0 * 12e6);
    EXPECT_LT(b, 2.5e9);
    EXPECT_GT(imageViewerBytes(256, 256, 49), kImageViewDetailBytes);
}
