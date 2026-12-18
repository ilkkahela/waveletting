#pragma once

// The image window: what `waveletting photo.png` opens. One scale of the
// monogenic Mexican hat transform at a time, as the main view (the *slice*).
// Beside it: the image itself, panned and zoomed together with the slice; the
// *scale profile* of the hovered pixel, its amplitude at every scale; and a
// readout of the hovered point.
//
// The scales come from an ImageScaleBuilder in the background. Zoomed out,
// the slice shows the builder's pooled overview. Zoomed in further than that
// holds, it shows the scale at full resolution, pooled to about one texel a
// screen pixel, once the builder has it.
//
// The class takes events and draws frames; the window and the loop are
// image_main.hpp's. So tests drive it with SDL's software renderer, no
// display needed (image_viewer_test.cpp).

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "image_pixels.hpp"
#include "image_scale_builder.hpp"
#include "image_view.hpp"
#include "plot_colors.hpp"
#include "ranges.hpp"
#include "ui_style.hpp"
#include "wavelet2d.hpp"

// About how much memory the window needs for a w x h image with `scales`
// scales: the transform's 64 bytes a pixel and its 12-byte output buffer, the
// overview and the detail at their budgets (ranges.hpp), and the textures.
inline double imageViewerBytes(int w, int h, size_t scales) {
    const double px = (double)w * h;
    const double overview = std::min(kImageViewOverviewBytes, px * (double)scales * sizeof(imgview::ScalePoint));
    const double detail = std::max(12.0 * px, kImageViewDetailBytes);
    return 76.0 * px + overview + detail + 12.0 * px;
}

class ImageViewer {
public:
    // The gamma keys' level as the window opens. Brighter than the WAV
    // window's 5 (amplitude cubed), which leaves a photo's slices nearly
    // black: a few highlights set each scale's peak. 7 is amplitude to the
    // power 1.17, close to plain amplitude.
    static constexpr int kDefaultGammaLevel = 7;

    // `image` must hold its colors (readImage(path, true)). `name` labels the
    // image panel.
    ImageViewer(SDL_Renderer* renderer, img::ImageData image, std::string name)
        : r_(renderer), name_(std::move(name)), w_(image.width), h_(image.height),
          luminance_(std::move(image.luminance)),
          wavelengths_(wavelet2d::imageWavelengths(w_, h_, kImageScalesPerOctave)),
          coi_(wavelet2d::coneOfInfluencePixels(wavelengths_)), scale_(imgview::middleScale((int)wavelengths_.size())),
          hx_(w_ / 2), hy_(h_ / 2) {
        formatInfo_ = std::format("{} x {}{}{}", w_, h_, image.format.empty() ? "" : " ", image.format);

        SDL_GetCurrentRenderOutputSize(r_, &outW_, &outH_);
        if (SDL_PropertiesID props = SDL_GetRendererProperties(r_)) {
            const Sint64 v = SDL_GetNumberProperty(props, SDL_PROP_RENDERER_MAX_TEXTURE_SIZE_NUMBER, 0);
            if (v > 0) maxTexSize_ = (int)v;
        }

        // The overview fits the slice panel as it opens, beside the other
        // panels; Tab's bigger slice uses the detail where it needs more.
        const imgview::Layout l = imgview::imageLayout((float)outW_, (float)outH_, false);
        const int pool = imgview::overviewPoolFactor(w_, h_, std::max(1, (int)l.slice.w), std::max(1, (int)l.slice.h),
                                                     wavelengths_.size(), kImageViewOverviewBytes);
        builder_ = std::make_unique<ImageScaleBuilder>(luminance_, w_, h_, wavelengths_, pool, kImageViewDetailBytes);

        makeImageTexture(image.rgba);
        std::vector<uint8_t>().swap(image.rgba);
        overviewTex_ = SDL_CreateTexture(r_, SDL_PIXELFORMAT_RGBA8888, SDL_TEXTUREACCESS_STREAMING,
                                         builder_->overviewWidth(), builder_->overviewHeight());
        overviewPixels_.resize((size_t)builder_->overviewWidth() * builder_->overviewHeight());
    }

    ~ImageViewer() {
        builder_.reset(); // stops the worker before anything it might touch goes
        for (SDL_Texture* t : {imageTex_, overviewTex_, detailTex_})
            if (t) SDL_DestroyTexture(t);
    }

    ImageViewer(const ImageViewer&) = delete;
    ImageViewer& operator=(const ImageViewer&) = delete;

    bool quitRequested() const { return quit_; }

    // Whether something is still on its way from the builder: scales of the
    // overview, or the full-resolution scale a zoomed-in view waits for.
    bool busy() const { return builder_->error().empty() && (!builder_->complete() || detailPending_); }

    // For tests, and for the loop to tell when to redraw.
    int scale() const { return scale_; }
    imgview::ColorMode colorMode() const { return mode_; }
    const imgview::View& view() const { return view_; }
    const ImageScaleBuilder& builder() const { return *builder_; }
    int hoverX() const { return hx_; }
    int hoverY() const { return hy_; }
    bool helpShown() const { return showHelp_; }
    bool sliceOnly() const { return sliceOnly_; }
    int gammaLevel() const { return gammaLevel_; }
    // Whether the slice shows the full-resolution scale (pooled to the
    // screen) rather than the overview.
    bool showingDetail() const { return detailShown_ == scale_; }
    imgview::Layout layout() const { return imgview::imageLayout((float)outW_, (float)outH_, sliceOnly_); }

    void handleEvent(const SDL_Event& ev) {
        switch (ev.type) {
        case SDL_EVENT_KEY_DOWN: key(ev.key.key); break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            if (ev.button.button == SDL_BUTTON_LEFT) press(ev.button.x, ev.button.y);
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (ev.button.button == SDL_BUTTON_LEFT) drag_ = Drag::None;
            break;
        case SDL_EVENT_MOUSE_MOTION: move(ev.motion.x, ev.motion.y, ev.motion.xrel, ev.motion.yrel); break;
        case SDL_EVENT_MOUSE_WHEEL: wheel(ev.wheel.mouse_x, ev.wheel.mouse_y, ev.wheel.y); break;
        default: break;
        }
    }

    void render() {
        SDL_GetCurrentRenderOutputSize(r_, &outW_, &outH_);
        const imgview::Layout l = layout();
        if (needsFit_ && l.slice.w > 0 && l.slice.h > 0) {
            view_ = imgview::fitView(w_, h_, l.slice);
            needsFit_ = false;
        }

        // Zoomed in further than the overview holds, the slice wants the
        // scale at full resolution, pooled at about a texel per screen pixel
        // (coarser only if a texture that size isn't allowed).
        int q = imgview::detailPoolFactor(view_.zoom);
        q = std::max({q, (w_ + maxTexSize_ - 1) / maxTexSize_, (h_ + maxTexSize_ - 1) / maxTexSize_});
        const bool wantDetail = q < builder_->poolFactor();
        builder_->setFocus(scale_, wantDetail);
        updateOverviewTexture();
        updateDetailTexture(q, wantDetail);

        SDL_SetRenderDrawBlendMode(r_, SDL_BLENDMODE_BLEND);
        SDL_SetRenderDrawColor(r_, kBackgroundColor.r, kBackgroundColor.g, kBackgroundColor.b, 255);
        SDL_RenderClear(r_);
        drawSlice(l);
        if (!sliceOnly_) {
            drawImagePanel(l);
            drawProfile(l);
            drawReadout(l);
        }
        if (showHelp_) drawHelp();
    }

private:
    enum class Drag { None, Slice, Image, Profile };

    struct TexKey {
        int scale = -1, factor = 0;
        imgview::ColorMode mode = imgview::ColorMode::Phase;
        int gamma = 0;
        bool operator==(const TexKey&) const = default;
    };

    // ── Input ────────────────────────────────────────────────────────────────

    void key(SDL_Keycode k) {
        const int n = (int)wavelengths_.size();
        switch (k) {
        case SDLK_ESCAPE: quit_ = true; break;
        case SDLK_F1: showHelp_ = !showHelp_; break;
        case SDLK_HOME: needsFit_ = true; break;
        case SDLK_TAB: sliceOnly_ = !sliceOnly_; break;
        case SDLK_G: showCone_ = !showCone_; break;
        case SDLK_C: mode_ = imgview::nextColorMode(mode_); break;
        case SDLK_UP: scale_ = imgview::stepScale(scale_, 1, n); break;
        case SDLK_DOWN: scale_ = imgview::stepScale(scale_, -1, n); break;
        case SDLK_PAGEUP: scale_ = imgview::stepScale(scale_, kImageScalesPerOctave, n); break;
        case SDLK_PAGEDOWN: scale_ = imgview::stepScale(scale_, -kImageScalesPerOctave, n); break;
        case SDLK_1: case SDLK_2: case SDLK_3: case SDLK_4: case SDLK_5:
        case SDLK_6: case SDLK_7: case SDLK_8: case SDLK_9: gammaLevel_ = (int)(k - SDLK_1) + 1; break;
        default: break;
        }
    }

    // The view of a panel: the slice's own, or the image panel's, which
    // shows the same region.
    imgview::View panelView(const imgview::Layout& l, Drag panel) const {
        return panel == Drag::Image ? imgview::sameRegion(view_, l.slice, l.image) : view_;
    }

    void press(float x, float y) {
        const imgview::Layout l = layout();
        if (l.slice.contains(x, y)) drag_ = Drag::Slice;
        else if (l.image.contains(x, y)) drag_ = Drag::Image;
        else if (l.profile.contains(x, y)) {
            drag_ = Drag::Profile;
            scale_ = imgview::scaleAtProfileX(x, (int)wavelengths_.size(), imgview::profilePlot(l.profile));
        }
    }

    void move(float x, float y, float dx, float dy) {
        const imgview::Layout l = layout();
        if (drag_ == Drag::Slice || drag_ == Drag::Image) {
            // The point under the cursor follows it, in whichever panel.
            const double k = panelView(l, drag_).zoom / view_.zoom;
            imgview::panBy(view_, dx / k, dy / k);
            imgview::clampCenter(view_, w_, h_);
        } else if (drag_ == Drag::Profile) {
            scale_ = imgview::scaleAtProfileX(x, (int)wavelengths_.size(), imgview::profilePlot(l.profile));
        }
        for (Drag panel : {Drag::Slice, Drag::Image}) {
            const imgview::Rect rect = panel == Drag::Slice ? l.slice : l.image;
            if (!rect.contains(x, y)) continue;
            const imgview::View v = panelView(l, panel);
            const int ix = (int)std::floor(imgview::toImageX(v, rect, x));
            const int iy = (int)std::floor(imgview::toImageY(v, rect, y));
            if (ix >= 0 && ix < w_ && iy >= 0 && iy < h_) {
                hx_ = ix;
                hy_ = iy;
            }
        }
        const imgview::Rect plot = imgview::profilePlot(l.profile);
        profileHover_ = l.profile.contains(x, y) ? imgview::scaleAtProfileX(x, (int)wavelengths_.size(), plot) : -1;
    }

    void wheel(float x, float y, float amount) {
        // Ctrl: the circle's size, which is the scale. A step per notch; a
        // touchpad's fractions add up to one.
        if (SDL_GetModState() & SDL_KMOD_CTRL) {
            if (wheelRest_ * amount < 0) wheelRest_ = 0;
            wheelRest_ += std::clamp(amount, -100.0f, 100.0f);
            const int steps = (int)wheelRest_;
            wheelRest_ -= (float)steps;
            scale_ = imgview::stepScale(scale_, steps, (int)wavelengths_.size());
            return;
        }
        wheelRest_ = 0;
        const imgview::Layout l = layout();
        const double factor = std::pow(1.15, std::clamp((double)amount, -8.0, 8.0));
        const double fit = imgview::fitZoom(w_, h_, l.slice);
        const double minZoom = std::min(fit, 1.0) * 0.5, maxZoom = std::max(64.0, fit);
        for (Drag panel : {Drag::Slice, Drag::Image}) {
            const imgview::Rect rect = panel == Drag::Slice ? l.slice : l.image;
            if (!rect.contains(x, y)) continue;
            // Zoom the panel under the cursor about the cursor, then carry
            // its center and zoom back to the slice's view.
            imgview::View v = panelView(l, panel);
            const double ratio = v.zoom / view_.zoom;
            imgview::zoomAbout(v, rect, x, y, factor, minZoom * ratio, maxZoom * ratio);
            view_ = {v.cx, v.cy, v.zoom / ratio};
            imgview::clampCenter(view_, w_, h_);
        }
    }

    // ── Textures ─────────────────────────────────────────────────────────────

    // The image's own colors, as stored. Shrunk by a whole factor if the
    // renderer can't hold it whole.
    void makeImageTexture(const std::vector<uint8_t>& rgba) {
        if (rgba.size() != (size_t)w_ * h_ * 4) return;
        imageTexelPx_ = std::max({1, (w_ + maxTexSize_ - 1) / maxTexSize_, (h_ + maxTexSize_ - 1) / maxTexSize_});
        const int f = imageTexelPx_, tw = imgview::pooledSize(w_, f), th = imgview::pooledSize(h_, f);
        std::vector<uint8_t> shrunk;
        const uint8_t* pixels = rgba.data();
        if (f > 1) {
            shrunk.assign((size_t)tw * th * 4, 0);
            for (int ty = 0; ty < th; ++ty)
                for (int tx = 0; tx < tw; ++tx) {
                    unsigned sum[4] = {0, 0, 0, 0}, count = 0;
                    for (int y = ty * f; y < std::min(h_, ty * f + f); ++y)
                        for (int x = tx * f; x < std::min(w_, tx * f + f); ++x, ++count)
                            for (int c = 0; c < 4; ++c) sum[c] += rgba[((size_t)y * w_ + x) * 4 + c];
                    for (int c = 0; c < 4; ++c) shrunk[((size_t)ty * tw + tx) * 4 + c] = (uint8_t)(sum[c] / count);
                }
            pixels = shrunk.data();
        }
        imageTex_ = SDL_CreateTexture(r_, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STATIC, tw, th);
        if (imageTex_) {
            SDL_UpdateTexture(imageTex_, nullptr, pixels, tw * 4);
            SDL_SetTextureBlendMode(imageTex_, SDL_BLENDMODE_NONE); // alpha is ignored, as in the analysis
        }
    }

    void updateOverviewTexture() {
        if (!overviewTex_ || !builder_->ready(scale_)) return;
        const TexKey k{scale_, builder_->poolFactor(), mode_, gammaLevel_};
        if (k == overviewKey_) return;
        imgview::colorPoints(builder_->overview(scale_), builder_->overviewWidth(), builder_->overviewHeight(), mode_,
                             builder_->peak(scale_), gammaLevel_, overviewPixels_.data());
        SDL_UpdateTexture(overviewTex_, nullptr, overviewPixels_.data(), builder_->overviewWidth() * 4);
        overviewKey_ = k;
    }

    void updateDetailTexture(int q, bool wanted) {
        detailShown_ = -1;
        detailPending_ = wanted;
        if (!wanted) return;
        const ImageScaleBuilder::Detail d = builder_->detail(scale_);
        if (!d || !builder_->ready(scale_)) return;
        const TexKey k{scale_, q, mode_, gammaLevel_};
        if (k != detailKey_) {
            const int tw = imgview::pooledSize(w_, q), th = imgview::pooledSize(h_, q);
            if (!detailTex_ || detailTexW_ != tw || detailTexH_ != th) {
                if (detailTex_) SDL_DestroyTexture(detailTex_);
                detailTex_ = SDL_CreateTexture(r_, SDL_PIXELFORMAT_RGBA8888, SDL_TEXTUREACCESS_STREAMING, tw, th);
                detailTexW_ = tw;
                detailTexH_ = th;
            }
            if (!detailTex_) return;
            detailPixels_.resize((size_t)tw * th);
            imgview::poolAndColor(d->data(), w_, h_, q, mode_, builder_->peak(scale_), gammaLevel_,
                                  detailPixels_.data());
            SDL_UpdateTexture(detailTex_, nullptr, detailPixels_.data(), tw * 4);
            detailKey_ = k;
        }
        detailShown_ = scale_;
        detailPending_ = false;
    }

    // ── Drawing ──────────────────────────────────────────────────────────────

    static SDL_FRect frect(imgview::Rect r) { return {r.x, r.y, r.w, r.h}; }

    void text(float x, float y, const std::string& s, SDL_Color c = kTextColor) {
        SDL_SetRenderDrawColor(r_, c.r, c.g, c.b, c.a);
        SDL_SetRenderScale(r_, kUiTextScale, kUiTextScale);
        SDL_RenderDebugText(r_, x / kUiTextScale, y / kUiTextScale, s.c_str());
        SDL_SetRenderScale(r_, 1.0f, 1.0f);
    }
    static float textWidth(size_t chars) { return (float)chars * SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kUiTextScale; }
    // `s` cut to fit `width`, with "..." where it was cut.
    static std::string fit(std::string s, float width) {
        const size_t room = (size_t)std::max(0.0f, width / textWidth(1));
        if (s.size() > room) s = room > 3 ? s.substr(0, room - 3) + "..." : s.substr(0, room);
        return s;
    }

    void panelFrame(imgview::Rect p) {
        const SDL_FRect f = frect(p);
        SDL_SetRenderDrawColor(r_, 60, 60, 90, 255);
        SDL_RenderRect(r_, &f);
    }

    // The screen rectangle of image region [x0, x1) x [y0, y1) in a panel,
    // clipped to it, as an SDL clip rectangle.
    static SDL_Rect clipOf(const imgview::View& v, imgview::Rect p, double x0, double y0, double x1, double y1) {
        const double sx0 = std::max<double>(p.x, imgview::toScreenX(v, p, x0));
        const double sy0 = std::max<double>(p.y, imgview::toScreenY(v, p, y0));
        const double sx1 = std::min<double>(p.x + p.w, imgview::toScreenX(v, p, x1));
        const double sy1 = std::min<double>(p.y + p.h, imgview::toScreenY(v, p, y1));
        const int ix0 = (int)std::lround(sx0), iy0 = (int)std::lround(sy0);
        return {ix0, iy0, std::max(0, (int)std::lround(sx1) - ix0), std::max(0, (int)std::lround(sy1) - iy0)};
    }

    // Draws a texture whose texels each cover texelPx x texelPx image pixels
    // from the image's top-left corner, through view v into panel p.
    void drawTexture(SDL_Texture* tex, int texW, int texH, int texelPx, const imgview::View& v, imgview::Rect p) {
        const double ix0 = std::max(0.0, imgview::toImageX(v, p, p.x));
        const double iy0 = std::max(0.0, imgview::toImageY(v, p, p.y));
        const double ix1 = std::min((double)texW * texelPx, imgview::toImageX(v, p, p.x + p.w));
        const double iy1 = std::min((double)texH * texelPx, imgview::toImageY(v, p, p.y + p.h));
        if (ix1 <= ix0 || iy1 <= iy0) return;
        const SDL_FRect src{(float)(ix0 / texelPx), (float)(iy0 / texelPx), (float)((ix1 - ix0) / texelPx),
                            (float)((iy1 - iy0) / texelPx)};
        const SDL_FRect dst{(float)imgview::toScreenX(v, p, ix0), (float)imgview::toScreenY(v, p, iy0),
                            (float)((ix1 - ix0) * v.zoom), (float)((iy1 - iy0) * v.zoom)};
        // A texel past the image's edge (a partial pooled block) is cut off
        // there.
        const SDL_Rect clip = clipOf(v, p, 0, 0, w_, h_);
        SDL_SetRenderClipRect(r_, &clip);
        SDL_SetTextureScaleMode(tex, v.zoom * texelPx >= 1.0 ? SDL_SCALEMODE_NEAREST : SDL_SCALEMODE_LINEAR);
        SDL_RenderTexture(r_, tex, &src, &dst);
        SDL_SetRenderClipRect(r_, nullptr);
    }

    void circle(double cx, double cy, double radius, SDL_Color c, imgview::Rect clip) {
        if (radius < 2.0) return;
        constexpr int n = 96;
        SDL_FPoint pts[n + 1];
        for (int i = 0; i <= n; ++i) {
            const double a = 2 * std::numbers::pi * i / n;
            pts[i] = {(float)(cx + radius * std::cos(a)), (float)(cy + radius * std::sin(a))};
        }
        const SDL_Rect r{(int)clip.x, (int)clip.y, (int)clip.w, (int)clip.h};
        SDL_SetRenderClipRect(r_, &r);
        SDL_SetRenderDrawColor(r_, c.r, c.g, c.b, c.a);
        SDL_RenderLines(r_, pts, n + 1);
        SDL_SetRenderClipRect(r_, nullptr);
    }

    // The hovered scale's footprint at the hovered pixel: a circle where its
    // wavelet crosses zero, sqrt 2 sigma out, the radius of the blob it
    // matches.
    void footprint(const imgview::View& v, imgview::Rect p) {
        const double radius = std::numbers::sqrt2 * wavelet2d::sigmaOfWavelength(wavelengths_[(size_t)scale_]);
        circle(imgview::toScreenX(v, p, hx_ + 0.5), imgview::toScreenY(v, p, hy_ + 0.5), radius * v.zoom,
               kHoverWaveletColor, p);
    }

    void drawSlice(const imgview::Layout& l) {
        const imgview::Rect p = l.slice;
        const double lambda = wavelengths_[(size_t)scale_];
        const double sigma = wavelet2d::sigmaOfWavelength(lambda);
        std::string label = std::format("SCALE {}/{}  wavelength {:.3g} px  sigma {:.3g} px  colors: {}", scale_ + 1,
                                        wavelengths_.size(), lambda, sigma, imgview::colorModeName(mode_));
        std::string status;
        if (!builder_->error().empty()) status = "stopped: " + builder_->error();
        else if (!builder_->prepared()) status = "preparing...";
        else if (!builder_->complete()) status = std::format("building {}/{}", builder_->readyCount(), wavelengths_.size());
        if (!status.empty()) {
            const float sw = textWidth(status.size());
            text(p.x + p.w - sw - 4, 4, status, SDL_Color{150, 150, 175, 255});
            label = fit(label, p.w - sw - 16);
        } else {
            label = fit(label, p.w - 8);
        }
        text(p.x + 4, 4, label);

        if (builder_->ready(scale_) && overviewKey_.scale == scale_)
            drawTexture(overviewTex_, builder_->overviewWidth(), builder_->overviewHeight(), builder_->poolFactor(),
                        view_, p);
        else
            text(p.x + p.w / 2 - textWidth(22) / 2, p.y + p.h / 2, "computing this scale...");
        if (detailShown_ == scale_ && detailTex_)
            drawTexture(detailTex_, detailTexW_, detailTexH_, detailKey_.factor, view_, p);

        if (showCone_) {
            // Inside this outline, nothing comes from the mirror at the edges.
            const double c = coi_[(size_t)scale_];
            if (2 * c < std::min(w_, h_)) {
                const SDL_FRect f{(float)imgview::toScreenX(view_, p, c), (float)imgview::toScreenY(view_, p, c),
                                  (float)((w_ - 2 * c) * view_.zoom), (float)((h_ - 2 * c) * view_.zoom)};
                const SDL_Rect clip{(int)p.x, (int)p.y, (int)p.w, (int)p.h};
                SDL_SetRenderClipRect(r_, &clip);
                SDL_SetRenderDrawColor(r_, 255, 255, 255, 90);
                SDL_RenderRect(r_, &f);
                SDL_SetRenderClipRect(r_, nullptr);
            }
        }
        footprint(view_, p);
        panelFrame(p);
    }

    void drawImagePanel(const imgview::Layout& l) {
        const imgview::Rect p = l.image;
        if (p.w <= 0 || p.h <= 0) return;
        text(p.x + 4, 4, fit("IMAGE  " + name_ + "  " + formatInfo_, p.w - 8));
        const imgview::View v = imgview::sameRegion(view_, l.slice, p);
        if (imageTex_)
            drawTexture(imageTex_, imgview::pooledSize(w_, imageTexelPx_), imgview::pooledSize(h_, imageTexelPx_),
                        imageTexelPx_, v, p);
        footprint(v, p);
        panelFrame(p);
    }

    // Amplitude against scale at the hovered pixel, from the overview: the
    // loudest point of the pooled block it is in, when the overview pools.
    void drawProfile(const imgview::Layout& l) {
        const imgview::Rect p = l.profile;
        if (p.w <= 0 || p.h <= 0) return;
        const int n = (int)wavelengths_.size(), pool = builder_->poolFactor();
        const imgview::Rect plot = imgview::profilePlot(p);
        const std::string where = std::format("PROFILE  pixel {}, {}", hx_, hy_);
        text(p.x + 4, p.y - imgview::kLabelHeight + 4,
             fit(pool > 1 ? std::format("{}  (pooled {}x{})", where, pool, pool) : where, p.w - 8));

        SDL_SetRenderDrawColor(r_, 16, 16, 26, 255);
        const SDL_FRect bg = frect(p);
        SDL_RenderFillRect(r_, &bg);

        // Wavelength ticks at powers of two.
        float lastLabelEnd = -1e9f;
        for (double lambda = 1; lambda <= wavelengths_.back() * 1.0001; lambda *= 2) {
            if (lambda < wavelengths_.front()) continue;
            const float x = (float)imgview::profileX(imgview::scaleIndexOf(lambda, wavelengths_), n, plot);
            SDL_SetRenderDrawColor(r_, 40, 40, 60, 255);
            SDL_RenderLine(r_, x, plot.y, x, plot.y + plot.h);
            const std::string t = std::format("{:g}", lambda);
            const float tx = x - textWidth(t.size()) / 2;
            if (tx > lastLabelEnd + 8 && tx + textWidth(t.size()) < p.x + p.w) {
                text(tx, plot.y + plot.h + 6, t, SDL_Color{150, 150, 175, 255});
                lastLabelEnd = tx + textWidth(t.size());
            }
        }

        const int bx = hx_ / pool, by = hy_ / pool;
        const size_t at = (size_t)by * builder_->overviewWidth() + bx;
        std::vector<double> amp((size_t)n, -1.0);
        double top = 0.0;
        int peakScale = -1;
        for (int s = 0; s < n; ++s)
            if (const imgview::ScalePoint* o = builder_->overview(s)) {
                amp[(size_t)s] = o[at].amplitude;
                top = std::max(top, amp[(size_t)s]);
                if (peakScale < 0 || amp[(size_t)s] > amp[(size_t)peakScale]) peakScale = s;
            }
        const auto yOf = [&](double a) { return imgview::profileY(a, top, plot); };

        // Amplitude ticks. The axis follows this pixel's own peak, so the
        // labels change from pixel to pixel.
        const double step = imgview::amplitudeTickStep(top, plot, 28.0);
        for (int i = 0; i == 0 || (step > 0 && yOf(i * step) >= plot.y); ++i) {
            const float y = yOf(i * step);
            SDL_SetRenderDrawColor(r_, 40, 40, 60, 255);
            SDL_RenderLine(r_, plot.x, y, plot.x + plot.w, y);
            const std::string t = imgview::amplitudeLabel(i, step);
            if (t.size() <= (size_t)imgview::kAmplitudeLabelChars)
                text(plot.x - 6 - textWidth(t.size()), y - 8, t, SDL_Color{150, 150, 175, 255});
        }

        // The current scale, and the one under the cursor.
        const auto vline = [&](int s, SDL_Color c) {
            const float x = (float)imgview::profileX(s, n, plot);
            SDL_SetRenderDrawColor(r_, c.r, c.g, c.b, c.a);
            SDL_RenderLine(r_, x, plot.y, x, plot.y + plot.h);
        };
        if (profileHover_ >= 0 && profileHover_ != scale_) vline(profileHover_, SDL_Color{120, 120, 150, 255});
        vline(scale_, kCursorColor);

        // Dim where the value is partly made of the mirror at the edges.
        for (int s = 1; s < n; ++s) {
            if (amp[(size_t)s - 1] < 0 || amp[(size_t)s] < 0) continue;
            const bool inside = imgview::insideCone(hx_, hy_, w_, h_, coi_[(size_t)s - 1]) ||
                                imgview::insideCone(hx_, hy_, w_, h_, coi_[(size_t)s]);
            const SDL_Color c = inside ? SDL_Color{110, 95, 70, 255} : kMustardColor;
            SDL_SetRenderDrawColor(r_, c.r, c.g, c.b, c.a);
            const float x0 = (float)imgview::profileX(s - 1, n, plot), x1 = (float)imgview::profileX(s, n, plot);
            SDL_RenderLine(r_, x0, yOf(amp[(size_t)s - 1]), x1, yOf(amp[(size_t)s]));
            SDL_RenderLine(r_, x0, yOf(amp[(size_t)s - 1]) + 1, x1, yOf(amp[(size_t)s]) + 1);
        }
        if (peakScale >= 0) {
            const SDL_FRect dot{(float)imgview::profileX(peakScale, n, plot) - 3, yOf(amp[(size_t)peakScale]) - 3, 7, 7};
            SDL_SetRenderDrawColor(r_, kMustardColor.r, kMustardColor.g, kMustardColor.b, 255);
            SDL_RenderFillRect(r_, &dot);
            text(plot.x + 4, plot.y + 2,
                 fit(std::format("peak {:.3g} at {:.3g} px", amp[(size_t)peakScale], wavelengths_[(size_t)peakScale]),
                     plot.w - 8));
        }
        if (profileHover_ >= 0) {
            const std::string t = std::format("{:.3g} px", wavelengths_[(size_t)profileHover_]);
            const float x = std::clamp((float)imgview::profileX(profileHover_, n, plot) + 6, plot.x,
                                       plot.x + plot.w - textWidth(t.size()));
            text(x, plot.y + 22, t, SDL_Color{180, 180, 205, 255});
        }
        panelFrame(p);
    }

    // The hovered point at the current scale: exact when the scale is kept
    // at full resolution or the overview doesn't pool, otherwise the loudest
    // point of the pooled block.
    void drawReadout(const imgview::Layout& l) {
        const imgview::Rect p = l.readout;
        if (p.w <= 0 || p.h <= 0) return;
        std::vector<std::string> lines;
        const double lambda = wavelengths_[(size_t)scale_];
        lines.push_back(std::format("pixel {}, {}  luminance {:.4f}", hx_, hy_, luminance_[(size_t)hy_ * w_ + hx_]));
        lines.push_back(std::format("wavelength {:.3g} px  sigma {:.3g} px", lambda, wavelet2d::sigmaOfWavelength(lambda)));
        double e = 0, o1 = 0, o2 = 0;
        bool have = false, exact = false;
        if (const ImageScaleBuilder::Detail d = builder_->detail(scale_)) {
            const float* v = d->data() + ((size_t)hy_ * w_ + hx_) * 3;
            e = v[0];
            o1 = v[1];
            o2 = v[2];
            have = exact = true;
        } else if (const imgview::ScalePoint* o = builder_->overview(scale_)) {
            const int pool = builder_->poolFactor();
            imgview::decodePoint(o[(size_t)(hy_ / pool) * builder_->overviewWidth() + hx_ / pool], e, o1, o2);
            have = true;
            exact = pool == 1;
        }
        if (have) {
            const double odd = std::hypot(o1, o2), amp = std::hypot(e, odd), phase = std::atan2(odd, e);
            const double orient = std::atan2(o2, o1) * 180.0 / std::numbers::pi;
            lines.push_back(std::format("amplitude {:.4g}  orientation {:.0f} deg", amp, orient));
            lines.push_back(std::format("phase {:.2f} rad: {}", phase, imgview::phaseKind(phase)));
            lines.push_back(std::format("e {:.3g}  o1 {:.3g}  o2 {:.3g}", e, o1, o2));
            const double c = coi_[(size_t)scale_];
            const bool inside = imgview::insideCone(hx_, hy_, w_, h_, c);
            const int pool = builder_->poolFactor();
            lines.push_back(std::format("{} the cone ({:.0f} px)  {}", inside ? "inside" : "outside", c,
                                        exact ? "exact" : std::format("pooled {}x{}", pool, pool)));
        } else {
            lines.push_back("computing this scale...");
        }
        for (size_t i = 0; i < lines.size(); ++i)
            text(p.x + 6, p.y + 4 + (float)i * imgview::kReadoutLineHeight, fit(lines[i], p.w - 12));
    }

    void drawHelp() {
        struct HelpLine {
            const char* key;
            const char* desc;
        };
        static const HelpLine lines[] = {
            {"F1", "Toggle this help screen"},
            {"Esc", "Quit"},
            {"Home", "Reset the view: the whole image"},
            {"Tab", "Slice fullscreen (hides the image, the profile and the readout)"},
            {"Up / Down", "Next coarser / finer scale"},
            {"PgUp / PgDn", "One octave coarser / finer"},
            {"C", "Colors: phase / orientation / signed e"},
            {"1-9", "Gamma: 1 = peaks only, 7 = default, 9 = lights up the darkest parts"},
            {"G", "Toggle the cone of influence: inside the outline, no mirrored edges"},
            {"", ""},
            {"Drag", "Pan: the slice and the image move together"},
            {"Scroll", "Zoom at the cursor"},
            {"Ctrl+Scroll", "Bigger / smaller circle: coarser / finer scale"},
            {"Hover", "Readout, the scale's size as a circle, and that pixel's profile"},
            {"Profile", "Click or drag to pick a scale"},
            {"", ""},
            {"Slice", "brightness = amplitude, each scale to its own peak"},
            {"  phase", "red = bright line or blob, green = edge, blue = dark line or blob"},
            {"  orient.", "red = brighter to the left, cyan = to the right (edge direction)"},
            {"  signed e", "red = positive (bright), blue = negative (dark)"},
            {"Profile", "amplitude against scale at the hovered pixel; dim = inside the cone"},
            {"  axis", "fits each pixel's own peak: compare the numbers"},
        };
        constexpr int numLines = (int)(sizeof(lines) / sizeof(lines[0]));
        const float ch = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kUiTextScale;
        const float keyColW = 12.0f * ch;
        size_t maxDesc = 20;
        for (const auto& l : lines) maxDesc = std::max(maxDesc, std::string(l.desc).size());
        const float panelW = std::min((float)outW_ - 8, keyColW + (float)maxDesc * ch + 32.0f);
        const float lineH = ch + 6.0f, panelH = lineH * (float)(numLines + 2) + 20.0f;
        const float px = ((float)outW_ - panelW) * 0.5f, py = std::max(4.0f, ((float)outH_ - panelH) * 0.5f);
        SDL_SetRenderDrawColor(r_, 12, 12, 22, 235);
        const SDL_FRect bg{px, py, panelW, panelH};
        SDL_RenderFillRect(r_, &bg);
        SDL_SetRenderDrawColor(r_, 90, 90, 130, 255);
        SDL_RenderRect(r_, &bg);
        text(px + 12, py + 10, "HELP  (F1 to close)");
        for (int i = 0; i < numLines; ++i) {
            if (lines[i].key[0] == '\0') continue;
            const float ly = py + 10.0f + lineH * ((float)i + 1.5f);
            text(px + 16, ly, lines[i].key);
            text(px + 16 + keyColW, ly, fit(lines[i].desc, panelW - keyColW - 24));
        }
    }

    SDL_Renderer* r_;
    std::string name_, formatInfo_;
    int w_, h_;
    std::vector<float> luminance_;
    std::vector<double> wavelengths_, coi_;
    std::unique_ptr<ImageScaleBuilder> builder_;

    int outW_ = 0, outH_ = 0, maxTexSize_ = 4096;
    SDL_Texture* imageTex_ = nullptr;
    int imageTexelPx_ = 1;
    SDL_Texture* overviewTex_ = nullptr;
    std::vector<uint32_t> overviewPixels_;
    TexKey overviewKey_;
    SDL_Texture* detailTex_ = nullptr;
    int detailTexW_ = 0, detailTexH_ = 0, detailShown_ = -1;
    bool detailPending_ = false;
    std::vector<uint32_t> detailPixels_;
    TexKey detailKey_;

    int scale_;
    imgview::ColorMode mode_ = imgview::ColorMode::Phase;
    int gammaLevel_ = kDefaultGammaLevel;
    imgview::View view_;
    bool needsFit_ = true, sliceOnly_ = false, showHelp_ = false, showCone_ = true, quit_ = false;
    int hx_, hy_, profileHover_ = -1;
    float wheelRest_ = 0; // Ctrl+scroll not yet worth a whole scale
    Drag drag_ = Drag::None;
};
