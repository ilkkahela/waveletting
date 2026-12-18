#pragma once

// Builds the image window's scales in the background. One worker thread owns
// the MonogenicTransform and computes one scale at a time at full resolution:
// the scale on screen first, then its neighbors outward.
//
// Every scale is max-pooled into the *overview*, which keeps them all, about
// screen-sized (image_view.hpp's overviewPoolFactor). The slice shows it
// zoomed out, and the scale profile reads it. A few scales are also kept at
// full resolution, the *detail*, for zooming in and for exact readouts: the
// one on screen, and once the overview is complete and the view is zoomed
// in, its two neighbors, so stepping to them is instant.
//
// The main thread says which scale is on screen and whether it needs the
// detail (setFocus); everything else it only reads. An overview scale, once
// ready(), never changes. Detail scales come and go, so detail() hands out
// shared pointers that stay valid however the cache changes.
//
// No SDL: image_view_test.cpp runs it headless.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "concurrency_limits.hpp"
#include "image_view.hpp"
#include "wavelet2d.hpp"

class ImageScaleBuilder {
public:
    using Detail = std::shared_ptr<const std::vector<float>>; // h x w x (e, o1, o2), as computeScale writes it

    // `poolFactor` sets the overview's size (image_view.hpp's
    // overviewPoolFactor). `detailBytes` bounds the full-resolution scales
    // kept, though the one on screen is always kept.
    ImageScaleBuilder(std::vector<float> luminance, int width, int height, std::vector<double> wavelengths,
                      int poolFactor, double detailBytes,
                      int maxThreads = maxParallelConvolutions(std::thread::hardware_concurrency()))
        : w_(width), h_(height), wavelengths_(std::move(wavelengths)), pool_(std::max(1, poolFactor)),
          ow_(imgview::pooledSize(width, pool_)), oh_(imgview::pooledSize(height, pool_)),
          overview_(wavelengths_.size()), peak_(wavelengths_.size(), 0.0f), ready_(wavelengths_.size()),
          focus_(imgview::middleScale((int)wavelengths_.size())), maxThreads_(maxThreads) {
        const double scaleBytes = 12.0 * (double)width * (double)height;
        detailCapacity_ = std::max<size_t>(1, (size_t)(detailBytes / scaleBytes));
        worker_ = std::thread([this, lum = std::move(luminance)]() mutable { run(std::move(lum)); });
    }

    ~ImageScaleBuilder() {
        {
            std::lock_guard lk(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        worker_.join();
    }

    ImageScaleBuilder(const ImageScaleBuilder&) = delete;
    ImageScaleBuilder& operator=(const ImageScaleBuilder&) = delete;

    // The scale on screen, and whether the view needs it at full resolution.
    void setFocus(int scale, bool wantDetail) {
        scale = std::clamp(scale, 0, scales() - 1);
        {
            std::lock_guard lk(mutex_);
            if (scale == focus_ && wantDetail == wantDetail_) return;
            focus_ = scale;
            wantDetail_ = wantDetail;
            touch(scale);
        }
        wake_.notify_all();
    }

    int scales() const { return (int)wavelengths_.size(); }
    int width() const { return w_; }
    int height() const { return h_; }
    int poolFactor() const { return pool_; }
    int overviewWidth() const { return ow_; }
    int overviewHeight() const { return oh_; }
    size_t detailCapacity() const { return detailCapacity_; }
    const std::vector<double>& wavelengths() const { return wavelengths_; }

    // True once the spectrum is computed and scales can follow.
    bool prepared() const { return prepared_.load(std::memory_order_acquire); }
    bool ready(int s) const { return ready_[(size_t)s].load(std::memory_order_acquire); }
    int readyCount() const { return readyCount_.load(std::memory_order_acquire); }
    bool complete() const { return readyCount() == scales(); }

    // The pooled scale, overviewHeight() rows of overviewWidth() points, or
    // null if it isn't ready.
    const imgview::ScalePoint* overview(int s) const { return ready(s) ? overview_[(size_t)s].data() : nullptr; }
    // Its largest amplitude, which pooling keeps: the scale's own peak.
    float peak(int s) const { return ready(s) ? peak_[(size_t)s] : 0.0f; }

    // The full-resolution scale, or null if it isn't kept just now.
    Detail detail(int s) const {
        std::lock_guard lk(mutex_);
        for (const auto& [scale, data] : cache_)
            if (scale == s) return data;
        return nullptr;
    }

    // Bumped whenever something new is ready, so the caller can tell when to
    // redraw.
    uint64_t generation() const { return generation_.load(std::memory_order_acquire); }

    // What stopped the worker (memory, usually), or "" while it is fine.
    std::string error() const {
        std::lock_guard lk(mutex_);
        return error_;
    }

private:
    void run(std::vector<float> luminance) {
        try {
            std::optional<wavelet2d::MonogenicTransform> transform;
            transform.emplace(luminance.data(), w_, h_, maxThreads_);
            std::vector<float>().swap(luminance);
            prepared_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_acq_rel);

            std::shared_ptr<std::vector<float>> buffer;
            for (;;) {
                int s = 0;
                bool keep = false;
                {
                    std::unique_lock lk(mutex_);
                    wake_.wait(lk, [&] { return stop_ || nextJob(s, keep); });
                    if (stop_) return;
                }
                if (!buffer) buffer = std::make_shared<std::vector<float>>((size_t)w_ * h_ * 3);
                transform->computeScale(wavelengths_[(size_t)s], buffer->data());
                if (!ready_[(size_t)s].load(std::memory_order_relaxed)) {
                    std::vector<imgview::ScalePoint> pooled((size_t)ow_ * oh_);
                    peak_[(size_t)s] = imgview::poolScale(buffer->data(), w_, h_, pool_, pooled.data());
                    overview_[(size_t)s] = std::move(pooled);
                    ready_[(size_t)s].store(true, std::memory_order_release);
                    readyCount_.fetch_add(1, std::memory_order_acq_rel);
                }
                if (keep) {
                    std::lock_guard lk(mutex_);
                    keepDetail(s, std::move(buffer));
                }
                generation_.fetch_add(1, std::memory_order_acq_rel);
            }
        } catch (const std::exception& e) {
            std::lock_guard lk(mutex_);
            error_ = e.what();
            generation_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    bool cached(int s) const {
        for (const auto& entry : cache_)
            if (entry.first == s) return true;
        return false;
    }

    // Under the lock: the next scale to compute, and whether to keep it at
    // full resolution. The scale on screen first (kept: zooming in on it is
    // likely), then every other overview scale nearest first, then, zoomed
    // in, the neighbors' detail.
    bool nextJob(int& s, bool& keep) {
        const int n = scales();
        if ((wantDetail_ && !cached(focus_)) || !ready(focus_)) {
            s = focus_;
            keep = true;
            return true;
        }
        for (int d = 1; d < n; ++d)
            for (int c : {focus_ + d, focus_ - d})
                if (c >= 0 && c < n && !ready(c)) {
                    s = c;
                    keep = false;
                    return true;
                }
        if (wantDetail_ && detailCapacity_ >= 3)
            for (int c : {focus_ + 1, focus_ - 1})
                if (c >= 0 && c < n && !cached(c)) {
                    s = c;
                    keep = true;
                    return true;
                }
        return false;
    }

    // Under the lock: most recently used first.
    void touch(int s) {
        auto it = std::find_if(cache_.begin(), cache_.end(), [&](const auto& e) { return e.first == s; });
        if (it != cache_.end()) std::rotate(cache_.begin(), it, it + 1);
    }

    // Under the lock: keeps a full-resolution scale, dropping the least
    // recently used ones past the capacity, never the one on screen.
    void keepDetail(int s, std::shared_ptr<std::vector<float>> data) {
        std::erase_if(cache_, [&](const auto& e) { return e.first == s; });
        cache_.insert(cache_.begin(), {s, std::move(data)});
        for (size_t i = cache_.size(); i-- > 0 && cache_.size() > detailCapacity_;)
            if (cache_[i].first != focus_) cache_.erase(cache_.begin() + (std::ptrdiff_t)i);
    }

    const int w_, h_;
    const std::vector<double> wavelengths_;
    const int pool_, ow_, oh_;
    std::vector<std::vector<imgview::ScalePoint>> overview_; // written once per scale by the worker, then read-only
    std::vector<float> peak_;
    std::vector<std::atomic<bool>> ready_;
    std::atomic<int> readyCount_{0};
    std::atomic<bool> prepared_{false};
    std::atomic<uint64_t> generation_{0};

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::vector<std::pair<int, Detail>> cache_; // guarded by mutex_
    size_t detailCapacity_ = 1;
    int focus_;
    bool wantDetail_ = false;
    bool stop_ = false;
    std::string error_;
    const int maxThreads_;
    std::thread worker_; // last: starts once everything above exists
};
