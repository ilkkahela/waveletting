#pragma once

// `waveletting photo.png`: an image opens in the image window, as a WAV file
// opens in the WAV window. wav_main.cpp's main() hands over anything that
// isn't a WAV file.
// The window and its loop are here; what it shows is image_viewer.hpp's.

#include <SDL3/SDL.h>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "cwtdump.hpp"
#include "image_reader.hpp"
#include "image_viewer.hpp"
#include "ranges.hpp"
#include "wavelet2d.hpp"

inline int runImageViewer(const std::string& path) {
    img::ImageData image;
    std::vector<double> wavelengths;
    try {
        image = img::readImage(path, /*keepRgba=*/true);
        wavelengths = wavelet2d::imageWavelengths(image.width, image.height, kImageScalesPerOctave);
    } catch (const std::exception& e) {
        SDL_Log("%s", e.what());
        return 1;
    }

    // Refuse what would crowd the machine, before allocating any of it.
    const double need = imageViewerBytes(image.width, image.height, wavelengths.size());
    const double ram = (double)SDL_GetSystemRAM() * 1048576.0;
    const std::string name = std::filesystem::path(path).filename().string();
    if (ram > 0 && need > kImageViewMaxRamFraction * ram) {
        SDL_Log("%s is %d x %d: viewing it would take about %s of memory, more than %.0f%% of this machine's %s. "
                "Scale it down first; --cwtdump still takes it, at 76 bytes a pixel.",
                name.c_str(), image.width, image.height, byteSizeText(need).c_str(), 100 * kImageViewMaxRamFraction,
                byteSizeText(ram).c_str());
        return 1;
    }
    std::fprintf(stderr, "%s: %d x %d, %zu scales from %.3g to %.4g px; about %s of memory.\n", name.c_str(),
                 image.width, image.height, wavelengths.size(), wavelengths.front(), wavelengths.back(),
                 byteSizeText(need).c_str());

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init: %s", SDL_GetError());
        return 1;
    }
    const std::string title = "waveletting  |  " + name + "  |  F1: help";
    SDL_Window* window = SDL_CreateWindow(title.c_str(), 1280, 800, SDL_WINDOW_RESIZABLE | SDL_WINDOW_FULLSCREEN);
    SDL_Renderer* renderer = window ? SDL_CreateRenderer(window, nullptr) : nullptr;
    if (!renderer) {
        SDL_Log("cannot open a window: %s", SDL_GetError());
        if (window) SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    if (!SDL_SetRenderVSync(renderer, -1)) SDL_SetRenderVSync(renderer, 1);

    int status = 0;
    try {
        ImageViewer viewer(renderer, std::move(image), name);
        bool running = true;
        while (running) {
            SDL_Event ev;
            // Idle, wait for something to happen rather than redraw the same
            // frame at the display's rate; while scales are still landing,
            // look every 50 ms.
            if (SDL_WaitEventTimeout(&ev, viewer.busy() ? 50 : 500)) {
                do {
                    if (ev.type == SDL_EVENT_QUIT) running = false;
                    viewer.handleEvent(ev);
                } while (SDL_PollEvent(&ev));
            }
            if (viewer.quitRequested()) running = false;
            viewer.render();
            SDL_RenderPresent(renderer);
        }
    } catch (const std::exception& e) {
        SDL_Log("%s", e.what());
        status = 1;
    }
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return status;
}
