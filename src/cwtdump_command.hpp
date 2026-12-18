#pragma once

// `waveletting --cwtdump in -o out.cwt [options]`: parses the arguments,
// looks at the input's first bytes, and hands a WAV file to cwtdump.hpp and
// anything else, as an image, to image_cwtdump.hpp. This is the one place
// that pulls in SDL3_image (through image_reader.hpp), so the two dumps
// themselves stay testable without it.

#include <cstdio>
#include <stdexcept>

#include "cwtdump.hpp"
#include "image_cwtdump.hpp"
#include "image_reader.hpp"

// Returns the process's exit code.
inline int runCwtDumpCommand(int argc, const char* const* argv) {
    CwtDumpArgs args;
    bool wav = false;
    try {
        args = parseCwtDumpArgs(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n%s", e.what(), cwtDumpUsage(argv[0]).c_str());
        return 2;
    }
    try {
        wav = looksLikeWav(args.in);
    } catch (const std::runtime_error& e) {
        std::fprintf(stderr, "cwtdump: %s\n", e.what());
        return 1;
    }
    try {
        if (wav) checkWavDumpArgs(args);
        else checkImageDumpArgs(args);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n%s", e.what(), cwtDumpUsage(argv[0]).c_str());
        return 2;
    }
    return wav ? runWavCwtDump(args)
               : runImageCwtDump(args, [](const std::string& path) { return img::readImage(path); });
}
