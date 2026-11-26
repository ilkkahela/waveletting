#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wav {

struct WavData {
    uint32_t sampleRate = 0;
    uint16_t numChannels = 0;
    uint16_t bitsPerSample = 0;
    // channels[c][i] = sample i of channel c, normalized to [-1..1]
    std::vector<std::vector<float>> channels;

    size_t frameCount() const { return channels.empty() ? 0 : channels[0].size(); }
    double durationSeconds() const {
        return sampleRate ? (double)frameCount() / (double)sampleRate : 0.0;
    }
};

class WavReader {
public:
    WavData read(const std::string& path) const {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) throw std::runtime_error("cannot open file: " + path);

        char magic[4];
        f.read(magic, 4);
        if (f.gcount() != 4 || std::string(magic, 4) != "RIFF")
            throw std::runtime_error("not a RIFF file: " + path);
        f.ignore(4); // riff size
        f.read(magic, 4);
        if (f.gcount() != 4 || std::string(magic, 4) != "WAVE")
            throw std::runtime_error("not a WAVE file: " + path);

        WavData out;
        uint16_t audioFormat = 0;
        bool haveFmt = false;
        std::vector<uint8_t> raw;

        while (f.good()) {
            char id[4];
            f.read(id, 4);
            if (f.gcount() != 4) break;
            uint32_t sz = readU32(f);
            std::string cid(id, 4);

            if (cid == "fmt ") {
                std::vector<uint8_t> chunk(sz);
                f.read(reinterpret_cast<char*>(chunk.data()), sz);
                if (sz < 16) throw std::runtime_error("fmt chunk too small");
                audioFormat        = le16(&chunk[0]);
                out.numChannels    = le16(&chunk[2]);
                out.sampleRate     = le32(&chunk[4]);
                out.bitsPerSample  = le16(&chunk[14]);
                haveFmt = true;
            } else if (cid == "data") {
                raw.resize(sz);
                f.read(reinterpret_cast<char*>(raw.data()), sz);
            } else {
                f.ignore(sz);
            }
            if (sz % 2 != 0) f.ignore(1); // chunks are word-aligned
        }

        if (!haveFmt) throw std::runtime_error("missing fmt chunk");
        if (out.numChannels == 0) throw std::runtime_error("zero channels");
        if (raw.empty()) throw std::runtime_error("missing data chunk");

        const int bytesPerSample = out.bitsPerSample / 8;
        if (bytesPerSample <= 0) throw std::runtime_error("unsupported bit depth");
        const size_t frameBytes = (size_t)bytesPerSample * out.numChannels;
        const size_t frames = raw.size() / frameBytes;

        out.channels.assign(out.numChannels, std::vector<float>(frames));
        for (size_t i = 0; i < frames; ++i) {
            const uint8_t* base = &raw[i * frameBytes];
            for (uint16_t c = 0; c < out.numChannels; ++c) {
                const uint8_t* p = base + (size_t)c * bytesPerSample;
                out.channels[c][i] = decodeSample(p, out.bitsPerSample, audioFormat);
            }
        }
        return out;
    }

private:
    static uint32_t readU32(std::ifstream& f) {
        uint8_t b[4]{};
        f.read(reinterpret_cast<char*>(b), 4);
        return le32(b);
    }
    static uint16_t le16(const uint8_t* p) {
        return (uint16_t)(p[0] | (p[1] << 8));
    }
    static uint32_t le32(const uint8_t* p) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    // audioFormat: 1 = PCM integer, 3 = IEEE float
    static float decodeSample(const uint8_t* p, uint16_t bits, uint16_t audioFormat) {
        if (audioFormat == 3 && bits == 32) {
            uint32_t u = le32(p);
            float v; std::memcpy(&v, &u, 4);
            return v;
        }
        switch (bits) {
            case 8: {
                // unsigned 8-bit, centered at 128
                return ((float)p[0] - 128.0f) / 128.0f;
            }
            case 16: {
                int16_t v = (int16_t)le16(p);
                return (float)v / 32768.0f;
            }
            case 24: {
                int32_t v = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
                if (v & 0x00800000) v |= (int32_t)0xFF000000; // sign-extend
                return (float)v / 8388608.0f;
            }
            case 32: {
                int32_t v = (int32_t)le32(p);
                return (float)v / 2147483648.0f;
            }
            default:
                return 0.0f;
        }
    }
};

} // namespace wav
