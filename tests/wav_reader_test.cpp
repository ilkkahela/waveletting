#include <gtest/gtest.h>

#include "wav_reader.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

void push16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back((uint8_t)(x & 0xFF));
    v.push_back((uint8_t)((x >> 8) & 0xFF));
}
void push32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)(x & 0xFF));
    v.push_back((uint8_t)((x >> 8) & 0xFF));
    v.push_back((uint8_t)((x >> 16) & 0xFF));
    v.push_back((uint8_t)((x >> 24) & 0xFF));
}

// Builds a minimal, valid RIFF/WAVE byte stream: optional extra chunks first,
// then fmt, then data. audioFormat: 1 = PCM, 3 = IEEE float.
std::vector<uint8_t> buildWav(uint16_t audioFormat, uint16_t numChannels, uint32_t sampleRate,
                               uint16_t bitsPerSample, const std::vector<uint8_t>& dataBytes,
                               const std::vector<std::pair<std::string, std::vector<uint8_t>>>& extraChunks = {}) {
    std::vector<uint8_t> fmt;
    push16(fmt, audioFormat);
    push16(fmt, numChannels);
    push32(fmt, sampleRate);
    uint32_t byteRate = sampleRate * numChannels * (bitsPerSample / 8);
    push32(fmt, byteRate);
    push16(fmt, (uint16_t)(numChannels * (bitsPerSample / 8)));
    push16(fmt, bitsPerSample);

    std::vector<uint8_t> body;
    for (const auto& [id, chunkBytes] : extraChunks) {
        body.insert(body.end(), id.begin(), id.end());
        push32(body, (uint32_t)chunkBytes.size());
        body.insert(body.end(), chunkBytes.begin(), chunkBytes.end());
        if (chunkBytes.size() % 2) body.push_back(0);
    }
    body.insert(body.end(), {'f', 'm', 't', ' '});
    push32(body, (uint32_t)fmt.size());
    body.insert(body.end(), fmt.begin(), fmt.end());
    if (fmt.size() % 2) body.push_back(0);

    body.insert(body.end(), {'d', 'a', 't', 'a'});
    push32(body, (uint32_t)dataBytes.size());
    body.insert(body.end(), dataBytes.begin(), dataBytes.end());
    if (dataBytes.size() % 2) body.push_back(0);

    std::vector<uint8_t> out;
    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    push32(out, (uint32_t)(4 + body.size()));
    out.insert(out.end(), {'W', 'A', 'V', 'E'});
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

std::string writeTempFile(const std::vector<uint8_t>& bytes, const std::string& suffix) {
    auto path = std::filesystem::temp_directory_path() / ("waveletting_wavtest_" + suffix + ".wav");
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
    f.close();
    return path.string();
}

} // namespace

TEST(WavReader, Mono16Basic) {
    std::vector<uint8_t> data;
    for (int16_t v : {(int16_t)0, (int16_t)32767, (int16_t)-32768, (int16_t)-16384, (int16_t)16384})
        push16(data, (uint16_t)v);
    auto path = writeTempFile(buildWav(1, 1, 44100, 16, data), "mono16");

    wav::WavReader reader;
    wav::WavData wd = reader.read(path);
    std::filesystem::remove(path);

    EXPECT_EQ(wd.sampleRate, 44100u);
    EXPECT_EQ(wd.numChannels, 1u);
    EXPECT_EQ(wd.bitsPerSample, 16u);
    ASSERT_EQ(wd.frameCount(), 5u);
    EXPECT_NEAR(wd.channels[0][0], 0.0f, 1e-6f);
    EXPECT_NEAR(wd.channels[0][1], 32767.0f / 32768.0f, 1e-6f);
    EXPECT_NEAR(wd.channels[0][2], -1.0f, 1e-6f);
    EXPECT_NEAR(wd.channels[0][3], -0.5f, 1e-6f);
    EXPECT_NEAR(wd.channels[0][4], 0.5f, 1e-6f);
}

TEST(WavReader, StereoDeinterleaving) {
    std::vector<uint8_t> data;
    for (int i = 0; i < 4; ++i) {
        push16(data, (uint16_t)(int16_t)(i * 1000));
        push16(data, (uint16_t)(int16_t)(-i * 1000));
    }
    auto path = writeTempFile(buildWav(1, 2, 48000, 16, data), "stereo16");

    wav::WavReader reader;
    wav::WavData wd = reader.read(path);
    std::filesystem::remove(path);

    ASSERT_EQ(wd.numChannels, 2u);
    ASSERT_EQ(wd.frameCount(), 4u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(wd.channels[0][i],  (float)(i * 1000) / 32768.0f, 1e-5f) << "left, frame " << i;
        EXPECT_NEAR(wd.channels[1][i], -(float)(i * 1000) / 32768.0f, 1e-5f) << "right, frame " << i;
    }
}

TEST(WavReader, BitDepthDecoding) {
    { // 8-bit unsigned, centered at 128
        std::vector<uint8_t> data = {0, 128, 255};
        auto path = writeTempFile(buildWav(1, 1, 8000, 8, data), "u8");
        wav::WavReader reader;
        auto wd = reader.read(path);
        std::filesystem::remove(path);
        ASSERT_EQ(wd.frameCount(), 3u);
        EXPECT_NEAR(wd.channels[0][0], -1.0f, 1e-6f);
        EXPECT_NEAR(wd.channels[0][1],  0.0f, 1e-6f);
        EXPECT_NEAR(wd.channels[0][2],  127.0f / 128.0f, 1e-6f);
    }
    { // 24-bit signed, little-endian, sign-extended
        std::vector<uint8_t> data;
        for (int32_t v : {0, 8388607, -8388608}) {
            data.push_back((uint8_t)(v & 0xFF));
            data.push_back((uint8_t)((v >> 8) & 0xFF));
            data.push_back((uint8_t)((v >> 16) & 0xFF));
        }
        auto path = writeTempFile(buildWav(1, 1, 44100, 24, data), "s24");
        wav::WavReader reader;
        auto wd = reader.read(path);
        std::filesystem::remove(path);
        ASSERT_EQ(wd.frameCount(), 3u);
        EXPECT_NEAR(wd.channels[0][0], 0.0f, 1e-6f);
        EXPECT_NEAR(wd.channels[0][1], 8388607.0f / 8388608.0f, 1e-6f);
        EXPECT_NEAR(wd.channels[0][2], -1.0f, 1e-6f);
    }
    { // 32-bit IEEE float, passthrough
        std::vector<uint8_t> data;
        for (float f : {0.25f, -0.75f}) {
            uint8_t b[4];
            std::memcpy(b, &f, 4);
            data.insert(data.end(), b, b + 4);
        }
        auto path = writeTempFile(buildWav(3, 1, 44100, 32, data), "f32");
        wav::WavReader reader;
        auto wd = reader.read(path);
        std::filesystem::remove(path);
        ASSERT_EQ(wd.frameCount(), 2u);
        EXPECT_NEAR(wd.channels[0][0], 0.25f, 1e-6f);
        EXPECT_NEAR(wd.channels[0][1], -0.75f, 1e-6f);
    }
}

// Real-world WAV files (e.g. ffmpeg output) carry a LIST/INFO metadata chunk
// alongside fmt/data. This also exercises the word-alignment padding path
// (chunk sizes must round up to an even byte count).
TEST(WavReader, SkipsUnknownChunksIncludingOddSizedPadding) {
    std::vector<uint8_t> data;
    push16(data, (uint16_t)(int16_t)1000);
    push16(data, (uint16_t)(int16_t)-1000);

    std::vector<uint8_t> listBytes = {'I', 'N', 'F', 'O', 'x'}; // odd size, needs padding
    auto path = writeTempFile(buildWav(1, 1, 22050, 16, data, {{"LIST", listBytes}}), "listchunk");

    wav::WavReader reader;
    auto wd = reader.read(path);
    std::filesystem::remove(path);

    EXPECT_EQ(wd.sampleRate, 22050u);
    ASSERT_EQ(wd.frameCount(), 2u);
    EXPECT_NEAR(wd.channels[0][0], 1000.0f / 32768.0f, 1e-5f);
    EXPECT_NEAR(wd.channels[0][1], -1000.0f / 32768.0f, 1e-5f);
}

TEST(WavReader, ThrowsOnInvalidInput) {
    wav::WavReader reader;

    EXPECT_THROW(reader.read("/nonexistent/path/does_not_exist.wav"), std::runtime_error);

    {
        std::vector<uint8_t> junk = {'X', 'Y', 'Z', '!', 0, 0, 0, 0};
        auto path = writeTempFile(junk, "notriff");
        EXPECT_THROW(reader.read(path), std::runtime_error);
        std::filesystem::remove(path);
    }
    {
        // Valid RIFF/WAVE/fmt but a zero-length data chunk.
        auto path = writeTempFile(buildWav(1, 1, 44100, 16, {}), "nodata");
        EXPECT_THROW(reader.read(path), std::runtime_error);
        std::filesystem::remove(path);
    }
}
