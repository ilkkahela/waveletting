#pragma once

// The .cwt container: a zstd-compressed tar holding the scalogram's metadata
// and its array, so the two can't get separated. Both are ordinary files of
// their kind, and `tar --zstd -xf x.cwt` unpacks them:
//   scalogram.json  first, so a reader can have it without unpacking the rest
//   scalogram.npy
// See cwtdump.hpp for what's in them.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <zstd.h>

// A ustar member's size has 11 octal digits, so a member is under 8 GiB.
inline constexpr uint64_t kTarMaxMemberSize = (uint64_t{1} << 33) - 1;

// One 512-byte POSIX ustar header for a plain file of `size` bytes.
inline std::string tarHeader(std::string_view name, uint64_t size, uint64_t mtime) {
    if (name.size() > 99) throw std::runtime_error("tar member name too long");
    if (size > kTarMaxMemberSize) throw std::runtime_error("too big for a tar member");
    std::string h(512, '\0');
    const auto put = [&](size_t at, std::string_view s) { h.replace(at, s.size(), s); };
    put(0, name);
    put(100, "0000644");
    put(108, "0000000");
    put(116, "0000000");
    put(124, std::format("{:011o}", size));
    put(136, std::format("{:011o}", mtime));
    put(148, "        "); // the checksum counts its own field as spaces
    put(156, "0");
    put(257, std::string_view("ustar\0" "00", 8));
    unsigned sum = 0;
    for (const char c : h) sum += (unsigned char)c;
    put(148, std::format("{:06o}", sum) + '\0');
    return h;
}

// Writes a .cwt front to back: the constructor writes the metadata and
// announces an array file of `npySize` bytes, write() supplies those bytes in
// any number of pieces, finish() completes the file. Throws std::runtime_error
// if anything fails, or if the pieces don't add up to npySize.
class CwtWriter {
public:
    // Level 1: a scalogram's low digits are noise, which no level can shrink.
    // On a real dump, 1 and 10 came out within 5 KB of each other.
    static constexpr int kLevel = 1;

    CwtWriter(std::FILE* out, std::string_view json, uint64_t npySize) : out_(out), npySize_(npySize) {
        if (!ctx_) throw std::runtime_error("out of memory");
        const uint64_t total = 512 + padded(json.size()) + 512 + padded(npySize) + kTarEnd;
        check(ZSTD_CCtx_setParameter(ctx_, ZSTD_c_compressionLevel, kLevel));
        check(ZSTD_CCtx_setParameter(ctx_, ZSTD_c_checksumFlag, 1));
        check(ZSTD_CCtx_setPledgedSrcSize(ctx_, total));
        const uint64_t now = (uint64_t)std::time(nullptr);
        compress(tarHeader("scalogram.json", json.size(), now));
        compress(json);
        compress(std::string(padded(json.size()) - json.size(), '\0'));
        compress(tarHeader("scalogram.npy", npySize, now));
    }
    ~CwtWriter() { ZSTD_freeCCtx(ctx_); }
    CwtWriter(const CwtWriter&) = delete;
    CwtWriter& operator=(const CwtWriter&) = delete;

    void write(const void* data, size_t size) {
        compress({(const char*)data, size});
        written_ += size;
    }
    void finish() {
        if (written_ != npySize_) throw std::runtime_error("the array is not the announced size");
        compress(std::string(padded(npySize_) - npySize_ + kTarEnd, '\0'), ZSTD_e_end);
    }

private:
    static constexpr uint64_t kTarEnd = 1024; // two empty blocks close a tar
    static uint64_t padded(uint64_t size) { return (size + 511) / 512 * 512; }
    static size_t check(size_t code) {
        if (ZSTD_isError(code)) throw std::runtime_error(std::string("zstd: ") + ZSTD_getErrorName(code));
        return code;
    }

    void compress(std::string_view data, ZSTD_EndDirective mode = ZSTD_e_continue) {
        ZSTD_inBuffer in{data.data(), data.size(), 0};
        for (;;) {
            ZSTD_outBuffer o{buffer_.data(), buffer_.size(), 0};
            const size_t pending = check(ZSTD_compressStream2(ctx_, &o, &in, mode));
            if (std::fwrite(buffer_.data(), 1, o.pos, out_) != o.pos) throw std::runtime_error("write failed");
            if (mode == ZSTD_e_end ? pending == 0 : in.pos == in.size) return;
        }
    }

    std::FILE* out_;
    uint64_t npySize_, written_ = 0;
    ZSTD_CCtx* ctx_ = ZSTD_createCCtx();
    std::vector<char> buffer_ = std::vector<char>(ZSTD_CStreamOutSize());
};
