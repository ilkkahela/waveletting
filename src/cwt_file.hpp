#pragma once

// The .cwt container: a zstd-compressed tar holding the scalogram's metadata
// and its arrays, so they can't get separated. All are ordinary files of
// their kind, and `tar --zstd -xf x.cwt` unpacks them:
//   scalogram.json  first, so a reader can have it without unpacking the rest
//   then the arrays: scalogram.npy for a recording (cwtdump.hpp); image.npy
//   and scalogram.npy for an image (image_cwtdump.hpp)
//
// A member over 8 GiB, too big for a ustar header's size field, gets a POSIX
// pax extended header carrying its size, which Python's tarfile, GNU tar and
// bsdtar all read.
#include <algorithm>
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

// One 512-byte POSIX ustar header for a member of `size` bytes: a plain file,
// or with `type` 'x', a pax extended header.
inline std::string tarHeader(std::string_view name, uint64_t size, uint64_t mtime, char type = '0') {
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
    h[156] = type;
    put(257, std::string_view("ustar\0" "00", 8));
    unsigned sum = 0;
    for (const char c : h) sum += (unsigned char)c;
    put(148, std::format("{:06o}", sum) + '\0');
    return h;
}

inline uint64_t tarPadded(uint64_t size) { return (size + 511) / 512 * 512; }

// The header block(s) that announce a plain file of `size` bytes: one ustar
// header, preceded by a pax extended header (and its record) when `size` is
// over `paxAbove`. Then the ustar size field holds 0 and the pax record the
// real size, as Python's tarfile writes it. `paxAbove` is a parameter only
// so tests can force the pax form on a small file.
inline std::string tarMemberHeaders(std::string_view name, uint64_t size, uint64_t mtime,
                                    uint64_t paxAbove = kTarMaxMemberSize) {
    if (size <= paxAbove && size <= kTarMaxMemberSize) return tarHeader(name, size, mtime);
    // A pax record is "<length> size=<size>\n", <length> counting itself.
    const std::string body = std::format(" size={}\n", size);
    size_t length = body.size() + 1;
    while (std::to_string(length).size() + body.size() != length) ++length;
    const std::string record = std::to_string(length) + body;
    std::string out = tarHeader(std::string("PaxHeaders/") + std::string(name), record.size(), mtime, 'x');
    out += record;
    out.append(tarPadded(record.size()) - record.size(), '\0');
    return out + tarHeader(name, 0, mtime);
}

// One array file of a .cwt, by name and size in bytes.
struct CwtMember {
    std::string name;
    uint64_t size;
};

// Writes a .cwt front to back: the constructor writes the metadata and
// announces the array files, write() supplies their bytes in order, in any
// number of pieces, finish() completes the file. Throws std::runtime_error if
// anything fails, or if the pieces don't add up to the announced sizes.
class CwtWriter {
public:
    // Level 1: a scalogram's low digits are noise, which no level can shrink.
    // On a real dump, 1 and 10 came out within 5 KB of each other.
    static constexpr int kLevel = 1;

    // A recording's .cwt: the metadata and scalogram.npy.
    CwtWriter(std::FILE* out, std::string_view json, uint64_t npySize)
        : CwtWriter(out, json, {CwtMember{"scalogram.npy", npySize}}) {}

    CwtWriter(std::FILE* out, std::string_view json, std::vector<CwtMember> members,
              uint64_t paxAbove = kTarMaxMemberSize)
        : out_(out), members_(std::move(members)), now_((uint64_t)std::time(nullptr)), paxAbove_(paxAbove) {
        if (!ctx_) throw std::runtime_error("out of memory");
        uint64_t total = 512 + tarPadded(json.size()) + kTarEnd;
        for (const CwtMember& m : members_)
            total += tarMemberHeaders(m.name, m.size, now_, paxAbove_).size() + tarPadded(m.size);
        check(ZSTD_CCtx_setParameter(ctx_, ZSTD_c_compressionLevel, kLevel));
        check(ZSTD_CCtx_setParameter(ctx_, ZSTD_c_checksumFlag, 1));
        check(ZSTD_CCtx_setPledgedSrcSize(ctx_, total));
        compress(tarHeader("scalogram.json", json.size(), now_));
        compress(json);
        compress(std::string(tarPadded(json.size()) - json.size(), '\0'));
        startMembers();
    }
    ~CwtWriter() { ZSTD_freeCCtx(ctx_); }
    CwtWriter(const CwtWriter&) = delete;
    CwtWriter& operator=(const CwtWriter&) = delete;

    void write(const void* data, size_t size) {
        const char* p = (const char*)data;
        while (size > 0) {
            if (current_ >= members_.size()) throw std::runtime_error("more bytes than the arrays announced");
            const size_t take = (size_t)std::min<uint64_t>(size, members_[current_].size - written_);
            compress({p, take});
            p += take;
            size -= take;
            written_ += take;
            startMembers();
        }
    }
    void finish() {
        if (current_ != members_.size()) throw std::runtime_error("the array is not the announced size");
        compress(std::string(kTarEnd, '\0'), ZSTD_e_end);
    }

private:
    static constexpr uint64_t kTarEnd = 1024; // two empty blocks close a tar

    // Closes every member that is complete and opens the next, so the next
    // byte written lands in the member it belongs to.
    void startMembers() {
        while (current_ < members_.size()) {
            const CwtMember& m = members_[current_];
            if (!opened_) {
                compress(tarMemberHeaders(m.name, m.size, now_, paxAbove_));
                opened_ = true;
            }
            if (written_ < m.size) return;
            compress(std::string(tarPadded(m.size) - m.size, '\0'));
            ++current_;
            written_ = 0;
            opened_ = false;
        }
    }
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
    std::vector<CwtMember> members_;
    uint64_t now_, paxAbove_;
    size_t current_ = 0;   // the member being written
    uint64_t written_ = 0; // bytes of it so far
    bool opened_ = false;  // its header is out
    ZSTD_CCtx* ctx_ = ZSTD_createCCtx();
    std::vector<char> buffer_ = std::vector<char>(ZSTD_CStreamOutSize());
};
