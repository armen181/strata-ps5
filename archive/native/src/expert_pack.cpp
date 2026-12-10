// SPDX-License-Identifier: MIT
#include "ps5_native/expert_pack.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace ps5_native {
namespace {
constexpr uint64_t kAlign = 4096;
constexpr char kMagic[16] = {'S','T','R','A','T','A','-','X','P','A','C','K','-','v','1','\0'};
constexpr uint32_t kChunkExperts = 32;

void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }
uint64_t round_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
uint64_t fnv(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xff; h *= 1099511628211ULL; }
    return h;
}
size_t align4(size_t v) { return (v + 3) & ~size_t(3); }

struct Header {
    char magic[16];
    uint64_t signature;
    uint64_t file_bytes;
    uint32_t layers;
    uint32_t complete;   // 1 only in a finished pack
};

void write_all(int fd, const void* data, size_t size, uint64_t offset, const std::string& path) {
    size_t done = 0;
    while (done < size) {
        const ssize_t n = pwrite(fd, static_cast<const char*>(data) + done, size - done, off_t(offset + done));
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "expert pack write failed on " + path + ": " + std::strerror(errno));
        done += size_t(n);
    }
}
} // namespace

ExpertPackLayout expert_pack_layout(const std::vector<ExpertLayer>& layers) {
    require(!layers.empty(), "expert pack needs layers");
    ExpertPackLayout out;
    uint64_t cursor = kAlign;   // header block
    uint64_t sig = 1469598103934665603ULL;
    for (const auto& layer : layers) {
        require(layer.experts > 0, "expert pack layer has no experts");
        const uint64_t stride = round_up(expert_stage_bytes(layer));
        out.offset.push_back(cursor);
        out.stride.push_back(stride);
        cursor += stride * layer.experts;
        sig = fnv(sig, layer.experts);
        for (const auto& role : layer.roles) {
            for (uint64_t v : {uint64_t(role.shard), role.offset, uint64_t(role.bytes), uint64_t(role.type),
                               uint64_t(role.columns), uint64_t(role.rows), uint64_t(role.row_bytes),
                               uint64_t(role.expert_stride())})
                sig = fnv(sig, v);
        }
    }
    out.file_bytes = cursor;
    out.signature = sig;
    return out;
}

bool expert_pack_valid(const std::string& path, const ExpertPackLayout& layout) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    Header h{};
    const bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && uint64_t(st.st_size) == layout.file_bytes &&
                    pread(fd, &h, sizeof h, 0) == ssize_t(sizeof h) &&
                    std::memcmp(h.magic, kMagic, sizeof kMagic) == 0 && h.signature == layout.signature &&
                    h.file_bytes == layout.file_bytes && h.layers == layout.offset.size() && h.complete == 1;
    close(fd);
    return ok;
}

void build_expert_pack(const std::string& path, const std::vector<ExpertLayer>& layers,
                       const std::vector<std::shared_ptr<ReadSource>>& sources, const ExpertPackLayout& layout,
                       const std::function<void(uint64_t, uint64_t)>& progress) {
    require(layout.offset.size() == layers.size(), "expert pack layout does not match the layers");
    const std::string part = path + ".part";
    const int fd = open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    require(fd >= 0, "cannot create " + part + ": " + std::strerror(errno));
    try {
        std::vector<uint8_t> roles[3];
        std::vector<uint8_t> records;
        uint64_t done = 0;
        const uint64_t total = layout.file_bytes - kAlign;
        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& layer = layers[l];
            const size_t stage = expert_stage_bytes(layer);
            const size_t at[3] = {0, align4(layer.roles[0].bytes),
                                  align4(layer.roles[0].bytes) + align4(layer.roles[1].bytes)};
            const uint64_t stride = layout.stride[l];
            for (uint32_t first = 0; first < layer.experts; first += kChunkExperts) {
                const uint32_t count = std::min(kChunkExperts, layer.experts - first);
                // One large read per role: the chunk's experts are adjacent in
                // each role tensor (expert_stride() apart).
                for (size_t r = 0; r < 3; ++r) {
                    const auto& span = layer.roles[r];
                    require(span.shard < sources.size(), "expert pack role source missing");
                    const size_t step = span.expert_stride();
                    roles[r].resize(size_t(count - 1) * step + span.bytes);
                    sources[span.shard]->read_exact(span.offset + uint64_t(first) * step, roles[r].size(),
                                                    roles[r].data());
                }
                records.assign(size_t(count) * stride, 0);
                for (uint32_t e = 0; e < count; ++e) {
                    uint8_t* image = records.data() + size_t(e) * stride;
                    for (size_t r = 0; r < 3; ++r)
                        std::memcpy(image + at[r], roles[r].data() + size_t(e) * layer.roles[r].expert_stride(),
                                    layer.roles[r].bytes);
                    (void) stage;
                }
                write_all(fd, records.data(), records.size(), layout.offset[l] + uint64_t(first) * stride, part);
                done += records.size();
                if (progress) progress(done, total);
            }
        }
        Header h{};
        std::memcpy(h.magic, kMagic, sizeof kMagic);
        h.signature = layout.signature;
        h.file_bytes = layout.file_bytes;
        h.layers = uint32_t(layers.size());
        h.complete = 1;
        std::vector<uint8_t> block(kAlign, 0);
        std::memcpy(block.data(), &h, sizeof h);
        write_all(fd, block.data(), block.size(), 0, part);
        require(fsync(fd) == 0, "expert pack fsync failed on " + part);
        require(close(fd) == 0, "expert pack close failed on " + part);
    } catch (...) {
        close(fd);
        unlink(part.c_str());
        throw;
    }
    require(std::rename(part.c_str(), path.c_str()) == 0, "cannot publish " + path + ": " + std::strerror(errno));
}
} // namespace ps5_native
