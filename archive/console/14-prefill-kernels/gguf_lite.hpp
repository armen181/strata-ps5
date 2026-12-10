// gguf_lite.hpp - read one tensor's bytes (or a byte range of it) from a GGUF file, header parsing only.
// Used by the prefill-kernel benches to load real weights. Read-only file access.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gguf_lite {

struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;   // absolute file offset of the data
};

inline bool rd(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }
inline std::string rs(FILE* f) {
    uint64_t n = 0;
    rd(f, &n, 8);
    std::string s(n, '\0');
    rd(f, s.data(), n);
    return s;
}
inline void skip_val(FILE* f, uint32_t t, uint64_t* align_out, const std::string& key) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { rs(f); return; }
    if (t == 9) {
        uint32_t it = 0; uint64_t n = 0;
        rd(f, &it, 4); rd(f, &n, 8);
        if (it == 8) { for (uint64_t i = 0; i < n; ++i) rs(f); return; }
        std::fseek(f, (long) (n * sz[it]), SEEK_CUR);
        return;
    }
    if (key == "general.alignment" && t == 4) { uint32_t a = 0; rd(f, &a, 4); *align_out = a; return; }
    std::fseek(f, sz[t], SEEK_CUR);
}

// all tensors of one file
inline std::vector<TensorInfo> list(const char* path) {
    std::vector<TensorInfo> out;
    FILE* f = std::fopen(path, "rb");
    if (!f) return out;
    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0, align = 32;
    rd(f, magic, 4); rd(f, &ver, 4); rd(f, &nt, 8); rd(f, &nkv, 8);
    if (std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(f); return out; }
    for (uint64_t i = 0; i < nkv; ++i) {
        const std::string key = rs(f);
        uint32_t t = 0;
        rd(f, &t, 4);
        skip_val(f, t, &align, key);
    }
    for (uint64_t i = 0; i < nt; ++i) {
        TensorInfo ti;
        ti.name = rs(f);
        uint32_t nd = 0;
        rd(f, &nd, 4);
        ti.dims.resize(nd);
        rd(f, ti.dims.data(), 8 * nd);
        rd(f, &ti.type, 4);
        rd(f, &ti.offset, 8);
        out.push_back(ti);
    }
    const uint64_t pos = (uint64_t) std::ftell(f);
    const uint64_t base = (pos + align - 1) / align * align;
    for (auto& t : out) t.offset += base;
    std::fclose(f);
    return out;
}

// bytes [off, off + n) of tensor `name`, searched in the given files; false if not found
inline bool read(const std::vector<std::string>& files, const std::string& name, uint64_t off, uint64_t n,
                 std::vector<uint8_t>& out, uint32_t* type = nullptr, std::vector<uint64_t>* dims = nullptr) {
    for (const auto& path : files) {
        for (const auto& t : list(path.c_str())) {
            if (t.name != name) continue;
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) return false;
            out.resize(n);
            std::fseek(f, (long) (t.offset + off), SEEK_SET);
            const bool ok = rd(f, out.data(), n);
            std::fclose(f);
            if (type) *type = t.type;
            if (dims) *dims = t.dims;
            return ok;
        }
    }
    return false;
}

}  // namespace gguf_lite
