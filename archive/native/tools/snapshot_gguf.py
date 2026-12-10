#!/usr/bin/env python3
"""Prepare a local reader override for bounded mappings and explicit POSIX reads.

The engine files stay untouched. Substitutions require the exact source anchors;
an upstream change fails preparation instead of silently applying another patch.
The default constructor still maps the whole file. Native callers explicitly
select a header limit and use read_tensor_bytes for payloads outside that view.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = ('strata/artifact/gguf_reader.hpp', 'strata/artifact/gguf_split.hpp',
           'strata/artifact/model_family.hpp', 'strata/core/geometry.hpp')


def prepare(include):
    include = Path(include)
    hashes = {}
    for name in HEADERS:
        data = (ROOT.parent / 'include' / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        path = include / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    path = include / HEADERS[0]
    source = path.read_text()

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('GGUF source anchor changed: ' + old[:100])
        source = source.replace(old, new, 1)

    replace('#include <cmath>', '#include <cmath>\n#include <cerrno>')
    replace('if (pos_ + n > size_)', 'if (pos_ > size_ || n > size_ - pos_)')
    replace('class GgufFile {', 'inline uint64_t tensor_payload_bytes(const TensorInfo& t);\n\nclass GgufFile {')
    replace('explicit GgufFile(const std::string& path) : path_(path) {',
            'explicit GgufFile(const std::string& path, uint64_t mapping_limit = 0)\n'
            '        : path_(path), mapping_limit_(mapping_limit) {')
    replace('    const std::string& path() const { return path_; }',
            '    const std::string& path() const { return path_; }\n'
            '    uint64_t mapped_bytes() const { return mapped_bytes_; }')
    replace('    const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }', r'''
    const uint8_t* tensor_data(const TensorInfo& t) const {
        const uint64_t bytes = tensor_payload_bytes(t);
        if (!bytes || data_start_ > mapped_bytes_ || t.offset > mapped_bytes_ - data_start_ ||
            bytes > mapped_bytes_ - data_start_ - t.offset)
            throw std::runtime_error("GGUF: tensor is outside mapped view; use explicit reads");
        return base_ + data_start_ + t.offset;
    }
    void read_tensor_bytes(const TensorInfo& t, uint64_t offset, void* output, size_t bytes) const {
        const uint64_t span = tensor_payload_bytes(t);
        if (!span || data_start_ > size_ || t.offset > size_ - data_start_ ||
            span > size_ - data_start_ - t.offset || offset > span || bytes > span - offset ||
            (bytes && !output)) throw std::runtime_error("GGUF: explicit tensor read outside payload");
        const uint64_t position = data_start_ + t.offset + offset;
#ifdef _WIN32
        if (position > mapped_bytes_ || bytes > mapped_bytes_ - position)
            throw std::runtime_error("GGUF: bounded explicit reads require POSIX");
        if (bytes) std::memcpy(output, base_ + position, bytes);
#else
        auto* target = static_cast<uint8_t*>(output);
        size_t done = 0;
        while (done < bytes) {
            const size_t request = std::min<size_t>(bytes - done, 1u << 20);
            const auto n = ::pread(fd_, target + done, request, static_cast<off_t>(position + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error("GGUF: explicit tensor read failed/short, errno=" + std::to_string(errno));
            done += static_cast<size_t>(n);
        }
#endif
    }''')
    replace('        size_ = (uint64_t)li.QuadPart;',
            '        size_ = (uint64_t)li.QuadPart;\n'
            '        mapped_bytes_ = mapping_limit_ ? std::min(size_, mapping_limit_) : size_;')
    replace('MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0)', 'MapViewOfFile(m, FILE_MAP_READ, 0, 0, mapped_bytes_)')
    replace('        size_ = (uint64_t)st.st_size;',
            '        size_ = (uint64_t)st.st_size;\n'
            '        mapped_bytes_ = mapping_limit_ ? std::min(size_, mapping_limit_) : size_;')
    replace('mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0)',
            'mmap(nullptr, mapped_bytes_, PROT_READ, MAP_PRIVATE, fd, 0)')
    replace('throw std::runtime_error("mmap failed")',
            'throw std::runtime_error("mmap failed, bytes=" + std::to_string(mapped_bytes_) + ", errno=" + std::to_string(errno))')
    replace('munmap((void*)base_, size_)', 'munmap((void*)base_, mapped_bytes_)')
    replace('        Cursor c(base_, size_);', '        Cursor c(base_, mapped_bytes_);')
    replace('    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32;',
            '    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32;\n'
            '    uint64_t mapping_limit_ = 0, mapped_bytes_ = 0;')
    replace('explicit GgufModel(const std::vector<std::string>& paths) {',
            'explicit GgufModel(const std::vector<std::string>& paths, uint64_t mapping_limit = 0) {')
    replace('std::make_unique<GgufFile>(p)', 'std::make_unique<GgufFile>(p, mapping_limit)')
    replace('static GgufModel open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }',
            'static GgufModel open(const std::string& any_shard, uint64_t mapping_limit = 0) {\n'
            '        return GgufModel(gguf_split_paths(any_shard), mapping_limit);\n    }')
    path.write_text(source)
    return {'upstream_headers_sha256': hashes,
            'reader_override_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'patch_recipe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.include), indent=2))
