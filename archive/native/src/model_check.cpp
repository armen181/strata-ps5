// SPDX-License-Identifier: MIT
// Native bring-up of Strata's GGUF parser with an optional bounded local mapping.
#include "strata/artifact/gguf_reader.hpp"
#include <dirent.h>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <time.h>

#ifndef STRATA_NATIVE_MODEL_PATH
#define STRATA_NATIVE_MODEL_PATH ""
#endif
#ifndef STRATA_NATIVE_TARGET_TYPE
#define STRATA_NATIVE_TARGET_TYPE 17 // IQ2_XS, the user's current native target
#endif
#ifndef STRATA_GGUF_MAPPING_LIMIT
#define STRATA_GGUF_MAPPING_LIMIT 0
#endif

namespace {
std::string quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += static_cast<char>(c); }
        else if (c < 32 || c >= 127) {
            char code[7]; std::snprintf(code, sizeof(code), "\\u%04x", c); out += code;
        } else out += static_cast<char>(c);
    }
    return out + '"';
}
void fail(const std::string& error) { throw std::runtime_error(error); }

void precheck(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) fail("open " + path + ": errno=" + std::to_string(errno));
    struct stat st{};
    uint64_t h[3]{};
    const bool regular = fstat(fd, &st) == 0 && S_ISREG(st.st_mode);
    ssize_t n = regular ? pread(fd, h, sizeof(h), 0) : -1;
    ::close(fd);
    if (!regular) fail("model must be a regular file: " + path);
    if (n != sizeof(h)) fail("truncated GGUF header: " + path);
    if (static_cast<uint32_t>(h[0]) != 0x46554747u || (h[0] >> 32) != 3)
        fail("expected GGUF v3: " + path);
    // Admission limits for this diagnostic, before the upstream parser allocates.
    if (h[1] > 32768 || h[2] > 16384 || st.st_size < 24 ||
        static_cast<uint64_t>(st.st_size) > (128ULL << 30)) fail("GGUF diagnostic limits exceeded: " + path);
}

std::string inspect(const std::string& path) {
    // Cap the split count before gguf_split_paths constructs its list.
    const size_t at = path.rfind("-of-");
    if (at != std::string::npos && path.size() == at + 14) {
        unsigned count = 0;
        for (size_t i = 0; i < 5; ++i) {
            char c = path[at + 4 + i];
            if (c < '0' || c > '9') fail("invalid shard count");
            count = count * 10 + static_cast<unsigned>(c - '0');
        }
        if (!count || count > 16) fail("GGUF diagnostic supports at most 16 shards");
    }
    precheck(path);
    const auto paths = strata::gguf_split_paths(path);
    for (const auto& p : paths) precheck(p);
    const strata::GgufModel model(paths
#ifdef STRATA_GGUF_BOUNDED_READER
                                , STRATA_GGUF_MAPPING_LIMIT
#endif
    );
    std::set<std::string> names;
    uint64_t total_bytes = 0, tensor_count = 0, iq3_count = 0, iq2_count = 0, sample_bytes = 0;
    uint64_t fingerprint = 14695981039346656037ULL;
    std::string architecture, geometry_error;
    std::map<std::string, uint64_t> types;
    std::map<std::string, uint64_t> role_types;
    std::ostringstream shards;
    for (size_t i = 0; i < paths.size(); ++i) {
        const auto& file = model.shard(i);
        if (i == 0) {
            if (const auto* a = file.get("general.architecture")) architecture = a->s;
            geometry_error = strata::check_engine_architecture(file);
        }
        total_bytes += file.file_size();
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        for (const auto& t : file.tensors()) {
            if (!names.insert(t.name).second) fail("duplicate cross-shard tensor: " + t.name);
            const uint64_t bytes = strata::tensor_payload_bytes(t);
            const uint64_t available = file.file_size() - file.data_start();
            if (!bytes || t.offset > available || bytes > available - t.offset)
                fail("invalid tensor payload span: " + t.name);
            spans.emplace_back(t.offset, t.offset + bytes);
            const std::string type_name = t.type == 29 ? "IQ1_M" : t.type_name();
            ++tensor_count; ++types[type_name];
            for (const char* role : {"gate", "up", "down"})
                if (t.name.find(std::string(".ffn_") + role + "_exps.weight") != std::string::npos)
                    ++role_types[std::string(role) + ":" + std::to_string(t.type) + ":" + type_name];
            if (t.type == 21) ++iq3_count;
            if (t.type == 17) ++iq2_count;
            // Bounded sample, not a complete file checksum or mathematical check.
            for (uint64_t pos : {uint64_t{0}, bytes - 1}) {
                uint8_t byte = 0;
#ifdef STRATA_GGUF_BOUNDED_READER
                file.read_tensor_bytes(t, pos, &byte, 1);
#else
                byte = file.tensor_data(t)[pos];
#endif
                fingerprint = (fingerprint ^ byte) * 1099511628211ULL; ++sample_bytes;
            }
        }
        std::sort(spans.begin(), spans.end());
        for (size_t j = 1; j < spans.size(); ++j)
            if (spans[j].first < spans[j-1].second) fail("overlapping tensor payloads: " + paths[i]);
        if (i) shards << ',';
        shards << "{\"path\":" << quote(paths[i]) << ",\"file_bytes\":" << file.file_size()
#ifdef STRATA_GGUF_BOUNDED_READER
               << ",\"mapped_header_bytes\":" << file.mapped_bytes()
#endif
               << ",\"tensors\":" << file.tensors().size() << '}';
    }
    std::ostringstream out;
    out << "{\"architecture\":" << quote(architecture)
        << ",\"target_quantization\":" << quote(strata::ggml_type_name(STRATA_NATIVE_TARGET_TYPE))
        << ",\"geometry_error\":" << quote(geometry_error)
        << ",\"architecture_geometry_matches\":" << (architecture == "qwen4exp" && geometry_error.empty() ? "true" : "false")
        << ",\"split_metadata_validated\":true"
        << ",\"target_metadata_matches\":"
        << (architecture == "qwen4exp" && geometry_error.empty() ? "true" : "false")
        << ",\"literal_target_format_present\":" << ((STRATA_NATIVE_TARGET_TYPE == 17 ? iq2_count : iq3_count) ? "true" : "false")
        << ",\"shards\":[" << shards.str() << "],\"total_file_bytes\":" << total_bytes
        << ",\"validated_tensor_spans\":" << tensor_count << ",\"iq3_s_tensors\":" << iq3_count
        << ",\"iq2_xs_tensors\":" << iq2_count
        << ",\"sample_bytes\":" << sample_bytes << ",\"sample_fnv1a64\":\"" << std::hex << fingerprint
        << "\",\"types\":{";
    bool comma = false;
    for (const auto& t : types) { if (comma) out << ','; comma = true; out << quote(t.first) << ':' << std::dec << t.second; }
    out << "},\"expert_role_types\":{";
    comma = false;
    for (const auto& t : role_types) { if (comma) out << ','; comma = true; out << quote(t.first) << ':' << std::dec << t.second; }
    out << "}}";
    return out.str();
}

[[maybe_unused]] std::string discover() {
    // Never follow symlinks, leave this filesystem, or visit other user storage.
    const std::string root = "/mnt/ext1";
    struct stat root_st{};
    if (lstat(root.c_str(), &root_st) || !S_ISDIR(root_st.st_mode)) fail("M.2 mount unavailable");
    std::vector<std::pair<std::string, unsigned>> pending{{root, 0}};
    unsigned entries = 0, directories = 0, errors = 0, matches = 0;
    bool truncated = false;
    std::ostringstream found;
    timespec ts{}; clock_gettime(CLOCK_MONOTONIC, &ts);
    const time_t deadline = ts.tv_sec + 3;
    while (!pending.empty()) {
        clock_gettime(CLOCK_MONOTONIC, &ts);
        if (directories >= 256 || entries >= 4096 || ts.tv_sec >= deadline) { truncated = true; break; }
        auto item = pending.back(); pending.pop_back();
        DIR* dir = opendir(item.first.c_str());
        if (!dir) { ++errors; continue; }
        ++directories;
        while (auto* e = readdir(dir)) {
            if (!std::strcmp(e->d_name, ".") || !std::strcmp(e->d_name, "..")) continue;
            if (++entries > 4096) { truncated = true; break; }
            std::string name = e->d_name, path = item.first + '/' + name;
            if (path == root + "/strata-native/gguf-reader-diagnostic-v1.gguf") continue;
            struct stat st{};
            if (lstat(path.c_str(), &st)) { ++errors; continue; }
            if (st.st_dev != root_st.st_dev || S_ISLNK(st.st_mode)) continue;
            if (S_ISDIR(st.st_mode)) {
                if (item.second < 8 && pending.size() < 256) pending.emplace_back(path, item.second+1);
                else truncated = true;
            } else if (S_ISREG(st.st_mode) && (name == "experts.bin" || name == "dense.bin" ||
                       (name.size() >= 5 && name.compare(name.size()-5, 5, ".gguf") == 0))) {
                if (matches >= 64) { truncated = true; continue; }
                if (matches++) found << ',';
                found << "{\"path\":" << quote(path) << ",\"bytes\":" << st.st_size << '}';
            }
        }
        closedir(dir);
    }
    std::ostringstream out;
    out << "{\"root\":" << quote(root) << ",\"directories\":" << directories << ",\"entries\":" << entries
        << ",\"errors\":" << errors << ",\"truncated\":" << (truncated ? "true" : "false")
        << ",\"excluded_project_fixtures\":true,\"model_files\":[" << found.str() << "]}";
    return out.str();
}

#ifdef STRATA_NATIVE_DIAGNOSTIC_FIXTURE
std::string fixture() {
    // A 256-element IQ3_S block with a deterministic byte pattern. No trained weights.
    std::vector<uint8_t> data;
    auto add = [&](uint64_t value, unsigned n) { for (unsigned i = 0; i < n; ++i) data.push_back(static_cast<uint8_t>(value >> (8*i))); };
    auto str = [&](const std::string& s) { add(s.size(), 8); data.insert(data.end(), s.begin(), s.end()); };
    add(0x46554747, 4); add(3, 4); add(1, 8); add(1, 8);
    str("general.architecture"); add(8, 4); str("qwen4exp");
    str("diagnostic.iq3_s"); add(1, 4); add(256, 8); add(21, 4); add(0, 8);
    while (data.size() % 32) data.push_back(0);
    for (unsigned i = 0; i < 110; ++i) data.push_back(static_cast<uint8_t>(i*7+11));
    const std::string path = "/mnt/ext1/strata-native/gguf-reader-diagnostic-v1.gguf";
    struct stat parent{};
    if (lstat("/mnt/ext1/strata-native", &parent) || !S_ISDIR(parent.st_mode))
        fail("diagnostic parent must be an existing non-symlink directory");
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) fail("diagnostic fixture requires a new file: errno=" + std::to_string(errno));
    const ssize_t written = write(fd, data.data(), data.size());
    const int closed = ::close(fd);
    if (written != static_cast<ssize_t>(data.size()) || closed) fail("diagnostic fixture write failed");
    return path;
}
#endif
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string result;
    int rc = 0;
    try {
        const std::string path = argc == 2 ? argv[1] : STRATA_NATIVE_MODEL_PATH;
        if (argc > 2) fail("usage: ps5-strata-model-check [model.gguf]");
        std::string operation = path.empty() ? "discover-model" : "inspect-model";
        std::string detail;
#ifdef STRATA_NATIVE_DIAGNOSTIC_FIXTURE
        operation = "synthetic-reader-self-test";
        detail = inspect(fixture());
#else
        detail = path.empty() ? discover() : inspect(path);
#endif
        result = "{\"schema\":\"strata-native-model-check-v1\",\"status\":\"ok\",\"operation\":" + quote(operation)
            + ",\"inference_available\":false,\"generated_tokens\":0,\"detail\":" + detail + '}';
    } catch (const std::exception& e) {
        result = "{\"schema\":\"strata-native-model-check-v1\",\"status\":\"error\",\"inference_available\":false,\"generated_tokens\":0,\"error\":" + quote(e.what()) + '}';
        rc = 1;
    }
    puts("STRATA_NATIVE_JSON_BEGIN"); puts(result.c_str()); puts("STRATA_NATIVE_JSON_END"); fflush(stdout);
#ifdef STRATA_PS5_NATIVE_TARGET
    _Exit(rc);
#else
    return rc;
#endif
}
