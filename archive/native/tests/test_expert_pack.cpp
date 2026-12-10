// SPDX-License-Identifier: MIT
// The expert pack must give exactly the bytes of the three-read path, refuse a
// pack built for another layout, and never validate a partial build.
#include "ps5_native/expert_pack.hpp"
#include "ps5_native/range_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ps5_native;

namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

std::string make_file(const std::string& path, size_t size, uint32_t seed) {
    std::vector<uint8_t> data(size);
    uint32_t x = seed;
    for (auto& b : data) { x = x * 1664525u + 1013904223u; b = uint8_t(x >> 24); }
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check(fd >= 0, "cannot create test source");
    check(write(fd, data.data(), data.size()) == ssize_t(data.size()), "cannot write test source");
    close(fd);
    return path;
}

// Two layers with roles on both shards and sizes that are not multiples of 4.
std::vector<ExpertLayer> layers() {
    std::vector<ExpertLayer> out(2);
    out[0].experts = 5;
    out[0].roles = {{{0, 101, 60, 0, 3, 5, 12}, {1, 7, 30, 1, 5, 3, 10}, {0, 4096, 74, 17, 256, 1, 74}}};
    out[1].experts = 3;
    out[1].roles = {{{1, 9000, 42, 0, 6, 7, 6}, {0, 20000, 18, 1, 2, 9, 2}, {1, 30001, 22, 17, 22, 1, 22}}};
    return out;
}

std::vector<std::vector<uint8_t>> read_all(ExpertStream& stream, const std::vector<ExpertLayer>& ls) {
    std::vector<std::vector<uint8_t>> out;
    for (uint32_t l = 0; l < ls.size(); ++l)
        for (uint32_t e = 0; e < ls[l].experts; ++e) {
            std::future<ExpertLease> f;
            check(stream.try_submit(l, e, f), "unexpected backpressure");
            auto lease = f.get();
            const auto* p = static_cast<const uint8_t*>(lease.data());
            out.emplace_back(p, p + expert_stage_bytes(ls[l]));
        }
    return out;
}
} // namespace

int main() {
    try {
        char dir[] = "/tmp/ps5-expert-pack-XXXXXX";
        check(mkdtemp(dir) != nullptr, "mkdtemp failed");
        const std::string base = dir;
        std::vector<std::shared_ptr<ReadSource>> sources = {
            open_read_only_file(make_file(base + "/s0.bin", 64 << 10, 1)),
            open_read_only_file(make_file(base + "/s1.bin", 64 << 10, 2))};
        const auto ls = layers();
        const auto layout = expert_pack_layout(ls);
        const std::string pack = base + "/experts.pack";
        check(!expert_pack_valid(pack, layout), "a missing pack validated");
        build_expert_pack(pack, ls, sources, layout);
        check(expert_pack_valid(pack, layout), "a fresh pack did not validate");
        check(access((pack + ".part").c_str(), F_OK) != 0, "the partial file was left behind");

        ExpertStreamConfig plain; plain.slots = 2; plain.workers = 1;
        ExpertStream reference(ls, sources, plain);
        ExpertStreamConfig packed = plain;
        packed.pack = open_read_only_file(pack);
        packed.pack_offsets = layout.offset;
        packed.pack_strides = layout.stride;
        ExpertStream from_pack(ls, sources, packed);
        const auto a = read_all(reference, ls), b = read_all(from_pack, ls);
        check(a.size() == b.size(), "expert count differs");
        for (size_t i = 0; i < a.size(); ++i) check(a[i] == b[i], "pack slot bytes differ from the role reads");

        // Batched pack reads give the same bytes.
        packed.batch_requests = 9;
        ExpertStream batched(ls, sources, packed);
        const auto c = read_all(batched, ls);
        for (size_t i = 0; i < a.size(); ++i) check(a[i] == c[i], "batched pack bytes differ");

        // A second copy through the range server: a server for another file
        // size is refused, two readers give the same bytes, and a failing
        // primary falls back to the local pack (logged once).
        {
            const int listener = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in address{}; address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            check(listener >= 0 && bind(listener, (sockaddr*)&address, sizeof address) == 0 && listen(listener, 2) == 0,
                  "cannot listen for the range server");
            socklen_t length = sizeof address;
            getsockname(listener, (sockaddr*)&address, &length);
            const uint16_t port = ntohs(address.sin_port);
            const int file = open(pack.c_str(), O_RDONLY);
            std::thread server([&] {
                for (int n = 0; n < 2; ++n) {
                    const int client = accept(listener, nullptr, nullptr);
                    if (client < 0) return;
                    serve_range_client(client, file, layout.file_bytes);
                    close(client);
                }
            });
            bool refused = false;
            try { (void)open_range_source("127.0.0.1", port, layout.file_bytes + 1); }
            catch (const std::exception&) { refused = true; }
            check(refused, "a range server for another file size was accepted");
            {
                std::shared_ptr<ReadSource> remote = open_range_source("127.0.0.1", port, layout.file_bytes);
                ExpertStreamConfig dual = packed;
                dual.batch_requests = 0; dual.workers = 2; dual.slots = 4;
                dual.pack2 = with_fallback(remote, open_read_only_file(pack));
                ExpertStream two(ls, sources, dual);
                const auto d = read_all(two, ls);
                for (size_t i = 0; i < a.size(); ++i) check(a[i] == d[i], "two-reader pack bytes differ");
            }   // the client closes; the server thread finishes
            server.join();
            close(listener);
            close(file);

            struct Broken final : ReadSource {
                SourceInfo i;
                explicit Broken(uint64_t size) { i.path = "broken"; i.size = size; }
                const SourceInfo& info() const override { return i; }
                void read_exact(uint64_t, size_t, void*) override { throw std::runtime_error("server gone"); }
            };
            int logged = 0;
            ExpertStreamConfig failing = packed;
            failing.batch_requests = 0; failing.workers = 2; failing.slots = 4;
            failing.pack2 = with_fallback(std::make_shared<Broken>(layout.file_bytes), open_read_only_file(pack),
                                          [&](const std::string&) { ++logged; });
            ExpertStream fallback(ls, sources, failing);
            const auto e = read_all(fallback, ls);
            for (size_t i = 0; i < a.size(); ++i) check(a[i] == e[i], "fallback pack bytes differ");
            check(logged <= 1, "the fallback switch was logged more than once");
        }
        // Another layout (one role moved) must not accept this pack.
        auto other = ls;
        other[1].roles[0].offset += 4;
        check(!expert_pack_valid(pack, expert_pack_layout(other)), "a pack for another layout validated");
        // A header that is not complete must not validate.
        {
            const int fd = open(pack.c_str(), O_WRONLY);
            check(fd >= 0, "cannot reopen pack");
            const uint32_t zero = 0;
            check(pwrite(fd, &zero, sizeof zero, 16 + 8 + 8 + 4) == ssize_t(sizeof zero), "cannot clear flag");
            close(fd);
            check(!expert_pack_valid(pack, layout), "an incomplete pack validated");
        }
        std::puts("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-expert-pack-check-v1\",\"status\":\"ok\"}"
                  "\nSTRATA_NATIVE_JSON_END");
        return 0;
    } catch (const std::exception& e) {
        std::printf("expert-pack test failed: %s\n", e.what());
        return 1;
    }
}
