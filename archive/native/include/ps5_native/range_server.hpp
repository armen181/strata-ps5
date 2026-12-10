// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/replay.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace ps5_native {
// A minimal byte-range protocol over a local TCP socket, so a payload outside
// the title's sandbox can serve reads of a file the title cannot open (the
// expert pack on the M.2). The server only serves ranges inside its one file.
//
// On connect the server sends RangeHello. Each request is a RangeRequest; the
// reply is a RangeReply followed by exactly `size` bytes when status == 0.
constexpr uint32_t kRangeMagic = 0x53524e47u;   // "SRNG"
constexpr uint32_t kRangeVersion = 1;
struct RangeHello { uint64_t file_size; uint32_t magic; uint32_t version; };
struct RangeRequest { uint64_t offset; uint32_t size; uint32_t magic; };
struct RangeReply { uint32_t status; uint32_t size; };

// Serves one connected client until it disconnects or sends a bad request.
// Returns false when the client asked the server to stop (size 0, offset ~0).
bool serve_range_client(int client, int fd, uint64_t file_size);

// Client source: one request in flight, reconnects on the next read after a
// failure. Refuses a server whose file size differs from `expected_size`.
std::unique_ptr<ReadSource> open_range_source(const std::string& host, uint16_t port, uint64_t expected_size);

// Reads from `primary` until it fails once, then from `fallback` for good.
// `log` (may be empty) is told about the switch.
std::unique_ptr<ReadSource> with_fallback(std::shared_ptr<ReadSource> primary, std::shared_ptr<ReadSource> fallback,
                                          std::function<void(const std::string&)> log = {});
} // namespace ps5_native
