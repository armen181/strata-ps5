// SPDX-License-Identifier: MIT
#include "ps5_native/range_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace ps5_native {
namespace {
bool send_all(int s, const void* data, size_t size) {
    size_t done = 0;
    while (done < size) {
#ifdef MSG_NOSIGNAL
        const ssize_t n = send(s, static_cast<const char*>(data) + done, size - done, MSG_NOSIGNAL);
#else
        const ssize_t n = send(s, static_cast<const char*>(data) + done, size - done, 0);
#endif
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += size_t(n);
    }
    return true;
}
bool recv_all(int s, void* data, size_t size) {
    size_t done = 0;
    while (done < size) {
        const ssize_t n = recv(s, static_cast<char*>(data) + done, size - done, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += size_t(n);
    }
    return true;
}
void quiet_socket(int s) {
    int one = 1;
#ifdef SO_NOSIGPIPE
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    int buffer = 4 << 20;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, &buffer, sizeof buffer);
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, &buffer, sizeof buffer);
}

class RangeSource final : public ReadSource {
public:
    RangeSource(std::string host, uint16_t port, uint64_t expected) : host_(std::move(host)), port_(port) {
        info_.path = "range://" + host_ + ":" + std::to_string(port_);
        info_.size = expected;
        connect_locked();   // fail early when the server is absent or serves another file
    }
    ~RangeSource() override { if (socket_ >= 0) close(socket_); }
    const SourceInfo& info() const override { return info_; }
    void read_exact(uint64_t offset, size_t size, void* buffer) override {
        if (size == 0) return;
        if (offset > info_.size || size > info_.size - offset || size > 0xffffffffu)
            throw std::runtime_error("range read outside " + info_.path);
        std::lock_guard<std::mutex> lock(mutex_);
        if (socket_ < 0) connect_locked();
        const RangeRequest request{offset, uint32_t(size), kRangeMagic};
        RangeReply reply{};
        if (!send_all(socket_, &request, sizeof request) || !recv_all(socket_, &reply, sizeof reply) ||
            reply.status != 0 || reply.size != size || !recv_all(socket_, buffer, size)) {
            close(socket_);
            socket_ = -1;
            throw std::runtime_error("range read failed on " + info_.path);
        }
    }
private:
    void connect_locked() {
        const int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) throw std::runtime_error("range socket failed: " + std::string(std::strerror(errno)));
        quiet_socket(s);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port_);
        if (inet_pton(AF_INET, host_.c_str(), &address.sin_addr) != 1) {
            close(s);
            throw std::runtime_error("range host must be an IPv4 address: " + host_);
        }
        RangeHello hello{};
        if (connect(s, reinterpret_cast<sockaddr*>(&address), sizeof address) != 0 ||
            !recv_all(s, &hello, sizeof hello)) {
            close(s);
            throw std::runtime_error("range server unavailable at " + info_.path);
        }
        if (hello.magic != kRangeMagic || hello.version != kRangeVersion || hello.file_size != info_.size) {
            close(s);
            throw std::runtime_error("range server at " + info_.path + " serves another file");
        }
        socket_ = s;
    }
    std::string host_;
    uint16_t port_;
    SourceInfo info_;
    std::mutex mutex_;
    int socket_ = -1;
};

class FallbackSource final : public ReadSource {
public:
    FallbackSource(std::shared_ptr<ReadSource> primary, std::shared_ptr<ReadSource> fallback,
                   std::function<void(const std::string&)> log)
        : primary_(std::move(primary)), fallback_(std::move(fallback)), log_(std::move(log)) {}
    const SourceInfo& info() const override { return fallback_->info(); }
    void read_exact(uint64_t offset, size_t size, void* buffer) override {
        if (!failed_.load(std::memory_order_relaxed)) {
            try {
                primary_->read_exact(offset, size, buffer);
                return;
            } catch (const std::exception& error) {
                if (!failed_.exchange(true) && log_)
                    log_(std::string("remote expert reads disabled, using the local pack: ") + error.what());
            }
        }
        fallback_->read_exact(offset, size, buffer);
    }
private:
    std::shared_ptr<ReadSource> primary_, fallback_;
    std::function<void(const std::string&)> log_;
    std::atomic<bool> failed_{false};
};
} // namespace

bool serve_range_client(int client, int fd, uint64_t file_size) {
    quiet_socket(client);
    const RangeHello hello{file_size, kRangeMagic, kRangeVersion};
    if (!send_all(client, &hello, sizeof hello)) return true;
    std::vector<char> buffer;
    for (;;) {
        RangeRequest request{};
        if (!recv_all(client, &request, sizeof request)) return true;
        if (request.magic != kRangeMagic) return true;
        if (request.size == 0 && request.offset == ~uint64_t(0)) return false;   // stop request
        RangeReply reply{0, request.size};
        if (request.offset > file_size || request.size > file_size - request.offset || request.size > (64u << 20)) {
            reply.status = 1;
            reply.size = 0;
            send_all(client, &reply, sizeof reply);
            return true;
        }
        buffer.resize(request.size);
        size_t done = 0;
        while (done < request.size) {
            const ssize_t n = pread(fd, buffer.data() + done, request.size - done, off_t(request.offset + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { reply.status = 2; reply.size = 0; break; }
            done += size_t(n);
        }
        if (!send_all(client, &reply, sizeof reply)) return true;
        if (reply.status != 0) return true;
        if (!send_all(client, buffer.data(), request.size)) return true;
    }
}

std::unique_ptr<ReadSource> open_range_source(const std::string& host, uint16_t port, uint64_t expected_size) {
    return std::make_unique<RangeSource>(host, port, expected_size);
}

std::unique_ptr<ReadSource> with_fallback(std::shared_ptr<ReadSource> primary, std::shared_ptr<ReadSource> fallback,
                                          std::function<void(const std::string&)> log) {
    return std::make_unique<FallbackSource>(std::move(primary), std::move(fallback), std::move(log));
}
} // namespace ps5_native
