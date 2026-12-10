// SPDX-License-Identifier: MIT
#include "ps5_native/http_server.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace {
using namespace std::chrono_literals;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

struct Started {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false;
    void enter() { { std::lock_guard<std::mutex> lock(mutex); entered = true; } changed.notify_all(); }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        check(changed.wait_for(lock, 3s, [&] { return entered; }), "handler did not start");
    }
};

int connect_client(uint16_t port) {
    const int client = socket(AF_INET, SOCK_STREAM, 0);
    check(client >= 0, "client socket failed");
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    check(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1, "address parse failed");
    check(connect(client, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "connect failed");
    return client;
}
}

int main() {
    try {
        auto started = std::make_shared<Started>();
        std::atomic<bool> saw_cancel{false};
        ps5_native::HttpServer server(0, "strata", [started, &saw_cancel](
                const std::vector<ps5_native::ChatMessage>&, const ps5_native::GenerateOptions& options) {
            started->enter();
            for (int i = 0; i < 1000; ++i) {
                if (options.should_stop && options.should_stop()) {
                    saw_cancel = true;
                    ps5_native::GenerateResult result;
                    result.text = "cancelled";
                    result.stop_reason = "cancel";
                    return result;
                }
                std::this_thread::sleep_for(2ms);
            }
            throw std::runtime_error("shutdown did not request cancellation");
        }, "shutdown-test");
        server.start();
        std::thread client([&] {
            const int fd = connect_client(server.port());
            const char* body = "{\"messages\":[{\"role\":\"user\",\"content\":\"slow\"}],\"max_tokens\":1}";
            const std::string request = std::string("POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: localhost\r\nContent-Type: application/json\r\nContent-Length: ") +
                std::to_string(std::strlen(body)) + "\r\nConnection: close\r\n\r\n" + body;
            size_t sent = 0;
            while (sent < request.size()) {
                const ssize_t n = send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
                if (n <= 0) break;
                sent += size_t(n);
            }
            char buffer[1024];
            while (recv(fd, buffer, sizeof(buffer), 0) > 0) {}
            close(fd);
        });
        started->wait();
        const auto began = std::chrono::steady_clock::now();
        server.stop();
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        client.join();
        server.stop();
        check(elapsed < 1.0, "HTTP shutdown waited for the whole generation");
        check(saw_cancel.load(), "HTTP shutdown did not request cancellation");
        std::puts("{\"schema\":\"strata-native-http-shutdown-v1\",\"status\":\"ok\"}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-http-shutdown-v1\",\"status\":\"error\",\"error\":\"%s\"}\n",
                    error.what());
        return 1;
    }
}
