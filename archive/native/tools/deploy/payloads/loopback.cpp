// Loopback TCP throughput between two threads of one payload, 1.44 MB messages.
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t msg = 1441792; const int count = 1500;
    int ls = socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(29137); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, 1)) { printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-loopback-v1\",\"status\":\"error\"}\nSTRATA_NATIVE_JSON_END\n"); return 0; }
    std::thread server([&] {
        int c = accept(ls, nullptr, nullptr); std::vector<char> buf(msg, 7);
        int sz = 4 << 20; setsockopt(c, SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
        for (int i = 0; i < count; ++i) { size_t done = 0; while (done < msg) { ssize_t n = send(c, buf.data() + done, msg - done, 0); if (n <= 0) return; done += n; } }
        close(c);
    });
    int s = socket(AF_INET, SOCK_STREAM, 0); int sz = 4 << 20; setsockopt(s, SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz);
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    connect(s, (sockaddr*)&a, sizeof a);
    std::vector<char> buf(msg); size_t total = 0; double t0 = now();
    for (int i = 0; i < count; ++i) { size_t done = 0; while (done < msg) { ssize_t n = recv(s, buf.data() + done, msg - done, 0); if (n <= 0) break; done += n; } total += done; }
    double t = now() - t0; server.join(); close(s); close(ls);
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-loopback-v1\",\"status\":\"ok\",\"bytes\":%zu,\"seconds\":%.3f,\"GBps\":%.3f,\"per_msg_ms\":%.3f}\nSTRATA_NATIVE_JSON_END\n", total, t, total / t / 1e9, 1000 * t / count);
    return 0;
}
