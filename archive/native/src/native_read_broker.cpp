// SPDX-License-Identifier: MIT
// Payload: serves byte ranges of the M.2 expert pack to the title over
// 127.0.0.1 (the title's sandbox cannot open /mnt/ext1). Read-only, one file,
// loopback only. Prints its status JSON at start, then keeps serving until a
// client sends the stop request.
#include "ps5_native/range_server.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef STRATA_BROKER_FILE
#define STRATA_BROKER_FILE "/mnt/ext1/strata-native/models/qwen38-iq2-xs/experts.pack"
#endif
#ifndef STRATA_BROKER_PORT
#define STRATA_BROKER_PORT 29138
#endif

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int fd = open(STRATA_BROKER_FILE, O_RDONLY);
    struct stat st{};
    const char* error = nullptr;
    int listener = -1;
    if (fd < 0 || fstat(fd, &st) != 0) error = "cannot open the pack";
    if (!error) {
        listener = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(STRATA_BROKER_PORT);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (listener < 0 || bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof address) != 0 ||
            listen(listener, 4) != 0)
            error = "cannot listen on 127.0.0.1 (already running?)";
    }
    std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-read-broker-v1\",\"status\":\"%s\","
                "\"file\":\"%s\",\"file_size\":%lld,\"port\":%d,\"error\":\"%s\"}\nSTRATA_NATIVE_JSON_END\n",
                error ? "error" : "ok", STRATA_BROKER_FILE, error ? 0LL : (long long) st.st_size, STRATA_BROKER_PORT,
                error ? error : "");
    if (error) return 0;
    for (;;) {
        const int client = accept(listener, nullptr, nullptr);
        if (client < 0) continue;
        const bool keep = ps5_native::serve_range_client(client, fd, uint64_t(st.st_size));
        close(client);
        if (!keep) break;
    }
    close(listener);
    close(fd);
    return 0;
}
