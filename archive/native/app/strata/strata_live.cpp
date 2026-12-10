// SPDX-License-Identifier: GPL-3.0-or-later
#include "strata_live.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/statvfs.h>

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <unistd.h>

#ifdef __PROSPERO__
extern "C" int64_t sceKernelGetDirectMemorySize(void);
extern "C" int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment,
                                                  int64_t *at, size_t *bytes);
#endif

namespace
{
std::mutex g_mutex;
StrataLiveStatus g_status;
std::chrono::steady_clock::time_point g_started;
std::chrono::steady_clock::time_point g_active_until;
std::chrono::steady_clock::time_point g_request_start;
std::chrono::steady_clock::time_point g_prefill_start;
std::chrono::steady_clock::time_point g_first_token;
std::chrono::steady_clock::time_point g_last_token;
uint64_t g_last_tokens = 0;
uint32_t g_request_tokens = 0;
bool g_decode_started = false;

std::string lan_address()
{
    struct ifaddrs *list = nullptr;
    if (getifaddrs(&list) != 0)
        return "0.0.0.0";
    std::string best;
    for (struct ifaddrs *it = list; it != nullptr; it = it->ifa_next)
    {
        if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET)
            continue;
        if ((it->ifa_flags & IFF_UP) == 0 || (it->ifa_flags & IFF_LOOPBACK) != 0)
            continue;
        char text[INET_ADDRSTRLEN] = {};
        const auto *address = reinterpret_cast<const sockaddr_in *>(it->ifa_addr);
        if (inet_ntop(AF_INET, &address->sin_addr, text, sizeof(text)) == nullptr)
            continue;
        if (std::strncmp(text, "127.", 4) == 0)
            continue;
        best = text;
        break;
    }
    freeifaddrs(list);
    return best.empty() ? "0.0.0.0" : best;
}
} // namespace

void strata_live_status(StrataLiveStatus *out)
{
    if (!out)
        return;
    std::lock_guard<std::mutex> lock(g_mutex);
    *out = g_status;
}

void strata_live_begin(const char *model, const char *quant, uint64_t model_bytes, uint32_t context)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_status = StrataLiveStatus{};
    g_status.state = StrataLiveStatus::loading;
    g_status.model_bytes = model_bytes;
    g_status.context = context;
    g_status.port = 8080;
    std::snprintf(g_status.model, sizeof(g_status.model), "%s", model ? model : "");
    std::snprintf(g_status.quant, sizeof(g_status.quant), "%s", quant ? quant : "");
    std::snprintf(g_status.lan, sizeof(g_status.lan), "%s", lan_address().c_str());
    g_started = std::chrono::steady_clock::now();
    g_active_until = g_started;
    g_last_tokens = 0;
}

void strata_live_context(uint32_t context)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_status.context = context;
}

void strata_live_ready(const char *backend, const char *gpu, uint16_t port, bool api_key,
                       bool streaming)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_status.state = StrataLiveStatus::serving;
    g_status.port = port;
    g_status.api_key = api_key ? 1 : 0;
    g_status.streaming = streaming ? 1 : 0;
    std::snprintf(g_status.backend, sizeof(g_status.backend), "%s", backend ? backend : "");
    std::snprintf(g_status.gpu, sizeof(g_status.gpu), "%s", gpu ? gpu : "");
    const std::string lan = lan_address();
    if (!lan.empty() && lan != "0.0.0.0")
        std::snprintf(g_status.lan, sizeof(g_status.lan), "%s", lan.c_str());
    g_status.uptime_s = uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
                                     std::chrono::steady_clock::now() - g_started)
                                     .count());
}

void strata_live_failed(const char *error)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_status.state = StrataLiveStatus::failed;
    std::snprintf(g_status.error, sizeof(g_status.error), "%s", error ? error : "");
    g_status.uptime_s = uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
                                     std::chrono::steady_clock::now() - g_started)
                                     .count());
}

void strata_live_request_start()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    ++g_status.requests;
    g_status.phase = StrataLiveStatus::phase_queued;
    g_status.prefill_done = 0;
    g_status.prefill_total = 0;
    g_status.prefill_tps = 0;
    g_status.ttft_s = 0;
    g_status.decode_tps = 0;
    g_status.total_s = 0;
    g_status.stop[0] = 0;
    g_request_start = std::chrono::steady_clock::now();
    g_prefill_start = g_request_start;
    g_first_token = g_request_start;
    g_last_token = g_request_start;
    g_request_tokens = 0;
    g_decode_started = false;
    g_active_until = g_request_start + std::chrono::seconds(5);
}

void strata_live_prefill_start()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_prefill_start = std::chrono::steady_clock::now();
    g_status.phase = StrataLiveStatus::phase_prefill;
    g_status.prefill_done = 0;
    g_status.prefill_total = 0;
    g_status.prefill_tps = 0;
}

void strata_live_prefill(uint32_t done, uint32_t total)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto now = std::chrono::steady_clock::now();
    g_status.phase = StrataLiveStatus::phase_prefill;
    g_status.prefill_done = done;
    g_status.prefill_total = total;
    g_status.prompt_tokens = done;
    const double elapsed = std::chrono::duration<double>(now - g_prefill_start).count();
    g_status.prefill_tps = elapsed > 0 ? double(done) / elapsed : 0;
    g_active_until = now + std::chrono::seconds(5);
}

void strata_live_token()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto now = std::chrono::steady_clock::now();
    if (!g_decode_started) {
        g_decode_started = true;
        g_first_token = now;
        g_status.ttft_s = std::chrono::duration<double>(now - g_request_start).count();
    }
    g_last_token = now;
    ++g_request_tokens;
    ++g_status.completion_tokens;
    g_status.phase = StrataLiveStatus::phase_decode;
    const double elapsed = std::chrono::duration<double>(g_last_token - g_first_token).count();
    if (g_request_tokens > 1 && elapsed > 0)
        g_status.decode_tps = double(g_request_tokens - 1) / elapsed;
    g_active_until = now + std::chrono::seconds(5);
}

void strata_live_finished(double queue_s, double encode_s, double prefill_tps, double ttft_s,
                          double decode_tps, double total_s, uint32_t prompt_tokens,
                          uint32_t completion_tokens, const char *stop)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_status.phase = StrataLiveStatus::phase_done;
    g_status.queue_s = queue_s;
    g_status.encode_s = encode_s;
    g_status.prefill_tps = prefill_tps;
    g_status.ttft_s = ttft_s;
    g_status.decode_tps = decode_tps;
    g_status.total_s = total_s;
    g_status.last_prompt_tokens = prompt_tokens;
    g_status.last_completion_tokens = completion_tokens;
    std::snprintf(g_status.stop, sizeof(g_status.stop), "%s", stop ? stop : "");
    g_status.clients = 0;
}

void strata_live_request_error(const char *error)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_status.phase = StrataLiveStatus::phase_error;
    std::snprintf(g_status.error, sizeof(g_status.error), "%s", error ? error : "");
    g_status.clients = 0;
}

void strata_live_tick()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto now = std::chrono::steady_clock::now();
    g_status.uptime_s = uint64_t(std::chrono::duration_cast<std::chrono::seconds>(now - g_started).count());
    g_status.clients = (g_status.phase == StrataLiveStatus::phase_prefill ||
                        g_status.phase == StrataLiveStatus::phase_decode ||
                        g_status.phase == StrataLiveStatus::phase_queued) ? 1 : 0;

#ifdef __PROSPERO__
    const int64_t total = sceKernelGetDirectMemorySize();
    int64_t at = 0;
    size_t available = 0;
    if (total > 0) {
        uint64_t free_total = 0;
        int64_t cursor = 0;
        for (int range = 0; range < 64 && cursor < total; ++range) {
            int64_t range_at = 0;
            size_t range_bytes = 0;
            if (sceKernelAvailableDirectMemorySize(cursor, total, 0x10000, &range_at, &range_bytes) != 0)
                break;
            free_total += range_bytes;
            if (range_at + int64_t(range_bytes) <= cursor) break;
            cursor = range_at + int64_t(range_bytes);
        }
        g_status.direct_total = uint64_t(total);
        g_status.direct_used = uint64_t(total) > free_total ? uint64_t(total) - free_total : 0;
    }
#else
    g_status.direct_total = 0;
    g_status.direct_used = 0;
#endif

    struct statvfs vfs = {};
    if (statvfs("/data", &vfs) == 0)
    {
        g_status.data_total = uint64_t(vfs.f_blocks) * vfs.f_frsize;
        g_status.data_free = uint64_t(vfs.f_bavail) * vfs.f_frsize;
    }
    const uint64_t delta = g_status.completion_tokens - g_last_tokens;
    g_last_tokens = g_status.completion_tokens;
    g_status.history[g_status.history_head] = uint16_t(std::min<uint64_t>(delta, 65535));
    g_status.history_head = (g_status.history_head + 1) % 32;
    uint64_t recent = 0;
    for (int i = 0; i < 5; ++i) {
        recent += g_status.history[(g_status.history_head + 32 - 1 - i) % 32];
    }
    g_status.tokens_per_second = float(recent) / 5.0f;
}
