// SPDX-License-Identifier: GPL-3.0-or-later
// Live status shared by the Strata design and the engine thread.
#pragma once

#include <cstdint>

struct StrataLiveStatus {
    enum State : uint32_t { idle = 0, loading = 1, serving = 2, failed = 3 };
    enum Phase : uint32_t { phase_idle = 0, phase_queued = 1, phase_prefill = 2,
                            phase_decode = 3, phase_done = 4, phase_error = 5 };

    uint32_t state = idle;
    uint32_t phase = phase_idle;
    uint32_t context = 0;
    uint16_t port = 0;
    uint8_t api_key = 0;
    uint8_t streaming = 0;
    char model[64] = {};
    char quant[32] = {};
    char backend[64] = {};
    char gpu[64] = {};
    char error[160] = {};
    char lan[32] = {};
    uint64_t model_bytes = 0;
    uint64_t uptime_s = 0;
    uint64_t requests = 0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    uint64_t clients = 0;
    uint32_t prefill_done = 0;
    uint32_t prefill_total = 0;
    uint32_t last_prompt_tokens = 0;
    uint32_t last_completion_tokens = 0;
    double prefill_tps = 0;
    double ttft_s = 0;
    double decode_tps = 0;
    double total_s = 0;
    double queue_s = 0;
    double encode_s = 0;
    char stop[32] = {};
    float tokens_per_second = 0.0f;
    uint64_t direct_used = 0;
    uint64_t direct_total = 0;
    uint64_t data_free = 0;
    uint64_t data_total = 0;
    uint16_t history[32] = {};
    uint32_t history_head = 0;
};

void strata_live_status(StrataLiveStatus *out);
void strata_live_begin(const char *model, const char *quant, uint64_t model_bytes,
                       uint32_t context);
// The context the engine actually admitted. begin() is called before /data is
// open and therefore before the settings file can be read, so it carries the
// compiled default; the engine thread replaces it with the effective value as
// soon as the file has been parsed, so the dashboard and /health cannot disagree.
void strata_live_context(uint32_t context);
void strata_live_ready(const char *backend, const char *gpu, uint16_t port, bool api_key,
                       bool streaming);
void strata_live_failed(const char *error);
void strata_live_request_start();
void strata_live_prefill_start();
void strata_live_prefill(uint32_t done, uint32_t total);
void strata_live_token();
void strata_live_finished(double queue_s, double encode_s, double prefill_tps, double ttft_s,
                          double decode_tps, double total_s, uint32_t prompt_tokens,
                          uint32_t completion_tokens, const char *stop);
void strata_live_request_error(const char *error);
void strata_live_tick();
