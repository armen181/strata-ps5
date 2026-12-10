// SPDX-License-Identifier: MIT
#include "ps5_native/capabilities.hpp"
#include "ps5_native/http_server.hpp"
#include <chrono>
#include <cstdio>
#include <thread>
#include <stdexcept>
#include <string>
int main(int argc, char** argv) {
    try {
        // `--mtp` advertises an MTP pack so the Python test can cover both the
        // available and the unavailable request path.
        const bool mtp = argc > 1 && std::string(argv[1]) == "--mtp";
        ps5_native::HttpServer server(0, "strata", [mtp](const std::vector<ps5_native::ChatMessage>& messages,
                                                      const ps5_native::GenerateOptions& options) {
            if (messages.back().content == "slow")
                std::this_thread::sleep_for(std::chrono::milliseconds(450));
            ps5_native::GenerateResult result;
            result.text = "echo:" + messages.back().content + (options.chat.enable_thinking ? "/think" : "/direct") + "/stop=" + std::to_string(options.stop.size());
            result.prompt_tokens = 3;
            result.completion_tokens = 2;
            result.ids = {11, 22};
            // The stub reports the same accounting fields as the real engine:
            // one of the two emitted tokens advanced the trunk, so prompt +
            // evaluated equals the committed length.
            result.evaluated_tokens = 1;
            result.mtp_enabled = mtp && options.speculation.max_draft_tokens > 0 &&
                                 options.speculation.drafter ==
                                     ps5_native::SpeculationOptions::UseDrafter::mtp;
            result.mtp_drafts = result.mtp_enabled ? 7 : 0;
            result.committed_tokens = 4;
            result.committed_ids = {7, 8, 9, 11};
            // The real engine publishes the effective quality mode and the GPU
            // timestamp state with every response; the stub reports the same
            // shape so a receipt tool can be tested against it.
            result.route_policy = "full";
            result.route_approximate_dropped = 0;
            result.route_tail_skipped = 0;
            result.gpu_timestamps_supported = false;
            result.gpu_timestamp_unavailable = "stub reports no device timestamps";
            result.profile_level = "off";
            if (options.profile_level != ps5_native::GenerateOptions::ProfileLevel::unset ||
                !options.route_trace_entries) {
                result.profile_json =
                    "{\"level\":\"phases\",\"intervals_overlap\":false,\"intervals\":{"
                    "\"request.total\":{\"calls\":1,\"total_s\":0.002,\"min_s\":0.002,\"max_s\":0.002},"
                    "\"request.prefill\":{\"calls\":1,\"total_s\":0.001,\"min_s\":0.001,\"max_s\":0.001},"
                    "\"request.decode\":{\"calls\":1,\"total_s\":0.001,\"min_s\":0.001,\"max_s\":0.001}},"
                    "\"counters\":{\"cache.hits\":0},\"latency_ms\":{},\"notes\":{},\"omitted_series\":0}";
                result.profile_level = "phases";
            }
            result.end = options.max_tokens != 1;
            result.stop_reason = result.end ? "eos" : "length";
            // A streaming request consumes the same incremental callback the
            // real engine drives from sampled tokens.
            if (options.on_text) options.on_text(result.text);
            return result;
        });
        server.set_prefix_cache_cap(1U << 20);
        server.set_mtp_available(mtp);
        // The real title publishes every field the validation tool requires;
        // the stub reports the same shape so the tool is tested against it.
        ps5_native::CapabilityInputs capability_inputs;
        capability_inputs.expert_workers = 4;
        capability_inputs.gpu_timestamps = false;
        capability_inputs.gpu_timestamp_unavailable = "stub reports no device timestamps";
        server.set_health_fields(std::string("\"preset\":\"reference\",\"gpu_hc\":false,"
                                 "\"memory_plan\":{\"required_bytes\":123,\"synthetic\":true},")
                                 + "\"context_tokens\":32768,\"config_source\":\"defaults\","
                                   "\"prefix_cache\":false,\"prefix_cache_note\":\"off\","
                                   "\"mtp\":" + (mtp ? "true" : "false") + ",\"mtp_error\":\"\","
                                   "\"dense_inventory\":{\"planned\":false,\"matrices\":0},"
                                   "\"dense_placement\":{\"agrees\":true,\"matrices\":0},"
                                   "\"gpu_timestamps\":{\"supported\":false,\"valid_bits\":0,"
                                   "\"period_ns\":0,\"unavailable\":\"stub reports no device timestamps\"},"
                                   "\"capabilities\":" + ps5_native::capability_report(capability_inputs).json() +
                                   ",\"config_profile\":\"off\",\"planned_dense_residency\":false,"
                                   "\"io_workers\":4,\"route_tail_rank\":0");
        server.start();
        std::printf("{\"status\":\"ok\",\"port\":%u}\n", unsigned(server.port()));        std::fflush(stdout);
        // Stay alive until the test client is done. The Python test sends
        // SIGTERM; a title would run this on a worker until the app closes.
        for (;;) {
            struct timespec ts {0, 100000000};
            nanosleep(&ts, nullptr);
        }
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
