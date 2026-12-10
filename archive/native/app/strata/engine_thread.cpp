// SPDX-License-Identifier: MIT
// The Strata engine thread: open /data, bring up RADV, load the Qwen model,
// and serve the OpenAI-compatible API while the UI stays on the main thread.
#include "ps5_native/http_server.hpp"
#include "ps5_native/gpu_preset.hpp"
#include "ps5_native/memory_plan.hpp"
#include "ps5_native/strata_engine.hpp"
#include "ps5_native/capabilities.hpp"
#include "ps5_native/title_config.hpp"
#include "ps5_native/kernel_bench.hpp"

#include "strata_live.h"

#include <vulkan/vulkan.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/param.h>
#include <sys/cpuset.h>
#include <sys/sysctl.h>
#include <sys/statvfs.h>

static std::string live_health_fields();
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>
#include <sys/stat.h>

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance, const char *);
extern "C" int sceNetInit(void);
#ifdef __PROSPERO__
extern "C" int sceKernelLoadStartModule(const char *, size_t, const void *, unsigned, const void *, int *);
extern "C" int sceKernelDlsym(int, const char *, void **);
extern "C" int sceKernelAprResolveFilepathsToIds(const char *const *, uint32_t, uint32_t *, uint32_t *);
extern "C" int sceKernelAprGetFileSize(uint32_t, uint64_t *);
extern "C" int sceKernelAprSubmitCommandBufferAndGetResult(void *, uint64_t, void *, uint32_t *);
extern "C" int sceKernelAprWaitCommandBuffer(uint32_t);
extern "C" const char *sceKernelGetFsSandboxRandomWord(void);
#endif

namespace {

// build_engine.sh writes this header from the engine archives and app sources
// before compiling, so /health and every response identify the same inputs.
#if defined(__has_include)
#  if __has_include("strata_build_id.h")
#    include "strata_build_id.h"
#  endif
#endif
#ifndef STRATA_NATIVE_BUILD_ID
#define STRATA_NATIVE_BUILD_ID "native-dev"
#endif

constexpr const char *kModelName = "Qwen3.8-Flash-Next";
constexpr const char *kBuildId = STRATA_NATIVE_BUILD_ID;
constexpr const char *kQuant = "IQ2_XS";
constexpr uint64_t kModelBytes = 68026093024ULL;
constexpr uint32_t kContext = 32768;
// Target model identity, from models/iq2-xs.json. These are the shard SHA-256
// values the transfer verified on the console; the title does not rehash 68 GB
// at serve time, so /health reports them as the target manifest identity rather
// than as a fresh verification.
constexpr const char *kModelSha256 =
    "shard1:92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7,"
    "shard2:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";
// The title's device-stage selection is explicit and reported. STRATA_GPU_PRESET
// names one of the presets in gpu_preset.hpp; the reference preset (every device
// stage off) remains the default so the deployed title is unchanged unless the
// caller asks for a measured candidate. A rejected name is logged and falls
// back to the reference instead of silently running something else.
constexpr const char *kDefaultPreset = "reference";

constexpr const char *kCandidates[] = {
    "/mnt/ext1/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/proc/1/root/mnt/ext1/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/download0/strata-models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/download0/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/download0/hui/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/user/strata-models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/user/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/mnt/usb0/strata-models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/mnt/ext0/strata-models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/app0/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/data/strata/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
};
constexpr const char *kLog = "/download0/hui/dev/engine.log";

void log_line(const char *text) {
    FILE *f = std::fopen("/data/strata/engine.log", "a");
    if (!f) f = std::fopen(kLog, "a");
    if (!f) return;
    std::fprintf(f, "%s\n", text);
    std::fclose(f);
}

// Reads the title's settings file. A console title has no shell environment, so
// this file is how a preset, an MTP pack, the prefix cache and the context are
// selected; environment variables still override it for development.
// The settings file is operator input, so its values are escaped before they
// are embedded in the JSON that /health returns.
std::string json_escape(const std::string &text) {
    std::string out;
    for (char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

std::string read_text_file(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return std::string();
    std::string out;
    char buffer[4096];
    size_t n;
    while ((n = std::fread(buffer, 1, sizeof(buffer), f)) > 0) out.append(buffer, n);
    std::fclose(f);
    return out;
}

bool data_open() {
    mkdir("/data/strata", 0777);
    DIR *d = opendir("/data/strata");
    if (!d) return false;
    closedir(d);
    return true;
}

void open_data() {
    if (data_open()) {
        log_line("data open");
        return;
    }
    char request[64];
    const int n = std::snprintf(request, sizeof(request), "{\"PID\":%d}\n", int(getpid()));
    const int fd = ::open("/download0/etahen_jailbreak", O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd >= 0) {
        (void)write(fd, request, size_t(n));
        close(fd);
    }
    for (int i = 0; i < 40; ++i) {
        usleep(250000);
        if (data_open()) {
            log_line("data opened by the HEN");
            return;
        }
    }
    log_line("data still closed; run strata_mount.elf and check etaHEN");
}


// A model named by engine.conf: the first shard must exist, and the second too
// when the name says the model is split in two. Sizes are not fixed here.
bool ready_configured(const std::string &path) {
    struct stat first;
    if (stat(path.c_str(), &first) != 0 || first.st_size <= 0) return false;
    const std::string marker = "-00001-of-00002.gguf";
    const size_t at = path.rfind(marker);
    if (at == std::string::npos) return true;
    std::string second(path);
    second.replace(at, marker.size(), "-00002-of-00002.gguf");
    struct stat rest;
    return stat(second.c_str(), &rest) == 0 && rest.st_size > 0;
}

uint64_t configured_model_bytes(const std::string &path) {
    uint64_t total = 0;
    struct stat st;
    if (stat(path.c_str(), &st) == 0) total += uint64_t(st.st_size);
    const std::string marker = "-00001-of-00002.gguf";
    const size_t at = path.rfind(marker);
    if (at != std::string::npos) {
        std::string second(path);
        second.replace(at, marker.size(), "-00002-of-00002.gguf");
        if (stat(second.c_str(), &st) == 0) total += uint64_t(st.st_size);
    }
    return total;
}

// apr_probe: does the PS5 game I/O path (APR) accept these files in this process?
// Logs only; nothing is read through it. EOPNOTSUPP (45) means not for this file.
void apr_probe(const std::string &model, const std::string &pack) {
#ifdef __PROSPERO__
    char line[640];
    // System libraries live under the sandbox's random word inside a title.
    const char *word = sceKernelGetFsSandboxRandomWord();
    const std::string lib = std::string("/") + (word ? word : "system") + "/common/lib/libSceAmpr.sprx";
    int start = 0;
    const int module = sceKernelLoadStartModule(lib.c_str(), 0, nullptr, 0, nullptr, &start);
    std::snprintf(line, sizeof(line), "apr probe: %s module %d start %d", lib.c_str(), module, start);
    log_line(line);
    const char *names[] = {"sceAmprAprCommandBufferConstructor", "sceAmprAprCommandBufferDestructor",
                           "sceAmprCommandBufferSetBuffer", "sceAmprAprCommandBufferReadFile"};
    void *fn[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 4; ++i) {
        const int rc = module >= 0 ? sceKernelDlsym(module, names[i], &fn[i]) : module;
        std::snprintf(line, sizeof(line), "apr probe: dlsym %s rc %d", names[i], rc);
        log_line(line);
    }
    std::string second = model;
    const std::string marker = "-00001-of-00002.gguf";
    const size_t at = second.rfind(marker);
    if (at != std::string::npos) second.replace(at, marker.size(), "-00002-of-00002.gguf");
    uint32_t pack_id = 0;
    for (const std::string &path : {std::string("/app0/eboot.bin"), std::string("/data/strata/engine.conf"),
                                    model, second, pack}) {
        if (path.empty()) continue;
        const char *list[1] = {path.c_str()};
        uint32_t id = 0, bad = 0;
        errno = 0;
        const int rc = sceKernelAprResolveFilepathsToIds(list, 1, &id, &bad);
        const int err = errno;
        uint64_t size = 0;
        const int size_rc = rc == 0 ? sceKernelAprGetFileSize(id, &size) : -1;
        std::snprintf(line, sizeof(line), "apr probe: resolve %s rc %d errno %d id %u size_rc %d bytes %llu",
                      path.c_str(), rc, err, id, size_rc, static_cast<unsigned long long>(size));
        log_line(line);
        if (rc == 0 && path == pack) pack_id = id;
    }
    if (!pack_id || !fn[0] || !fn[2] || !fn[3]) return;
    // One 2 MiB read through APR, compared with pread of the same range.
    typedef int (*ctor_fn)(void *, void *, void *);
    typedef int (*setbuf_fn)(void *, void *, uint32_t);
    typedef int (*read_fn)(void *, void *, void *, uint32_t, void *, uint64_t, uint64_t);
    typedef int (*dtor_fn)(void *);
    alignas(64) static uint8_t cb[256];
    static uint32_t cmd[16384] __attribute__((aligned(4096)));
    const uint64_t bytes = 2u << 20, offset = 1234ull << 20;
    std::vector<uint8_t> dst(bytes + 4096), ref(bytes);
    uint8_t *d = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(dst.data()) + 4095) & ~uintptr_t(4095));
    std::memset(cb, 0, sizeof(cb));
    std::memset(d, 0xA5, bytes);
    int r1 = reinterpret_cast<ctor_fn>(fn[0])(cb, cb + 0x18, cb + 0x20);
    int r2 = reinterpret_cast<setbuf_fn>(fn[2])(cb, cmd, sizeof(cmd));
    int r3 = reinterpret_cast<read_fn>(fn[3])(cb, cb + 0x18, cb + 0x20, pack_id, d, bytes, offset);
    struct { int32_t result; uint32_t error_offset; } result = {-1, 0};
    uint32_t id = 0;
    int s = -1, w = -1;
    double ms = 0;
    if (r1 == 0 && r2 == 0 && r3 == 0) {
        const auto t0 = std::chrono::steady_clock::now();
        s = sceKernelAprSubmitCommandBufferAndGetResult(cb, 0, &result, &id);
        if (s == 0) w = sceKernelAprWaitCommandBuffer(id);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    const int fd = ::open(pack.c_str(), O_RDONLY);
    const ssize_t got = fd >= 0 ? pread(fd, ref.data(), bytes, off_t(offset)) : -1;
    if (fd >= 0) close(fd);
    std::snprintf(line, sizeof(line),
                  "apr probe: read ctor %d setbuf %d readfile %d submit %d errno %d wait %d result %d err_off %u "
                  "%.3f ms same %s", r1, r2, r3, s, errno, w, result.result, result.error_offset, ms,
                  got == ssize_t(bytes) && std::memcmp(ref.data(), d, bytes) == 0 ? "yes" : "no");
    log_line(line);
    if (fn[1]) reinterpret_cast<dtor_fn>(fn[1])(cb);
#else
    (void)model; (void)pack;
#endif
}

bool ready(const char *path) {
    struct stat first;
    if (stat(path, &first) != 0 || first.st_size != 39225954592LL) return false;
    std::string second(path);
    const std::string marker = "-00001-of-00002.gguf";
    const size_t at = second.rfind(marker);
    if (at == std::string::npos) return false;
    second.replace(at, marker.size(), "-00002-of-00002.gguf");
    struct stat rest;
    return stat(second.c_str(), &rest) == 0 && rest.st_size == 28800138432LL;
}

void run() {
    log_line("engine thread start");
    open_data();
    log_line("before sceNetInit");
    if (sceNetInit() < 0) log_line("sceNetInit failed");
    log_line("after sceNetInit");
    try {
        ps5_native::VulkanCompute gpu(vk_icdGetInstanceProcAddr);
        log_line(("vulkan: " + gpu.device_name()).c_str());
        // Settings, in increasing precedence: defaults, the title's file, the
        // environment (development only). Every source is logged, and the
        // effective values go to /health.
        ps5_native::TitleConfig title;
        ps5_native::TitleConfigParse parsed;
        std::string config_path;
        for (const char *path : {"/data/strata/engine.conf", "/download0/hui/dev/engine.conf"}) {
            const std::string text = read_text_file(path);
            if (text.empty()) continue;
            parsed = ps5_native::parse_title_config_full(text);
            title = parsed.config;
            config_path = path;
            break;
        }
        for (const auto &note : parsed.notes)
            log_line(("engine.conf: " + note).c_str());
        // A key this build recognizes but cannot honour is logged separately: it
        // is not a typo, and a receipt must not read it as an applied setting.
        for (const auto &entry : parsed.unsupported)
            log_line(("engine.conf unsupported: " + entry).c_str());
        std::string config_source = config_path.empty() ? "defaults" : config_path;
        if (const char *value = std::getenv("STRATA_GPU_PRESET"); value && *value) {
            title.gpu_preset = value;
            config_source += "+env:gpu_preset";
        }
        if (const char *value = std::getenv("STRATA_MTP_PACK"); value && *value) {
            title.mtp_pack = value;
            config_source += "+env:mtp_pack";
        }
        if (std::getenv("STRATA_PREFIX_CACHE")) {
            title.prefix_cache = true;
            config_source += "+env:prefix_cache";
        }
        // /health must describe the effective values, including an environment
        // override, not just what the file said.
        parsed.config = title;
        log_line(("engine.conf: " + config_source + " preset=" + title.gpu_preset +
                  " mtp=" + (title.mtp_pack.empty() ? std::string("off") : title.mtp_pack) +
                  " prefix_cache=" + (title.prefix_cache ? "on" : "off") +
                  " context=" + std::to_string(title.context_tokens)).c_str());

        ps5_native::Qwen4ExpSession::Config config;
        config.max_tokens = 32;
        config.context_tokens = title.context_tokens;
        // R03/R17: opt-in controls, each defaulting to the previous behaviour.
        config.planned_dense_residency = title.planned_dense_residency;
        config.expert_cache_layer_partitioned = title.expert_cache_policy != "global";
        // The compiled default is set first so engine.conf can override it
        // (before, the default was assigned after this and io_workers was ignored).
        config.expert_workers = 4;
        if (title.io_workers) config.expert_workers = title.io_workers;
        // io_depth: one reader submits up to this many expert reads together
        // through kernel AIO. 0 keeps the per-role blocking reads.
        config.expert_batch_requests = title.io_depth;
        config.prefill_layer_major_tokens = title.prefill_layer_major;
        config.expert_group = title.expert_group;
        config.expert_slot_classes_proportional = title.expert_slot_classes == "proportional";
        config.cpu_workers = title.cpu_workers;
        config.memory_reserve = size_t(title.memory_reserve_mib) << 20;
        config.expert_pack = title.expert_pack;
        config.expert_pack_remote = title.expert_pack_remote;
        config.expert_pack2 = title.expert_pack2;
        config.expert_pack_build = title.expert_pack_build;
        gpu.set_fast_gemv(title.fast_gemv);
        config.expert_predict = title.expert_predict;
        config.log = [](const std::string& line) { log_line(line.c_str()); };
        if (title.expert_staging_mib) {
            config.expert_stage_budget = size_t(title.expert_staging_mib) << 20;
            // With the memory plan this is the requested tier; the plan grants
            // what fits and publishes it (memory_plan.staging_bytes/expert_slots).
            config.expert_stage_request = size_t(title.expert_staging_mib) << 20;
        }
        if (title.expert_cache_mib) config.expert_cache_bytes = size_t(title.expert_cache_mib) << 20;
        // R14: the approximate route policy is a title setting, named in /health
        // and in every response, and off unless the file asks for it.
        config.route_tail_rank = title.route_tail_rank;
        config.route_entry_cap = title.verify_entry_cap;
        config.route_rank_fold = title.verify_rank_fold;
        config.use_memory_plan = true;
        // Explicit device-stage selection. The default is the unchanged CPU
        // reference path; a candidate is chosen by name and published in
        // /health, the engine log and every chat response.
        const std::string preset = title.gpu_preset;
        if (!ps5_native::apply_gpu_preset(config, preset)) {
            log_line(("unknown gpu_preset '" + preset + "'; using reference").c_str());
            (void)ps5_native::apply_gpu_preset(config, kDefaultPreset);
        }
        // The effective settings are published verbatim, so another agent can
        // read /health instead of trusting the file on the console.
        const std::string config_fields = ps5_native::title_config_json(parsed);
        const std::string preset_fields = ps5_native::preset_json(config) +
            ",\"model_sha256\":\"" + (title.model.empty() ? std::string(kModelSha256) : std::string()) + "\"" +
            ",\"model_bytes\":" + std::to_string(title.model.empty() ? kModelBytes : configured_model_bytes(title.model)) +
            ",\"model_quant\":\"" + json_escape(title.model.empty() ? std::string(kQuant) : title.model_quant) + "\"" +
            ",\"context_tokens\":" + std::to_string(config.context_tokens) +
            ",\"config_source\":\"" + json_escape(config_source) + "\"" +
            ",\"mtp_pack\":\"" + json_escape(title.mtp_pack) + "\"";
        log_line(("gpu preset: " + ps5_native::preset_name(config) + " (" + preset_fields + ")").c_str());
        // `strata_live_begin` ran before /data was open and could only report the
        // compiled default. Publish the context the engine actually admits now,
        // from the same variable that drives the session, so the dashboard and
        // /health cannot disagree.
        strata_live_context(config.context_tokens);
        if (title.kernel_bench) {
            try {
                for (const auto &line : ps5_native::run_kernel_bench(gpu)) log_line(line.c_str());
            } catch (const std::exception &error) {
                log_line((std::string("kernel bench failed: ") + error.what()).c_str());
            }
        }
        log_line("before engine construction");
        std::string model;
        for (int second = 0; second < 14400 && model.empty(); ++second) {
            if (!title.model.empty()) {
                // engine.conf names the model: wait for that path only (it may
                // appear after launch, e.g. a mount made by a payload).
                if (ready_configured(title.model)) { model = title.model; break; }
                if (second % 60 == 0) {
                    char line[640];
                    std::snprintf(line, sizeof(line), "waiting for the configured model %s errno=%d",
                                  title.model.c_str(), errno);
                    log_line(line);
                }
                usleep(1000000);
                continue;
            }
            for (const char *candidate : kCandidates) {
                if (ready(candidate)) { model = candidate; break; }
            }
            if (second == 0) {
                for (const char *candidate : kCandidates) {
                    char line[512];
                    std::snprintf(line, sizeof(line), "candidate %s errno=%d", candidate, errno);
                    log_line(line);
                }
            }
            if (model.empty()) {
                if (second % 60 == 0) log_line("waiting for a title-visible model path");
                usleep(1000000);
            }
        }
        if (model.empty()) {
            log_line("model not visible to the title");
            strata_live_failed("model not visible to the title");
            return;
        }
        log_line(("model path: " + model).c_str());
        if (title.apr_probe) apr_probe(model, title.expert_pack);
#ifdef STRATA_ENGINE_PROBE
        log_line("PROBE complete; not loading the model");
        return;
#endif
        ps5_native::StrataEngine engine(gpu, model, config);
        // R01: the configured profile level, applied to every request that does
        // not override it.
        {
            ps5_native::Profile::Level level = ps5_native::Profile::Level::off;
            (void)ps5_native::Profile::parse_level(title.profile, level);
            engine.set_profile_level(level);
        }
        log_line("model loaded");
        // The plan the session actually applied, published on /health so a
        // receipt can compare admission with live allocation instead of reading
        // the source. Written once: the plan does not change at runtime.
        const std::string memory_plan_fields = ps5_native::memory_plan_json(engine.session().memory_plan());
        log_line(("memory plan: " + memory_plan_fields).c_str());
        // R03: the enumerated dense inventory and the placement the plan settled
        // on. Published as summaries so /health stays small; the per-matrix list
        // is available from a request's response when it asks for it.
        const std::string dense_fields = ",\"dense_inventory\":" +
            engine.session().dense_inventory().summary_json() +
            ",\"dense_placement\":" + engine.session().dense_placement().summary_json();
        log_line(("dense inventory: " + engine.session().dense_inventory().summary_json()).c_str());


        // MTP drafting is opt-in: a native pack written by
        // tools/pack_mtp_native.py, named by engine.conf or STRATA_MTP_PACK.
        // Without a pack the engine never constructs the drafter, so the default
        // path is unchanged and a request cannot ask for it.
        bool mtp_loaded = false;
        std::string mtp_error;
        uint64_t mtp_pack_bytes = 0, mtp_resident_bytes = 0, mtp_state_bytes = 0, mtp_budget = 0;
        std::string mtp_source_sha256;
        if (!title.mtp_pack.empty()) {
            try {
                ps5_native::MtpDrafter::Config mtp;
                // One K/V cell per position; the session context bounds it.
                mtp.context_tokens = std::min<uint32_t>(config.context_tokens, 4096);
                // The drafter allocates outside the trunk's plan. Admit it against
                // the GPU headroom the plan left, or it is refused with both
                // numbers instead of failing halfway through construction.
                mtp.resident_budget = engine.session().memory_plan().gpu_unreserved_bytes;
                if (title.mtp_expert_slots >= 8) {
                    // Keep that many MTP experts cached (Q2_0, 1,382,400 bytes each),
                    // so a draft step does not read its experts from storage.
                    mtp.expert_slots = title.mtp_expert_slots;
                    mtp.expert_cache_slots = title.mtp_expert_slots - 4;
                    mtp.expert_stage_budget = size_t(title.mtp_expert_slots) * 1400000;
                    mtp.expert_workers = 1;
                    // The trunk plan does not count the drafter: admit it against the
                    // pool's live headroom instead of the plan's GPU remainder.
                    mtp.resident_budget = 0;
                }
                engine.enable_mtp(title.mtp_pack, mtp);
                mtp_loaded = true;
                mtp_budget = mtp.resident_budget;
                const auto *drafter = engine.mtp();
                mtp_pack_bytes = drafter->pack_bytes();
                mtp_resident_bytes = drafter->planned_resident_bytes();
                mtp_state_bytes = drafter->state_bytes();
                mtp_source_sha256 = drafter->source_sha256();
                log_line(("mtp pack: " + title.mtp_pack +
                          " cells=" + std::to_string(mtp.context_tokens) +
                          " resident<=" + std::to_string(mtp_resident_bytes) +
                          " budget=" + std::to_string(mtp_budget)).c_str());
            } catch (const std::exception &error) {
                mtp_error = error.what();
                mtp_budget = engine.session().memory_plan().gpu_unreserved_bytes;
                log_line((std::string("mtp disabled: ") + mtp_error).c_str());
            }
        }
        ps5_native::HttpServer::Handler handler =
            [&engine](const std::vector<ps5_native::ChatMessage> &messages,
                      const ps5_native::GenerateOptions &options) {
                strata_live_request_start();
                ps5_native::GenerateOptions live = options;
                live.on_prefill_start = [] { strata_live_prefill_start(); };
                live.on_prefill = [](uint32_t done, uint32_t total) { strata_live_prefill(done, total); };
                live.on_token = [](uint32_t) { strata_live_token(); };
                try {
                    auto result = engine.generate(messages, live);
                    strata_live_finished(result.queue_s, result.encode_s, result.prefill_tps, result.ttft_s,
                                         result.decode_tps, result.total_s, result.prompt_tokens,
                                         result.completion_tokens, result.stop_reason.c_str());
                    return result;
                } catch (const std::exception &error) {
                    strata_live_request_error(error.what());
                    throw;
                }
            };
        ps5_native::HttpServer server(8080, "strata", std::move(handler), kBuildId,
                                      preset_fields + ",\"memory_plan\":" + memory_plan_fields);
        server.set_mtp_available(mtp_loaded);
        server.set_default_cache_events(title.cache_event_entries);
        // Exact prefix reuse is opt-in per request and bounded. A checkpoint now
        // serializes only the active prefix, so its size depends on the prompt
        // length rather than on the configured context: a 2K prompt fits the cap
        // comfortably, a full 32K one does not and is simply not cached. The cap
        // is therefore enforced per request by the engine, not by refusing the
        // feature at startup.
        bool prefix_cache = false;
        std::string prefix_cache_note = "off";
        if (title.prefix_cache) {
            constexpr uint64_t kPrefixCap = 512ULL << 20;
            server.set_prefix_cache_cap(kPrefixCap);
            prefix_cache = true;
            const uint64_t full_context = engine.session().memory_plan().checkpoint_bytes;
            prefix_cache_note = "on, cap " + std::to_string(kPrefixCap) +
                                " bytes; a full-context checkpoint would need " +
                                std::to_string(full_context) +
                                " bytes, so a longer prompt is not cached";
            log_line(("prefix cache " + prefix_cache_note).c_str());
        }
        // R17: what this build can and cannot do, computed from the settings that
        // actually constructed the session. A requirement this build does not
        // implement is reported as such, so no receipt can cite a number from a
        // code path that is not here.
        ps5_native::CapabilityInputs capability_inputs;
        capability_inputs.planned_dense_residency = config.planned_dense_residency;
        capability_inputs.profile_enabled = engine.profile_level() != ps5_native::Profile::Level::off;
        capability_inputs.cache_events = title.cache_event_entries != 0;
        capability_inputs.expert_cache_bytes = config.expert_cache_bytes;
        capability_inputs.expert_workers = config.expert_workers;
        capability_inputs.demand_ahead = title.demand_ahead;
        capability_inputs.route_tail_rank = title.route_tail_rank;
        capability_inputs.verify_entry_cap = title.verify_entry_cap;
        capability_inputs.verify_rank_fold = title.verify_rank_fold;
        capability_inputs.kv_format = "fp32";
        capability_inputs.draft_kind = mtp_loaded ? "mtp" : "off";
        capability_inputs.context_over_32k = config.context_tokens > 32768;
        capability_inputs.gpu_qsa_attention = config.gpu_qsa_attention;
        capability_inputs.gpu_hc = config.gpu_hc;
        capability_inputs.gpu_ple = config.gpu_ple;
        capability_inputs.gpu_timestamps = gpu.gpu_timestamps_supported();
        capability_inputs.gpu_timestamp_unavailable = gpu.timestamp_unavailable_reason();
        capability_inputs.fast_gemv = gpu.fast_gemv();
        // The multi-token window is a property of the shader, not a runtime
        // switch; report it when the fast path is on at all.
        capability_inputs.fast_gemv_multi_token = gpu.fast_gemv();
        const std::string capability_fields = ps5_native::capability_report(capability_inputs).json();
        log_line(("capabilities: " + capability_fields).c_str());
        server.set_live_health(live_health_fields);
        server.set_health_fields(preset_fields + ",\"memory_plan\":" + memory_plan_fields + dense_fields +
                                 ",\"capabilities\":" + capability_fields +
                                 ",\"gpu_timestamps\":{\"supported\":" +
                                 (gpu.gpu_timestamps_supported() ? std::string("true") : std::string("false")) +
                                 ",\"valid_bits\":" + std::to_string(gpu.timestamp_valid_bits()) +
                                 ",\"period_ns\":" + std::to_string(double(gpu.timestamp_period_ns())) +
                                 ",\"unavailable\":\"" + json_escape(gpu.timestamp_unavailable_reason()) + "\"}" +
                                 "," + config_fields +
                                 ",\"prefix_cache\":" + (prefix_cache ? "true" : "false") +
                                 ",\"prefix_cache_note\":\"" + prefix_cache_note + "\"" +
                                 ",\"mtp\":" + (mtp_loaded ? "true" : "false") +
                                 ",\"mtp_error\":\"" + json_escape(mtp_error) + "\"" +
                                 ",\"mtp_pack_bytes\":" + std::to_string(mtp_pack_bytes) +
                                 ",\"mtp_state_bytes\":" + std::to_string(mtp_state_bytes) +
                                 ",\"mtp_resident_bytes\":" + std::to_string(mtp_resident_bytes) +
                                 ",\"mtp_resident_budget\":" + std::to_string(mtp_budget) +
                                 ",\"mtp_source_sha256\":\"" + json_escape(mtp_source_sha256) + "\"");
        server.start();
        strata_live_ready(gpu.api_version().c_str(), gpu.device_name().c_str(), 8080, false, false);
        std::thread([] {
            for (;;) {
                strata_live_tick();
                usleep(1000000);
            }
        }).detach();
        log_line("serving on 0.0.0.0:8080");
        for (;;) usleep(1000000);
    } catch (const std::exception &error) {
        log_line((std::string("engine failed: ") + error.what()).c_str());
        strata_live_failed(error.what());
    }
}

} // namespace

extern "C" void strata_start_engine() {
    strata_live_begin(kModelName, kQuant, kModelBytes, kContext);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16u << 20);
    pthread_t thread;
    pthread_create(&thread, &attr, [](void *) -> void * { run(); return nullptr; }, nullptr);
    pthread_attr_destroy(&attr);
}
#ifdef __PROSPERO__
extern "C" int64_t sceKernelGetDirectMemorySize(void);
extern "C" int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment,
                                                  int64_t* at, size_t* bytes);
extern "C" int sceKernelAvailableFlexibleMemorySize(size_t* bytes);
extern "C" int sceKernelConfiguredFlexibleMemorySize(uint64_t* bytes);
#endif
// Live memory and CPU figures for /health: what the title can still allocate
// after the model is loaded, and how much CPU time all its threads have used.
static std::string live_health_fields() {
    std::string out;
#ifdef __PROSPERO__
    const int64_t total = sceKernelGetDirectMemorySize();
    uint64_t free_total = 0, largest = 0;
    int64_t cursor = 0;
    for (int range = 0; total > 0 && range < 256 && cursor < total; ++range) {
        int64_t at = 0;
        size_t bytes = 0;
        if (sceKernelAvailableDirectMemorySize(cursor, total, 0x10000, &at, &bytes) != 0) break;
        free_total += bytes;
        largest = std::max<uint64_t>(largest, bytes);
        if (at + int64_t(bytes) <= cursor) break;
        cursor = at + int64_t(bytes);
    }
    size_t flexible_free = 0;
    uint64_t flexible_configured = 0;
    const int flex_rc = sceKernelAvailableFlexibleMemorySize(&flexible_free);
    const int conf_rc = sceKernelConfiguredFlexibleMemorySize(&flexible_configured);
    out += "\"live_direct_total_bytes\":" + std::to_string(total > 0 ? total : 0) +
           ",\"live_direct_free_bytes\":" + std::to_string(free_total) +
           ",\"live_direct_largest_free_bytes\":" + std::to_string(largest) +
           ",\"live_flexible_free_bytes\":" + std::to_string(flex_rc == 0 ? flexible_free : 0) +
           ",\"live_flexible_configured_bytes\":" + std::to_string(conf_rc == 0 ? flexible_configured : 0) + ",";
#endif
    struct rusage usage{};
    double cpu_s = 0;
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        cpu_s = double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
                double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
    int ncpu = 0;
    size_t length = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &length, nullptr, 0) != 0) ncpu = 0;
    int allowed = 0;
    cpuset_t mask;
    CPU_ZERO(&mask);
    if (cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_PID, -1, sizeof(mask), &mask) == 0) allowed = CPU_COUNT(&mask);
    struct statvfs vfs{};
    if (statvfs("/data", &vfs) == 0)
        out += "\"live_data_free_bytes\":" + std::to_string(uint64_t(vfs.f_bavail) * vfs.f_frsize) + ",";
    out += "\"live_process_cpu_s\":" + std::to_string(cpu_s) +
           ",\"live_cpus\":" + std::to_string(ncpu) +
           ",\"live_cpus_allowed\":" + std::to_string(allowed);
    return out;
}

