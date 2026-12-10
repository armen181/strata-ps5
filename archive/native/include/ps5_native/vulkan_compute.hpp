// SPDX-License-Identifier: MIT
#pragma once
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ps5_native {
struct DenseInventory;
class DensePlacementLog;
enum class Operator { quant_rows, elementwise, rms_norm, gdn_conv, gdn_prepare, gdn_step, gdn_norm, quant_rows_tiled, qsa_attention, qsa_scores, qsa_norm_rope, qsa_pool, hc_norm, hc_combine, hc_write, ple_state, qsa_select,
                      quant_gemv };
uint64_t quant_row_bytes(uint32_t type, uint32_t columns);
struct OperatorParams {
    uint32_t width = 0, rows = 0, tokens = 1, type = 0, row_bytes = 0, byte_offset = 0;
    uint32_t mode = 0, experts = 0;
    // Output view for quantized row kernels. out_rows is the per-token stride
    // and out_row_offset is the row where this dispatch writes. Zero stride
    // means "rows" (the compact single-tile layout used everywhere else).
    uint32_t out_rows = 0, out_row_offset = 0;
    float epsilon = 1e-6f;
    // Expert group mode for quant_rows (one token, fast path only): `group`
    // experts in one dispatch, expert e's weights at offsets[e] in buffer 0, its
    // input at x[e * x_stride] (0 = shared) and its output at y[e * rows].
    uint32_t group = 0, x_stride = 0;
    uint32_t offsets[16] = {};
};
static_assert(sizeof(OperatorParams) == 116, "SPIR-V push constant layout changed");
struct VulkanState;
struct VulkanStats {
    uint64_t dispatches = 0, submits = 0, waits = 0;
    // Device time measured with timestamp queries inside the submitted command
    // buffer, when the queue reports valid timestamps. `gpu_ticks` counts the
    // query pairs actually read back. This is the GPU's own execution span and
    // is NOT the host fence wait: the two are separate fields on purpose.
    uint64_t gpu_tick_pairs = 0;
    double gpu_busy_s = 0;
    // How many quant_rows calls the fast path served, and how many of those were
    // multi-token windows (1..8 rows). A receipt can then prove the fast kernel
    // ran instead of inferring it from speed.
    uint64_t fast_gemv_calls = 0, fast_gemv_multi_token_calls = 0;
    // Number of InvalidateMappedMemoryRanges calls. Regression tests use this
    // to prove non-coherent buffers were invalidated even on drivers that
    // behave coherently despite the memory-type flags.
    uint64_t invalidations = 0;
    double upload_s = 0;
    double submit_s = 0;
    double wait_s = 0;
    double download_s = 0;
};
// Exact accounting for every buffer this executor creates. `allocated_bytes`
// falls again when a ComputeBuffer is destroyed; `limit_bytes == 0` means no
// cap was configured.
struct VulkanMemoryStats {
    uint64_t allocations = 0;
    uint64_t allocated_bytes = 0;
    uint64_t peak_allocated_bytes = 0;
    uint64_t limit_bytes = 0;
    uint64_t rejected_bytes = 0;
    // Aggregate dense weight buffers. `used` counts every DenseCompute weight
    // buffer; `limit == 0` means unlimited.
    uint64_t dense_used_bytes = 0;
    uint64_t dense_peak_bytes = 0;
    uint64_t dense_limit_bytes = 0;
};
class ComputeBuffer {
public:
    ComputeBuffer();
    ~ComputeBuffer();
    ComputeBuffer(ComputeBuffer&&) noexcept;
    ComputeBuffer& operator=(ComputeBuffer&&) noexcept;
    ComputeBuffer(const ComputeBuffer&) = delete;
    ComputeBuffer& operator=(const ComputeBuffer&) = delete;
    void* data();
    const void* data() const;
    size_t bytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit ComputeBuffer(std::unique_ptr<Impl>);
    friend class VulkanCompute;
};

/* Operator substrate for the native port, not a CUDA/HIP runtime replacement.
 * No window/surface, subgroup-size assumption, shader-int64 or 8-bit storage.
 * All calls use the supplied resolver: host vkGetInstanceProcAddr or native
 * RADV's vk_icdGetInstanceProcAddr. A native driver must still be linked. */
class VulkanCompute {
public:
    explicit VulkanCompute(PFN_vkGetInstanceProcAddr resolver);
    ~VulkanCompute();
    ComputeBuffer make_buffer(size_t bytes);
    // Shared codebooks for the supported IQ formats, uploaded once per executor.
    ComputeBuffer make_quant_grid();
    // One immutable 32 KiB codebook buffer shared by every executor on this
    // device. Never upload a private copy per projection.
    ComputeBuffer& quant_grid();
    // Synchronous fence completion. Buffers may be recycled only after return.
    // Not thread-safe; this initial path has one queue and one command buffer.
    // A bounded list of dependent device operations recorded into one command
    // buffer, submitted once and waited once. Buffers must outlive the call.
    // Barriers are inserted between calls; the synchronous dispatch remains
    // the reference path.
    struct OperatorCall {
        Operator op;
        std::array<ComputeBuffer*, 4> buffers;
        OperatorParams params;
    };
    void dispatch(Operator, const std::array<ComputeBuffer*, 4>&, const OperatorParams&);
    void dispatch_batch(const std::vector<OperatorCall>& calls);
    // One-token BF16/IQ4_XS quant_rows calls use the quant_gemv kernel (word
    // loads, several short rows per workgroup). Off by default.
    void set_fast_gemv(bool on);
    bool fast_gemv() const;
    // True when an expert group dispatch (OperatorParams::group) can serve this
    // storage type and row width: fast path on and a quant_gemv decoder for it.
    bool group_supported(uint32_t type, uint32_t width) const;
    VulkanStats stats() const;
    void reset_stats();
    // Timestamp-query capability, from the selected queue family and device
    // limits. When unsupported, dispatch never inserts queries and
    // VulkanStats::gpu_tick_pairs stays zero; callers must report the counters
    // as unavailable rather than as zero shader time.
    bool gpu_timestamps_supported() const;
    uint32_t timestamp_valid_bits() const;
    float timestamp_period_ns() const;
    std::string timestamp_unavailable_reason() const;
    // Enforce a hard upper bound on the sum of Vulkan allocations made after
    // this call. Zero disables the bound. Existing allocations count too.
    void set_allocation_limit(uint64_t bytes);
    // Test hook: prefer non-coherent host-visible memory when available. This
    // exercises the explicit flush/invalidate paths; it does not change values.
    void set_prefer_noncoherent(bool value);
    bool supports_noncoherent_host_memory() const;
    // Aggregate dense weight residency. reserve returns the granted bytes
    // (possibly less than requested); the caller must release exactly that.
    // `set_dense_pending_allocations` tells the ledger how many dense matrices
    // the current plan still has to construct and the minimum tile each needs.
    // Every grant then leaves that floor for the remaining ones, so an early
    // matrix cannot consume the whole allowance and make a later constructor
    // fail. Zero matrices disables the floor.
    void set_dense_resident_limit(uint64_t bytes);
    void set_dense_pending_allocations(uint32_t matrices, uint64_t min_tile_bytes);
    uint32_t dense_pending_allocations() const;
    size_t reserve_dense_resident(size_t bytes);
    void release_dense_resident(size_t bytes);
    VulkanMemoryStats memory_stats() const;
    // Dense placement context (R03). When set, every DenseCompute reports the
    // residency it actually achieved and the plan it was given, keyed by the
    // matrix's physical location. The session owns both objects; they must
    // outlive the projections built under them.
    void set_dense_placement(const DenseInventory* plan, DensePlacementLog* log);
    const DenseInventory* dense_plan() const;
    DensePlacementLog* dense_placement_log() const;
    std::string device_name() const;
    std::string api_version() const;
private:
    std::shared_ptr<VulkanState> state_;
    ComputeBuffer quant_grid_;
    bool quant_grid_ready_ = false;
};
} // namespace ps5_native
