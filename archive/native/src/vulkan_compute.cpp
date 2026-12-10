// SPDX-License-Identifier: MIT
#include "ps5_native/vulkan_compute.hpp"
#include "ps5_native/dense_inventory.hpp"
#include "operator_shaders.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace ps5_native {
uint64_t quant_row_bytes(uint32_t type, uint32_t columns) {
    uint64_t block = 1, bytes = 0;
    switch (type) {
        case 16: block=256; bytes=66; break;
        case 17: block=256; bytes=74; break;
        case 21: block=256; bytes=110; break;
        case 18: block=256; bytes=98; break;
        case 12: block=256; bytes=144; break;
        case 13: block=256; bytes=176; break;
        case 23: block=256; bytes=136; break;
        case 14: block=256; bytes=210; break;
        case 8: block=32; bytes=34; break;
        case 22: block=256; bytes=82; break;
        case 29: block=256; bytes=56; break;
        case 42: block=64; bytes=18; break;
        case 20: block=32; bytes=18; break;
        case 0: bytes=4; break;
        case 1: case 30: bytes=2; break;
        default: throw std::runtime_error("unsupported quantized row type");
    }
    if (!columns || columns%block) throw std::runtime_error("quantized row width is not a whole block");
    return uint64_t(columns)/block*bytes;
}
namespace {
void require(bool ok, const char* text) { if (!ok) throw std::runtime_error(text); }
void checked(VkResult rc, const char* text) {
    if (rc != VK_SUCCESS) throw std::runtime_error(std::string(text) + ": VkResult=" + std::to_string(rc));
}
template<class T> T info(VkStructureType type) { T value{}; value.sType = type; return value; }

// Bytes of the shared IQ codebook a quantized row kernel reads. Zero means the
// format uses no grid. Kept in one place so the synchronous dispatch and the
// batch recorder cannot disagree about which formats need one.
uint64_t quant_codebook_bytes(uint32_t type) {
    switch (type) {
        case 17: return 512 * 8;
        case 16: return 768 * 8;
        case 22: return 1792 * 8;
        case 29: return 3840 * 8;
        case 21: return 4096 * 8;
        case 18: return 4224 * 8;
        default: return 0;
    }
}

// Shared validation for a quantized dense projection (synchronous dispatch and
// dispatch_batch). The batch recorder previously checked only the input and
// output sizes, so a truncated packed weight, an unsupported type, a short
// stride or a missing codebook could reach the shader through a batch while the
// synchronous path refused it. One function now serves both.
// quant_gemv for a 1..8 token BF16/IQ4_XS/IQ2_S/IQ2_XXS/Q2_0 row product:
// rows per workgroup as a power of two so that each row keeps enough words per
// lane, and (for more than one token) one accumulator per token so a weight
// group is decoded once for the whole verify window.
bool gemv_shape(const OperatorParams& p, uint32_t& mode, uint64_t& groups, bool group = false) {
    if (p.tokens == 0 || p.tokens > 8 || p.out_rows == 0xffffffffu) return false;
    uint32_t units = 0;
    bool words = true;   // BF16/IQ4_XS read whole words and need 4-byte rows
    if (p.type == 30) { if (p.width % 2) return false; units = p.width / 2; }
    else if (p.type == 23) { if (p.width % 256) return false; units = p.width / 32; }
    else if (p.type == 22 || p.type == 16) { if (p.width % 256) return false; units = p.width / 8; words = false; }
    else if (p.type == 42) { if (p.width % 64) return false; units = p.width / 64; words = false; }
    else if (p.type == 21 || p.type == 18) { if (p.width % 256) return false; units = p.width / 8; words = false; }
    else if (group && p.type == 20) { if (p.width % 32) return false; units = p.width / 32; words = false; }
    // IQ4_NL (20) has a quant_gemv path, but for the 640-wide expert down projection the row kernel
    // measured faster on the console (49 vs 61 us, kernel bench 13 Nov), so it stays on quant_rows.
    // Q4_K/Q5_K/Q6_K have a quant_gemv path (tested), but on the console it was slower than the row kernel
    // for the dense matrices (13 Nov 2026, probe c0), so they stay on quant_rows.
    else return false;
    if (words && ((p.byte_offset % 4) || (p.row_bytes % 4))) return false;
    uint32_t lanes = 64;
    while (lanes > 8 && units < lanes * 4) lanes >>= 1;
    mode = 0;
    for (uint32_t r = 64 / lanes; r > 1; r >>= 1) ++mode;
    groups = (uint64_t(p.rows) + (64 / lanes) - 1) / (64 / lanes);
    return true;
}
// Expert group mode: same decoders as quant_gemv, one token, up to 16 experts
// whose weights sit at their own offsets in buffer 0. Every expert's extent, the
// strided input and the packed output are checked like a single call.
void validate_group_call(const std::array<ComputeBuffer*, 4>& buffers, const OperatorParams& p,
                         uint32_t& mode, uint64_t& groups) {
    require(p.group >= 1 && p.group <= 16 && p.tokens == 1 && p.rows && p.width, "invalid expert group geometry");
    require(p.out_rows == 0 && p.out_row_offset == 0, "expert group writes a packed output");
    OperatorParams shape = p;
    shape.byte_offset = 0;
    require(gemv_shape(shape, mode, groups, true), "expert group: no fast decoder for this type/width");
    const uint64_t row_bytes = quant_row_bytes(p.type, p.width);
    require(p.row_bytes >= row_bytes, "matrix row stride too short");
    const bool words = p.type == 30 || p.type == 23;
    if (words) require(p.row_bytes % 4 == 0, "expert group rows must be 4-byte aligned");
    const uint64_t codebook = quant_codebook_bytes(p.type);
    if (codebook) require(buffers[3]->bytes() >= codebook, "quant codebook buffer too small");
    for (uint32_t e = 0; e < p.group; ++e) {
        if (words) require(p.offsets[e] % 4 == 0, "expert group offset must be 4-byte aligned");
        require(uint64_t(p.offsets[e]) + uint64_t(p.rows - 1) * p.row_bytes + row_bytes <= buffers[0]->bytes(),
                "expert group weight extent exceeds the buffer");
    }
    require(buffers[1]->bytes() >= (uint64_t(p.group - 1) * p.x_stride + p.width) * 4, "expert group input too small");
    require(buffers[2]->bytes() >= uint64_t(p.group) * p.rows * 4, "expert group output too small");
}
void validate_quant_call(const std::array<ComputeBuffer*, 4>& buffers, const OperatorParams& p) {
    require(p.rows != 0 && p.width != 0 && p.tokens != 0, "invalid quantized matrix geometry");
    // quant_row_bytes() rejects an unsupported storage type and a row width that
    // is not a whole block.
    const uint64_t row_bytes = quant_row_bytes(p.type, p.width);
    const uint64_t codebook = quant_codebook_bytes(p.type);
    if (codebook) require(buffers[3]->bytes() >= codebook, "quant codebook buffer too small");
    require(p.row_bytes >= row_bytes, "matrix row stride too short");
    const uint64_t output_rows = p.out_rows ? p.out_rows : p.rows;
    require(p.out_row_offset <= output_rows && p.rows <= output_rows - p.out_row_offset,
            "quant output view out of range");
    // Whole packed-weight extent: the last row must fit inside buffer 0.
    require(p.byte_offset <= buffers[0]->bytes(), "quant weight offset outside the buffer");
    const uint64_t available = buffers[0]->bytes() - p.byte_offset;
    require(available / p.row_bytes >= p.rows &&
                uint64_t(p.rows - 1) * p.row_bytes + row_bytes <= available,
            "packed weight extent exceeds the buffer");
    require(buffers[1]->bytes() >= uint64_t(p.width) * p.tokens * 4, "quant input buffer too small");
    require(buffers[2]->bytes() >= output_rows * p.tokens * 4, "quant output buffer too small");
}
}

#define INSTANCE_FUNCTIONS(X) \
 X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) \
 X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(GetDeviceProcAddr)
#define DEVICE_FUNCTIONS(X) \
 X(DestroyDevice) X(DeviceWaitIdle) X(GetDeviceQueue) X(CreateBuffer) X(DestroyBuffer) \
 X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) X(MapMemory) X(UnmapMemory) \
 X(FlushMappedMemoryRanges) X(InvalidateMappedMemoryRanges) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) \
 X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateShaderModule) X(DestroyShaderModule) \
 X(CreateComputePipelines) X(DestroyPipeline) X(CreateDescriptorPool) X(DestroyDescriptorPool) \
 X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) X(DestroyCommandPool) \
 X(AllocateCommandBuffers) X(ResetCommandPool) X(BeginCommandBuffer) X(EndCommandBuffer) \
 X(CmdPipelineBarrier) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) \
 X(CreateFence) X(DestroyFence) X(ResetFences) X(QueueSubmit) X(WaitForFences) X(ResetDescriptorPool) \
 X(CreateQueryPool) X(DestroyQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults)

struct VulkanState {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::array<VkPipeline, 18> pipelines{};
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorPool batch_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    // Device timestamps: created only when the selected queue reports valid
    // timestamp bits and the caller asked for them. `timestamp_failure` keeps
    // the reason a receipt must report as "unavailable" instead of zero.
    VkQueryPool query_pool = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    uint32_t timestamp_valid_bits = 0;
    bool timestamps_enabled = false;
    std::string timestamp_failure = "not queried";
    bool poisoned = false;
    bool fast_gemv = false;
    VulkanStats stats;
    mutable std::mutex memory_mutex;
    std::atomic<bool> prefer_noncoherent{false};
    VulkanMemoryStats memory_stats;
    uint64_t dense_limit_bytes = 0;
    uint64_t dense_used_bytes = 0;
    uint64_t dense_peak_bytes = 0;
    uint32_t dense_pending = 0;
    uint64_t dense_min_tile = 0;
    const DenseInventory* dense_plan = nullptr;
    DensePlacementLog* dense_log = nullptr;
#define DECLARE(name) PFN_vk##name name = nullptr;
    INSTANCE_FUNCTIONS(DECLARE)
    DEVICE_FUNCTIONS(DECLARE)
#undef DECLARE
    ~VulkanState() {
        if (device) {
            if (DeviceWaitIdle) DeviceWaitIdle(device);
            if (DestroyFence && fence) DestroyFence(device, fence, nullptr);
            if (DestroyQueryPool && query_pool) DestroyQueryPool(device, query_pool, nullptr);
            if (DestroyCommandPool && command_pool) DestroyCommandPool(device, command_pool, nullptr);
            if (DestroyDescriptorPool && batch_pool) DestroyDescriptorPool(device, batch_pool, nullptr);
            if (DestroyDescriptorPool && descriptor_pool) DestroyDescriptorPool(device, descriptor_pool, nullptr);
            for (auto pipeline : pipelines) if (DestroyPipeline && pipeline) DestroyPipeline(device, pipeline, nullptr);
            if (DestroyPipelineLayout && pipeline_layout) DestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (DestroyDescriptorSetLayout && set_layout) DestroyDescriptorSetLayout(device, set_layout, nullptr);
            if (DestroyDevice) DestroyDevice(device, nullptr);
        }
        if (DestroyInstance && instance) DestroyInstance(instance, nullptr);
    }
};

// One timestamp pair per submission. Wrapping is handled from the queue's
// reported valid-bit count, which is 32 on some devices: a naive subtraction
// would turn a valid measurement into a huge or negative duration.
namespace {
void reset_timestamps(VulkanState& s, VkCommandBuffer command) {
    if (!s.timestamps_enabled) return;
    s.CmdResetQueryPool(command, s.query_pool, 0, 2);
}
void write_timestamp(VulkanState& s, VkCommandBuffer command, uint32_t index,
                     VkPipelineStageFlagBits stage) {
    if (!s.timestamps_enabled) return;
    s.CmdWriteTimestamp(command, stage, s.query_pool, index);
}
double read_timestamps(VulkanState& s) {
    if (!s.timestamps_enabled) return -1;
    uint64_t values[2] = {0, 0};
    const VkResult rc = s.GetQueryPoolResults(s.device, s.query_pool, 0, 2, sizeof(values), values,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (rc != VK_SUCCESS) {
        // Report the failure once; keep the reason so a receipt never turns a
        // failed read into "zero shader time".
        s.timestamp_failure = "GetQueryPoolResults failed: VkResult=" + std::to_string(rc);
        return -1;
    }
    uint64_t begin = values[0], end = values[1];
    if (s.timestamp_valid_bits < 64) {
        const uint64_t mask = (uint64_t(1) << s.timestamp_valid_bits) - 1;
        begin &= mask;
        end &= mask;
        if (end < begin) end += mask + 1;   // wrapped during the submission
    }
    return double(end - begin) * double(s.properties.limits.timestampPeriod) * 1e-9;
}
} // namespace

struct ComputeBuffer::Impl {
    std::shared_ptr<VulkanState> state;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapping = nullptr;
    size_t size = 0;
    size_t allocation_bytes = 0;
    bool coherent = false;
    ~Impl() {
        if (!state) return;
        auto& s = *state;
        // dispatch is synchronous; on any incomplete submission keep the
        // device alive and wait before unmapping bytes the GPU may still read.
        if (s.poisoned) s.DeviceWaitIdle(s.device);
        if (mapping) s.UnmapMemory(s.device, memory);
        if (buffer) s.DestroyBuffer(s.device, buffer, nullptr);
        if (memory) s.FreeMemory(s.device, memory, nullptr);
        if (allocation_bytes) {
            std::lock_guard<std::mutex> lock(s.memory_mutex);
            s.memory_stats.allocated_bytes -= allocation_bytes;
        }
    }
};
ComputeBuffer::ComputeBuffer(std::unique_ptr<Impl> p) : impl_(std::move(p)) {}
ComputeBuffer::ComputeBuffer() = default;
ComputeBuffer::~ComputeBuffer() = default;
ComputeBuffer::ComputeBuffer(ComputeBuffer&&) noexcept = default;
ComputeBuffer& ComputeBuffer::operator=(ComputeBuffer&&) noexcept = default;
void* ComputeBuffer::data() { return impl_ ? impl_->mapping : nullptr; }
const void* ComputeBuffer::data() const { return impl_ ? impl_->mapping : nullptr; }
size_t ComputeBuffer::bytes() const { return impl_ ? impl_->size : 0; }

VulkanCompute::VulkanCompute(PFN_vkGetInstanceProcAddr resolver) : state_(std::make_shared<VulkanState>()) {
    require(resolver != nullptr, "Vulkan resolver missing");
    auto& s = *state_;
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(resolver(VK_NULL_HANDLE, "vkCreateInstance"));
    require(create_instance != nullptr, "Vulkan CreateInstance unavailable");
    auto app = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "Strata native operator bring-up"; app.apiVersion = VK_API_VERSION_1_1;
    auto instance = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO); instance.pApplicationInfo = &app;
    checked(create_instance(&instance, nullptr, &s.instance), "CreateInstance");
#define LOAD_INSTANCE(name) s.name = reinterpret_cast<PFN_vk##name>(resolver(s.instance, "vk" #name)); \
    require(s.name != nullptr, "missing Vulkan function " #name);
    INSTANCE_FUNCTIONS(LOAD_INSTANCE)
#undef LOAD_INSTANCE
    uint32_t count = 0;
    checked(s.EnumeratePhysicalDevices(s.instance, &count, nullptr), "EnumeratePhysicalDevices");
    require(count > 0, "no Vulkan device");
    std::vector<VkPhysicalDevice> physical(count);
    checked(s.EnumeratePhysicalDevices(s.instance, &count, physical.data()), "EnumeratePhysicalDevices");
    VkPhysicalDevice selected = VK_NULL_HANDLE; uint32_t family = 0;
    uint32_t timestamp_bits = 0;
    for (auto candidate : physical) {
        uint32_t n = 0; s.GetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        s.GetPhysicalDeviceQueueFamilyProperties(candidate, &n, families.data());
        for (uint32_t i = 0; i < n; ++i) if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            selected = candidate; family = i; timestamp_bits = families[i].timestampValidBits; break;
        }
        if (selected) break;
    }
    require(selected != VK_NULL_HANDLE, "no Vulkan compute queue");
    s.GetPhysicalDeviceProperties(selected, &s.properties);
    s.GetPhysicalDeviceMemoryProperties(selected, &s.memory);
    s.queue_family = family;
    s.timestamp_valid_bits = timestamp_bits;
    require(s.properties.apiVersion >= VK_API_VERSION_1_1 && s.properties.limits.maxComputeWorkGroupInvocations >= 64 &&
            s.properties.limits.maxComputeWorkGroupSize[0] >= 64 && s.properties.limits.maxPushConstantsSize >= sizeof(OperatorParams),
            "Vulkan operator limits unsupported");
    const float priority = 1.f;
    auto queue = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queue.queueFamilyIndex = family; queue.queueCount = 1; queue.pQueuePriorities = &priority;
    auto device = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    device.queueCreateInfoCount = 1; device.pQueueCreateInfos = &queue;
    checked(s.CreateDevice(selected, &device, nullptr, &s.device), "CreateDevice");
#define LOAD_DEVICE(name) s.name = reinterpret_cast<PFN_vk##name>(s.GetDeviceProcAddr(s.device, "vk" #name)); \
    require(s.name != nullptr, "missing Vulkan device function " #name);
    DEVICE_FUNCTIONS(LOAD_DEVICE)
#undef LOAD_DEVICE
    s.GetDeviceQueue(s.device, family, 0, &s.queue);
    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i].binding = i; bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1; bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    auto layout = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    layout.bindingCount = (uint32_t)bindings.size(); layout.pBindings = bindings.data();
    checked(s.CreateDescriptorSetLayout(s.device, &layout, nullptr, &s.set_layout), "CreateDescriptorSetLayout");
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OperatorParams)};
    auto pipeline_layout = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pipeline_layout.setLayoutCount = 1; pipeline_layout.pSetLayouts = &s.set_layout;
    pipeline_layout.pushConstantRangeCount = 1; pipeline_layout.pPushConstantRanges = &push;
    checked(s.CreatePipelineLayout(s.device, &pipeline_layout, nullptr, &s.pipeline_layout), "CreatePipelineLayout");
    const uint32_t* shaders[] = {spirv::quant_rows, spirv::elementwise, spirv::rms_norm,
        spirv::gdn_conv, spirv::gdn_prepare, spirv::gdn_step, spirv::gdn_norm, spirv::quant_rows_tiled,
        spirv::qsa_attention, spirv::qsa_scores, spirv::qsa_norm_rope, spirv::qsa_pool,
        spirv::hc_norm, spirv::hc_combine, spirv::hc_write, spirv::ple_state, spirv::qsa_select,
        spirv::quant_gemv};
    const size_t sizes[] = {sizeof(spirv::quant_rows), sizeof(spirv::elementwise), sizeof(spirv::rms_norm),
        sizeof(spirv::gdn_conv), sizeof(spirv::gdn_prepare), sizeof(spirv::gdn_step), sizeof(spirv::gdn_norm),
        sizeof(spirv::quant_rows_tiled), sizeof(spirv::qsa_attention), sizeof(spirv::qsa_scores),
        sizeof(spirv::qsa_norm_rope), sizeof(spirv::qsa_pool),
        sizeof(spirv::hc_norm), sizeof(spirv::hc_combine), sizeof(spirv::hc_write),
        sizeof(spirv::ple_state), sizeof(spirv::qsa_select), sizeof(spirv::quant_gemv)};
    // One shader per Operator, in enum order.
    static_assert(size_t(Operator::quant_gemv) + 1 == 18, "operator enum changed; update the shader table");
    static_assert(sizeof(shaders) / sizeof(shaders[0]) == size_t(Operator::quant_gemv) + 1 &&
                  sizeof(sizes) / sizeof(sizes[0]) == size_t(Operator::quant_gemv) + 1,
                  "one pipeline per operator");
    for (size_t i = 0; i < s.pipelines.size(); ++i) {
        auto module_info = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        module_info.codeSize = sizes[i]; module_info.pCode = shaders[i];
        VkShaderModule module = VK_NULL_HANDLE;
        checked(s.CreateShaderModule(s.device, &module_info, nullptr, &module), "CreateShaderModule");
        auto stage = info<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = module; stage.pName = "main";
        auto pipeline = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pipeline.stage = stage; pipeline.layout = s.pipeline_layout;
        VkResult rc = s.CreateComputePipelines(s.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &s.pipelines[i]);
        s.DestroyShaderModule(s.device, module, nullptr); checked(rc, "CreateComputePipelines");
    }
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    auto pool = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    pool.maxSets = 1; pool.poolSizeCount = 1; pool.pPoolSizes = &pool_size;
    checked(s.CreateDescriptorPool(s.device, &pool, nullptr, &s.descriptor_pool), "CreateDescriptorPool");
    VkDescriptorPoolSize batch_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * 64};
    auto batch_pool = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    batch_pool.maxSets = 64; batch_pool.poolSizeCount = 1; batch_pool.pPoolSizes = &batch_size;
    checked(s.CreateDescriptorPool(s.device, &batch_pool, nullptr, &s.batch_pool), "CreateDescriptorPool");
    auto set = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    set.descriptorPool = s.descriptor_pool; set.descriptorSetCount = 1; set.pSetLayouts = &s.set_layout;
    checked(s.AllocateDescriptorSets(s.device, &set, &s.set), "AllocateDescriptorSets");
    auto command_pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    command_pool.queueFamilyIndex = family;
    checked(s.CreateCommandPool(s.device, &command_pool, nullptr, &s.command_pool), "CreateCommandPool");
    auto commands = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    commands.commandPool = s.command_pool; commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; commands.commandBufferCount = 1;
    checked(s.AllocateCommandBuffers(s.device, &commands, &s.command), "AllocateCommandBuffers");
    auto fence = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    checked(s.CreateFence(s.device, &fence, nullptr, &s.fence), "CreateFence");
    // Device timestamps are optional. A queue that reports zero valid bits, a
    // driver that cannot create the query pool, or a timestampPeriod that is
    // not finite all leave them off with a named reason; nothing is silently
    // reported as zero GPU time.
    if (!s.timestamp_valid_bits) {
        s.timestamp_failure = "queue reports 0 timestamp valid bits";
    } else if (!std::isfinite(s.properties.limits.timestampPeriod) || s.properties.limits.timestampPeriod <= 0) {
        s.timestamp_failure = "device reports an unusable timestampPeriod";
    } else {
        auto pool_info = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        pool_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        pool_info.queryCount = 2;
        if (s.CreateQueryPool && s.CmdResetQueryPool && s.CmdWriteTimestamp && s.GetQueryPoolResults &&
            s.CreateQueryPool(s.device, &pool_info, nullptr, &s.query_pool) == VK_SUCCESS) {
            s.timestamps_enabled = true;
            s.timestamp_failure.clear();
        } else {
            s.query_pool = VK_NULL_HANDLE;
            s.timestamp_failure = "timestamp query pool unavailable";
        }
    }
}

bool VulkanCompute::gpu_timestamps_supported() const { return state_->timestamps_enabled; }
uint32_t VulkanCompute::timestamp_valid_bits() const { return state_->timestamp_valid_bits; }
float VulkanCompute::timestamp_period_ns() const { return state_->properties.limits.timestampPeriod; }
std::string VulkanCompute::timestamp_unavailable_reason() const {
    return state_->timestamps_enabled ? std::string() : state_->timestamp_failure;
}
VulkanCompute::~VulkanCompute() = default;
std::string VulkanCompute::device_name() const { return state_->properties.deviceName; }
std::string VulkanCompute::api_version() const {
    const uint32_t v = state_->properties.apiVersion;
    return "Vulkan " + std::to_string(VK_VERSION_MAJOR(v)) + "." + std::to_string(VK_VERSION_MINOR(v)) +
           "." + std::to_string(VK_VERSION_PATCH(v));
}

ComputeBuffer VulkanCompute::make_buffer(size_t bytes) {
    auto& s = *state_;
    require(bytes > 0 && bytes <= s.properties.limits.maxStorageBufferRange && bytes <= UINT32_MAX - 3,
            "Vulkan buffer size outside operator limits");
    auto p = std::make_unique<ComputeBuffer::Impl>(); p->state = state_; p->size = (bytes + 3) & ~size_t{3};
    auto buffer = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    buffer.size = p->size; buffer.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; buffer.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    checked(s.CreateBuffer(s.device, &buffer, nullptr, &p->buffer), "CreateBuffer");
    VkMemoryRequirements need{}; s.GetBufferMemoryRequirements(s.device, p->buffer, &need);
    uint32_t type = UINT32_MAX;
    const int first = s.prefer_noncoherent.load() ? 0 : 1;
    for (int pass = 0; pass < 2 && type == UINT32_MAX; ++pass) {
        const int prefer_coherent = pass == 0 ? first : 1 - first;
        for (uint32_t i = 0; i < s.memory.memoryTypeCount; ++i) {
            const auto flags = s.memory.memoryTypes[i].propertyFlags;
            if (!(need.memoryTypeBits & (1u << i)) || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            const bool coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            if (prefer_coherent && coherent) { type = i; break; }
            if (!prefer_coherent && !coherent) { type = i; break; }
        }
    }
    require(type != UINT32_MAX, "no host-visible Vulkan storage memory");
    p->coherent = (s.memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    {
        std::lock_guard<std::mutex> lock(s.memory_mutex);
        if (s.memory_stats.limit_bytes &&
            (need.size > s.memory_stats.limit_bytes || s.memory_stats.allocated_bytes > s.memory_stats.limit_bytes - need.size)) {
            s.memory_stats.rejected_bytes += need.size;
            throw std::runtime_error("Vulkan allocation exceeds the configured memory limit");
        }
        s.memory_stats.allocated_bytes += need.size;
        p->allocation_bytes = need.size;
        ++s.memory_stats.allocations;
        s.memory_stats.peak_allocated_bytes = std::max(s.memory_stats.peak_allocated_bytes, s.memory_stats.allocated_bytes);
    }
    auto allocation = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    allocation.allocationSize = need.size; allocation.memoryTypeIndex = type;
    checked(s.AllocateMemory(s.device, &allocation, nullptr, &p->memory), "AllocateMemory");
    checked(s.BindBufferMemory(s.device, p->buffer, p->memory, 0), "BindBufferMemory");
    checked(s.MapMemory(s.device, p->memory, 0, VK_WHOLE_SIZE, 0, &p->mapping), "MapMemory");
    std::memset(p->mapping, 0, p->size);
    if (!p->coherent) {
        // Write the zeroing back now. Otherwise the host cache keeps dirty
        // lines for a buffer the GPU writes first, and the invalidation after
        // that GPU write can put the stale zeros back over its result (seen
        // when a fresh output buffer is first written by dispatch_batch).
        auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
        range.memory = p->memory; range.size = VK_WHOLE_SIZE;
        checked(s.FlushMappedMemoryRanges(s.device, 1, &range), "FlushMappedMemoryRanges");
    }
    return ComputeBuffer(std::move(p));
}

ComputeBuffer& VulkanCompute::quant_grid() {
    if (!quant_grid_ready_) { quant_grid_ = make_quant_grid(); quant_grid_ready_ = true; }
    return quant_grid_;
}

ComputeBuffer VulkanCompute::make_quant_grid() {
    static_assert(sizeof(iq3s_grid)==512*4,"IQ3_S codebook layout changed");
    static_assert(sizeof(iq3xxs_grid)==256*4,"IQ3_XXS codebook layout changed");
    auto result = make_buffer(4224*8);
    auto* target = static_cast<uint8_t*>(result.data());
    std::memcpy(target,iq2xs_grid,sizeof(iq2xs_grid));
    std::memcpy(target+512*8,iq2xxs_grid,sizeof(iq2xxs_grid));
    std::memcpy(target+768*8,iq2s_grid,sizeof(iq2s_grid));
    std::memcpy(target+1792*8,iq1s_grid,sizeof(iq1s_grid));
    std::memcpy(target+3840*8,iq3s_grid,sizeof(iq3s_grid));
    std::memcpy(target+4096*8,iq3xxs_grid,sizeof(iq3xxs_grid));
    return result;
}

void VulkanCompute::dispatch_batch(const std::vector<OperatorCall>& calls) {
    auto& s = *state_;
    require(!s.poisoned, "Vulkan context has an incomplete/failed submission");
    require(!calls.empty() && calls.size() <= 64, "invalid Vulkan batch size");
    const auto upload_start = std::chrono::steady_clock::now();
    std::vector<VkDescriptorSet> sets(calls.size());
    checked(s.ResetDescriptorPool(s.device, s.batch_pool, 0), "ResetDescriptorPool");
    std::vector<VkDescriptorSetLayout> layouts(calls.size(), s.set_layout);
    auto allocate = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    allocate.descriptorPool = s.batch_pool; allocate.descriptorSetCount = uint32_t(calls.size());
    allocate.pSetLayouts = layouts.data();
    checked(s.AllocateDescriptorSets(s.device, &allocate, sets.data()), "AllocateDescriptorSets");
    // Flush every host-visible input once. Duplicate buffers are harmless.
    for (const auto& call : calls) {
        for (unsigned i = 0; i < 4; ++i) {
            require(call.buffers[i] && call.buffers[i]->impl_ && call.buffers[i]->impl_->state == state_,
                    "batch buffer/context mismatch");
            if (!call.buffers[i]->impl_->coherent && i != 2) {
                auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
                range.memory = call.buffers[i]->impl_->memory; range.size = VK_WHOLE_SIZE;
                checked(s.FlushMappedMemoryRanges(s.device, 1, &range), "FlushMappedMemoryRanges");
            }
        }
    }
    checked(s.ResetCommandPool(s.device, s.command_pool, 0), "ResetCommandPool");
    checked(s.ResetFences(s.device, 1, &s.fence), "ResetFences");
    auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checked(s.BeginCommandBuffer(s.command, &begin), "BeginCommandBuffer");
    reset_timestamps(s, s.command);
    auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    s.CmdPipelineBarrier(s.command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    // The measured span starts at the first dispatch and ends after the last
    // one, so upload/barrier setup is not attributed to the shaders.
    bool timestamp_started = false;
    for (size_t n = 0; n < calls.size(); ++n) {
        const auto& call = calls[n];
        const auto& p = call.params;
        require(p.width && p.tokens, "invalid batch operator geometry");
        uint64_t gx = 0, gy = 1;
        auto fits = [&](unsigned i, uint64_t bytes) {
            require(bytes <= call.buffers[i]->bytes(), "batch operator buffer too small");
        };
        const uint64_t count = uint64_t(p.width) * p.tokens;
        Operator bound = call.op;
        OperatorParams pushed = p;
        if (call.op == Operator::quant_rows && p.group) {
            uint32_t mode = 0; uint64_t groups = 0;
            require(s.fast_gemv, "expert group needs the fast path");
            validate_group_call(call.buffers, p, mode, groups);
            bound = Operator::quant_gemv; pushed.mode = mode; gx = groups; gy = p.group;
            ++s.stats.fast_gemv_calls;
        } else if (call.op == Operator::quant_rows || call.op == Operator::quant_rows_tiled) {
            require(p.group == 0, "expert group is a quant_rows mode");
            validate_quant_call(call.buffers, p);
            gx = p.rows; gy = call.op == Operator::quant_rows_tiled ? (uint64_t(p.tokens) + 7) / 8 : p.tokens;
            uint32_t mode = 0; uint64_t groups = 0;
            // Both the single-row kernel and the tiled one map onto quant_gemv
            // when the window is 1..8 tokens and the layout qualifies: gemv
            // decodes each weight group once for the whole window, which is
            // strictly what the tiled kernel does per row group.
            if ((call.op == Operator::quant_rows || call.op == Operator::quant_rows_tiled) &&
                s.fast_gemv && gemv_shape(p, mode, groups)) {
                bound = Operator::quant_gemv; pushed.mode = mode; gx = groups; gy = 1;
                ++s.stats.fast_gemv_calls;
                if (p.tokens > 1) ++s.stats.fast_gemv_multi_token_calls;
            }
        } else if (call.op == Operator::elementwise) {
            require(p.mode <= 2, "invalid batch elementwise mode");
            fits(2, count * 4);
            if (p.mode == 1) {
                require(p.experts > 0 && p.experts <= 512, "invalid batch combine expert count");
                fits(0, count * p.experts * 4); fits(1, uint64_t(p.tokens) * p.experts * 4);
            } else { fits(0, count * 4); fits(1, count * 4); }
            gx = (count + 63) / 64;
        } else if (call.op == Operator::rms_norm) {
            require(std::isfinite(p.epsilon) && p.epsilon > 0, "batch RMS epsilon must be finite and positive");
            fits(0, count * 4); fits(1, uint64_t(p.width) * 4); fits(2, count * 4); gx = p.tokens;
        } else if (call.op == Operator::gdn_conv) {
            require(p.width <= 65535 && p.tokens <= 32, "batch GDN convolution geometry limit");
            require(call.buffers[0] != call.buffers[1] && call.buffers[0] != call.buffers[3],
                    "batch GDN history must not alias input");
            fits(0, uint64_t(p.width)*3*4); fits(1, count*4); fits(2, count*4); fits(3, uint64_t(p.width)*4*4);
            gx = (p.width + 63) / 64;
        } else if (call.op == Operator::gdn_prepare || call.op == Operator::gdn_step ||
                   call.op == Operator::gdn_norm) {
            require(p.width == 128 && p.rows && p.rows <= 64 && p.experts && p.experts <= 64 &&
                    p.experts % p.rows == 0 && p.tokens <= 32,
                    "batch GDN requires S=128 and divisible bounded head counts");
            const uint64_t channels = (2*uint64_t(p.rows) + p.experts) * p.width;
            const uint64_t packed = channels + 2*p.experts;
            if (call.op == Operator::gdn_prepare) {
                require(std::isfinite(p.epsilon) && p.epsilon > 0, "batch GDN L2 epsilon must be finite and positive");
                fits(0, channels*p.tokens*4); fits(1, uint64_t(p.tokens)*2*p.experts*4);
                fits(2, packed*p.tokens*4); fits(3, uint64_t(2)*p.experts*4);
                gx = 2*p.rows + p.experts; gy = p.tokens;
            } else if (call.op == Operator::gdn_step) {
                require(call.buffers[0] != call.buffers[1] && call.buffers[0] != call.buffers[3],
                        "batch GDN state must not alias input");
                fits(0, uint64_t(p.width)*p.width*p.experts*4); fits(1, packed*p.tokens*4);
                fits(2, uint64_t(p.width)*p.experts*p.tokens*4);
                gx = (uint64_t(p.width)*p.experts + 63) / 64;
            } else {
                require(std::isfinite(p.epsilon) && p.epsilon > 0, "batch GDN RMS epsilon must be finite and positive");
                fits(0, count*p.experts*4); fits(1, count*p.experts*4); fits(2, count*p.experts*4);
                fits(3, uint64_t(p.width)*4); gx = uint64_t(p.tokens)*p.experts;
            }
        } else if (call.op == Operator::qsa_select) {
            require(p.width >= 2 && p.width <= 16384 && (p.width & (p.width - 1)) == 0 &&
                    p.tokens == 1 && p.type >= 2 && p.type <= p.width &&
                    (p.type & (p.type - 1)) == 0 && p.mode >= 1 && p.mode < p.type &&
                    (p.mode & (p.mode - 1)) == 0,
                    "invalid batch QSA selection stage");
            fits(0, uint64_t(p.width) * 4); fits(1, uint64_t(p.width) * 4);
            fits(2, 4); fits(3, 4);
            gx = (uint64_t(p.width) / 2 + 63) / 64;
        } else {
            throw std::runtime_error("unsupported batch operator");
        }
        require(gx <= s.properties.limits.maxComputeWorkGroupCount[0] &&
                gy <= s.properties.limits.maxComputeWorkGroupCount[1], "batch dispatch exceeds group limits");
        std::array<VkDescriptorBufferInfo, 4> infos{};
        std::array<VkWriteDescriptorSet, 4> writes{};
        for (unsigned i = 0; i < 4; ++i) {
            infos[i] = {call.buffers[i]->impl_->buffer, 0, call.buffers[i]->impl_->size};
            writes[i] = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            writes[i].dstSet = sets[n]; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
        }
        s.UpdateDescriptorSets(s.device, 4, writes.data(), 0, nullptr);
        s.CmdBindPipeline(s.command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipelines[size_t(bound)]);
        s.CmdBindDescriptorSets(s.command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0, 1, &sets[n], 0, nullptr);
        s.CmdPushConstants(s.command, s.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pushed), &pushed);
        if (!timestamp_started) { write_timestamp(s, s.command, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); timestamp_started = true; }
        s.CmdDispatch(s.command, uint32_t(gx), uint32_t(gy), 1);
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        s.CmdPipelineBarrier(s.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
    if (timestamp_started) write_timestamp(s, s.command, 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    checked(s.EndCommandBuffer(s.command), "EndCommandBuffer");
    s.stats.upload_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - upload_start).count();
    auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.commandBufferCount = 1; submit.pCommandBuffers = &s.command;
    s.poisoned = true;
    const auto submit_start = std::chrono::steady_clock::now();
    checked(s.QueueSubmit(s.queue, 1, &submit, s.fence), "QueueSubmit");
    s.stats.submit_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - submit_start).count();
    ++s.stats.submits;
    const auto wait_start = std::chrono::steady_clock::now();
    checked(s.WaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_C(30000000000)), "WaitForFences");
    s.stats.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
    ++s.stats.waits;
    s.poisoned = false;
    if (timestamp_started) {
        const double busy = read_timestamps(s);
        if (busy >= 0) { s.stats.gpu_busy_s += busy; ++s.stats.gpu_tick_pairs; }
    }
    s.stats.dispatches += calls.size();
    // `download_s` is the post-wait invalidation/mapped-read time only. The old
    // batch path started this from `wait_start`, so its "download" figure
    // repeated the fence wait and could not be subtracted from wall time.
    const auto download_start = std::chrono::steady_clock::now();
    for (const auto& call : calls) {
        // Mirror dispatch(): GDN stages write buffer 0, and qsa_select updates
        // both index and score buffers in place. Invalidating only index 2
        // leaves GPU-written state stale on noncoherent memory, and the next
        // batch's host flush could overwrite the sort result.
        for (unsigned i : {0u, 1u, 2u}) {
            if (i == 0 && call.op != Operator::gdn_conv && call.op != Operator::gdn_step &&
                call.op != Operator::qsa_select) continue;
            if (i == 1 && call.op != Operator::qsa_select) continue;
            auto& output = *call.buffers[i]->impl_;
            if (!output.coherent) {
                auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
                range.memory = output.memory; range.size = VK_WHOLE_SIZE;
                checked(s.InvalidateMappedMemoryRanges(s.device, 1, &range), "InvalidateMappedMemoryRanges");
                ++s.stats.invalidations;
            }
        }
    }
    s.stats.download_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - download_start).count();
}

VulkanStats VulkanCompute::stats() const { return state_->stats; }
void VulkanCompute::reset_stats() { state_->stats = VulkanStats{}; }
void VulkanCompute::set_fast_gemv(bool on) { state_->fast_gemv = on; }
bool VulkanCompute::fast_gemv() const { return state_->fast_gemv; }
bool VulkanCompute::group_supported(uint32_t type, uint32_t width) const {
    if (!state_->fast_gemv) return false;
    OperatorParams p; p.type = type; p.width = width; p.rows = 1; p.tokens = 1; p.row_bytes = 0;
    try { p.row_bytes = uint32_t(quant_row_bytes(type, width)); } catch (const std::exception&) { return false; }
    uint32_t mode = 0; uint64_t groups = 0;
    return gemv_shape(p, mode, groups, true);
}

void VulkanCompute::set_prefer_noncoherent(bool value) {
    state_->prefer_noncoherent.store(value, std::memory_order_relaxed);
}

bool VulkanCompute::supports_noncoherent_host_memory() const {
    const auto& memory = state_->memory;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto flags = memory.memoryTypes[i].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            !(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return true;
    }
    return false;
}

void VulkanCompute::set_allocation_limit(uint64_t bytes) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    s.memory_stats.limit_bytes = bytes;
}

void VulkanCompute::set_dense_resident_limit(uint64_t bytes) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    s.dense_limit_bytes = bytes;
}

void VulkanCompute::set_dense_pending_allocations(uint32_t matrices, uint64_t min_tile_bytes) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    s.dense_pending = matrices;
    s.dense_min_tile = min_tile_bytes;
}

uint32_t VulkanCompute::dense_pending_allocations() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    return s.dense_pending;
}

size_t VulkanCompute::reserve_dense_resident(size_t bytes) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    if (!bytes) return 0;
    uint64_t granted = bytes;
    if (s.dense_limit_bytes) {
        if (s.dense_used_bytes >= s.dense_limit_bytes) return 0;
        uint64_t budget = s.dense_limit_bytes - s.dense_used_bytes;
        // Leave a minimum tile for every dense matrix the plan still has to
        // construct (this one included). Without it, an early large matrix can
        // take the last bytes and a later constructor fails even though the
        // plan admitted both.
        const uint32_t pending = s.dense_pending;
        if (pending > 1 && s.dense_min_tile) {
            const uint64_t reserve = (pending - 1) * s.dense_min_tile;
            if (reserve < budget && budget - reserve >= s.dense_min_tile) budget -= reserve;
            else if (budget > s.dense_min_tile) budget = s.dense_min_tile;
            else return 0;
        }
        granted = std::min<uint64_t>(bytes, budget);
    }
    if (!granted) return 0;
    s.dense_used_bytes += granted;
    s.dense_peak_bytes = std::max(s.dense_peak_bytes, s.dense_used_bytes);
    if (s.dense_pending) --s.dense_pending;
    return size_t(granted);
}

void VulkanCompute::release_dense_resident(size_t bytes) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    s.dense_used_bytes -= std::min<uint64_t>(s.dense_used_bytes, bytes);
}

void VulkanCompute::set_dense_placement(const DenseInventory* plan, DensePlacementLog* log) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    s.dense_plan = plan;
    s.dense_log = log;
}

const DenseInventory* VulkanCompute::dense_plan() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    return s.dense_plan;
}

DensePlacementLog* VulkanCompute::dense_placement_log() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    return s.dense_log;
}

VulkanMemoryStats VulkanCompute::memory_stats() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.memory_mutex);
    VulkanMemoryStats result = s.memory_stats;
    result.dense_used_bytes = s.dense_used_bytes;
    result.dense_peak_bytes = s.dense_peak_bytes;
    result.dense_limit_bytes = s.dense_limit_bytes;
    return result;
}

void VulkanCompute::dispatch(Operator op, const std::array<ComputeBuffer*,4>& buffers, const OperatorParams& p) {
    auto& s = *state_;
    require(!s.poisoned, "Vulkan context has an incomplete/failed submission");
    require((unsigned)op < s.pipelines.size() && p.width && p.tokens, "invalid Vulkan operator geometry");
    for (const auto* b : buffers) require(b && b->impl_ && b->impl_->state == state_, "Vulkan buffer/context mismatch");
    require(buffers[2] != buffers[0] && buffers[2] != buffers[1] && buffers[2] != buffers[3], "operator output must not alias input");
    auto fits = [&](unsigned i, uint64_t bytes) { require(bytes <= buffers[i]->bytes(), "operator buffer too small"); };
    const uint64_t count = (uint64_t)p.width * p.tokens;
    uint64_t gx = 0, gy = 1;
    Operator bound = op;
    OperatorParams pushed = p;
    if (op == Operator::quant_rows && p.group) {
        uint32_t mode = 0; uint64_t groups = 0;
        require(s.fast_gemv, "expert group needs the fast path");
        validate_group_call(buffers, p, mode, groups);
        bound = Operator::quant_gemv; pushed.mode = mode; gx = groups; gy = p.group;
        ++s.stats.fast_gemv_calls;
    } else if (op == Operator::quant_rows || op == Operator::quant_rows_tiled) {
        require(p.group == 0, "expert group is a quant_rows mode");
        validate_quant_call(buffers, p);
        gx = p.rows; gy = op == Operator::quant_rows_tiled ? (uint64_t(p.tokens) + 7) / 8 : p.tokens;
        uint32_t mode = 0; uint64_t groups = 0;
        if ((op == Operator::quant_rows || op == Operator::quant_rows_tiled) &&
            s.fast_gemv && gemv_shape(p, mode, groups)) {
            bound = Operator::quant_gemv; pushed.mode = mode; gx = groups; gy = 1;
            ++s.stats.fast_gemv_calls;
            if (p.tokens > 1) ++s.stats.fast_gemv_multi_token_calls;
        }
    } else if (op == Operator::rms_norm) {
        require(std::isfinite(p.epsilon) && p.epsilon > 0, "RMS epsilon must be finite and positive");
        fits(0, count * 4); fits(1, (uint64_t)p.width * 4); fits(2, count * 4); gx = p.tokens;
    } else if (op == Operator::gdn_conv) {
        require(p.width <= 65535 && p.tokens <= 32, "GDN convolution geometry limit");
        require(buffers[0] != buffers[1] && buffers[0] != buffers[3], "GDN history must not alias input");
        fits(0, uint64_t(p.width)*3*4); fits(1, count*4); fits(2, count*4); fits(3, uint64_t(p.width)*4*4);
        gx = (p.width+63)/64;
    } else if (op == Operator::gdn_prepare || op == Operator::gdn_step || op == Operator::gdn_norm) {
        require(p.width == 128 && p.rows && p.rows <= 64 && p.experts && p.experts <= 64 &&
                p.experts%p.rows == 0 && p.tokens <= 32, "GDN requires S=128 and divisible bounded head counts");
        const uint64_t channels=(2*uint64_t(p.rows)+p.experts)*p.width;
        const uint64_t packed=channels+2*p.experts;
        if (op == Operator::gdn_prepare) {
            require(std::isfinite(p.epsilon) && p.epsilon > 0, "GDN L2 epsilon must be finite and positive");
            fits(0,channels*p.tokens*4); fits(1,uint64_t(p.tokens)*2*p.experts*4);
            fits(2,packed*p.tokens*4); fits(3,uint64_t(2)*p.experts*4);
            gx=2*p.rows+p.experts; gy=p.tokens;
        } else if (op == Operator::gdn_step) {
            require(buffers[0] != buffers[1] && buffers[0] != buffers[3], "GDN state must not alias input");
            fits(0,uint64_t(p.width)*p.width*p.experts*4); fits(1,packed*p.tokens*4);
            fits(2,uint64_t(p.width)*p.experts*p.tokens*4);
            gx=(uint64_t(p.width)*p.experts+63)/64;
        } else {
            require(std::isfinite(p.epsilon) && p.epsilon > 0, "GDN RMS epsilon must be finite and positive");
            fits(0,count*p.experts*4); fits(1,count*p.experts*4); fits(2,count*p.experts*4);
            fits(3,uint64_t(p.width)*4); gx=uint64_t(p.tokens)*p.experts;
        }
    } else if (op == Operator::qsa_attention) {
        require(p.width && p.rows && p.type && p.row_bytes && p.tokens == 1 &&
                p.rows % p.type == 0 && p.row_bytes <= 4096 && std::isfinite(p.epsilon) && p.epsilon > 0,
                "invalid QSA attention geometry");
        fits(0, uint64_t(p.rows) * 2 * p.width * 4);
        fits(1, uint64_t(p.experts) * 2 * p.type * p.width * 4);
        fits(2, uint64_t(p.rows) * p.width * 4);
        fits(3, uint64_t(p.row_bytes) * 4);
        gx = p.rows;
    } else if (op == Operator::qsa_scores) {
        require(p.width && p.rows && p.tokens == 1 && p.type <= p.row_bytes && p.row_bytes && p.experts &&
                p.row_bytes <= p.experts, "invalid QSA block-score geometry");
        fits(0, uint64_t(p.experts) * p.width * 4);
        fits(1, uint64_t(p.rows) * p.width * 4);
        fits(2, uint64_t(p.row_bytes) * 4);
        fits(3, uint64_t(p.width) * 4);
        gx = p.row_bytes;
    } else if (op == Operator::qsa_norm_rope) {
        require(p.width && p.width <= 1024 && p.rows && p.tokens == 1 && p.row_bytes >= p.width &&
                p.type && p.type <= p.width && p.type % 2 == 0 && std::isfinite(p.epsilon) && p.epsilon > 0,
                "invalid QSA norm/RoPE geometry");
        fits(0, (uint64_t(p.byte_offset) + uint64_t(p.rows) * p.row_bytes) * 4);
        fits(1, uint64_t(p.width) * 4);
        fits(2, uint64_t(p.rows) * p.width * 4);
        gx = p.rows;
    } else if (op == Operator::qsa_pool) {
        require(p.width && p.width <= 1024 && p.rows && p.tokens == 1 &&
                p.type && p.type <= p.width && p.type % 2 == 0 &&
                std::isfinite(p.epsilon) && p.epsilon > 0,
                "invalid QSA pooling geometry");
        fits(0, uint64_t(p.rows) * p.width * 4);
        fits(1, uint64_t(p.width) * 4);
        fits(2, uint64_t(p.width) * 4);
        fits(3, 4);
        gx = 1;
    } else if (op == Operator::qsa_select) {
        require(p.width >= 2 && p.width <= 16384 && (p.width & (p.width - 1)) == 0 &&
                p.tokens == 1 && p.type >= 2 && p.type <= p.width &&
                (p.type & (p.type - 1)) == 0 && p.mode >= 1 && p.mode < p.type &&
                (p.mode & (p.mode - 1)) == 0,
                "invalid QSA selection stage");
        fits(0, uint64_t(p.width) * 4); fits(1, uint64_t(p.width) * 4);
        fits(2, 4); fits(3, 4);
        gx = (uint64_t(p.width) / 2 + 63) / 64;
    } else if (op == Operator::hc_norm) {
        require(p.width && p.width <= 32768 && p.rows && p.rows <= 16 && p.tokens && p.tokens <= 32 &&
                std::isfinite(p.epsilon) && p.epsilon > 0,
                "invalid HC normalization geometry");
        fits(0, uint64_t(p.width) * p.rows * p.tokens * 4);
        fits(1, uint64_t(p.width) * p.rows * 4);
        fits(2, uint64_t(p.width) * p.rows * p.tokens * 4);
        fits(3, 4);
        gx = p.tokens; gy = p.rows;
    } else if (op == Operator::hc_combine) {
        require(p.width && p.rows && p.rows <= 16 && p.tokens && p.tokens <= 32,
                "invalid HC stream-combine geometry");
        fits(0, count * p.rows * 4);
        fits(1, count * p.rows * 4);
        fits(2, count * 4);
        fits(3, 4);
        gx = (count + 63) / 64;
    } else if (op == Operator::hc_write) {
        require(p.width && p.rows && p.rows <= 16 && p.tokens && p.tokens <= 32,
                "invalid HC residual-write geometry");
        fits(0, count * p.rows * 4);
        fits(1, count * 4);
        fits(2, count * p.rows * 4);
        fits(3, uint64_t(p.tokens) * p.rows * 4);
        gx = p.tokens; gy = p.rows;
    } else if (op == Operator::ple_state) {
        // width=hidden, rows=streams, tokens=kernel, type=ngram,
        // experts=history_length, mode=cursor.
        require(p.width && p.width <= 32768 && p.rows >= 2 && p.rows <= 16 &&
                p.tokens && p.tokens <= 32 && p.type >= 2 && p.type <= 8 &&
                std::isfinite(p.epsilon) && p.epsilon > 0,
                "invalid PLE state geometry");
        const uint64_t channels = uint64_t(p.width) * p.rows;
        const uint64_t history_length = p.experts;
        require(history_length == uint64_t(p.tokens - 1) * p.type,
                "PLE history length differs from kernel/ngram");
        require(history_length ? p.mode < history_length : p.mode == 0,
                "invalid PLE history cursor");
        require(buffers[3] != buffers[0] && buffers[3] != buffers[1] && buffers[3] != buffers[2],
                "PLE output must not alias input/history");
        fits(0, channels * 3 * 4);
        fits(1, (channels * 3 + channels * p.tokens) * 4);
        fits(2, std::max<uint64_t>(1, channels * history_length) * 4);
        fits(3, channels * 4);
        gx = p.rows;
    } else {
        require(p.mode <= 2, "unsupported elementwise operator");
        fits(2, count * 4);
        if (p.mode == 1) {
            require(p.experts > 0 && p.experts <= 512, "invalid combine expert count");
            fits(0, count * p.experts * 4); fits(1, (uint64_t)p.tokens * p.experts * 4);
        } else { fits(0, count * 4); fits(1, count * 4); }
        gx = (count + 63) / 64;
    }
    require(gx <= s.properties.limits.maxComputeWorkGroupCount[0] && gy <= s.properties.limits.maxComputeWorkGroupCount[1],
            "dispatch exceeds device group limits");
    const auto upload_start = std::chrono::steady_clock::now();
    std::array<VkDescriptorBufferInfo,4> infos{};
    std::array<VkWriteDescriptorSet,4> writes{};
    for (unsigned i = 0; i < buffers.size(); ++i) {
        auto& b = *buffers[i]->impl_;
        if (!b.coherent) {
            auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
            range.memory = b.memory; range.size = VK_WHOLE_SIZE;
            checked(s.FlushMappedMemoryRanges(s.device, 1, &range), "FlushMappedMemoryRanges");
        }
        infos[i] = {b.buffer, 0, b.size};
        writes[i] = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        writes[i].dstSet = s.set; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
    }
    s.UpdateDescriptorSets(s.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    checked(s.ResetCommandPool(s.device, s.command_pool, 0), "ResetCommandPool");
    checked(s.ResetFences(s.device, 1, &s.fence), "ResetFences");
    auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checked(s.BeginCommandBuffer(s.command, &begin), "BeginCommandBuffer");
    reset_timestamps(s, s.command);
    auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    s.CmdPipelineBarrier(s.command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    s.CmdBindPipeline(s.command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipelines[(size_t)bound]);
    s.CmdBindDescriptorSets(s.command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0, 1, &s.set, 0, nullptr);
    s.CmdPushConstants(s.command, s.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pushed), &pushed);
    write_timestamp(s, s.command, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    s.CmdDispatch(s.command, (uint32_t)gx, (uint32_t)gy, 1);
    write_timestamp(s, s.command, 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    s.CmdPipelineBarrier(s.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0, 1, &barrier, 0, nullptr, 0, nullptr);
    checked(s.EndCommandBuffer(s.command), "EndCommandBuffer");
    s.stats.upload_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - upload_start).count();
    auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO); submit.commandBufferCount = 1; submit.pCommandBuffers = &s.command;
    s.poisoned = true;
    const auto submit_start = std::chrono::steady_clock::now();
    checked(s.QueueSubmit(s.queue, 1, &submit, s.fence), "QueueSubmit");
    s.stats.submit_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - submit_start).count();
    ++s.stats.submits;
    const auto wait_start = std::chrono::steady_clock::now();
    checked(s.WaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_C(30000000000)), "WaitForFences");
    s.stats.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
    ++s.stats.waits;
    s.poisoned = false;
    {
        const double busy = (gpu_timestamps_supported() ? read_timestamps(s) : -1.0);
        if (busy >= 0) { s.stats.gpu_busy_s += busy; ++s.stats.gpu_tick_pairs; }
    }
    ++s.stats.dispatches;
    const auto download_start = std::chrono::steady_clock::now();
    for (unsigned i : {0u,2u,3u}) {
        if (i==0 && op!=Operator::gdn_conv && op!=Operator::gdn_step) continue;
        // ple_state writes its history ring (binding 2) and the output row
        // (binding 3); both are host-mapped and may be non-coherent.
        if (i==3 && op!=Operator::ple_state) continue;
        auto& output = *buffers[i]->impl_;
        if (!output.coherent) {
            auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
            range.memory = output.memory; range.size = VK_WHOLE_SIZE;
            checked(s.InvalidateMappedMemoryRanges(s.device, 1, &range), "InvalidateMappedMemoryRanges");
            ++s.stats.invalidations;
        }
    }
    s.stats.download_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - download_start).count();
}
} // namespace ps5_native
