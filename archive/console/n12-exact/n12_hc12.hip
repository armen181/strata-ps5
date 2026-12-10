// n12_hc12.hip - STRATA_PS5_HC12=1 (n12, 13 Nov 2026): the registry, the one device allocation and the bulk decode
// of the 12-bit hyper-connection projections (format: n12_hc12.cuh).
//
// NativeDense::load stages every skipped bf16 row (the arena does not hold it: hc_q8_requested) from the pack and
// commits them into ONE allocation. commit() checks the device decode of every matrix against the host decode of the
// same planes, and stage() the host decode against the source bf16, both bit for bit: a mismatch stops the load.
#include "n12_hc12.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace n12hc {
namespace {
struct Staged {
    const void* ref;
    size_t n;
    std::vector<uint8_t> L, E;
    std::vector<uint16_t> H, S;
};
struct Entry {
    DevDesc d;
    size_t n = 0;
};
std::vector<Staged> g_staged;
std::unordered_map<const void*, Entry> g_by_ref;
std::unordered_map<const void*, Entry> g_by_handle;
std::mutex g_mu;
void* g_arena = nullptr;

__global__ void decode_kernel(DevDesc d, uint16_t* __restrict__ out, size_t n8) {
    for (size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x; k < n8; k += (size_t) gridDim.x * blockDim.x)
        reinterpret_cast<uint4*>(out)[k] = load8(d, k * 8);
}
}  // namespace

bool on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PS5_HC12"); return e != nullptr && e[0] == '1' && e[1] == 0; }();
    return v;
}

bool stage(const void* weight_ref, const uint16_t* bf16, size_t n, std::string* err) {
    if (n == 0 || n % kBlock != 0) { if (err) *err = "STRATA_PS5_HC12: a matrix is not whole 64-value blocks"; return false; }
    Staged s;
    s.ref = weight_ref;
    s.n = n;
    if (!encode(bf16, n, s.L, s.E, s.H, s.S)) { if (err) *err = "STRATA_PS5_HC12: too many escaped blocks in one matrix"; return false; }
    for (size_t i = 0; i < n; ++i)   // the host decode against the source, bit for bit
        if (decode_one(s.L.data(), s.E.data(), s.H.data(), s.S.data(), i) != bf16[i]) {
            if (err) *err = "STRATA_PS5_HC12: the host round trip differs at element " + std::to_string(i);
            return false;
        }
    std::lock_guard<std::mutex> lk(g_mu);
    g_staged.push_back(std::move(s));
    return true;
}

bool commit(std::string* err, uint64_t* bytes, uint64_t* escaped_blocks, uint64_t* blocks) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    size_t total = 0;
    uint64_t esc = 0, blk = 0;
    for (const auto& s : g_staged) {
        total += up(s.L.size()) + up(s.E.size()) + up(s.H.size() * 2) + up(s.S.size() * 2);
        esc += s.S.size() / kBlock;
        blk += s.H.size();
    }
    if (bytes) *bytes = total;
    if (escaped_blocks) *escaped_blocks = esc;
    if (blocks) *blocks = blk;
    if (total == 0) return true;
    if (hipMalloc(&g_arena, total) != hipSuccess) {
        (void) hipGetLastError();
        if (err) *err = "STRATA_PS5_HC12: the 12-bit projections do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) g_arena;
    size_t max_n = 0;
    for (const auto& s : g_staged) max_n = s.n > max_n ? s.n : max_n;
    uint16_t* check = nullptr;
    if (hipMalloc(&check, max_n * 2) != hipSuccess) {
        (void) hipGetLastError();
        if (err) *err = "STRATA_PS5_HC12: no room for the decode check";
        return false;
    }
    std::vector<uint16_t> host(max_n);
    for (auto& s : g_staged) {
        Entry e;
        e.n = s.n;
        uint8_t* lp = p; p += up(s.L.size());
        uint8_t* ep = p; p += up(s.E.size());
        uint16_t* hp = (uint16_t*) p; p += up(s.H.size() * 2);
        uint16_t* sp = (uint16_t*) p; p += up(s.S.size() * 2);
        if (hipMemcpy(lp, s.L.data(), s.L.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(ep, s.E.data(), s.E.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(hp, s.H.data(), s.H.size() * 2, hipMemcpyHostToDevice) != hipSuccess ||
            (!s.S.empty() && hipMemcpy(sp, s.S.data(), s.S.size() * 2, hipMemcpyHostToDevice) != hipSuccess)) {
            (void) hipGetLastError();
            if (err) *err = "STRATA_PS5_HC12: upload failed";
            return false;
        }
        e.d.lp = lp; e.d.ep = ep; e.d.hdr = hp; e.d.side = sp;
        // the device decode (the read kernels' load8) against the host decode of the same planes, bit for bit
        hipLaunchKernelGGL(decode_kernel, dim3(1024), dim3(256), 0, nullptr, e.d, check, s.n / 8);
        if (hipDeviceSynchronize() != hipSuccess || hipMemcpy(host.data(), check, s.n * 2, hipMemcpyDeviceToHost) != hipSuccess) {
            (void) hipGetLastError();
            if (err) *err = "STRATA_PS5_HC12: the decode check could not run";
            return false;
        }
        for (size_t i = 0; i < s.n; ++i)
            if (host[i] != decode_one(s.L.data(), s.E.data(), s.H.data(), s.S.data(), i)) {
                if (err) *err = "STRATA_PS5_HC12: the device decode differs at element " + std::to_string(i);
                return false;
            }
        g_by_ref[s.ref] = e;
        g_by_handle[(const void*) lp] = e;
    }
    (void) hipFree(check);
    g_staged.clear();
    g_staged.shrink_to_fit();
    return true;
}

const void* handle_for(const void* weight_ref) {
    if (weight_ref == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_by_ref.find(weight_ref);
    return it == g_by_ref.end() ? nullptr : (const void*) it->second.d.lp;
}

const DevDesc* dev_by_handle(const void* handle) {
    if (handle == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_by_handle.find(handle);
    return it == g_by_handle.end() ? nullptr : &it->second.d;
}

bool decode_ref(const void* weight_ref, uint16_t* out, void* stream) {
    Entry e;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_by_ref.find(weight_ref);
        if (it == g_by_ref.end()) return false;
        e = it->second;
    }
    hipLaunchKernelGGL(decode_kernel, dim3(1024), dim3(256), 0, (hipStream_t) stream, e.d, out, e.n / 8);
    return hipGetLastError() == hipSuccess;
}
}  // namespace n12hc
