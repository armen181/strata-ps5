// Host-side integration test for bounded file GPU plans. No GPU allocations or model weights.
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::core;
using namespace strata::kernels::cpu;
namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
struct Source : ExpertSource {
    int split_fail = 0;
    int reads = 0;
    int fail_expert = -1;
    int batches = 0;
    int planned = 0, completed = 0, hot_below = 5;
    bool planned_fail = false, bad_alias = false;
    bool retain_demands_planned(int64_t l, const int32_t* ids, size_t n, const DemandPlan& plan) override {
        ++planned;
        std::vector<unsigned long long> alias(n);
        std::vector<uint8_t> pending(n);
        for (size_t j = 0; j < n; ++j) {
            alias[j] = 0x200000000ull + (unsigned long long)ids[j] * expert_layout().max_blob;
            pending[j] = ids[j] >= hot_below;
        }
        if (bad_alias && n) alias.back() = 0;
        if (!plan(alias.data(), pending.data())) return false;
        // Callback has returned while cold data is not yet ready. Partial read
        // failure must leave the completed cold count at zero at flag B.
        if (planned_fail) return false;
        completed = 1;
        (void)l;
        return true;
    }
    bool retain_demands_split(int64_t l, const int32_t* ids, size_t n,
                              const DemandPlan& plan, const DemandProgress& ready) override {
        ++planned;
        std::vector<unsigned long long> alias(n);
        std::vector<uint8_t> pending(n);
        size_t total = 0;
        for (size_t j=0; j<n; ++j) {
            alias[j] = 0x200000000ull + (unsigned long long)ids[j] * expert_layout().max_blob;
            total += pending[j] = ids[j] >= hot_below;
        }
        if (!plan(alias.data(), pending.data()) || split_fail == 1) return false;
        if (total) {
            completed = 1;
            if (!ready((total+1)/2,total)) return false;
            if (split_fail == 2) return false;
        }
        completed = 2;
        (void)l;
        return true;
    }
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    bool copy_blob(int64_t l, int64_t e, uint8_t* dst) override {
        ++reads;
        if (e == fail_expert) return false;
        std::memset(dst, (int) (e + 17), (size_t) expert_layout().blob_bytes(l));
        return true;
    }
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override {
        ++batches;
        return ExpertSource::copy_blobs(layers, experts, dst, n);
    }
};
struct Fixture {
    Source src;
    GpuPlanSink sink;
    ExpertDispatch dispatch;
    std::array<int32_t, 4> counts{};
    std::array<int32_t, 32> start{}, start2{}, dst{}, tok{};
    std::array<unsigned long long, 32> ptr{}, ptr2{};
    std::vector<uint8_t> host;
    std::vector<int32_t> res;
    std::vector<float> x, out;
    std::array<int32_t, 20> ids{0,1,2,3,4,5,6,7,8,9, 9,8,7,6,5,4,3,2,1,0};
    int published = 0;
    int fetch_n = -1;
    Fixture(int64_t layer = 1) :
        host(10 * (size_t) expert_layout().max_blob + 64, 0xcd),
        res(48 * 512, -1), x(2 * H, 0.0f), out(20 * H, 123.0f) {
        sink.counts = counts.data(); sink.start = start.data(); sink.start2 = start2.data();
        sink.dst = dst.data(); sink.tok = tok.data(); sink.ptr = ptr.data(); sink.ptr2 = ptr2.data();
        sink.cap = 20; sink.staging_cap = 64; sink.pcie_mode = 2;
        sink.file_stage_host = host.data(); sink.file_stage_device = 0x100000000ull;
        sink.file_stage_stride = expert_layout().max_blob; sink.file_stage_slots = 10;
        sink.ctx = this;
        sink.publish = [](void* ctx) { ++static_cast<Fixture*>(ctx)->published; };
        sink.fetch = [](void* ctx, const uint8_t* const*, int n, size_t) { static_cast<Fixture*>(ctx)->fetch_n = n; };
        dispatch.src = &src; dispatch.plan = &sink; dispatch.n_expert = 512;
        dispatch.host_res = res.data(); dispatch.pcie_num = 256; dispatch.layers = layer;
    }
    void run() { expert_pool_dispatch_multi(dispatch, x.data(), ids.data(), 2, 10, out.data()); }
};
void check_plan() {
    Fixture f;
    // One resident expert: it must win over file staging; repeated routes share one staged blob.
    f.res[512] = 0; f.dispatch.cache_base = f.host.data();
    f.run();
    require(!f.dispatch.failed && f.published == 1, "complete top-10 plan was not published");
    require(f.counts[0] == 1 && f.counts[1] == 20 && f.counts[2] == 9 && f.src.reads == 9 && f.src.batches == 1,
            "resident priority or distinct expert coalescing failed");
    require(f.fetch_n == 0, "graph-copy mode issued a host DMA call");
    std::array<int, 20> seen{};
    for (int i = 0; i < f.counts[1]; ++i) {
        require(f.dst[i] >= 0 && f.dst[i] < 20 && f.tok[i] == f.dst[i] / 10, "route/token index changed");
        ++seen[f.dst[i]];
    }
    require(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }), "a top-10 route was lost/duplicated");
    const size_t stride = f.sink.file_stage_stride;
    const size_t bytes = (size_t) expert_layout().blob_bytes(1);
    require(bytes < stride, "fixture must exercise unequal native layer blob sizes");
    for (int q = 0; q < 9; ++q) {
        require(f.ptr2[q] == f.sink.file_stage_device + (size_t) q * stride, "host/device alias or max-blob stride incorrect");
        const int expert = f.ids[f.dst[f.start2[q]]];
        for (size_t b = 0; b < bytes; ++b)
            require(f.host[(size_t) q * stride + b] == expert + 17, "staged expert bytes differ from source");
        for (size_t b = bytes; b < stride; ++b)
            require(f.host[(size_t) q * stride + b] == 0xcd, "copy overwrote padding/next slot");
    }
    require(std::all_of(f.host.begin() + 9 * stride, f.host.end(), [](uint8_t b) { return b == 0xcd; }),
            "copy exceeded the bounded ring");
    // Reuse at a later layer only after a simulated next doorbell, same buffers, larger blob.
    f.dispatch.layers = 0; f.res[0] = 0; f.run();
    require(!f.dispatch.failed && f.published == 2 && f.src.reads == 18, "later layer did not refill bounded slots");
}
void check_failure() {
    Fixture f; f.src.fail_expert = 2; f.run();
    require(f.dispatch.failed && f.dispatch.fail_expert == -1 && f.published == 0,
            "read failure published incomplete GPU weights");
}
void check_capacity() {
    Fixture f; f.sink.file_stage_slots = 2; f.run();
    // The fake source deliberately provides no CPU blob. Remaining routes must reach that failure,
    // proving they are preserved instead of silently skipped when mapped staging fills up.
    require(f.src.reads == 2 && f.counts[2] == 2 && f.dispatch.failed && f.dispatch.missing == 1,
            "ring capacity did not leave excess experts on the CPU path");
    const size_t end = 2 * f.sink.file_stage_stride;
    require(std::all_of(f.host.begin() + end, f.host.end(), [](uint8_t b) { return b == 0xcd; }),
            "capacity overrun");
}
void check_overlap(bool fail, bool bad_alias, int hot_below) {
    Fixture f;
    f.sink.pcie_mode = 1; f.sink.demand_overlap = true;
    f.src.planned_fail = fail; f.src.bad_alias = bad_alias; f.src.hot_below = hot_below;
    f.res[512] = 0; f.dispatch.cache_base = f.host.data();
    f.sink.publish = [](void* ctx) {
        auto& f = *static_cast<Fixture*>(ctx);
        const bool serial = std::getenv("STRATA_PS5_DEMAND_OVERLAP_SERIAL") != nullptr;
        require((f.src.completed != 0) == serial, "hot plan publication timing differs from selected control");
        require(f.counts[2] == 0 && (serial || f.counts[3] == 0), "early plan enabled cold work");
        ++f.published;
    };
    f.sink.fetch = [](void* ctx, const uint8_t* const*, int n, size_t) {
        auto& f = *static_cast<Fixture*>(ctx);
        require(n == 0, "overlap issued a GPU transfer from the serving thread");
        if (!f.src.completed) require(f.counts[3] == 0, "failed read released cold consumers");
        f.fetch_n = n;
    };
    f.run();
    require(f.src.planned == 1 && f.src.reads == 0, "planned retention was not used");
    require(f.dispatch.failed == (fail || bad_alias), "overlap failure was not propagated");
    const bool serial = std::getenv("STRATA_PS5_DEMAND_OVERLAP_SERIAL") != nullptr;
    require(f.published == ((bad_alias || (fail && serial)) ? 0 : 1), "invalid plan was published");
    require(f.counts[3] == ((fail || bad_alias) ? 0 : 10 - std::max(1, hot_below)), "cold completion count incorrect");
    if (fail || bad_alias) return;
    require(f.counts[0] == std::max(1, hot_below) && f.counts[1] == 20, "hot/cold split lost a route");
    require(f.counts[2] == 0, "cold count must be loaded after B, never in the early snapshot");
    std::array<int,20> seen{};
    for (int pass=0; pass<2; ++pass) {
        int groups = pass ? f.counts[3] : f.counts[0];
        auto& starts = pass ? f.start2 : f.start;
        auto& ptrs = pass ? f.ptr2 : f.ptr;
        for (int q=0; q<groups; ++q) for (int j=starts[q]; j<starts[q+1]; ++j) {
            const int row = f.dst[j], e = f.ids[row];
            require(row >= 0 && row < 20 && f.tok[j] == row/10, "original row/token was not retained");
            require((pass != 0) == (e >= hot_below && e != 0), "hot/cold work mixed");
            const auto want = e == 0 ? (unsigned long long)f.host.data() :
                0x200000000ull + (unsigned long long)e * expert_layout().max_blob;
            require(ptrs[q] == want, "planned GPU alias changed");
            ++seen[row];
        }
    }
    require(std::all_of(seen.begin(),seen.end(),[](int c){return c==1;}), "duplicate/coalesced routes were lost");
}
void check_split(int hot_below, int fail) {
    Fixture f;
    int32_t second = -1;
    f.sink.pcie_mode = 1; f.sink.demand_overlap = f.sink.demand_split = true;
    f.sink.split_second_complete = &second;
    f.src.hot_below = hot_below; f.src.split_fail = fail;
    f.res[512] = 0; f.dispatch.cache_base = f.host.data();
    const int ncold = 10-std::max(1,hot_below), first = (ncold+1)/2;
    f.sink.publish = [](void* ctx) {
        auto& f = *static_cast<Fixture*>(ctx);
        require(f.src.completed == 0 && f.counts[3] == 0 &&
                *f.sink.split_second_complete == 0, "split published unfinished cold work");
        ++f.published;
    };
    f.sink.fetch = [](void* ctx, const uint8_t* const*, int n, size_t) {
        auto& f = *static_cast<Fixture*>(ctx);
        require(n==0, "split made a GPU transfer call");
        if (f.src.completed == 1) {
            const int ncold = 10-std::max(1,f.src.hot_below);
            require(f.counts[3]==(ncold+1)/2 && *f.sink.split_second_complete==0,
                    "first release authorized second-half work");
        } else require(f.counts[3]==0, "first failure released a cold group");
        f.fetch_n = n;
    };
    f.run();
    require(f.dispatch.failed == (fail != 0), "split failure not propagated");
    require(f.published == 1 && f.fetch_n==0, "split left waits unreleased");
    require(f.counts[3] == (fail==1 ? 0 : first), "released first count changed");
    require(second == (fail ? 0 : ncold-first), "second count not gated by full completion");
    if (fail) return;
    std::array<int,20> seen{};
    for (int pass=0;pass<3;++pass) {
        const int base = pass==2 ? (int)f.sink.cap/2 : 0;
        const int groups = pass==0 ? f.counts[0] : pass==1 ? first : second;
        const auto& starts = pass==0 ? f.start : f.start2;
        const auto& ptrs = pass==0 ? f.ptr : f.ptr2;
        for (int q=0;q<groups;++q) for (int j=starts[base+q];j<starts[base+q+1];++j) {
            const int row=f.dst[j],e=f.ids[row];
            require(row>=0 && row<20 && f.tok[j]==row/10,"split route/token index invalid");
            require((pass!=0)==(e>=hot_below && e!=0),"split hot/cold classification invalid");
            const auto want=e==0 ? (unsigned long long)f.host.data() :
                0x200000000ull+(unsigned long long)e*expert_layout().max_blob;
            require(ptrs[base+q]==want,"split group alias invalid");
            ++seen[row];
        }
    }
    require(std::all_of(seen.begin(),seen.end(),[](int c){return c==1;}),"split lost or duplicated rows");
}
void check_overlap_wide(bool split = false) {
    Source src; GpuPlanSink sink; ExpertDispatch d;
    int32_t second = 0;
    std::array<int32_t,4> counts{};
    std::array<int32_t,81> start{}, start2{};
    std::array<int32_t,80> dst{},tok{},ids{};
    std::array<unsigned long long,80> ptr{},ptr2{};
    std::vector<int32_t> res(48*512,-1);
    std::vector<float> x(8*H),out(80*H);
    for (int i=0;i<80;++i) ids[i]=i;
    sink.counts=counts.data();sink.start=start.data();sink.start2=start2.data();
    sink.dst=dst.data();sink.tok=tok.data();sink.ptr=ptr.data();sink.ptr2=ptr2.data();
    sink.cap=80;sink.pcie_mode=1;sink.demand_overlap=true;
    sink.demand_split=split; sink.split_second_complete=&second;
    sink.publish=[](void*){};sink.fetch=[](void*,const uint8_t* const*,int,size_t){};
    d.src=&src;d.plan=&sink;d.n_expert=512;d.host_res=res.data();d.pcie_num=256;d.layers=1;
    expert_pool_dispatch_multi(d,x.data(),ids.data(),8,10,out.data());
    require(!d.failed && counts[0]==5 && counts[1]==80 && counts[2]==0 && counts[3]==(split ? 38 : 75) && (!split || second==37),
            "80-route plan did not respect verifier capacity");
    std::array<int,80> seen{};
    for (int i=0;i<80;++i) { require(dst[i]>=0 && dst[i]<80 && tok[i]==dst[i]/10,"wide row invalid");++seen[dst[i]]; }
    require(std::all_of(seen.begin(),seen.end(),[](int n){return n==1;}),"wide route lost");
}
void check_overlap_unsupported() {
    Fixture f; f.sink.demand_overlap = true; f.run();
    require(f.dispatch.failed && !f.published && !f.src.planned, "unsupported overlap mode was accepted");
}
void check_disabled() {
    Fixture f; f.sink.file_stage_host = nullptr; f.run();
    require(f.src.reads == 0 && f.counts[2] == 0 && f.dispatch.failed && f.dispatch.missing == 1,
            "disabled path changed legacy file/CPU dispatch");
}
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    // Pin all policy switches so this tests transport, not opt-in approximations or CPU batch tuning.
    set_tail_skip_rank(0);
    std::string err;
    if (!expert_layout_load(argv[1], 48, 512, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    try { check_plan(); check_failure(); check_capacity(); check_disabled();
        check_overlap(false, false, 5); check_overlap(false, false, 10);
        check_overlap(false, false, 0); check_overlap(true, false, 5);
        check_overlap(false, true, 5); check_overlap_unsupported(); check_overlap_wide();
        if (!std::getenv("STRATA_PS5_DEMAND_OVERLAP_SERIAL")) {
            for (int hot=0;hot<=10;++hot) check_split(hot,0);
            check_split(5,1); check_split(5,2); check_overlap_wide(true);
        } }
    catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
    std::puts("PASS: file GPU transport, overlap, and two-batch cold completion: ordering, routes, all-hot/all-cold, failure, invalid alias, unsupported and disabled paths (no GPU executed)");
    return 0; // explicit: this main is also included under a different name
}
