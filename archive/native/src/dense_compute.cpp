// SPDX-License-Identifier: MIT
#include "ps5_native/dense_compute.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
}
DenseCompute::DenseCompute(VulkanCompute& gpu,ExpertSpan span,std::shared_ptr<ReadSource> source,
                           size_t budget,uint32_t tokens,DensePlacement placement)
    : gpu_(gpu),span_(span),source_(std::move(source)),max_tokens_(tokens),tile_rows_(0),resident_(false) {
    require(source_ && tokens && tokens<=32 && span.rows && span.columns,"invalid dense executor geometry/source");
    const auto row=quant_row_bytes(span.type,span.columns);
    require(span.row_bytes==row && uint64_t(span.rows)*row==span.bytes,"invalid dense matrix row span");
    const auto& info=source_->info();
    require(span.offset<=info.size && span.bytes<=info.size-span.offset,"dense matrix outside source");
    require((budget&~size_t(3))>=row && budget<=(256U<<20),
            "dense weight budget must fit a padded row and be at most 256 MiB");
    require(uint64_t(span.columns)*tokens*4<=(256U<<20) && uint64_t(span.rows)*tokens*4<=(256U<<20),
            "dense activation budget exceeds 256 MiB");
    // A settled inventory plan decides residency; without one the older
    // "fits the granted tile" rule applies. Either way the aggregate ledger is
    // still the hard bound, so a plan cannot over-allocate silently.
    DenseResidency planned = DenseResidency::undecided;
    uint64_t planned_bytes = 0;
    bool plan_known = false;
    if (placement.plan) plan_known = planned_placement(*placement.plan, placement.name, planned, planned_bytes);
    if (!placement.plan && gpu_.dense_plan()) {
        // Identified by physical location, which is how a projection built from
        // an ExpertSpan is looked up without threading a name through every
        // sub-executor.
        std::string name, category;
        if (planned_placement_at(*gpu_.dense_plan(), span.shard, span.offset, planned, name, category,
                                 planned_bytes)) {
            plan_known = true;
            placement.plan = gpu_.dense_plan();
            placement.name = name;
            placement.category = category;
            if (!placement.log) placement.log = gpu_.dense_placement_log();
        }
    }
    const bool plan_wants_resident = planned == DenseResidency::resident || planned == DenseResidency::head;
    const bool plan_wants_streamed = plan_known && planned == DenseResidency::streamed;
    // A settled plan decides: a resident matrix is requested whole, a streamed
    // one keeps its bounded tile so it cannot take memory another matrix was
    // promised. Without a plan the older "fits the granted tile" rule applies.
    const uint64_t plan_rows = plan_wants_resident
        ? uint64_t(span.rows) : std::min<uint64_t>(span.rows, (budget&~size_t(3))/row);
    const uint32_t wanted_rows=static_cast<uint32_t>(std::min<uint64_t>(span.rows,plan_rows));
    const size_t wanted_bytes=size_t(wanted_rows)*span.row_bytes;
    const size_t granted=gpu_.reserve_dense_resident(wanted_bytes);
    if (!granted) throw std::runtime_error("aggregate dense weight budget exhausted");
    // Never exceed the grant, and always keep at least one whole row. Release
    // the unusable remainder before allocating buffers.
    const uint32_t granted_rows=static_cast<uint32_t>(std::min<uint64_t>(wanted_rows,granted/row));
    if (!granted_rows) {
        gpu_.release_dense_resident(granted);
        throw std::runtime_error("aggregate dense weight budget cannot fit one row");
    }
    tile_rows_=granted_rows;
    // Never mark a matrix resident that the plan decided to stream: the read
    // path would then silently keep bytes the plan did not admit for it.
    resident_=tile_rows_==span.rows && !plan_wants_streamed;
    reserved_weight_bytes_=size_t(tile_rows_)*span.row_bytes;
    if (granted>reserved_weight_bytes_) gpu_.release_dense_resident(granted-reserved_weight_bytes_);
    struct ReleaseOnThrow {
        VulkanCompute& gpu; size_t bytes; bool armed=true;
        ~ReleaseOnThrow() { if (armed) gpu.release_dense_resident(bytes); }
    } release_on_throw{gpu_, reserved_weight_bytes_, true};
    weights_=gpu_.make_buffer(reserved_weight_bytes_);
    input_=gpu_.make_buffer(size_t(span.columns)*tokens*4);
    // One full [token][row] output view. Tiled dispatches write their slice
    // through out_rows/out_row_offset, so no CPU gather is needed.
    output_=gpu_.make_buffer(size_t(span.rows)*tokens*4);
    grid_=&gpu_.quant_grid();
    if (resident_) source_->read_exact(span.offset,span.bytes,weights_.data());
    release_on_throw.armed=false;
    if (placement.log) {
        DensePlacementLog::Entry entry;
        entry.name = placement.log_name.empty() ? placement.name : placement.log_name;
        entry.category = placement.category;
        entry.planned = planned;
        entry.resident = resident_;
        entry.allocated_bytes = reserved_weight_bytes_;
        entry.whole_matrix_bytes = span.bytes;
        entry.tile_rows = tile_rows_;
        entry.rows = span.rows;
        placement.log->record(std::move(entry));
    }
}

DenseCompute::~DenseCompute() {
    if (reserved_weight_bytes_) gpu_.release_dense_resident(reserved_weight_bytes_);
}
const float* DenseCompute::evaluate(const float* input,uint32_t nt) {
    require(input && nt && nt<=max_tokens_,"invalid dense projection input");
    std::memcpy(input_.data(),input,size_t(span_.columns)*nt*4);
    return project(input_,nt);
}
const float* DenseCompute::evaluate_buffer(const ComputeBuffer& input,uint32_t nt) {
    require(nt && nt<=max_tokens_,"invalid dense projection window");
    require(input.bytes()>=size_t(span_.columns)*nt*4,"dense device input buffer too small");
    return project(const_cast<ComputeBuffer&>(input),nt);
}
VulkanCompute::OperatorCall DenseCompute::call(ComputeBuffer& input,uint32_t nt) {
    require(resident_ && nt && nt<=max_tokens_,"dense batch call needs a resident matrix and a valid window");
    require(input.bytes()>=size_t(span_.columns)*nt*4,"dense batch input buffer too small");
    OperatorParams p;p.width=span_.columns;p.tokens=nt;p.type=span_.type;p.row_bytes=span_.row_bytes;
    p.out_rows=uint32_t(span_.rows);p.rows=uint32_t(span_.rows);p.out_row_offset=0;
    return {(nt>=4 ? Operator::quant_rows_tiled : Operator::quant_rows),{&weights_,&input,&output_,grid_},p};
}
const float* DenseCompute::project(ComputeBuffer& input,uint32_t nt) {
    OperatorParams p;p.width=span_.columns;p.tokens=nt;p.type=span_.type;p.row_bytes=span_.row_bytes;
    p.out_rows=uint32_t(span_.rows);
    for (uint32_t start=0;start<span_.rows;) {
        p.rows=std::min(tile_rows_,span_.rows-start);
        p.out_row_offset=start;
        if (!resident_)
            source_->read_exact(span_.offset+uint64_t(start)*span_.row_bytes,size_t(p.rows)*span_.row_bytes,weights_.data());
        gpu_.dispatch((nt >= 4 ? Operator::quant_rows_tiled : Operator::quant_rows),
                      {&weights_,&input,&output_,grid_}, p);
        start+=p.rows;
    }
    return static_cast<const float*>(output_.data());
}
} // namespace ps5_native
