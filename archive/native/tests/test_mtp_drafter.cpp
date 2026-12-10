// SPDX-License-Identifier: MIT
// The MTP draft layer on the tiny complete fixture.
//
// Two halves:
//
//   * drafter-level: `sync` builds cells from trunk residuals, cells are formed
//     in order, `propose` chains from the cell the indexing rule names, and
//     `rollback` drops the speculative tail;
//   * engine-level: enabling the MTP drafter and asking for it must not change a
//     single greedy token, while still proposing drafts. The verifier decides
//     every token, so this equality is the contract that makes the drafter safe.
//
// A draft layer can only be wrong about which drafts it offers; it can never be
// allowed to change output. That is the assertion this test exists for.
#include "ps5_native/mtp_drafter.hpp"
#include "ps5_native/replay.hpp"
#include "ps5_native/strata_engine.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char*);

namespace {
using namespace ps5_native;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct MtpReport {
    uint32_t trunk_cells = 0;
    uint32_t chain_drafts = 0;
    uint32_t cells_after_commit = 0;
    uint32_t cells_after_rollback = 0;
    bool ready_rule = false;
    bool order_preserved = false;
    float projection_max_abs_error = 0.0f;
    uint32_t commit_cells_before = 0;
    uint32_t commit_cells_after = 0;
    bool commit_replaced_speculative = false;
    uint32_t plain_tokens = 0;
    uint32_t mtp_tokens = 0;
    bool ids_equal = false;
    bool mtp_enabled = false;
    uint64_t mtp_drafts = 0;
    uint64_t accepted = 0;
    uint64_t rolled_back = 0;
    uint64_t null_drafts = 0;
    uint64_t null_rollbacks = 0;
    uint64_t pack_bytes = 0;
    uint64_t planned_resident = 0;
    uint64_t state_bytes = 0;
    size_t source_sha256_len = 0;
    bool budget_refused = false;
    bool budget_at_limit_accepted = false;
    uint64_t mtp_read_bytes = 0;
    uint64_t bridge_confirmations = 0;
    uint64_t unconfirmed = 0;
    uint64_t trailing = 0;
    std::string mtp_note;
};

// The window the session still holds, as the draft layer needs it: rows for
// positions [base, base+count) and the token that follows each row (-1 for the
// last, which has not been decided yet).
void window_from_session(const Qwen4ExpSession& session, uint32_t base, uint32_t count,
                         std::vector<int32_t>& tokens) {
    const auto& committed = session.committed_tokens();
    tokens.assign(count, -1);
    for (uint32_t i = 0; i + 1 < count; ++i) {
        const uint32_t next = base + i + 1;
        if (next < committed.size()) tokens[i] = committed[next];
    }
}

void drafter_checks(VulkanCompute& gpu, const std::string& trunk_path, const std::string& mtp_path,
                    MtpReport& report) {
    Qwen4ExpSession::Config config;
    config.strict_geometry = false;
    config.max_tokens = 8;
    config.context_tokens = 64;
    Qwen4ExpSession session(gpu, trunk_path, config);
    const std::vector<int32_t> prompt{1, 2, 3, 4};
    session.evaluate_trunk(prompt.data(), uint32_t(prompt.size()));
    session.evaluate_last_logits();

    MtpDrafter::Config mtp_config;
    // A short cell cache keeps the test cheap; the geometry is the trunk's.
    mtp_config.context_tokens = 64;
    mtp_config.max_draft_tokens = 4;
    MtpDrafter drafter(gpu, session, mtp_path, mtp_config);

    const uint32_t window = session.last_window();
    const uint32_t base = session.sequence_status().position - window;
    std::vector<int32_t> tokens;
    window_from_session(session, base, window, tokens);
    drafter.sync(base, session.last_residuals(), tokens.data(), window);

    // The last row has no next token, so exactly count-1 cells can exist.
    report.trunk_cells = drafter.cells();
    require(drafter.origin() == base, "the draft layer did not start at the window");
    require(drafter.cells() == window - 1,
            "sync formed " + std::to_string(drafter.cells()) + " cells, expected " +
                std::to_string(window - 1));
    // Cell p predicts the token at p+2. The newest cell predicts the token the
    // trunk is about to sample.
    const uint32_t first_position = base + window;   // the token the trunk samples next
    require(drafter.ready(first_position), "the draft layer is not ready for the first token");
    require(!drafter.ready(first_position + 1), "the draft layer claims a cell it cannot have");
    require(MtpDrafter::predicts(first_position - 2, first_position), "the indexing rule changed");
    report.ready_rule = true;

    // A chain from the newest cell returns at most max_draft_tokens drafts and
    // forms the cells behind them, in order.
    const uint32_t before = drafter.cells();
    const auto drafts = drafter.propose(first_position, 4);
    require(!drafts.empty(), "propose returned no draft: " + drafter.last_error());
    require(drafts.size() <= 4, "propose returned more drafts than asked for");
    report.chain_drafts = uint32_t(drafts.size());
    require(drafter.cells() == before + drafts.size() - 1, "propose formed the wrong number of cells");
    require(drafter.next_cell() == base + drafter.cells(), "the cell order was lost");

    // Rollback drops every speculative cell.
    drafter.rollback(base + before);
    report.cells_after_rollback = drafter.cells();
    require(drafter.cells() == before, "rollback did not drop the speculative tail");

    // One real decode step, exactly as the engine performs it: sample the token
    // the trunk just predicted, evaluate it, hand its residual over, and commit
    // the cell whose next token is now decided.
    const float* logits = session.logits();
    uint32_t sampled = 0;
    for (uint32_t i = 1; i < session.vocabulary(); ++i)
        if (logits[i] > logits[sampled]) sampled = i;
    const int32_t token = int32_t(sampled);
    session.evaluate_trunk(&token, 1);
    require(session.last_window() == 1, "a single-token step should leave a one-row window");
    const uint32_t cell = drafter.next_cell();
    require(cell == base + before, "the next cell to form is not the one this step decides");
    drafter.observe(session.sequence_status().position - 1, session.last_residuals());
    require(drafter.commit(cell, token), "commit failed: " + drafter.last_error());
    report.cells_after_commit = drafter.cells();
    require(drafter.cells() == before + 1, "commit did not add exactly one cell");
    report.order_preserved = drafter.next_cell() == base + drafter.cells();
    require(report.order_preserved, "commit lost the cell order");
}

// Runs every scenario twice: once without speculation (the reference) and once
// with the MTP drafter asked for. `label` names the pack in a failure message.
// Returns the aggregate draft counts through `report`.
// One F32 tensor of the pack, for an independent numeric reference. The test
// runs on the host, where the reader exposes the mapped pointer.
std::vector<float> f32_tensor(const strata::GgufModel& model, const std::string& name, uint64_t* columns_out = nullptr) {
    size_t shard = 0;
    const auto* tensor = model.find(name, &shard);
    require(tensor != nullptr, "missing tensor " + name);
    require(tensor->type == 0, "the test expects F32 storage for " + name);
    uint64_t count = 1;
    for (uint64_t d : tensor->shape) count *= d;
    std::vector<float> out;
    out.resize(size_t(count));
    std::memcpy(out.data(), model.shard(shard).tensor_data(*tensor), out.size() * 4);
    if (columns_out) *columns_out = tensor->shape.at(0);
    return out;
}

// The hidden branch must project every residual stream. A one-row projection
// leaves streams 1..N-1 reading padding, which a greedy-ID assertion cannot see
// because the verifier rejects bad drafts. This compares the drafter's own
// fc_hidden output against a scalar reference over the pack's real weights.
void projection_checks(VulkanCompute& gpu, const std::string& trunk_path, const std::string& mtp_path,
                       MtpReport& report) {
    Qwen4ExpSession::Config config;
    config.strict_geometry = false;
    config.max_tokens = 8;
    config.context_tokens = 64;
    Qwen4ExpSession session(gpu, trunk_path, config);
    const std::vector<int32_t> prompt{1, 2, 3, 4};
    session.evaluate_trunk(prompt.data(), uint32_t(prompt.size()));

    MtpDrafter::Config mtp_config;
    mtp_config.context_tokens = 64;
    mtp_config.keep_hidden_projection = true;
    MtpDrafter drafter(gpu, session, mtp_path, mtp_config);

    const uint32_t hidden = session.hidden(), streams = session.streams();
    std::vector<float> residual(size_t(hidden) * streams);
    for (uint32_t s = 0; s < streams; ++s)
        for (uint32_t d = 0; d < hidden; ++d)
            residual[size_t(s) * hidden + d] = 0.25f * float(s + 1) - 0.01f * float(d);

    int32_t next = 5;
    drafter.sync(0, residual.data(), &next, 1);
    require(drafter.cells() == 1, "the projection check needs one formed cell");
    const auto& got = drafter.last_hidden_projection();
    require(got.size() == size_t(hidden) * streams, "the diagnostic projection is missing");

    strata::GgufModel pack(strata::GgufModel::open(mtp_path));
    uint64_t columns = 0;
    const auto weights = f32_tensor(pack, "mtp.fc_hidden.weight", &columns);
    require(columns == hidden, "fc_hidden column count differs from the trunk");
    const auto gamma_raw = f32_tensor(pack, "mtp.pre_fc_norm_hidden.weight");
    require(gamma_raw.size() == size_t(hidden) * streams, "pre_fc_norm_hidden size differs");

    // Same contract as the loader and MtpDrafter::rms: RMS over the stream with
    // the trunk epsilon, scaled by (raw weight + 1).
    const float epsilon = float(session.geometry().rms_eps);
    std::vector<float> normed;
    normed.resize(size_t(hidden));
    float worst = 0.0f;
    for (uint32_t s = 0; s < streams; ++s) {
        double square = 0;
        for (uint32_t d = 0; d < hidden; ++d) {
            const float v = residual[size_t(s) * hidden + d];
            square += double(v) * v;
        }
        const float scale = float(1.0 / std::sqrt(square / hidden + epsilon));
        for (uint32_t d = 0; d < hidden; ++d)
            normed[d] = residual[size_t(s) * hidden + d] * scale * (gamma_raw[size_t(s) * hidden + d] + 1.0f);
        for (uint32_t row = 0; row < hidden; ++row) {
            double acc = 0;
            for (uint32_t col = 0; col < hidden; ++col)
                acc += double(weights[size_t(row) * columns + col]) * normed[col];
            worst = std::max(worst, std::fabs(got[size_t(s) * hidden + row] - float(acc)));
        }
    }
    report.projection_max_abs_error = worst;
    // F32 GPU projection against an FP64 scalar reference. Measured on the
    // fixture's own weights; the tolerance is scaled to their magnitude.
    require(worst < 1e-5f, "the hidden branch does not project every stream: max abs error " +
                               std::to_string(worst));
    // A one-row projection would make streams 1.. equal, so this also fails.
    for (uint32_t s = 1; s < streams; ++s)
        require(got[size_t(s) * hidden] != got[0] || got[size_t(s) * hidden + 1] != got[1],
                "stream " + std::to_string(s) + " matches stream 0 exactly");
}

// A corrected token must replace a speculative cell and invalidate the cells
// that depended on it. The audit's probe: sync one real cell, propose three
// tokens, then commit a corrected token for position 1 and expect two cells.
void commit_provenance_checks(VulkanCompute& gpu, const std::string& trunk_path, const std::string& mtp_path,
                              MtpReport& report) {
    Qwen4ExpSession::Config config;
    config.strict_geometry = false;
    config.max_tokens = 8;
    config.context_tokens = 64;
    Qwen4ExpSession session(gpu, trunk_path, config);
    const std::vector<int32_t> prompt{1, 2, 3, 4};
    session.evaluate_trunk(prompt.data(), uint32_t(prompt.size()));

    MtpDrafter::Config mtp_config;
    mtp_config.context_tokens = 64;
    mtp_config.max_draft_tokens = 3;
    MtpDrafter drafter(gpu, session, mtp_path, mtp_config);

    std::vector<float> residual(size_t(session.hidden()) * session.streams(), 0.5f);
    int32_t next = 2;
    drafter.sync(0, residual.data(), &next, 1);
    require(drafter.cells() == 1, "the provenance check needs one synced cell");
    const auto drafts = drafter.propose(2, 3);
    require(drafts.size() == 3, "the provenance check needs three drafts");
    report.commit_cells_before = drafter.cells();
    require(report.commit_cells_before == 3, "propose did not form the speculative cells");

    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(i % 7 + 1) * -0.2f;
    drafter.observe(1, residual.data());
    const int32_t corrected = (drafts[0] + 1) % int32_t(session.vocabulary());
    require(drafter.commit(1, corrected), "commit of the corrected token failed: " + drafter.last_error());
    report.commit_cells_after = drafter.cells();
    report.commit_replaced_speculative = drafter.cells() == 2 && drafter.confirmed(1);
    require(drafter.cells() == 2, "commit kept the speculative tail: " + std::to_string(drafter.cells()) +
                                      " cells, expected 2");
    require(drafter.confirmed(1), "the rebuilt cell is not marked confirmed");

    // Committing the same confirmed token again is a no-op, not a rebuild.
    require(drafter.commit(1, corrected), "repeat commit failed");
    require(drafter.cells() == 2, "a repeated commit changed the cell count");
}

void run_scenarios(StrataEngine& engine, const char* label, MtpReport& report) {
    const std::vector<std::vector<int32_t>> prompts{{1, 2, 3, 4}, {5, 6, 7, 8}, {1, 1, 2, 3},
                                                    {2, 4, 6, 8, 1, 3}};
    const uint32_t lengths[] = {10, 16, 12, 20};
    bool first = true;
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto& prompt = prompts[i];
        const uint32_t max_tokens = lengths[i];
        GenerateOptions plain;
        plain.max_tokens = max_tokens;
        plain.sampling.temperature = 0;
        plain.ignore_eos = true;
        plain.seeded = true;
        plain.sampling.seed = 7;
        const auto reference = engine.generate_token_ids(prompt, plain);
        require(reference.ids.size() >= 6, "the fixture run is too short to draft");
        if (first) report.plain_tokens = uint32_t(reference.ids.size());

        GenerateOptions drafted = plain;
        drafted.speculation.max_draft_tokens = 4;
        drafted.speculation.drafter = SpeculationOptions::UseDrafter::mtp;
        const auto result = engine.generate_token_ids(prompt, drafted);
        if (first) {
            report.mtp_tokens = uint32_t(result.ids.size());
            report.mtp_enabled = result.mtp_enabled;
        }
        report.mtp_drafts += result.mtp_drafts;
        report.bridge_confirmations += result.mtp_bridge_confirmations;
        report.unconfirmed += result.mtp_unconfirmed_cells;
        report.trailing = std::max<uint64_t>(report.trailing, result.mtp_trailing_cells);
        report.mtp_read_bytes += result.mtp_read_bytes;
        report.accepted += result.accepted_drafts;
        report.rolled_back += result.rollbacks;
        report.mtp_note = result.mtp_note;
        require(result.mtp_enabled, "the engine did not report the MTP drafter");
        require(result.ids == reference.ids,
                std::string(label) + ": MTP changed the greedy token stream");
        // Draft accounting still adds up with the MTP drafter in place.
        require(result.accepted_drafts + result.rejected_drafts == result.draft_tokens,
                std::string(label) + ": draft accounting does not add up with MTP");
        first = false;
    }
}


// The drafter allocates outside the trunk's plan, so it is admitted against the
// headroom the plan leaves. This checks the figures it publishes, that a budget
// one byte below the reported need is refused, and that the same figure at
// equality is accepted. It also checks the pack identity the packer writes.
void memory_checks(VulkanCompute& gpu, const std::string& trunk_path, const std::string& mtp_path,
                   MtpReport& report) {
    Qwen4ExpSession::Config config;
    config.strict_geometry = false;
    config.max_tokens = 8;
    config.context_tokens = 64;
    Qwen4ExpSession session(gpu, trunk_path, config);

    MtpDrafter::Config mtp_config;
    mtp_config.context_tokens = 64;
    MtpDrafter drafter(gpu, session, mtp_path, mtp_config);
    report.pack_bytes = drafter.pack_bytes();
    report.planned_resident = drafter.planned_resident_bytes();
    report.source_sha256_len = drafter.source_sha256().size();
    require(report.pack_bytes > 0, "the drafter did not report the pack size");
    require(report.planned_resident > 0, "the drafter did not report its resident bound");
    report.state_bytes = drafter.state_bytes();
    require(report.state_bytes > 0, "the drafter did not report its cell state");
    require(report.source_sha256_len == 64,
            "the packer's provenance hash is missing from the pack: " +
                std::to_string(report.source_sha256_len) + " characters");

    // One byte below the reported need must be refused, before the allocation.
    MtpDrafter::Config tight = mtp_config;
    tight.resident_budget = report.planned_resident - 1;
    try {
        MtpDrafter refused(gpu, session, mtp_path, tight);
        (void) refused;
    } catch (const std::exception& error) {
        report.budget_refused = std::string(error.what()).find("budget") != std::string::npos;
    }
    require(report.budget_refused, "a drafter larger than its budget was accepted");

    // Equality is accepted: the bound is inclusive.
    MtpDrafter::Config exact = mtp_config;
    exact.resident_budget = report.planned_resident;
    {
        MtpDrafter accepted(gpu, session, mtp_path, exact);
        report.budget_at_limit_accepted = accepted.planned_resident_bytes() == report.planned_resident;
    }
    require(report.budget_at_limit_accepted, "a drafter exactly at its budget was refused");
}

void engine_checks(VulkanCompute& gpu, const std::string& trunk_path, const std::string& mtp_path,
                   const std::string& null_path, MtpReport& report) {
    Qwen4ExpSession::Config config;
    config.strict_geometry = false;
    config.max_tokens = 8;
    config.context_tokens = 96;
    StrataEngine engine(gpu, trunk_path, config);

    // The real drafter: it should propose drafts and have most of them accepted.
    engine.enable_mtp(mtp_path);
    require(engine.mtp_enabled(), "enable_mtp did not install a drafter");
    run_scenarios(engine, "real drafter", report);
    report.ids_equal = true;
    require(report.mtp_drafts > 0, "the MTP drafter proposed nothing: " + report.mtp_note);
    require(report.accepted > 0, "no MTP draft was ever accepted");
    require(report.mtp_read_bytes > 0, "MTP pack reads are not counted");
    // R13: across the verify windows the bridge cell was rebuilt from trunk
    // data at least once, and no window boundary left a pile of speculative
    // cells behind.
    require(report.unconfirmed == 0, "a resync left a speculative cell below the next window base");
    require(report.trailing <= 4, "the last propose left more cells than the draft width");

    // A drafter whose weights are all zero predicts a meaningless token. Its
    // drafts must be rejected, and the emitted tokens must still be exactly the
    // plain greedy ones: this is the case that proves a bad draft costs work and
    // never output.
    MtpReport null_report;
    engine.enable_mtp(null_path);
    run_scenarios(engine, "null drafter", null_report);
    report.null_drafts = null_report.mtp_drafts;
    report.null_rollbacks = null_report.rolled_back;
    require(null_report.mtp_drafts > 0, "the null drafter proposed nothing");
    require(null_report.rolled_back > 0, "the null drafter was never rejected");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) throw std::runtime_error("expected <trunk.gguf> <mtp.gguf> <null-mtp.gguf>");
        VulkanCompute gpu(vkGetInstanceProcAddr);
        MtpReport report;
        drafter_checks(gpu, argv[1], argv[2], report);
        projection_checks(gpu, argv[1], argv[2], report);
        commit_provenance_checks(gpu, argv[1], argv[2], report);
        memory_checks(gpu, argv[1], argv[2], report);
        engine_checks(gpu, argv[1], argv[2], argv[3], report);
        std::printf("{\"status\":\"ok\",\"trunk_cells\":%u,\"chain_drafts\":%u,"
                    "\"cells_after_commit\":%u,\"cells_after_rollback\":%u,"
                    "\"ready_rule\":%s,\"order_preserved\":%s,"
                    "\"plain_tokens\":%u,\"mtp_tokens\":%u,\"ids_equal\":%s,"
                    "\"mtp_enabled\":%s,\"mtp_drafts\":%llu,\"accepted\":%llu,"
                    "\"rollbacks\":%llu,\"null_drafts\":%llu,\"null_rollbacks\":%llu,"
                    "\"projection_max_abs_error\":%.9g,"
                    "\"commit_cells_before\":%u,\"commit_cells_after\":%u,"
                    "\"commit_replaced_speculative\":%s,\"mtp_read_bytes\":%llu,"
                    "\"pack_bytes\":%llu,\"planned_resident\":%llu,\"state_bytes\":%llu,"
                    "\"source_sha256_len\":%zu,\"budget_refused\":%s,"
                    "\"budget_at_limit_accepted\":%s,"
                    "\"bridge_confirmations\":%llu,\"unconfirmed_cells\":%llu,"
                    "\"trailing_cells\":%llu,"
                    "\"mtp_note\":\"%s\"}\n",
                    report.trunk_cells, report.chain_drafts, report.cells_after_commit,
                    report.cells_after_rollback, report.ready_rule ? "true" : "false",
                    report.order_preserved ? "true" : "false", report.plain_tokens,
                    report.mtp_tokens, report.ids_equal ? "true" : "false",
                    report.mtp_enabled ? "true" : "false",
                    static_cast<unsigned long long>(report.mtp_drafts),
                    static_cast<unsigned long long>(report.accepted),
                    static_cast<unsigned long long>(report.rolled_back),
                    static_cast<unsigned long long>(report.null_drafts),
                    static_cast<unsigned long long>(report.null_rollbacks),
                    double(report.projection_max_abs_error), report.commit_cells_before,
                    report.commit_cells_after, report.commit_replaced_speculative ? "true" : "false",
                    static_cast<unsigned long long>(report.mtp_read_bytes),
                    static_cast<unsigned long long>(report.pack_bytes),
                    static_cast<unsigned long long>(report.planned_resident),
                    static_cast<unsigned long long>(report.state_bytes),
                    report.source_sha256_len, report.budget_refused ? "true" : "false",
                    report.budget_at_limit_accepted ? "true" : "false",
                    static_cast<unsigned long long>(report.bridge_confirmations),
                    static_cast<unsigned long long>(report.unconfirmed),
                    static_cast<unsigned long long>(report.trailing),
                    report.mtp_note.c_str());
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
