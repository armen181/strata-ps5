// ---- strata-ps5 r42 mmq-ids-slack (1 Dec 2026, opt-in STRATA_PS5_MMQ_IDS_SLACK=1; 15-upstream/up_draft.py), ported from
// upstream Strata f225844d1 (PR #5108, quantforge-br; mmq_ids_margin.hpp / mmq_ids_rows). llama.cpp's MMQ reads the row-id
// table past an expert's last row: its main kernel copies a whole J-column tile of ids (up to J - 1 past the rows), and
// the stream-k fixup reads up to roundup(max_rows, J) from the expert's first row. J is at most 128 (mul_mat_q_switch_J:
// 8 .. 128 in steps of 8) and an expert takes at most one row per token (max_rows <= T), so a table of T*K rows needs
// roundup(T, 128) + 128 more. They are allocated and given identity ids too (never routed to). Unset: the table is T*K
// rows as before (Alloc::take's 256 bytes and its rounding to 256 bytes are the only slack). 0: the size overflows.
bool ps5_mmq_ids_slack_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PS5_MMQ_IDS_SLACK");
        const bool v = e != nullptr && e[0] == '1' && e[1] == 0;
        if (v) std::fprintf(stderr, "strata ps5: STRATA_PS5_MMQ_IDS_SLACK=1: the MMQ row-id tables get the tile over-read slack\n");
        return v;
    }();
    return on;
}
size_t ps5_mmq_ids_table_rows(size_t rows, size_t max_rows) {   // rows + roundup(max_rows, 128) + 128 (0: overflow)
    if (!ps5_mmq_ids_slack_on()) return rows;
    constexpr size_t J = 128;
    if (max_rows > ((size_t) 1 << 40)) return 0;   // (no chunk is near this: an overflow guard only)
    const size_t margin = (max_rows + J - 1) / J * J + J;
    return rows > ((size_t) 1 << 50) ? 0 : rows + margin;
}
size_t mmq_ids_rows(size_t T) {   // the MoE identity table of a T-token chunk (carve, bytes_needed_impl, the iotas)
    if (!ps5_mmq_ids_slack_on()) return T * (size_t) K;
    return T > ((size_t) 1 << 40) ? 0 : ps5_mmq_ids_table_rows(T * (size_t) K, T);
}
