// ---- strata-ps5 r42 mtp-head-buf (1 Dec 2026; 15-upstream/up_draft.py), ported from upstream Strata 0e091d4f9 (#5841,
// mtp_head_rule.hpp): --mtp-q4 head|all rewrites the gathered draft-head subset in place as Q4_0 rows (n_embd / 32 * 18
// bytes). The buffer was sized for the head's own row, and an IQ4_XS head (IQ2_XS's: 1,360 bytes against Q4_0's 1,440 at
// n_embd 2560) has the narrower row, so the write went past it ("mtp: writing the draft head", config xI4n in
// console/n12-exact/RESULTS.md section 27). The buffer, bind_bytes and the vram_ account take the wider of the two rows.
// Heads at least as wide as Q4_0 (Q6_K, Q8_0), --mtp-q4 off and the in-place shortlist (STRATA_PS5_MTP_SL, no copy) are
// unchanged.
static int64_t ps5_mtp_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) {
    const int64_t q4_row = (q4_head && n_embd > 0 && n_embd % 32 == 0) ? (n_embd / 32) * 18 : 0;
    return std::max(head_row_bytes, q4_row);
}

