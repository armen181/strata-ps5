"""up_kernels: gfx1013 kernel ports from upstream Strata (after ffa80d7) and project-maya (1 Dec 2026).

Six patches, all on base-tree kernel sources of libstrata_kernels.a (q38_variant_build compiles each patched source into
NAME/base and puts it on the link line). Apply order (after the 47 patches of r41): iq-fast-sign iq-mul24 mb-argmax
sampler-u8 qsa-rows8 gdn-lds. None depends on another; none touches a file of another area. Build-level patches (no
variable) change only how integers are computed, and a unit test in 15-upstream/kernels/ proves bit-identity; the
others are off unless their variable is set (unset: the engine runs exactly the code it ran before).

Console tests (T=/data/build/Strata-q38-serve-20261104, in console/15-upstream/kernels/):
  /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip test_iq_sign.hip -I$T/include -o test_iq_sign
  ./test_iq_sign $T/third_party/ggml/ggml-common.h                                  -> "test_iq_sign: PASS"
  /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip test_sampler_u8.hip -o test_sampler_u8
  ./test_sampler_u8                                                                 -> "test_sampler_u8: PASS"
A/B on fresh servers for every patch: p8k IQ2_XS (xI5s4) and IQ3_S (xXm); the 4 answer hashes of docs/08-benchmark.md
must equal r41's (r39's for xXm). Kernel level, if built: native_expert_bench / expdec_bench on the IQ2_S, IQ2_XXS,
IQ3_S, IQ3_XXS layers (r41 binary against r42).

iq-fast-sign   build-level (no variable). In src/kernels/cuda/iq_kernels.cu, every i-quant sign expansion
               `signsN = __vcmpne4(<nibble spread to 4 bytes>, 0); ... __vsub4(g ^ signsN, signsN)` becomes
               `signsN = ps5_iq_sbits(<nibble>); ... ps5_iq_sneg(g, signsN)`, and `signs = unpack_ksigns(v)` becomes
               `ps5_iq_ksigns8(v)` (kernels/iq_sign.inc, inserted after unpack_ksigns). 8 sites each of the K form
               (IQ2_XXS / IQ2_XS / IQ3_XXS) and the P form (IQ2_S / IQ3_S): vec_dot_iq2_xxs/xs/s and iq3_xxs/s_q8_1
               (Fmt<16/17/18/21/22>::dot: the default and AMD-layout kernels, mmvq), Split<16/17/22>::load (staged and
               global grid: STRATA_EXPDEC's expdec_gu_kernel, our gate/up path for hits and misses), Split<18/21>::load
               <false> (load<true>, which EXPDEC uses for IQ3_XXS / IQ3_S, already reads LDS sign masks: unchanged),
               S26Split<21> / S26IQ3S (STRATA_EXPERT_V2) and DotG<16/18/21/22> (mode 5 only: modes 6-8 use SG = 1).
               Why: on gfx1013 __vcmpne4 and __vsub4 are SWAR emulations; a sign-expanded grid word took ~13 VALU ops
               (one a quarter-rate v_mul_lo_u32), now 5 (v_and or v_lshrrev, v_mul_u32_u24, v_and, v_perm_b32,
               v_xad_u32). Static count (old and patched code compiled for gfx1013 with clang 22 on the PC, ISA
               counted, not timed): one EXPDEC step, Split<TG>::load<true> + apply_u over 32 weights, IQ2_S 182 -> 94
               VALU instructions (10 -> 2 v_mul_lo_u32), IQ2_XXS 144 -> 88 (13 -> 1); the loads are unchanged.
               Expected gain: the misses' gate/up compute on the critical path (~3.6 ms/window of staged compute, part
               of it gate/up) -> ~0.3-0.6 ms of an ~88 ms IQ2_XS window (~0.5%); more once the SSD wait falls. IQ3_S
               pack: its IQ2_S gate/up only (IQ3_S / IQ3_XXS under EXPDEC use the LDS masks).
               Exact: the same integers (no codebook byte is 0, so the word add cannot carry; test_iq_sign.hip runs old
               and new on the GPU for every codebook word x every sign byte, both forms, both words, plus a per-byte
               reference). Sources: upstream 750cbf0db (split engine iqdot_hip.cuh, tools/iqdot_test.cu; claim: 0 of 25M
               dots differ, IQ3_S 26K-token answer identical, R9700), open PR #7353 (3zerevelt: iq_sign_negate4 with
               v_perm_b32, iq_ksigns8), project-maya 3ab51d48 src/ik2/ik2_kernels.cu iqf_sgn4 (MIT). Not taken from
               #7353: its gfx11/12 DPP reductions (other arch guards), its LDS sign-table removal for IQ3_XXS / IQ3_S (on
               gfx1013's emulated dp4a the LDS lookup is likely cheaper than ~5 more VALU ops, and a different LDS
               footprint cannot be switched by a variable), its native_gu_fused / native_down_lds hunks (mode 7/8 use
               DotG SG = 1, no sign expansion). Risk: none known for the output; speed should only improve (fewer
               ops, same loads), but it is not measured.
iq-mul24       build-level. The IQ2/IQ3 sub-block scale multiplies (`sumi * ls`, `sumi0 * ls0 + sumi1 * ls1`, `ls * sumi`,
               `sumi *= ls`) in vec_dot_iq2_xxs/xs/s, iq3_xxs/s, Split<16/18/21> and SplitLs2 apply / apply_u and
               DotG<16/18/21/22> (both SG forms) become ps5_iq_mul24 (kernels/iq_mul24.inc: __mul24 =
               v_mul_i32_i24, full rate, instead of v_mul_lo_u32, quarter rate; in the gfx1013 ISA, the same step as
               above: IQ2_S 94 -> 92 VALU, the last 2 / 1 v_mul_lo_u32 gone). One multiply per 32 weights: small.
               Exact: |sumi| <= 32 x 62 x 128 = 253,952 < 2^23 and ls <= 31 (test_iq_sign.hip checks every a in
               [-2^23, 2^23) x b in 0..31). Source: open PR #7353 (iq_mul24). The nibble-slot path (NibLoad,
               STRATA_EXPERT_NIBBLE) is left alone.
mb-argmax      STRATA_MULTI_BLOCK_ARGMAX=1 (upstream's own variable; unset or 0: as before). multi_block_head_ops() /
               argmax_rows_wanted() (verify_kernels.cu) open the multi-block head kernels (argmax_rows: 128 blocks a row;
               row_top_prob_split: 32 single-warp blocks) to any wave32 HIP device; base allowed them on gfx12 only, so
               the variable did nothing on gfx1013. The kernels are compiled for gfx1013 already. Used by: the verify
               head's greedy pick (verify.cpp: argmax_rows instead of sample_tokens' one-block sampler_greedy_kernel),
               the MTP draft's pick and top probability (mtp.cpp, when the draft is not coupled-sampled). Gain: the
               one-block pick walks 248,320 logits with 1,024 threads (243 dependent rounds); claimed RX 7800 XT
               argmax_rows 34.1 -> 6.7 us (1 row), 51.7 -> 12.0 us (5 rows). Estimate here: 0.05-0.3 ms/window.
               Exact: argmax_rows takes the larger value, on equality the lower index (sampler_greedy_kernel's order);
               row_top_prob_split's thread j of block b is row_top_prob's thread 32 b + j and the 32 warp sums are added
               in the same order (claimed bitwise, verify_parity). Source: open PR #7290 (3zerevelt; it also turns
               gfx1101 on by default: not taken). Risk: the last-block pattern (__threadfence, atomicAdd, volatile reads
               of the other blocks' results) was run on gfx11/gfx12, never on gfx10: check the answer hashes.
sampler-u8     build-level. sampler_greedy_kernel (sampler.cu): eight logit loads in flight per thread, then the same
               compares in the same order, the tail loop unchanged (kernels/sampler_u8.inc). The same token and value
               bits by construction; test_sampler_u8.hip runs both loops (ties, NaN, -inf, bias, odd lengths). Used
               where the greedy pick is sample_tokens (the verify head and the MTP pick, both without mb-argmax). Gain:
               the one-block pick is latency-bound; claimed 2x MI50: about -0.4% end to end. Here: tens of us a
               window. Source: PR #5033 (freapsy, draft), commit 870ac8052. Its row_top_prob_kernel half is not
               needed: base already has `#pragma unroll 8` on that loop for HIP.
qsa-rows8      STRATA_PS5_QSA_ROWS_MAX=N, N = 5..8 (needs STRATA_QSA_ROWS=1, set in our configs; unset: 4, as before).
               qsa_block_scores_rows (qsa_select.cu) takes calls of up to N queries with block_scores_rows_kernel<5..8>
               instead of falling back to block_scores_multi_kernel: IQ2_XS runs --spec 4, so its 5-row verify windows
               leave the rows kernel today. Exact: the rows kernel computes each query alone with the same expression
               and tree for any NQ (the same score bits as the multi kernel: base's QSAROWS claim; #3233 extended the
               parity test to nq 5..8). Gain: scores ~14 us/layer at 8K (n_q 4, our select_bench): <= 0.1-0.2 ms/window
               at 8K, 0.3-0.6 ms at 64-128K, 5-row windows only. Source: open PR #3233 part (a) (bsorensen110). Not
               taken: its DPP16 row_xmask sums and gfx1030/11/12 barriers (other arch guards), its WMMA / thread-scorer
               changes (prompt path). Registers (the kernel compiled for gfx1013 with clang 22): NQ 4 / 5 / 6 / 8 use
               95 / 113 / 131 / 167 VGPRs, no spills; start the A/B with N = 5 (our windows have at most 5 rows).
gdn-lds        STRATA_PS5_GDN_LDS=1 (unset: as before). gdn_step_norm_multi (verify_kernels.cu: the window's GDN
               recurrence with outputs, not split, not the commit) launches ps5_gdn_step_norm_multi_kernel
               (kernels/ps5_gdn_lds.inc): #3226's version of gdn_step_norm_multi_kernel - barriers that only make LDS
               visible (`s_waitcnt lgkmcnt(0); s_barrier` on gfx1013: __syncthreads also waits for every global load in
               flight and invalidates L0 in WGP mode) and the next token's k / q read into a register before the kv dot,
               stored to LDS after it (the v, beta and z loads move up). Gain: unknown; GDN is ~7.6 ms of the window's
               critical path (projections included), 3-4 barriers per token step x the GDN layers; guess 0.1-0.5
               ms/window. ISA (clang 22, gfx1013): the original has 4 x (vmcnt(0), vscnt(0), buffer_gl0_inv) at its
               barriers, the new kernel none (its loads stay in flight across them). Exact: the same float operations
               in the same order (#3226: gdn_parity 100% bitwise, T = 1..8,
               RDNA4), but code moves, so FLAGGED: needs the answer-hash check (HIP contracts mul + add across
               statements; a moved load could in principle change a contraction). Source: open PR #3226 (bsorensen110),
               gfx1013 added to its barrier (gfx10 has s_waitcnt lgkmcnt and s_barrier; the asm assembles for gfx1013
               with clang 22). Not taken: the batched-commit default under STRATA_GDN_SPLIT (we do not run the split),
               the barriers of gdn_conv_l2 / gdn_step_commit / the split kernels (shared bodies; the commit runs once a
               window). Risk: an inline-asm barrier on gfx10.1, never run there upstream (AMD's composable_kernel uses
               the same asm on gfx103x).

Base mode 8 (STRATA_EXP_MODE=8) already covers IQ2_XXS (16), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23); it
lacks IQ1_M (29: 6 gate/up tensors of the IQ2_XS pack, which keep the mode-0 launch_gu path). Upstream 7c3f971e1 adds
IQ2_XS (17, not in our packs) and NVFP4 (40); 3d69a1d3b rewrites native_gu_fused_kernel onto Split loads and adds IQ1_M
and Q2_0 - not a contained change, not ported.
"""
from pathlib import Path

_HERE = Path(__file__).resolve().parent
IQ = 'base/src/kernels/cuda/iq_kernels.cu'
VK = 'base/src/kernels/cuda/verify_kernels.cu'
SAMPLER = 'base/src/kernels/cuda/sampler.cu'
QSA = 'base/src/kernels/cuda/qsa_select.cu'


def _inc(name):
    return (_HERE / 'kernels' / name).read_text()


_UNPACK = '''__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
'''

# ---------------------------------------------------------------------------------------------------------- iq-fast-sign
_SIGN_EDITS = [
    ('signs = unpack_ksigns(', 'signs = ps5_iq_ksigns8(', 8),
    ('__vcmpne4(signs & 0x08040201, 0)', 'ps5_iq_sbits(signs)', 8),
    ('__vcmpne4(signs & 0x80402010, 0)', 'ps5_iq_sbits(signs >> 4)', 8),
    ('__vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000)',
     'ps5_iq_sbits(signs_packed_8[l0 / 2])', 8),
    ('__vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000)',
     'ps5_iq_sbits(signs_packed_8[l0 / 2] >> 4)', 8),
    ('__vsub4(grid_pos.x ^ signs0, signs0)', 'ps5_iq_sneg(grid_pos.x, signs0)', 13),
    ('__vsub4(grid_pos.y ^ signs1, signs1)', 'ps5_iq_sneg(grid_pos.y, signs1)', 13),
    ('__vsub4(grid_pos[0] ^ signs0, signs0)', 'ps5_iq_sneg(grid_pos[0], signs0)', 3),
    ('__vsub4(grid_pos[1] ^ signs1, signs1)', 'ps5_iq_sneg(grid_pos[1], signs1)', 3),
    # last, so that no pattern above can match the helpers' comments
    (_UNPACK, _UNPACK + _inc('iq_sign.inc')),
]

# ---------------------------------------------------------------------------------------------------------- iq-mul24
_MUL24_EDITS = [
    ('sumi = sumi * ls / 8;', 'sumi = ps5_iq_mul24(sumi, ls) / 8;', 2),
    ('sumi = sumi * r.ls / 8;', 'sumi = ps5_iq_mul24(sumi, r.ls) / 8;', 2),
    ('const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;',
     'const int sumi = (ps5_iq_mul24(sumi0, ls0) + ps5_iq_mul24(sumi1, ls1) + (sumi0 + sumi1) / 2) / 4;', 3),
    ('const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;',
     'const int sumi = (ps5_iq_mul24(sumi0, r.ls0) + ps5_iq_mul24(sumi1, r.ls1) + (sumi0 + sumi1) / 2) / 4;', 2),
    ('sumi = (ls * sumi + sumi / 2) / 2;', 'sumi = (ps5_iq_mul24(ls, sumi) + sumi / 2) / 2;', 2),
    ('sumi = (r.ls * sumi + sumi / 2) / 2;', 'sumi = (ps5_iq_mul24(r.ls, sumi) + sumi / 2) / 2;', 2),
    ('sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);',
     'sumi = ps5_iq_mul24(sumi, 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F));', 2),
    ('sumi *= r.ls;', 'sumi = ps5_iq_mul24(sumi, r.ls);', 2),
    (_UNPACK, _UNPACK + _inc('iq_mul24.inc')),
]

# ---------------------------------------------------------------------------------------------------------- mb-argmax
_MBH_OLD = '''    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4: the only HIP target #3264 was run on), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1;
'''
_MBH_NEW = '''    // strata-ps5 mb-argmax (1 Dec 2026, ported from open PR #7290): 2 is now another wave32 device, 3 a wave64 one;
    // STRATA_MULTI_BLOCK_ARGMAX=1 opens the multi-block head ops on a wave32 device that is not gfx12 (gfx1013).
    // Unset or 0: as before (gfx12 only).
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4: the only HIP target #3264 was run on), 2 other wave32, 3 wave64
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        arch[dev] = got && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 1 : (got && p.warpSize == 32 ? 2 : 3);
    }
    return arch[dev] == 1 || (env == 1 && arch[dev] == 2);
'''
_ARW_OLD = '    return arch[dev] == 1 && multi_block_head_ops();\n'
_ARW_NEW = ('    // strata-ps5 mb-argmax: wherever multi_block_head_ops() holds - gfx12 as before; another wave32 device only with\n'
            '    // STRATA_MULTI_BLOCK_ARGMAX=1 (unset: false there, as before)\n'
            '    return multi_block_head_ops();\n')

# ---------------------------------------------------------------------------------------------------------- sampler-u8
_SAMPLER_OLD = '''    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
        if (s > bv) { bv = s; best = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
'''
_SAMPLER_NEW = _inc('sampler_u8.inc') + '''    for (int off = 16; off > 0; off >>= 1) {
'''

# ---------------------------------------------------------------------------------------------------------- qsa-rows8
_ROWS_OLD = '''    if (nq > 4 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = (int) nq;
    if (n == 1) block_scores_rows_kernel<1><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 2) block_scores_rows_kernel<2><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 3) block_scores_rows_kernel<3><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else block_scores_rows_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
'''
_ROWS_NEW = '''    // strata-ps5 qsa-rows8 (1 Dec 2026, ported from open PR #3233 part a): STRATA_PS5_QSA_ROWS_MAX=N (5..8) takes calls of
    // up to N queries here (a --spec 4 verify window has 5 rows); each query's scores are computed alone, with the
    // same expression and tree for any NQ: the same bits. Unset: up to 4, as before.
    static const int rows_max = [] {
        const char* v = std::getenv("STRATA_PS5_QSA_ROWS_MAX");
        const int x = v != nullptr ? std::atoi(v) : 0;
        return x >= 5 && x <= MQ ? x : 4;
    }();
    if (nq > rows_max || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = (int) nq;
    if (n == 1) block_scores_rows_kernel<1><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 2) block_scores_rows_kernel<2><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 3) block_scores_rows_kernel<3><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 4) block_scores_rows_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 5) block_scores_rows_kernel<5><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 6) block_scores_rows_kernel<6><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 7) block_scores_rows_kernel<7><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else block_scores_rows_kernel<8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
'''

# ---------------------------------------------------------------------------------------------------------- gdn-lds
_GDN_AT = '// S25 (STRATA_GDN_SPLIT=1): the same recurrence with each head\'s 128 state columns over 4 blocks of 32 columns\n'
_GDN_DISPATCH_OLD = '''    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
'''
_GDN_DISPATCH_NEW = _GDN_DISPATCH_OLD + '''    if (ps5_gdn_lds_on()) {   // strata-ps5 gdn-lds (STRATA_PS5_GDN_LDS=1): the same launches, ps5_gdn_step_norm_multi_kernel
        if (xq && t_out_begin < n_tok) {
            if (all_out) ps5_gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
            else ps5_gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
        } else if (all_out) {
            ps5_gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
        } else {
            ps5_gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (ps5 lds)");
        return;
    }
'''

PATCHES = {
    'iq-fast-sign': dict(edits=[(IQ, _SIGN_EDITS)]),
    'iq-mul24': dict(edits=[(IQ, _MUL24_EDITS)]),
    'mb-argmax': dict(edits=[(VK, [(_MBH_OLD, _MBH_NEW), (_ARW_OLD, _ARW_NEW)])]),
    'sampler-u8': dict(edits=[(SAMPLER, [(_SAMPLER_OLD, _SAMPLER_NEW)])]),
    'qsa-rows8': dict(edits=[(QSA, [(_ROWS_OLD, _ROWS_NEW)])]),
    'gdn-lds': dict(edits=[(VK, [(_GDN_AT, _inc('ps5_gdn_lds.inc') + _GDN_AT),
                                 (_GDN_DISPATCH_OLD, _GDN_DISPATCH_NEW)])]),
}
