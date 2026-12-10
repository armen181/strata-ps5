// strata-ps5 iq-fast-sign (1 Dec 2026): helpers that up_kernels.py inserts into
// src/kernels/cuda/iq_kernels.cu right after unpack_ksigns, and that test_iq_sign.hip includes as they are.
// Ported from upstream Strata 750cbf0db (split engine src/split/src/iqdot_hip.cuh: iq_sign_bytes / iq_negate), open
// Strata PR #7353 (iq_sign_negate4 with v_perm_b32, iq_ksigns8) and project-maya 3ab51d48
// src/ik2/ik2_kernels.cu iqf_sgn4 (MIT, Peasant Smith and the Project Maya contributors).
//
// The i-quant sign expansion in three word operations per sign nibble plus three per grid word, in place of
// __vcmpne4 / __vsub4, which HIP emulates with ~5-6 SWAR word operations each (hip_compat/intrinsics.hpp).
//   ps5_iq_sbits(s): bit i (i = 0..3) of s as 0x00 / 0x01 in byte i. The nibble's four shifted copies (shifts 0, 7, 14,
//     21: 0x00204081) do not overlap, so the multiply carries nothing; both operands fit 24 bits (v_mul_u32_u24).
//   ps5_iq_sneg(g, t): g with each byte whose t byte is 1 negated: (b ^ 0xff) + 1 = -b mod 256. The word-wide add
//     cannot carry into the next byte because no codebook byte is 0 (iq2xxs / iq2xs / iq2s 0x08..0x2b, iq3xxs
//     0x04..0x3e, iq3s 0x01..0x0f). The 0x00 / 0xff mask is one v_perm_b32: selector byte 0 picks byte 0 of
//     0x0000ff00 (0x00), selector byte 1 its byte 1 (0xff).
//   ps5_iq_ksigns8(v): the low byte of unpack_ksigns(v) (the 7 stored signs, bit 7 their parity), not repeated in the
//     four bytes (the multiply by 0x01010101 is gone).
// So with signsN = ps5_iq_sbits(nibble) in place of signsN = __vcmpne4(<nibble spread to the 4 bytes>, 0),
// ps5_iq_sneg(g, signsN) is __vsub4(g ^ maskN, maskN): the same integers for every codebook word and sign byte.
__device__ __forceinline__ uint32_t ps5_iq_sbits(uint32_t s) { return __umul24(s & 0xFu, 0x00204081u) & 0x01010101u; }
__device__ __forceinline__ int ps5_iq_sneg(uint32_t g, uint32_t t) {
#if defined(__HIPCC__)
    return (int) ((g ^ __builtin_amdgcn_perm(0u, 0x0000FF00u, t)) + t);
#else
    return (int) ((g ^ (t * 0xFFu)) + t);
#endif
}
__device__ __forceinline__ uint32_t ps5_iq_ksigns8(uint32_t v) {
    const uint32_t s = v & 0x7Fu;
    return s | ((__popc(s) & 1u) << 7);
}
