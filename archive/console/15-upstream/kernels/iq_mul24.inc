// strata-ps5 iq-mul24 (1 Dec 2026): the helper that up_kernels.py inserts into src/kernels/cuda/iq_kernels.cu after
// iq_sign.inc's helpers (patch iq-mul24, after iq-fast-sign), and that test_iq_sign.hip includes as it is.
// Ported from open Strata PR #7353 (iq_mul24).
//   ps5_iq_mul24(a, b): a * b as v_mul_i32_i24 (full rate) instead of v_mul_lo_u32 (quarter rate). Exact when
//     |a|, |b| < 2^23 (the low 24 bits of each, sign-extended, multiplied; the product fits 32 bits): the IQ2/IQ3 block
//     sums it scales are at most 32 products of a signed grid byte (|g| <= 62) and an int8 (|q| <= 128), so
//     |sumi| <= 253,952, and the scales are 0..31.
__device__ __forceinline__ int ps5_iq_mul24(int a, int b) {
#if defined(__HIPCC__)
    return __mul24(a, b);
#else
    return a * b;
#endif
}
