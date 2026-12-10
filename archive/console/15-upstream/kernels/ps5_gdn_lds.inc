// strata-ps5 gdn-lds (1 Dec 2026, opt-in STRATA_PS5_GDN_LDS=1): inserted by up_kernels.py into
// src/kernels/cuda/verify_kernels.cu after gdn_step_norm_multi_kernel. Ported from open Strata PR #3226 (bsorensen110,
// "optimize GDN verify kernels with LDS-only barriers"), with gfx1013 added to its barrier.
//
// ps5_vk_sync_lds: a block barrier that only makes the block's LDS stores visible. On gfx10 in WGP mode (the HIP
// default) __syncthreads() is also a workgroup-scope fence: s_waitcnt vmcnt(0) / vscnt(0) (every global load and store
// of the wave in flight) and buffer_gl0_inv after the s_barrier. The kernel below shares only LDS between its threads
// (sk, sq, red_kv, red_o, wsum); its global reads are read-only inputs and every global write is the writing thread's
// own (y, xq, its state rows), so the LDS-only barrier orders everything the threads exchange.
__device__ __forceinline__ void ps5_vk_sync_lds() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1013__) || defined(__gfx1030__) || defined(__gfx1100__) || \
    defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// gdn_step_norm_multi_kernel with #3226's changes: the barriers are ps5_vk_sync_lds; the next token's k (row group 0)
// or q (row group 1) is loaded into a register at the top of a step and stored to the other LDS buffer after this
// step's kv dot (the loads of v, beta and z move up too). Every float operation is the original's, on the same
// values, in the same order (the PR's gdn_parity: 100% bitwise, T = 1..8 on RDNA4); not run on gfx1013 - check the
// answer hashes.
template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(S * RG) ps5_gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {}) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    }
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    if (n > 0 && (rg == 0 || (rg == 1 && (ALL_OUT || 0 >= t_out_begin)))) {
        const float kq0 = hbuf[(rg == 0 ? qk : 0) + qh * S + col];
        if (rg == 0) sk[0][col] = kq0;
        else sq[0][col] = kq0;
    }
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        ps5_vk_sync_lds();   // every thread is past step t - 1, which read the buffers `nxt` names now
        const bool load_kq = (t + 1 < n) && (rg == 0 || (rg == 1 && (ALL_OUT || (t + 1 >= t_out_begin))));
        float kq_next = 0.0f;
        if (load_kq) {
            const float* ht_next = ht + C;
            kq_next = ht_next[(rg == 0 ? qk : 0) + qh * S + col];
        }
        const float vt = ht[2 * qk + head * S + col];
        const float g = __expf(gate[(size_t) t * h_v + head]);
        const float bt = beta[(size_t) t * h_v + head];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        if (load_kq) {
            if (rg == 0) sk[nxt][col] = kq_next;
            else sq[nxt][col] = kq_next;
        }
        ps5_vk_sync_lds();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (vt - g * kv_col) * bt;
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            continue;
        }
        const float zz = (rg == 0) ? z[(size_t) t * value_dim + head * S + col] : 0.0f;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        ps5_vk_sync_lds();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        ps5_vk_sync_lds();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

// STRATA_PS5_GDN_LDS=1: gdn_step_norm_multi launches the kernel above in place of gdn_step_norm_multi_kernel (the
// window's rows; the split kernels, the commit and the batch groups keep theirs)
bool ps5_gdn_lds_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_GDN_LDS"); return v != nullptr && v[0] == '1'; }();
    return on;
}

