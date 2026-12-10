    // strata-ps5 sampler-u8 (1 Dec 2026; ported from Strata PR #5033, freapsy, 870ac8052): eight loads in flight a
    // thread (one per round leaves the argmax latency-bound: 243 dependent rounds over a 248,320-logit row); the same
    // elements in the same ascending order with the same strict `>`, so the same token. The tail loop is the old loop.
    constexpr int U = 8;
    const int bd = (int) blockDim.x;
    int v = threadIdx.x;
    for (; v + (U - 1) * bd < n_vocab; v += U * bd) {
        float x[U];
#pragma unroll
        for (int u = 0; u < U; ++u) x[u] = l[v + u * bd];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int vu = v + u * bd;
            const float s = apply_penalties(p.logit_bias ? x[u] + p.logit_bias[vu] : x[u], hit_count(vu), p);
            if (s > bv) { bv = s; best = vu; }
        }
    }
    for (; v < n_vocab; v += bd) {
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
        if (s > bv) { bv = s; best = v; }
    }
