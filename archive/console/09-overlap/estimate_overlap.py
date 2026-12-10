#!/usr/bin/env python3
"""The per-layer time model of 09-overlap-design.md, section 5 (estimates, not measurements).

    python3 -I estimate_overlap.py

One verify layer takes  C = max(C_crit, C_gpu, C_drive)  ms:
  C_crit  = dispatch + [first-read latency + t_dem * D'] + gap       (the serving thread's path; D' > 0)
  C_gpu   = GPU work of the layer + the predictor's GPU work + dispatch
  C_drive = first-read latency + t_drive * (D' + P)                  (the drive cannot exceed its rate)
D' = the layer's demand reads left after the useful predictions of the layer before.  A window takes 48 C + W.
"""

D0, T_FIRST, T_DEM, T_DRIVE = 0.08, 0.19, 0.39, 0.33   # ms; t_dem: today's per-expert demand cost (5.26 GB/s busy rate)
U_CPU = 0.57      # useful CPU-ahead reads per layer today (thinking40 FINAL counters, another build: 33.7% of 1.67)
LAND = 0.85       # share of useful predictions that land before the next layer's dispatch (the rest are joined)
PRED_GPU = 0.17   # the predictor's GPU work per layer (= the measured "router+plan+bell" stage, which it repeats)

WORKLOADS = {
    # name: (ms per window today, tokens per window, pool ms/layer, gap ms/layer, GPU work ms/layer, label)
    # run C: STRATA_DECODE_TIMING (pool = per-layer host, gap = GPU-reach wait) and STRATA_VERIFY_PROFILE (GPU
    # work = the layers' non-wait stages, 38.37 GDN + 14.35 QSA ms/window), measured on the PS5 on 10 Nov.
    "run C (8K prompt, 1,000 tokens, T 3.47; measured 10 Nov)": (117.37, 2.81, 61.78 / 48, 42.01 / 48, 52.72 / 48, "M"),
    "long game, thinking pass (07: 107.1 ms, 1.73 tok)": (107.1, 1.73, None, 0.70, 0.95, "A"),
    "short game pass (07: 125.2 ms, 3.15 tok)": (125.2, 3.15, None, 0.90, 1.12, "A"),
}
DEMAND_TODAY = {   # demand reads per layer where the pool time is not measured (07 bytes x 61% demand share)
    "long game, thinking pass (07: 107.1 ms, 1.73 tok)": 2.66,
    "short game pass (07: 125.2 ms, 3.15 tok)": 3.00,
}
SCENARIOS = [("CPU-like precision", 2, 0.34), ("P=2, p=0.50", 2, 0.50), ("P=2, p=0.65", 2, 0.65),
             ("P=3, p=0.65", 3, 0.65), ("P=3, p=0.75", 3, 0.75), ("P=3, p=0.85", 3, 0.85), ("ideal", None, 1.0)]


def layer_ms(D, gap, gpu, P, pred_gpu):
    crit = D0 + (T_FIRST + T_DEM * D if D > 0.05 else 0.0) + gap
    gpu_b = gpu + pred_gpu + D0
    drive = T_FIRST + T_DRIVE * (D + P)
    return max(crit, gpu_b, drive), crit, gpu_b, drive


def main():
    print(__doc__)
    for name, (win, tok, pool, gap, gpu, label) in WORKLOADS.items():
        D_today = (pool - D0 - T_FIRST) / T_DEM if pool is not None else DEMAND_TODAY[name]
        pool_today = D0 + T_FIRST + T_DEM * D_today
        C_today = pool_today + gap
        W = win - 48 * C_today
        need = D_today + U_CPU
        print(f"{name} [{label}]: today {win:.1f} ms/window, {1000 * tok / win:.1f} t/s; per layer: pool {pool_today:.3f}, "
              f"gap {gap:.3f}, GPU work {gpu:.3f} ms; demand reads {D_today:.2f}/layer, needed without prediction "
              f"{need:.2f}; other {W:.1f} ms/window")
        for sname, P, p in SCENARIOS:
            if P is None:
                P = need
            U = min(p * P, 0.9 * need if p < 1.0 else need)
            U_eff = U * (LAND + 0.5 * (1.0 - LAND)) if p < 1.0 else U
            Dp = max(0.0, need - U_eff)
            C, crit, gpu_b, drive = layer_ms(Dp, gap, gpu, P, PRED_GPU)
            T = 48 * C + W
            bound = "drive" if C == drive else ("GPU" if C == gpu_b else "reads+gap")
            print(f"  {sname:20s} D'={Dp:4.2f}  layer {C:.3f} ms ({bound})  window {T:6.1f} ms  x{win / T:.2f}  "
                  f"{1000 * tok / T:5.1f} t/s")
    # --spec-split on run C: two token groups; each group's reads hide the other group's gap work
    name = "run C (8K prompt, 1,000 tokens, T 3.47; measured 10 Nov)"
    win, tok, pool, gap, gpu, _ = WORKLOADS[name]
    D_today = (pool - D0 - T_FIRST) / T_DEM
    W = win - 48 * (pool + gap)
    print("--spec-split on run C (A: dense GPU work 0.72 ms per group and layer; per-group ECAP grows the misses by f)")
    for f in (1.0, 1.25, 1.5):
        D = D_today * f
        DA, DB = 0.55 * D, 0.45 * D
        poolA, poolB = D0 + T_FIRST + T_DEM * DA, D0 + T_FIRST + T_DEM * DB
        gap_group = 0.077 + 0.016 + 0.72   # one group's cold experts, combine and next-layer mixer + router
        reads = poolA + poolB + max(0.0, gap_group - poolB) + max(0.0, gap_group - poolA)
        gpu2 = 2 * (0.72 + 0.6 * (0.17 + 0.077) + 0.016) + 2 * D0
        C = max(reads, gpu2)
        T = 48 * C + W
        print(f"  f={f:.2f}: reads {DA:.2f}+{DB:.2f}/layer, serving path {reads:.3f} ms, GPU {gpu2:.3f} ms -> layer "
              f"{C:.3f} ms, window {T:.1f} ms, x{win / T:.2f}")
    return 0


if __name__ == "__main__":
    main()
