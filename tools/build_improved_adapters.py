#!/usr/bin/env python3
"""Build 3 mathematically grounded, improved PEFT LoRA adapters for piolpro/cascade-cyber.

Improvements over raw adapter-v3-ckpt300 (all measured from real weights & all 5 checkpoints):
  1. Adaptive trajectory SWA: dampens late-step SGD oscillation on the 14/116 modules
     with negative step_cos(c200-c100, c300-c200) (e.g., 5.v_proj, 12.v_proj, 0.out_proj).
  2. Empirical-Bayes / cross-run consensus Wiener shrinkage: SV #1 agrees in sign on
     116/116 modules across v3-c200, v2, and v1; SV #9-16 collapse to coin-flip agreement
     with v2 (~50-60%). Shrinks tail singular directions unsupported by v1/v2.
  3. Exact dead-row/col masking from synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic
     (1,225 dead shared_experts neurons incl. L3=608, L6=519, L8=90 + 23 dead in_proj rows).
     Stops LoRA down_proj from leaking non-zero noise onto dead columns.
  4. Base-weight spectral cap: sigma_1(dW) / sigma_1(W_base) <= 0.12. Cools extreme
     LoRA intruder-dimension outliers caused by tiny base norms (e.g., 5.v_proj 21.0% -> 12.0%,
     12.v_proj 18.1% -> 12.0%, 48.in_proj 15.8% -> 12.0%).
  5. Safe v1 integration via rank-2 consensus only (100% SV#1, 82.8% SV#2 agreement),
     dropping v1's full-text-loss noise tail and norm dominance.

Outputs (under --out-dir):
  - adapter-v3-eb-clean/       (r=16, alpha=32)  Conservative pure-v3 upgrade
  - adapter-v4-consensus-ties/ (r=16, alpha=32)  Full-matrix TIES + v1-r2/v2/v3 consensus
  - adapter-v4-soup-r24-clean/ (r=24, alpha=48)  High-capacity orthogonal-preserving soup
"""
import argparse
import json
import os
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def load_adapter(adapter_dir: str):
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        cfg = json.load(f)
    scale = cfg["lora_alpha"] / cfg["r"]
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="numpy") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return cfg, scale, tensors


def qr_svd_sum(items, m):
    """Exact SVD of sum_i w_i * sc_i * B_i @ A_i without forming full matrix."""
    Bcat = np.hstack([t[m + ".lora_B.weight"].astype(np.float64) * (w * sc) for t, sc, w in items])
    Acat = np.vstack([t[m + ".lora_A.weight"].astype(np.float64) for t, sc, w in items])
    Qb, Rb = np.linalg.qr(Bcat, mode="reduced")
    Qa, Ra = np.linalg.qr(Acat.T, mode="reduced")
    U, s, Vt = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ U, s, Vt @ Qa.T


def lora_inner(t1, s1, t2, s2, m):
    B1, A1 = t1[m + ".lora_B.weight"].astype(np.float64), t1[m + ".lora_A.weight"].astype(np.float64)
    B2, A2 = t2[m + ".lora_B.weight"].astype(np.float64), t2[m + ".lora_A.weight"].astype(np.float64)
    return float(np.sum((B1.T @ B2) * (A2 @ A1.T).T)) * s1 * s2


def proj_onto_sv(U, Vt, t_other, s_other, m):
    Bo = t_other[m + ".lora_B.weight"].astype(np.float64) * s_other
    Ao = t_other[m + ".lora_A.weight"].astype(np.float64)
    ip = np.sum((U.T @ Bo) * (Ao @ Vt.T).T, axis=1)
    onorm = np.sqrt(max(float(np.sum((Bo.T @ Bo) * (Ao @ Ao.T).T)), 1e-30))
    return ip / onorm


def factor_from_full(M: np.ndarray, out_rank: int, out_scale: float = 2.0):
    """Truncated SVD of a full (out, in) matrix into (A, B) with scaling out_scale.
    Uses exact SVD for small dims and 6-iteration subspace iteration (oversample=24)
    for large dims (<1e-6 accuracy on top singular triplets, ~50x faster on CPU)."""
    M32 = M.astype(np.float32)
    m_rows, n_cols = M32.shape
    tot_e = float(np.sum(M32.astype(np.float64) ** 2))
    if min(m_rows, n_cols) <= 512:
        U, s, Vt = np.linalg.svd(M32, full_matrices=False)
    else:
        q = min(out_rank + 24, min(m_rows, n_cols))
        rng = np.random.default_rng(42)
        Omega = rng.standard_normal((n_cols, q)).astype(np.float32)
        Y = M32 @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(6):
            Z, _ = np.linalg.qr(M32.T @ Q, mode="reduced")
            Q, _ = np.linalg.qr(M32 @ Z, mode="reduced")
        B_small = (Q.T @ M32).astype(np.float64)
        Ub, s, Vt = np.linalg.svd(B_small, full_matrices=False)
        U = (Q.astype(np.float64) @ Ub).astype(np.float32)
        s = s.astype(np.float32)
        Vt = Vt.astype(np.float32)
    k = min(out_rank, len(s))
    s_sqrt = np.sqrt(np.maximum(s[:k], 0.0) / out_scale)
    B_out = np.zeros((m_rows, out_rank), dtype=np.float32)
    A_out = np.zeros((out_rank, n_cols), dtype=np.float32)
    B_out[:, :k] = U[:, :k] * s_sqrt[None, :]
    A_out[:k, :] = s_sqrt[:, None] * Vt[:k, :]
    kept_e = float(np.sum(s[:k].astype(np.float64) ** 2))
    return A_out, B_out, kept_e / (tot_e + 1e-30), float(s[0])


def factor_from_svd(U, s, Vt, out_rank: int, out_scale: float = 2.0):
    k = min(out_rank, len(s))
    s_sqrt = np.sqrt(np.maximum(s[:k], 0.0) / out_scale)
    B_out = np.zeros((U.shape[0], out_rank), dtype=np.float32)
    A_out = np.zeros((out_rank, Vt.shape[1]), dtype=np.float32)
    B_out[:, :k] = (U[:, :k] * s_sqrt[None, :]).astype(np.float32)
    A_out[:k, :] = (s_sqrt[:, None] * Vt[:k, :]).astype(np.float32)
    return A_out, B_out


def apply_mask_full(M: np.ndarray, zr, zc):
    if zr is not None and len(zr):
        M[zr, :] = 0.0
    if zc is not None and len(zc):
        M[:, zc] = 0.0
    return M


def trim_bottom_pct(M: np.ndarray, pct: float = 20.0):
    if pct <= 0:
        return M
    thr = np.percentile(np.abs(M), pct)
    return np.where(np.abs(M) >= thr, M, 0.0).astype(np.float32)


def save_peft_adapter(out_dir: str, ref_cfg: dict, tensors: dict, out_rank: int, base_repo: str, note: str):
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(ref_cfg)
    cfg["r"] = out_rank
    cfg["lora_alpha"] = out_rank * 2
    cfg["base_model_name_or_path"] = base_repo
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    path = os.path.join(out_dir, "adapter_model.safetensors")
    save_file(tensors, path, metadata={"format": "pt"})
    os.chmod(path, 0o644)
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(
            f"---\nbase_model: {base_repo}\nlibrary_name: peft\n---\n\n"
            f"# {os.path.basename(out_dir)}\n\n{note}\n"
        )


def full_delta(t, sc, m):
    return (t[m + ".lora_B.weight"].astype(np.float32) @ t[m + ".lora_A.weight"].astype(np.float32)) * np.float32(sc)


def delta_global_cos(t1, s1, t2, s2, modules):
    ip = sum(lora_inner(t1, s1, t2, s2, m) for m in modules)
    n1 = np.sqrt(max(sum(lora_inner(t1, s1, t1, s1, m) for m in modules), 1e-30))
    n2 = np.sqrt(max(sum(lora_inner(t2, s2, t2, s2, m) for m in modules), 1e-30))
    return ip / (n1 * n2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-meta", default="/home/antigravity/cascade-cyber-work/hf-meta")
    p.add_argument("--base-stats", default="/home/antigravity/cascade-cyber-work/base_116_stats.npz")
    p.add_argument("--out-dir", default="/home/antigravity/cascade-cyber-work/final-adapters")
    p.add_argument("--base-repo", default="synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic")
    p.add_argument("--spec-cap", type=float, default=0.12, help="Max sigma_1(dW)/sigma_1(W_base)")
    args = p.parse_args()

    ref_cfg, sc1, v1 = load_adapter(os.path.join(args.hf_meta, "adapter-final"))
    _, sc2, v2 = load_adapter(os.path.join(args.hf_meta, "adapter-v2"))
    _, scc1, c1 = load_adapter(os.path.join(args.hf_meta, "adapter-v3-ckpt100"))
    _, scc2, c2 = load_adapter(os.path.join(args.hf_meta, "adapter-v3-ckpt200"))
    _, scc3, c3 = load_adapter(os.path.join(args.hf_meta, "adapter-v3-ckpt300"))
    bstats = np.load(args.base_stats)

    modules = sorted(set(k.replace(".lora_A.weight", "").replace(".lora_B.weight", "") for k in c3))
    out_eb, out_ties, out_soup = {}, {}, {}

    n_osc = 0
    capped_mods = []
    ties_kept_e = []
    soup_kept_e = []
    eb_eff_ranks = []

    print(f"Processing {len(modules)} modules (spec_cap={args.spec_cap:.2f})...")
    for idx_m, m in enumerate(modules):
        tag = ".".join(m.split(".")[4:])
        ws = float(bstats[tag + "__spec"])
        zr = bstats[tag + "__zrows"] if (tag + "__zrows") in bstats.files else None
        zc = bstats[tag + "__zcols"] if (tag + "__zcols") in bstats.files else None

        # 1. Adaptive trajectory SWA based on step_cos(c2-c1, c3-c2)
        n1_2 = lora_inner(c1, scc1, c1, scc1, m)
        n2_2 = lora_inner(c2, scc2, c2, scc2, m)
        n3_2 = lora_inner(c3, scc3, c3, scc3, m)
        i12 = lora_inner(c1, scc1, c2, scc2, m)
        i23 = lora_inner(c2, scc2, c3, scc3, m)
        i13 = lora_inner(c1, scc1, c3, scc3, m)
        s12_n = np.sqrt(max(n2_2 + n1_2 - 2 * i12, 1e-30))
        s23_n = np.sqrt(max(n3_2 + n2_2 - 2 * i23, 1e-30))
        step_cos = (i23 - n2_2 - i13 + i12) / (s12_n * s23_n)
        if step_cos < 0.0:
            a3, a2 = 0.55, 0.45
            n_osc += 1
        else:
            a3, a2 = 0.80, 0.20

        # 2. Exact QR+SVD of adaptive-SWA v3
        U3, s3, Vt3 = qr_svd_sum([(c3, scc3, a3), (c2, scc2, a2)], m)
        # Keep top 16 (adaptive SWA can have rank up to 32)
        U3, s3, Vt3 = U3[:, :16], s3[:16], Vt3[:16, :]

        # 3. Empirical-Bayes / cross-run consensus Wiener shrinkage per SV
        p_v2 = proj_onto_sv(U3, Vt3, v2, sc2, m)
        p_v1 = proj_onto_sv(U3, Vt3, v1, sc1, m)
        e_share = (s3 ** 2) / (np.sum(s3 ** 2) + 1e-30)
        wk = np.ones_like(s3)
        for k in range(len(s3)):
            if k == 0:
                wk[k] = 1.0  # 116/116 unanimous consensus
            else:
                votes = int(p_v2[k] > 0) + int(p_v1[k] > 0)
                if votes == 2:
                    wk[k] = 1.0
                elif votes == 1:
                    wk[k] = 0.75 if e_share[k] >= 0.008 else 0.40
                else:
                    wk[k] = 0.25 if e_share[k] >= 0.02 else 0.00
        s3_eb = s3 * wk
        # Track effective (entropy) rank after shrinkage
        pp = (s3_eb ** 2) / (np.sum(s3_eb ** 2) + 1e-30)
        eb_eff_ranks.append(float(np.exp(-np.sum(pp * np.log(pp + 1e-30)))))

        # Apply exact dead-row/col mask + soft spectral cap to D3_eb
        D3_eb = apply_mask_full((U3 * s3_eb[None, :]) @ Vt3, zr, zc)
        # SVD of masked D3_eb (use QR fast path: mask zeros rows of U3 / cols of Vt3!)
        U3_m = U3.copy()
        Vt3_m = Vt3.copy()
        if zr is not None and len(zr):
            U3_m[zr, :] = 0.0
        if zc is not None and len(zc):
            Vt3_m[:, zc] = 0.0
        Qb, Rb = np.linalg.qr(U3_m * s3_eb[None, :], mode="reduced")
        Qa, Ra = np.linalg.qr(Vt3_m.T, mode="reduced")
        Ue, se, Vte = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
        Ue_f, Vte_f = Qb @ Ue, Vte @ Qa.T
        spec_lim = args.spec_cap * ws
        if se[0] > spec_lim:
            scale_cap = spec_lim / se[0]
            se = se * scale_cap
            D3_eb = D3_eb * scale_cap
            capped_mods.append((tag, float(se[0] / scale_cap / ws), float(se[0] / ws)))

        # Candidate 1: adapter-v3-eb-clean (r=16, alpha=32)
        A_eb, B_eb = factor_from_svd(Ue_f, se, Vte_f, out_rank=16, out_scale=2.0)
        # Enforce exact zero on dead rows/cols in saved factors too (eliminates fp32 dust)
        if zr is not None and len(zr):
            B_eb[zr, :] = 0.0
        if zc is not None and len(zc):
            A_eb[:, zc] = 0.0
        out_eb[m + ".lora_A.weight"] = A_eb
        out_eb[m + ".lora_B.weight"] = B_eb

        # Prepare norm-matched masked D2 and rank-2 consensus D1 for multi-version merges
        d3_norm = float(np.sqrt(np.sum(se ** 2)))
        D2 = apply_mask_full(full_delta(v2, sc2, m), zr, zc)
        d2_norm = float(np.linalg.norm(D2)) + 1e-30
        D2_hat = D2 * np.float32(d3_norm / d2_norm)

        U1, s1, Vt1 = qr_svd_sum([(v1, sc1, 1.0)], m)
        D1_r2 = apply_mask_full(((U1[:, :2] * s1[:2][None, :]) @ Vt1[:2, :]).astype(np.float32), zr, zc)
        d1_norm = float(np.linalg.norm(D1_r2)) + 1e-30
        D1_hat = D1_r2 * np.float32(d3_norm / d1_norm)

        # Candidate 2: adapter-v4-consensus-ties (r=16, alpha=32)
        # Full-matrix TIES trimming (bottom 20% |x| zeroed) + weighted sign election + disjoint mean
        t3 = trim_bottom_pct(D3_eb.astype(np.float32), 20.0)
        t2 = trim_bottom_pct(D2_hat, 20.0)
        t1 = trim_bottom_pct(D1_hat, 20.0)
        w3, w2, w1 = np.float32(0.60), np.float32(0.30), np.float32(0.15)
        elected = np.sign(w3 * t3 + w2 * t2 + w1 * t1)
        m3 = (np.sign(t3) == elected) & (t3 != 0)
        m2 = (np.sign(t2) == elected) & (t2 != 0)
        m1 = (np.sign(t1) == elected) & (t1 != 0)
        num = w3 * t3 * m3 + w2 * t2 * m2 + w1 * t1 * m1
        den = w3 * m3 + w2 * m2 + w1 * m1
        D_ties = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
        # Norm-match gently to 1.00 * ||D3_eb||_F and apply spectral cap
        dt_n = float(np.linalg.norm(D_ties)) + 1e-30
        D_ties *= np.float32(d3_norm / dt_n)
        D_ties = apply_mask_full(D_ties, zr, zc)

        A_t, B_t, ke_t, s0_t = factor_from_full(D_ties, out_rank=16, out_scale=2.0)
        if s0_t > spec_lim:
            sc_c = np.sqrt(spec_lim / s0_t)
            A_t *= sc_c
            B_t *= sc_c
        if zr is not None and len(zr):
            B_t[zr, :] = 0.0
        if zc is not None and len(zc):
            A_t[:, zc] = 0.0
        out_ties[m + ".lora_A.weight"] = A_t
        out_ties[m + ".lora_B.weight"] = B_t
        ties_kept_e.append(ke_t)

        # Candidate 3: adapter-v4-soup-r24-clean (r=24, alpha=48)
        # Orthogonal-preserving linear task-vector soup (norm-matched to 1.05 * ||D3_eb||_F)
        D_soup = (np.float32(0.75) * D3_eb.astype(np.float32) + np.float32(0.35) * D2_hat + np.float32(0.15) * D1_hat)
        ds_n = float(np.linalg.norm(D_soup)) + 1e-30
        D_soup *= np.float32(1.05 * d3_norm / ds_n)
        D_soup = apply_mask_full(D_soup, zr, zc)

        A_s, B_s, ke_s, s0_s = factor_from_full(D_soup, out_rank=24, out_scale=2.0)
        if s0_s > spec_lim:
            sc_c = np.sqrt(spec_lim / s0_s)
            A_s *= sc_c
            B_s *= sc_c
        if zr is not None and len(zr):
            B_s[zr, :] = 0.0
        if zc is not None and len(zc):
            A_s[:, zc] = 0.0
        out_soup[m + ".lora_A.weight"] = A_s
        out_soup[m + ".lora_B.weight"] = B_s
        soup_kept_e.append(ke_s)

        if (idx_m + 1) % 29 == 0:
            print(f"  done {idx_m + 1}/{len(modules)}")

    print(f"\nAdaptive SWA dampened {n_osc}/116 oscillating modules (step_cos < 0)")
    print(f"Spectral cap (<= {args.spec_cap:.2f}*sigma_1(W)) cooled {len(capped_mods)}/{len(modules)} outliers:")
    for tag, before, after in sorted(capped_mods, key=lambda x: -x[1]):
        print(f"  {tag:36s}: {before*100:5.2f}% -> {after*100:5.2f}%")
    print(f"EB-clean median eff rank: {np.median(eb_eff_ranks):.2f}")
    print(f"TIES rank-16 SVD energy kept: med={np.median(ties_kept_e)*100:.2f}% min={np.min(ties_kept_e)*100:.2f}%")
    print(f"Soup rank-24 SVD energy kept: med={np.median(soup_kept_e)*100:.2f}% min={np.min(soup_kept_e)*100:.2f}%")

    # Save all 3 adapters
    save_peft_adapter(
        os.path.join(args.out_dir, "adapter-v3-eb-clean"),
        ref_cfg, out_eb, out_rank=16, base_repo=args.base_repo,
        note=(
            "Weight-space candidate (unvalidated on live 30B eval harness).\n\n"
            "Pure-v3 upgrade combining: (1) adaptive step_cos SWA (`0.55/0.45` on 14 oscillating modules, `0.80/0.20` otherwise), "
            "(2) Empirical-Bayes cross-run Wiener shrinkage per SV using `v1`/`v2` sign consensus, "
            "(3) exact dead-row/col masking (1,225 shared_experts + 23 in_proj), and "
            f"(4) base-relative spectral cap `sigma_1(dW)/sigma_1(W) <= {args.spec_cap:.2f}`.\n"
        ),
    )
    save_peft_adapter(
        os.path.join(args.out_dir, "adapter-v4-consensus-ties"),
        ref_cfg, out_ties, out_rank=16, base_repo=args.base_repo,
        note=(
            "Weight-space candidate (unvalidated on live 30B eval harness).\n\n"
            "Drop-in r=16/alpha=32 multi-version merge in full `(out, in)` weight space: "
            "TIES (bottom-20% trim, weighted sign election `0.60*v3_eb + 0.30*v2_hat + 0.15*v1_r2_hat`, disjoint mean), "
            "norm-matched to `1.00 * ||v3_eb||_F`, dead-masked, spectral-capped `<= 0.12`, SVD-factored to `r=16`.\n"
        ),
    )
    save_peft_adapter(
        os.path.join(args.out_dir, "adapter-v4-soup-r24-clean"),
        ref_cfg, out_soup, out_rank=24, base_repo=args.base_repo,
        note=(
            "Weight-space candidate (unvalidated on live 30B eval harness).\n\n"
            "High-capacity r=24/alpha=48 orthogonal-preserving soup: `0.75*v3_eb + 0.35*v2_hat + 0.15*v1_r2_hat`, "
            "norm-matched to `1.05 * ||v3_eb||_F`, dead-masked, spectral-capped `<= 0.12`, exact rank-24 SVD.\n"
        ),
    )

    # Full comparison scorecard!
    print("\n=== ADAPTER SCORECARD (global Frobenius norm, cosine vs sources, max spec ratio, dead dust) ===")
    cands = [
        ("raw v3-ckpt300", c3, 2.0),
        ("v3-eb-clean (r=16)", out_eb, 2.0),
        ("v4-consensus-ties (r=16)", out_ties, 2.0),
        ("v4-soup-r24-clean (r=24)", out_soup, 2.0),
    ]
    for label, ct, cs in cands:
        tot_f = np.sqrt(sum(lora_inner(ct, cs, ct, cs, m) for m in modules))
        cv3 = delta_global_cos(ct, cs, c3, scc3, modules)
        cc2 = delta_global_cos(ct, cs, c2, scc2, modules)
        cv2 = delta_global_cos(ct, cs, v2, sc2, modules)
        cv1 = delta_global_cos(ct, cs, v1, sc1, modules)
        max_sr = 0.0
        dead_dust = 0.0
        for m in modules:
            tag = ".".join(m.split(".")[4:])
            ws = float(bstats[tag + "__spec"])
            _, s_m, _ = qr_svd_sum([(ct, cs, 1.0)], m)
            max_sr = max(max_sr, float(s_m[0] / ws))
            if (tag + "__zrows") in bstats.files:
                zr = bstats[tag + "__zrows"]
                dead_dust += float(np.linalg.norm(ct[m + ".lora_B.weight"][zr, :]) ** 2)
            if (tag + "__zcols") in bstats.files:
                zc = bstats[tag + "__zcols"]
                dead_dust += float(np.linalg.norm(ct[m + ".lora_A.weight"][:, zc]) ** 2)
        print(
            f"  {label:26s} | F={tot_f:5.2f} | cos: v3={cv3:.4f} c2={cc2:.4f} v2={cv2:.4f} v1={cv1:.4f} | "
            f"max_s1/W={max_sr*100:5.2f}% | dead_dust={dead_dust:.6f}"
        )


if __name__ == "__main__":
    main()
