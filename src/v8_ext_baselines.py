"""External detectors, shared-class controls and finite-ridge Gaussian diagnostics."""
import argparse
import gzip
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

import v7_multivit_gate as v7
import v8_continuum_final as v8

OUT_EXT = v7.OUTPUT / "v8_ext"


@torch.no_grad()
def finite_tau_null(S22, S23, S33, tau):
    """Quadratic correlation for centered Gaussian residuals with FP64 covariance blocks."""
    d2, d3 = S23.shape
    ev3, ec3 = torch.linalg.eigh(S33 + tau * torch.eye(d3, device=S33.device, dtype=torch.float64))
    A3_inv = (ec3 * ev3.clamp_min(1e-12).reciprocal()) @ ec3.T
    B23 = S23 @ A3_inv
    S2_3_tau = 0.5 * ((S22 + tau * torch.eye(d2, device=S33.device, dtype=torch.float64) - B23 @ S23.T) +
                      (S22 + tau * torch.eye(d2, device=S33.device, dtype=torch.float64) - B23 @ S23.T).T)
    ev2, ec2 = torch.linalg.eigh(S2_3_tau)
    A2_inv = (ec2 * ev2.clamp_min(1e-12).reciprocal()) @ ec2.T

    C_YX = S23 - B23 @ S33  # exact == +tau * B23!
    sign_chk = float((C_YX - tau * B23).abs().max().item())
    C_Y = S22 - B23 @ S23.T - S23 @ B23.T + B23 @ S33 @ B23.T
    M_X = A3_inv @ S33
    M_Y = A2_inv @ C_Y
    var_X = float(2.0 * (M_X * M_X.T).sum().item())
    var_Y = float(2.0 * (M_Y * M_Y.T).sum().item())
    cov_XY = float(2.0 * ((A3_inv @ C_YX.T) * (A2_inv @ C_YX).T).sum().item())
    rho_null_analytic = cov_XY / math.sqrt(max(var_X * var_Y, 1e-18))

    return dict(B=B23, P3=A3_inv, P2=A2_inv, cross=C_YX,
                rho=rho_null_analytic, sign_error=sign_chk)


@torch.no_grad()
def compute_external_baselines(raw_tr, y_tr, y_tr_np, raw_val, oods, W_h, b_h, train_hashes, uniq_masks):
    """Run all 7 external baselines on the exact same 5 hash-grouped seeds (40..44) as v8."""
    dims = [x.size(1) for x in raw_tr]
    z_tr = raw_tr[2]
    z_va = raw_val[2]
    z_oo = {s: oods[s][2] for s in v7.SETS}

    # Precompute deterministic logits (Energy, MaxLogit)
    def logits_of(z):
        out = torch.empty((len(z), W_h.size(0)), device=z.device, dtype=torch.float32)
        for i in range(0, len(z), 2048):
            out[i:i + 2048] = F.linear(z[i:i + 2048], W_h, b_h)
        return out

    lg_va = logits_of(z_va)
    lg_oo = {s: logits_of(z_oo[s]) for s in v7.SETS}
    energy_va = lg_va.logsumexp(1)
    energy_oo = {s: lg_oo[s].logsumexp(1) for s in v7.SETS}
    maxlog_va = lg_va.max(1).values
    maxlog_oo = {s: lg_oo[s].max(1).values for s in v7.SETS}
    del lg_va, lg_oo

    # Deterministic ReAct (90th percentile on a subsample of each fit partition)
    seed_results = {}
    null_diag = {}

    for seed in v7.SEEDS:
        fi_np, ci_np = v7.hash_grouped_80_20_split(y_tr_np, seed, train_hashes)
        fi, ci = torch.from_numpy(fi_np).cuda(), torch.from_numpy(ci_np).cuda()
        yf, yc = y_tr[fi], y_tr[ci]
        zf = z_tr[fi]
        cand = {
            "Energy": (energy_va, energy_oo),
            "MaxLogit": (maxlog_va, maxlog_oo),
        }

        # 1. ReAct (90th-pct activation clip on fit subset, 8K seeded subsample -> exact & avoids torch.quantile 2^24 limit)
        q_idx = torch.randperm(len(zf), generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda")[:8000]
        c_react = float(np.quantile(zf[q_idx].cpu().numpy().ravel(), 0.90))
        def react_fn(z):
            out = torch.empty(len(z), device=z.device)
            for i in range(0, len(z), 2048):
                out[i:i + 2048] = F.linear(z[i:i + 2048].clamp(max=c_react), W_h, b_h).logsumexp(1)
            return out
        cand["ReAct"] = (react_fn(z_va), {s: react_fn(z_oo[s]) for s in v7.SETS})

        # 2. ViM (principal subspace rank D/2)
        D = zf.size(1)
        u_origin = -torch.linalg.pinv(W_h.double()) @ b_h.double()
        zf_c = zf.double() - u_origin
        cov_v = (zf_c.T @ zf_c) / len(zf_c)
        ev, ec = torch.linalg.eigh(cov_v)
        NS = ec[:, :D // 2].float()  # null space of top D/2 principal directions
        # Alpha matching training residual norm to max logit
        tr_res = ((zf - u_origin.float()) @ NS).norm(dim=1).mean()
        tr_ml = torch.empty(len(zf), device="cuda")
        for i in range(0, len(zf), 2048):
            tr_ml[i:i + 2048] = F.linear(zf[i:i + 2048], W_h, b_h).max(1).values
        alpha_vim = float((tr_ml.mean() / tr_res.clamp_min(1e-6)).item())
        def vim_fn(z):
            out = torch.empty(len(z), device=z.device)
            u0 = u_origin.float()
            for i in range(0, len(z), 2048):
                zb = z[i:i + 2048]
                vlogit = ((zb - u0) @ NS).norm(dim=1) * alpha_vim
                lg = F.linear(zb, W_h, b_h)
                out[i:i + 2048] = lg.logsumexp(1) - vlogit
            return out
        cand["ViM"] = (vim_fn(z_va), {s: vim_fn(z_oo[s]) for s in v7.SETS})

        # 3. KNN (k=50 cosine on 10% stratified fit bank)
        rng = np.random.default_rng(seed)
        bank_ix = []
        yf_np = yf.cpu().numpy()
        for c in range(1000):
            cx = np.flatnonzero(yf_np == c)
            rng.shuffle(cx)
            bank_ix.append(cx[:max(1, len(cx) // 10)])
        bank_i = torch.from_numpy(np.concatenate(bank_ix)).cuda()
        bank_u = F.normalize(zf[bank_i], dim=1).half()
        def knn_fn(z):
            out = torch.empty(len(z), device=z.device)
            for i in range(0, len(z), 1024):
                u = F.normalize(z[i:i + 1024], dim=1).half()
                sim = (u @ bank_u.T).float()
                top50 = sim.topk(50, dim=1).values[:, -1]
                out[i:i + 1024] = top50  # higher cosine = smaller distance = more InD
            return out
        cand["KNN"] = (knn_fn(z_va), {s: knn_fn(z_oo[s]) for s in v7.SETS})

        # 4. KPCA-RFF (— Cosine-Gaussian RFF global subspace reconstruction error)
        uf = F.normalize(zf, dim=1)
        med_u = v7.med_sqdist(uf, seed)
        W0_rff, b_rff = v7.sample_base_freq(D, 4096, seed + 777, orthogonal=False)
        W_rff = W0_rff * math.sqrt(2.0 / med_u)
        coef_r = math.sqrt(2.0 / 4096)
        phi_f = torch.empty((len(uf), 4096), device="cuda", dtype=torch.float32)
        for i in range(0, len(uf), 4096):
            phi_f[i:i + 4096] = torch.cos(uf[i:i + 4096] @ W_rff + b_rff) * coef_r
        mu_phi = phi_f.mean(0, keepdim=True)
        cov_phi = torch.zeros((4096, 4096), device="cuda", dtype=torch.float64)
        for i in range(0, len(phi_f), 8192):
            rc = (phi_f[i:i + 8192] - mu_phi).double()
            cov_phi.addmm_(rc.T, rc)
        cov_phi /= len(phi_f)
        ev_k, ec_k = torch.linalg.eigh(cov_phi)
        # Retain the leading 512 components.
        q_kpca = 512
        U_k = ec_k[:, -q_kpca:].float()
        del phi_f, cov_phi
        def kpca_fn(z):
            out = torch.empty(len(z), device=z.device)
            for i in range(0, len(z), 4096):
                u = F.normalize(z[i:i + 4096], dim=1)
                ph = torch.cos(u @ W_rff + b_rff) * coef_r - mu_phi
                proj = ph @ U_k
                rec_err = (ph.square().sum(1) - proj.square().sum(1)).clamp_min_(0.0)
                out[i:i + 4096] = -rec_err
            return out
        cand["KPCA-RFF"] = (kpca_fn(z_va), {s: kpca_fn(z_oo[s]) for s in v7.SETS})

        # 5. Adapted three-layer X-Maha with mixing or concatenation.
        if dims[0] == dims[1] == dims[2]:
            # Transformer feature mixing: standardize each layer on fit, weight by Fisher/inter-class variance ratio.
            l_mus = [raw_tr[l][fi].mean(0, keepdim=True) for l in range(3)]
            l_sds = [raw_tr[l][fi].std(0, keepdim=True).clamp_min(1e-6) for l in range(3)]
            # Compute between-class / within-class trace ratio (Fisher ratio) per layer strictly on fit
            f_ratios = []
            for l in range(3):
                xn = (raw_tr[l][fi] - l_mus[l]) / l_sds[l]
                csum = torch.zeros((1000, dims[l]), device="cuda")
                ccnt = torch.zeros(1000, device="cuda")
                csum.index_add_(0, yf, xn)
                ccnt.index_add_(0, yf, torch.ones(len(yf), device="cuda"))
                cmean = csum / ccnt[:, None]
                between_v = (cmean.square().sum(1) * ccnt).sum() / len(xn)
                total_v = xn.square().sum() / len(xn)
                f_ratios.append(float((between_v / (total_v - between_v).clamp_min(1e-6)).item()))
            f_sum = sum(f_ratios)
            alphas = [r / f_sum for r in f_ratios]
            def xmix(xs):
                return sum(alphas[l] * ((xs[l] - l_mus[l]) / l_sds[l]) for l in range(3))
            xm_f = xmix([raw_tr[l][fi] for l in range(3)])
            xm_c = xmix([raw_tr[l][ci] for l in range(3)])
            st_xm = v7.fit_maha(xm_f, yf, xm_c, yc)
            cand["X-Maha"] = (v7.score_maha(xmix(raw_val), st_xm["A"], st_xm["m"]),
                              {s: v7.score_maha(xmix(oods[s]), st_xm["A"], st_xm["m"]) for s in v7.SETS})
            # Spherical X-Maha variant
            st_xms = v7.fit_maha(F.normalize(xm_f, dim=1), yf, F.normalize(xm_c, dim=1), yc)
            cand["X-Maha-sph"] = (v7.score_maha(F.normalize(xmix(raw_val), dim=1), st_xms["A"], st_xms["m"]),
                                  {s: v7.score_maha(F.normalize(xmix(oods[s]), dim=1), st_xms["A"], st_xms["m"]) for s in v7.SETS})
        else:
            # Pyramidal backbones (heterogeneous dims): normalized concatenation + Mahalanobis
            l_mus = [raw_tr[l][fi].mean(0, keepdim=True) for l in range(3)]
            l_sds = [raw_tr[l][fi].std(0, keepdim=True).clamp_min(1e-6) for l in range(3)]
            def xcat(xs):
                return torch.cat([F.normalize((xs[l] - l_mus[l]) / l_sds[l], dim=1) for l in range(3)], dim=1)
            st_xm = v7.fit_maha(xcat([raw_tr[l][fi] for l in range(3)]), yf, xcat([raw_tr[l][ci] for l in range(3)]), yc)
            cand["X-Maha"] = (v7.score_maha(xcat(raw_val), st_xm["A"], st_xm["m"]),
                              {s: v7.score_maha(xcat(oods[s]), st_xm["A"], st_xm["m"]) for s in v7.SETS})
            cand["X-Maha-sph"] = cand["X-Maha"]

        # 6. EXACT THEOREM 2 FINITE-TAU GAUSSIAN NULL + TRUE-CLASS VS PREDICTED-CLASS + STRICT MATCHED-CLASS CONTROL + ADDITIVE LATENCY.
        for geom in ("sph", "raw"):
            prep = (lambda x: F.normalize(x, dim=1)) if geom == "sph" else (lambda x: x)
            xs_f = [prep(raw_tr[l][fi]) for l in range(3)]
            xs_c = [prep(raw_tr[l][ci]) for l in range(3)]
            xs_v = [prep(raw_val[l]) for l in range(3)]
            xs_o = {s: [prep(oods[s][l]) for l in range(3)] for s in v7.SETS}
            st_sc = v8.fit_exact_schur(xs_f, yf, xs_c, yc)
            # Extract EXACT Schur final-block predicted class c*_schur on cal, val, and OOD.
            _, _, _, cstar_c = v8.score_exact_schur(xs_c, st_sc)
            _, _, _, cstar_v = v8.score_exact_schur(xs_v, st_sc)
            cstar_o = {s: v8.score_exact_schur(xs_o[s], st_sc)[3] for s in v7.SETS}
            # Fit independent per-layer Mahalanobis & score Additive-SqrtW1 using the EXACT SAME c*_schur.
            sts_l = [v7.fit_maha(xs_f[l], yf, xs_c[l], yc) for l in range(3)]
            def maha_at_c(x, A, m, c_idx):
                return -((x.float() @ A) - m[c_idx]).square().sum(1)
            add_c = [maha_at_c(xs_c[l], sts_l[l]["A"], sts_l[l]["m"], cstar_c) for l in range(3)]
            add_v = [maha_at_c(xs_v[l], sts_l[l]["A"], sts_l[l]["m"], cstar_v) for l in range(3)]
            add_o = {s: [maha_at_c(xs_o[s][l], sts_l[l]["A"], sts_l[l]["m"], cstar_o[s]) for l in range(3)] for s in v7.SETS}
            # Use InD cosine-prototype SqrtW1 weights
            accs = []
            for l in range(3):
                uf_l, uc_l = F.normalize(raw_tr[l][fi], dim=1), F.normalize(raw_tr[l][ci], dim=1)
                pr_sum = torch.zeros((1000, dims[l]), device="cuda")
                pr_cnt = torch.zeros(1000, device="cuda")
                pr_sum.index_add_(0, yf, uf_l)
                pr_cnt.index_add_(0, yf, torch.ones(len(yf), device="cuda"))
                pr = F.normalize(pr_sum / pr_cnt[:, None], dim=1)
                accs.append(float(((uc_l @ pr.T).argmax(1) == yc).float().mean().item()))
            w_sq = [ac / accs[-1] for ac in accs]
            mu_a = [s.mean() for s in add_c]
            sd_a = [s.std().clamp_min(1e-6) for s in add_c]
            sv_add_samec = sum(w_sq[l] * ((add_v[l] - mu_a[l]) / sd_a[l]) for l in range(3))
            so_add_samec = {s: sum(w_sq[l] * ((add_o[s][l] - mu_a[l]) / sd_a[l]) for l in range(3)) for s in v7.SETS}
            cand[f"Add_SqrtW1_sameC_{geom}"] = (sv_add_samec, so_add_samec)

            if seed == 40:
                # Direct CUDA-event latency benchmark for Additive-SqrtW1 (raw, B1 and B512)
                if geom == "raw":
                    lat_add = {}
                    for bs in (1, 512):
                        xb = [xs_v[l][:bs].contiguous() for l in range(3)]
                        for _ in range(30):
                            _ = sum(w_sq[l] * ((v7.score_maha(xb[l], sts_l[l]["A"], sts_l[l]["m"]) - mu_a[l]) / sd_a[l]) for l in range(3))
                        torch.cuda.synchronize()
                        ev_s = torch.cuda.Event(enable_timing=True)
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_s.record()
                        for _ in range(200):
                            _ = sum(w_sq[l] * ((v7.score_maha(xb[l], sts_l[l]["A"], sts_l[l]["m"]) - mu_a[l]) / sd_a[l]) for l in range(3))
                        ev_e.record()
                        torch.cuda.synchronize()
                        lat_add[f"b{bs}_ms_per_img"] = float(ev_s.elapsed_time(ev_e) / (200.0 * bs))
                    null_diag["additive_latency_raw"] = lat_add

                # Compute exact empirical rho_quad under BOTH predicted class c* AND ground-truth class y_c.
                c3_pred, c2_pred, _, _ = v8.score_exact_schur(xs_c, st_sc)
                c3_true, c2_true, _, _ = v8.score_exact_schur(xs_c, st_sc, cstar_override=yc)
                rho_pred = v8.pearson_corr(c3_pred, c2_pred)
                rho_true = v8.pearson_corr(c3_true, c2_true)

                # Exact analytical finite-tau Gaussian null correlation.
                d1, d2, d3 = dims
                s2, s3 = slice(d1, d1 + d2), slice(d1 + d2, d1 + d2 + d3)
                X_f = torch.cat(xs_f, dim=1)
                sums = torch.zeros((1000, sum(dims)), device="cuda", dtype=torch.float64)
                cnts = torch.zeros(1000, device="cuda", dtype=torch.float64)
                for i in range(0, len(X_f), 8192):
                    sums.index_add_(0, yf[i:i + 8192], X_f[i:i + 8192].double())
                    cnts.index_add_(0, yf[i:i + 8192], torch.ones(min(8192, len(X_f) - i), device="cuda", dtype=torch.float64))
                mus = sums / cnts[:, None]
                cov = torch.zeros((sum(dims), sum(dims)), device="cuda", dtype=torch.float64)
                for i in range(0, len(X_f), 8192):
                    r = X_f[i:i + 8192].double() - mus[yf[i:i + 8192]]
                    cov.addmm_(r.T, r)
                cov /= len(X_f)
                cov = 0.5 * (cov + cov.T)
                S33 = cov[s3, s3]
                S22 = cov[s2, s2]
                S23 = cov[s2, s3]
                tau = st_sc["tau"]
                null = finite_tau_null(S22, S23, S33, tau)
                A3_inv, A2_inv, B23 = null["P3"], null["P2"], null["B"]
                rho_null_analytic, sign_chk = null["rho"], null["sign_error"]

                # Matched synthetic Gaussian Monte Carlo null (N=20,000 samples drawn from exact N(0, Sigma_23)).
                S23_blk = cov[slice(d1, d1 + d2 + d3), slice(d1, d1 + d2 + d3)]
                ev_b, ec_b = torch.linalg.eigh(0.5 * (S23_blk + S23_blk.T))
                L_b = ec_b * ev_b.clamp_min(0.0).sqrt()
                g_mc = torch.Generator(device="cuda").manual_seed(4040)
                Z_mc = torch.randn((20000, d2 + d3), generator=g_mc, device="cuda", dtype=torch.float64) @ L_b.T
                r3_mc = Z_mc[:, d2:]
                r2_mc = Z_mc[:, :d2] - r3_mc @ B23.T
                d3_mc = ((r3_mc @ A3_inv) * r3_mc).sum(1).float()
                d2_mc = ((r2_mc @ A2_inv) * r2_mc).sum(1).float()
                rho_null_mc = v8.pearson_corr(d3_mc, d2_mc)

                null_diag[geom] = dict(
                    rho_pred=rho_pred, rho_true=rho_true,
                    rho_null_analytic=rho_null_analytic, rho_null_mc=rho_null_mc,
                    sign_chk=sign_chk, tau=tau,
                )
                print(f"  [NULL {geom}] rho_pred={rho_pred:+.4f} rho_true={rho_true:+.4f} | "
                      f"analytic_null={rho_null_analytic:+.6f} mc_null={rho_null_mc:+.4f} (sign_err={sign_chk:.1e})", flush=True)

        seed_res = {k: v7.summarize(vt, omap, uniq_masks=uniq_masks) for k, (vt, omap) in cand.items()}
        seed_results[str(seed)] = seed_res

    agg = {}
    for m in seed_results["40"]:
        m7s = [seed_results[str(s)][m]["m7"] for s in v7.SEEDS]
        fprs = [seed_results[str(s)][m]["fpr"] for s in v7.SEEDS]
        fars = [seed_results[str(s)][m]["far"] for s in v7.SEEDS]
        nears = [seed_results[str(s)][m]["near"] for s in v7.SEEDS]
        m6s = [seed_results[str(s)][m]["m6"] for s in v7.SEEDS]
        agg[m] = dict(
            m7_mean=float(np.mean(m7s)), m7_sd=float(np.std(m7s, ddof=1)),
            fpr_mean=float(np.mean(fprs)), far_mean=float(np.mean(fars)),
            near_mean=float(np.mean(nears)), m6_mean=float(np.mean(m6s)),
        )
    return agg, seed_results, null_diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["rn", "conv", "swin", "deit3", "timm", "swag", "vitl16"])
    a = ap.parse_args()
    t0 = v7.now()
    v8.extract_arch_v8(a.arch)
    base_d = v7.CACHE / a.arch
    raw_tr = [torch.from_numpy(np.load(base_d / "train" / f"{l}.npy")).cuda().float() for l in range(3)]
    y_tr_np = np.load(base_d / "train/y.npy")
    y_tr = torch.from_numpy(y_tr_np).cuda().long()
    raw_val = [torch.from_numpy(np.load(base_d / "val" / f"{l}.npy")).cuda().float() for l in range(3)]
    oods = {s: [torch.from_numpy(np.load(base_d / s / f"{l}.npy")).cuda().float() for l in range(3)] for s in v7.SETS}
    hd = torch.load(base_d / "head.pt", map_location="cpu", weights_only=True)
    W_h, b_h = hd["W"].cuda().float(), hd["b"].cuda().float()
    uniq_masks, _ = v7.get_unique_eval_masks(base_d)
    train_hashes = v7.train_digests(base_d)

    agg, seeds, null_diag = compute_external_baselines(raw_tr, y_tr, y_tr_np, raw_val, oods, W_h, b_h, train_hashes, uniq_masks)
    OUT_EXT.mkdir(parents=True, exist_ok=True)
    out_p = OUT_EXT / f"{a.arch}-ext.gz"
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        json.dump(dict(arch=a.arch, agg=agg, seeds=seeds, null_diag=null_diag, seconds=v7.now() - t0), f)
    print(f"SAVED {out_p} ({v7.now() - t0:.1f}s)", flush=True)
    for k, v in agg.items():
        print(f"  {k:12s} M7={v['m7_mean']:6.2f} FPR={v['fpr_mean']:5.2f} Far={v['far_mean']:5.2f} Near={v['near_mean']:5.2f} M6={v['m6_mean']:6.2f}", flush=True)


if __name__ == "__main__":
    main()
