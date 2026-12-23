"""Exploratory Schur probe with separate block regularizers. See v8 for Theorem 2."""
import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F

import v7_multivit_gate as v7


@torch.no_grad()
def fit_class_cov_joint(xs_f, y_f):
    """Compute class means & full joint within-class covariance in FP64."""
    X = torch.cat(xs_f, dim=1)
    N, D = X.shape
    sums = torch.zeros((1000, D), device=X.device, dtype=torch.float64)
    cnts = torch.zeros(1000, device=X.device, dtype=torch.float64)
    for i in range(0, N, 8192):
        xb = X[i:i + 8192].double()
        yb = y_f[i:i + 8192]
        sums.index_add_(0, yb, xb)
        cnts.index_add_(0, yb, torch.ones(len(yb), device=X.device, dtype=torch.float64))
    mus = sums / cnts[:, None]
    cov = torch.zeros((D, D), device=X.device, dtype=torch.float64)
    for i in range(0, N, 8192):
        r = X[i:i + 8192].double() - mus[y_f[i:i + 8192]]
        cov.addmm_(r.T, r)
    cov /= N
    return mus, cov


@torch.no_grad()
def fit_block_prec(cov_blk, x_c_res, y_c_or_none=None, rhos=v7.RHOS):
    """Fit CV-NLL Tikhonov precision A on residual covariance block."""
    v, u = torch.linalg.eigh(cov_blk)
    v = v.clamp_min(0.0)
    h = torch.zeros(cov_blk.size(0), device=cov_blk.device, dtype=torch.float64)
    for i in range(0, len(x_c_res), 4096):
        h += (x_c_res[i:i + 4096].double() @ u).square().sum(0)
    h /= len(x_c_res)
    vmean = v.mean()
    best_r, best_nll = rhos[0], 1e30
    for r in rhos:
        e = v + r * vmean
        nll = float(0.5 * (e.log() + h / e).sum().item())
        if nll < best_nll:
            best_nll, best_r = nll, r
    A = (u * (v + best_r * vmean).rsqrt()).float()
    return A, best_r


@torch.no_grad()
def fit_schur_model(xs_f, y_f, xs_c, y_c):
    """Three-block conditional scores with block-specific regularization."""
    dims = [x.size(1) for x in xs_f]
    d1, d2, d3 = dims
    s1 = slice(0, d1)
    s2 = slice(d1, d1 + d2)
    s3 = slice(d1 + d2, d1 + d2 + d3)
    s23 = slice(d1, d1 + d2 + d3)

    mus, cov = fit_class_cov_joint(xs_f, y_f)
    mu1, mu2, mu3 = mus[:, s1], mus[:, s2], mus[:, s3]
    mu23 = mus[:, s23]

    # Block 3: final layer Sigma_33
    S33 = cov[s3, s3]
    r3_c = xs_c[2].double() - mu3[y_c]
    A3, rho3 = fit_block_prec(S33, r3_c)

    # Regularized inverse of S33 for stable cross-layer regression B_{2|3} = S23 (S33 + tau3 I)^{-1}
    v3, u3 = torch.linalg.eigh(S33)
    tau3 = rho3 * v3.clamp_min(0.0).mean()
    S33_inv = (u3 * (v3.clamp_min(0.0) + tau3).reciprocal()) @ u3.T
    B2_3 = cov[s2, s3] @ S33_inv  # (d2, d3)
    S2_3 = cov[s2, s2] - B2_3 @ cov[s3, s2]
    S2_3 = 0.5 * (S2_3 + S2_3.T)
    r2_3_c = (xs_c[1].double() - mu2[y_c]) - r3_c @ B2_3.T
    A2_3, rho2 = fit_block_prec(S2_3, r2_3_c)

    # Block 1 | (2, 3): B_{1|23} = S_{1,23} (S_{23,23} + tau23 I)^{-1}
    S23_23 = cov[s23, s23]
    v23, u23 = torch.linalg.eigh(S23_23)
    tau23 = max(rho2, rho3) * v23.clamp_min(0.0).mean()
    S23_inv = (u23 * (v23.clamp_min(0.0) + tau23).reciprocal()) @ u23.T
    B1_23 = cov[s1, s23] @ S23_inv  # (d1, d2+d3)
    S1_23 = cov[s1, s1] - B1_23 @ cov[s23, s1]
    S1_23 = 0.5 * (S1_23 + S1_23.T)
    r23_c = torch.cat([xs_c[1], xs_c[2]], dim=1).double() - mu23[y_c]
    r1_23_c = (xs_c[0].double() - mu1[y_c]) - r23_c @ B1_23.T
    A1_23, rho1 = fit_block_prec(S1_23, r1_23_c)

    # Notice: y_hat(x) = argmin_c ||(x3 - mu3_c) A3||^2 OR min_c over joint.
    # We compute exact per-class orthogonalized features:
    #   z3 = x3 @ A3,                     m3 = mu3 @ A3
    #   z2_3 = (x2 - x3 @ B2_3.T) @ A2_3, m2_3 = (mu2 - mu3 @ B2_3.T) @ A2_3
    #   z1_23 = (x1 - x23 @ B1_23.T) @ A1_23, m1_23 = (mu1 - mu23 @ B1_23.T) @ A1_23
    # The conditional residual for ANY class c is simply (z_blk(x) - m_blk[c])!.
    B2_3f, B1_23f = B2_3.float(), B1_23.float()
    m3 = (mu3.float() @ A3)
    m2_3 = ((mu2.float() - mu3.float() @ B2_3f.T) @ A2_3)
    m1_23 = ((mu1.float() - mu23.float() @ B1_23f.T) @ A1_23)

    st = dict(A3=A3, A2_3=A2_3, A1_23=A1_23, B2_3=B2_3f, B1_23=B1_23f,
              m3=m3, m2_3=m2_3, m1_23=m1_23, rhos=[rho1, rho2, rho3])

    # Calibrate moments of each conditional block score on InD cal
    d3_c, d2_c, d1_c, d_all_c = score_schur_blocks(xs_c, st)
    st["cal_stats"] = [
        (float(d3_c.mean()), float(d3_c.std().clamp_min(1e-8))),
        (float(d2_c.mean()), float(d2_c.std().clamp_min(1e-8))),
        (float(d1_c.mean()), float(d1_c.std().clamp_min(1e-8))),
    ]
    return st


@torch.no_grad()
def score_schur_blocks(xs, st, bs=2048):
    """Return (-d3_min, -d2|3_at_cstar, -d1|23_at_cstar, and per-class joint min!)."""
    A3, A2_3, A1_23 = st["A3"], st["A2_3"], st["A1_23"]
    B2_3, B1_23 = st["B2_3"], st["B1_23"]
    m3, m2_3, m1_23 = st["m3"], st["m2_3"], st["m1_23"]
    m3_sq = m3.square().sum(1)
    m2_sq = m2_3.square().sum(1)
    m1_sq = m1_23.square().sum(1)
    N = len(xs[0])
    s3 = torch.empty(N, device=xs[0].device)
    s2_c = torch.empty(N, device=xs[0].device)
    s1_c = torch.empty(N, device=xs[0].device)
    s2_min = torch.empty(N, device=xs[0].device)
    s1_min = torch.empty(N, device=xs[0].device)
    for i in range(0, N, bs):
        x1, x2, x3 = xs[0][i:i + bs], xs[1][i:i + bs], xs[2][i:i + bs]
        x23 = torch.cat([x2, x3], dim=1)
        z3 = x3 @ A3
        z2 = (x2 - x3 @ B2_3.T) @ A2_3
        z1 = (x1 - x23 @ B1_23.T) @ A1_23
        d3 = (z3.square().sum(1, keepdim=True) + m3_sq - 2.0 * (z3 @ m3.T)).clamp_min_(0.0)
        d2 = (z2.square().sum(1, keepdim=True) + m2_sq - 2.0 * (z2 @ m2_3.T)).clamp_min_(0.0)
        d1 = (z1.square().sum(1, keepdim=True) + m1_sq - 2.0 * (z1 @ m1_23.T)).clamp_min_(0.0)
        min3, cstar = d3.min(1)
        s3[i:i + bs] = -min3
        # Exact conditional residual evaluated at the SAME matched class c* (joint Schur likelihood!)
        rows = torch.arange(len(x3), device=x3.device)
        s2_c[i:i + bs] = -d2[rows, cstar]
        s1_c[i:i + bs] = -d1[rows, cstar]
        # Independent min_c per residual block
        s2_min[i:i + bs] = -d2.min(1).values
        s1_min[i:i + bs] = -d1.min(1).values
    return s3, s2_c, s1_c, (s2_min, s1_min)


def ev(v, o):
    r = v7.summarize(v, o)
    return f"M7={r['m7']:6.2f} FPR={r['fpr']:5.2f} Far={r['far']:6.2f} Near={r['near']:6.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch")
    a = ap.parse_args()
    v7.extract_arch_shm(a.arch)
    base = v7.CACHE / a.arch
    raw_tr = [torch.from_numpy(np.load(base / "train" / f"{l}.npy")).cuda().float() for l in range(3)]
    y_tr_np = np.load(base / "train/y.npy")
    y_tr = torch.from_numpy(y_tr_np).cuda().long()
    raw_val = [torch.from_numpy(np.load(base / "val" / f"{l}.npy")).cuda().float() for l in range(3)]
    oods = {s: [torch.from_numpy(np.load(base / s / f"{l}.npy")).cuda().float() for l in range(3)] for s in v7.SETS}
    hd = torch.load(base / "head.pt", map_location="cpu", weights_only=True)
    W_h, b_h = hd["W"].cuda().float(), hd["b"].cuda().float()

    train_hashes = v7.train_digests(base)
    fi_np, ci_np = v7.hash_grouped_80_20_split(y_tr_np, 40, train_hashes)
    fi, ci = torch.from_numpy(fi_np).cuda(), torch.from_numpy(ci_np).cuda()
    yf, yc = y_tr[fi], y_tr[ci]

    dims = [x.size(1) for x in raw_tr]
    accs = []
    for l in range(3):
        uf, uc = F.normalize(raw_tr[l][fi], dim=1), F.normalize(raw_tr[l][ci], dim=1)
        pr_sum = torch.zeros((1000, dims[l]), device="cuda")
        pr_cnt = torch.zeros(1000, device="cuda")
        pr_sum.index_add_(0, yf, uf)
        pr_cnt.index_add_(0, yf, torch.ones(len(yf), device="cuda"))
        pr = F.normalize(pr_sum / pr_cnt[:, None], dim=1)
        accs.append(float(((uc @ pr.T).argmax(1) == yc).float().mean().item()))
    w1 = [(ac / accs[-1]) ** 2 for ac in accs]

    z_sort = raw_tr[2][fi].sort(1).values.mean(0)
    def ras_fn(z):
        out = torch.empty(len(z), device=z.device, dtype=torch.float32)
        for i in range(0, len(z), 1024):
            h = z[i:i + 1024].float()
            out[i:i + 1024] = F.linear(torch.empty_like(h).scatter_(1, h.sort(1).indices, z_sort.expand_as(h)), W_h, b_h).logsumexp(1)
        return out
    rc = ras_fn(raw_tr[2][ci])
    rmu, rsd = float(rc.mean()), float(rc.std().clamp_min(1e-8))
    ras_va = v7.znorm(ras_fn(raw_val[2]), rmu, rsd)
    ras_oo = {s: v7.znorm(ras_fn(oods[s][2]), rmu, rsd) for s in v7.SETS}

    for geom in ["sph", "raw"]:
        print(f"\n================ SCHUR PROBE {a.arch} ({geom}) accs={[round(x*100,1) for x in accs]} w1={[round(x,3) for x in w1]} ================")
        prep = (lambda x: F.normalize(x, dim=1)) if geom == "sph" else (lambda x: x)
        tr_g = [prep(raw_tr[l]) for l in range(3)]
        va_g = [prep(raw_val[l]) for l in range(3)]
        oo_g = {s: [prep(oods[s][l]) for l in range(3)] for s in v7.SETS}

        # Baselines: Single_Maha, Additive W1_Maha
        m_sts = [v7.fit_maha(tr_g[l][fi], yf, tr_g[l][ci], yc) for l in range(3)]
        m_va = [v7.znorm(v7.score_maha(va_g[l], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)]
        m_oo = {s: [v7.znorm(v7.score_maha(oo_g[s][l], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)] for s in v7.SETS}
        w1_va = sum(w1[l] * m_va[l] for l in range(3))
        w1_oo = {s: sum(w1[l] * m_oo[s][l] for l in range(3)) for s in v7.SETS}
        w1_cal = sum(w1[l] * v7.znorm(v7.score_maha(tr_g[l][ci], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3))
        wmu, wsd = float(w1_cal.mean()), float(w1_cal.std().clamp_min(1e-8))
        print(f"  {'RAS':28s} | {ev(ras_va, ras_oo)}")
        print(f"  {'Single_Maha':28s} | {ev(m_va[2], {s: m_oo[s][2] for s in v7.SETS})}")
        print(f"  {'Additive_W1_Maha':28s} | {ev(w1_va, w1_oo)}")
        print(f"  {'Additive_W1_Maha+RAS':28s} | {ev(v7.znorm(w1_va, wmu, wsd) + ras_va, {s: v7.znorm(w1_oo[s], wmu, wsd) + ras_oo[s] for s in v7.SETS})}")
        # EXACT MATCHED-WEIGHT CONTROL: Additive_SqrtW1_Maha (same lambda_l = acc_l / acc_L, NO Schur regression!)
        sw = [math.sqrt(x) for x in w1]
        sw_va = sum(sw[l] * m_va[l] for l in range(3))
        sw_oo = {s: sum(sw[l] * m_oo[s][l] for l in range(3)) for s in v7.SETS}
        sw_cal = sum(sw[l] * v7.znorm(v7.score_maha(tr_g[l][ci], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3))
        smu, ssd = float(sw_cal.mean()), float(sw_cal.std().clamp_min(1e-8))
        print(f"  {'Additive_SqrtW1_Maha':28s} | {ev(sw_va, sw_oo)}")
        print(f"  {'Additive_SqrtW1_Maha+RAS':28s} | {ev(v7.znorm(sw_va, smu, ssd) + ras_va, {s: v7.znorm(sw_oo[s], smu, ssd) + ras_oo[s] for s in v7.SETS})}")
        # Also Additive_0.5_0.5 control
        a5_va = m_va[2] + 0.5 * m_va[1] + 0.5 * m_va[0]
        a5_oo = {s: m_oo[s][2] + 0.5 * m_oo[s][1] + 0.5 * m_oo[s][0] for s in v7.SETS}
        a5_cal = v7.znorm(v7.score_maha(tr_g[2][ci], m_sts[2]["A"], m_sts[2]["m"]), m_sts[2]["mu"], m_sts[2]["sd"]) + \
                 0.5 * v7.znorm(v7.score_maha(tr_g[1][ci], m_sts[1]["A"], m_sts[1]["m"]), m_sts[1]["mu"], m_sts[1]["sd"]) + \
                 0.5 * v7.znorm(v7.score_maha(tr_g[0][ci], m_sts[0]["A"], m_sts[0]["m"]), m_sts[0]["mu"], m_sts[0]["sd"])
        a5mu, a5sd = float(a5_cal.mean()), float(a5_cal.std().clamp_min(1e-8))
        print(f"  {'Additive_0.5_0.5_Maha':28s} | {ev(a5_va, a5_oo)}")
        print(f"  {'Additive_0.5_0.5_Maha+RAS':28s} | {ev(v7.znorm(a5_va, a5mu, a5sd) + ras_va, {s: v7.znorm(a5_oo[s], a5mu, a5sd) + ras_oo[s] for s in v7.SETS})}")

        # Block-specific Schur regularization.
        st = fit_schur_model([tr_g[l][fi] for l in range(3)], yf, [tr_g[l][ci] for l in range(3)], yc)
        c3, c2, c1, (c2m, c1m) = score_schur_blocks([tr_g[l][ci] for l in range(3)], st)
        v3, v2, v1, (v2m, v1m) = score_schur_blocks(va_g, st)
        o_blk = {s: score_schur_blocks(oo_g[s], st) for s in v7.SETS}

        # Check empirical InD correlation between conditional blocks.
        def corr(a_t, b_t):
            a0, b0 = a_t - a_t.mean(), b_t - b_t.mean()
            return float((a0 * b0).sum() / (a0.norm() * b0.norm()).clamp_min(1e-8))
        print(f"  [InD Cal Corr] corr(D3, D2|3)={corr(c3, c2):+.3f} corr(D3, D1|23)={corr(c3, c1):+.3f} corr(D2|3, D1|23)={corr(c2, c1):+.3f} rhos={st['rhos']}")

        def std_b(cal_t, val_t, oo_map):
            mu, sd = float(cal_t.mean()), float(cal_t.std().clamp_min(1e-8))
            return v7.znorm(cal_t, mu, sd), v7.znorm(val_t, mu, sd), {s: v7.znorm(oo_map[s], mu, sd) for s in v7.SETS}

        zc3, zv3, zo3 = std_b(c3, v3, {s: o_blk[s][0] for s in v7.SETS})
        zc2, zv2, zo2 = std_b(c2, v2, {s: o_blk[s][1] for s in v7.SETS})
        zc1, zv1, zo1 = std_b(c1, v1, {s: o_blk[s][2] for s in v7.SETS})
        zc2m, zv2m, zo2m = std_b(c2m, v2m, {s: o_blk[s][3][0] for s in v7.SETS})
        zc1m, zv1m, zo1m = std_b(c1m, v1m, {s: o_blk[s][3][1] for s in v7.SETS})

        print(f"  {'Schur_D2|3_only':28s} | {ev(zv2, zo2)}")
        print(f"  {'Schur_D1|23_only':28s} | {ev(zv1, zo1)}")

        for name, (l1, l2), use_min in [
            ("Schur_W1 (c*)",      (w1[0], w1[1]), False),
            ("Schur_SqrtW1 (c*)",  (math.sqrt(w1[0]), math.sqrt(w1[1])), False),
            ("Schur_0.5_0.5 (c*)", (0.5, 0.5), False),
            ("Schur_1.0_1.0 (c*)", (1.0, 1.0), False),
            ("Schur_W1 (min_c)",   (w1[0], w1[1]), True),
            ("Schur_SqrtW1 (min)", (math.sqrt(w1[0]), math.sqrt(w1[1])), True),
            ("Schur_1.0_1.0 (min)",(1.0, 1.0), True),
        ]:
            if use_min:
                fc = zc3 + l2 * zc2m + l1 * zc1m
                fv = zv3 + l2 * zv2m + l1 * zv1m
                fo = {s: zo3[s] + l2 * zo2m[s] + l1 * zo1m[s] for s in v7.SETS}
            else:
                fc = zc3 + l2 * zc2 + l1 * zc1
                fv = zv3 + l2 * zv2 + l1 * zv1
                fo = {s: zo3[s] + l2 * zo2[s] + l1 * zo1[s] for s in v7.SETS}
            fmu, fsd = float(fc.mean()), float(fc.std().clamp_min(1e-8))
            print(f"  {name:28s} | {ev(fv, fo)}")
            print(f"  {name+'+RAS':28s} | {ev(v7.znorm(fv, fmu, fsd) + ras_va, {s: v7.znorm(fo[s], fmu, fsd) + ras_oo[s] for s in v7.SETS})}")


if __name__ == "__main__":
    main()
