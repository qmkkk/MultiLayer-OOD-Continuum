"""Seed-40 phase-free ORFF bandwidth sweep with linear controls."""
import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F

import v7_multivit_gate as v7


@torch.no_grad()
def fit_cs_orff(x_fit, y_fit, x_cal, y_cal, W0_half, alpha, seed=40):
    m = W0_half.size(1)
    med = v7.med_sqdist(x_fit, seed)
    W = W0_half * math.sqrt(2.0 * alpha / med)
    coef = 1.0 / math.sqrt(m)

    def fmap(x):
        out = torch.empty((len(x), 2 * m), device=x.device, dtype=torch.float32)
        for i in range(0, len(x), 4096):
            z = x[i:i + 4096].float() @ W
            out[i:i + 4096, :m] = torch.cos(z) * coef
            out[i:i + 4096, m:] = torch.sin(z) * coef
        return out

    st = v7.fit_maha(fmap(x_fit), y_fit, fmap(x_cal), y_cal)
    st.update(W=W, m_half=m, coef=coef, med=med, alpha=alpha)
    return st


@torch.no_grad()
def score_cs_orff(x, st, bs=4096):
    W, m, coef, A, mu = st["W"], st["m_half"], st["coef"], st["A"], st["m"]
    m_sq = mu.square().sum(1)
    out = torch.empty(len(x), device=x.device, dtype=torch.float32)
    for i in range(0, len(x), bs):
        z = x[i:i + bs].float() @ W
        phi = torch.cat([torch.cos(z), torch.sin(z)], dim=1) * coef
        xw = phi @ A
        d2 = (xw.square().sum(1, keepdim=True) + m_sq - 2.0 * (xw @ mu.T)).clamp_min_(0.0)
        out[i:i + bs] = -d2.min(1).values
    return out


@torch.no_grad()
def fit_cs_joint(xs_f, y_fit, xs_c, y_cal, weights, W0s_half, alpha, seed=40):
    m = W0s_half[0].size(1)
    meds = [v7.med_sqdist(x, seed + l) for l, x in enumerate(xs_f)]
    Ws = [W0 * math.sqrt(2.0 * alpha * w / md) for W0, w, md in zip(W0s_half, weights, meds)]
    coef = 1.0 / math.sqrt(m)

    def fmap(xs):
        n = len(xs[0])
        out = torch.empty((n, 2 * m), device=xs[0].device, dtype=torch.float32)
        for i in range(0, n, 4096):
            acc = torch.zeros((min(4096, n - i), m), device=xs[0].device, dtype=torch.float32)
            for x, W in zip(xs, Ws):
                acc.addmm_(x[i:i + 4096].float(), W)
            out[i:i + 4096, :m] = torch.cos(acc) * coef
            out[i:i + 4096, m:] = torch.sin(acc) * coef
        return out

    st = v7.fit_maha(fmap(xs_f), y_fit, fmap(xs_c), y_cal)
    st.update(Ws=Ws, m_half=m, coef=coef, meds=meds, alpha=alpha)
    return st


@torch.no_grad()
def score_cs_joint(xs, st, bs=4096):
    Ws, m, coef, A, mu = st["Ws"], st["m_half"], st["coef"], st["A"], st["m"]
    m_sq = mu.square().sum(1)
    n = len(xs[0])
    out = torch.empty(n, device=xs[0].device, dtype=torch.float32)
    for i in range(0, n, bs):
        acc = torch.zeros((min(bs, n - i), m), device=xs[0].device, dtype=torch.float32)
        for x, W in zip(xs, Ws):
            acc.addmm_(x[i:i + bs].float(), W)
        phi = torch.cat([torch.cos(acc), torch.sin(acc)], dim=1) * coef
        xw = phi @ A
        d2 = (xw.square().sum(1, keepdim=True) + m_sq - 2.0 * (xw @ mu.T)).clamp_min_(0.0)
        out[i:i + bs] = -d2.min(1).values
    return out


def eval_scores(val_s, oo_s):
    res = v7.summarize(val_s, oo_s)
    return f"M7={res['m7']:6.2f} FPR={res['fpr']:5.2f} Far={res['far']:6.2f} Near={res['near']:6.2f}"


def run_probe(arch: str, geoms=("sph", "raw"), D: int = 2048):
    v7.extract_arch_shm(arch)
    base = v7.CACHE / arch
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
    w1 = [(a / accs[-1]) ** 2 for a in accs]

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

    W0s = [v7.sample_base_freq(dims[l], D // 2, 4000 + l, orthogonal=True)[0] for l in range(3)]

    for geom in geoms:
        print(f"\n================ {arch} ({geom}, D={D}) accs={[round(a*100,1) for a in accs]} w1={[round(w,3) for w in w1]} ================")
        def prep(x):
            return F.normalize(x, dim=1) if geom == "sph" else x
        tr_g = [prep(raw_tr[l]) for l in range(3)]
        va_g = [prep(raw_val[l]) for l in range(3)]
        oo_g = {s: [prep(oods[s][l]) for l in range(3)] for s in v7.SETS}

        m_sts = [v7.fit_maha(tr_g[l][fi], yf, tr_g[l][ci], yc) for l in range(3)]
        m_va = [v7.znorm(v7.score_maha(va_g[l], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)]
        m_oo = {s: [v7.znorm(v7.score_maha(oo_g[s][l], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)] for s in v7.SETS}
        w1_m_va = sum(w1[l] * m_va[l] for l in range(3))
        w1_m_oo = {s: sum(w1[l] * m_oo[s][l] for l in range(3)) for s in v7.SETS}
        w1_m_cal = sum(w1[l] * v7.znorm(v7.score_maha(tr_g[l][ci], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3))
        wm_mu, wm_sd = float(w1_m_cal.mean()), float(w1_m_cal.std().clamp_min(1e-8))
        print(f"  {'RAS':28s} | {eval_scores(ras_va, ras_oo)}")
        print(f"  {'Linear_Single_Maha':28s} | {eval_scores(m_va[2], {s: m_oo[s][2] for s in v7.SETS})}")
        print(f"  {'Linear_W1_Maha':28s} | {eval_scores(w1_m_va, w1_m_oo)}")
        print(f"  {'Linear_W1_Maha+RAS':28s} | {eval_scores(v7.znorm(w1_m_va, wm_mu, wm_sd) + ras_va, {s: v7.znorm(w1_m_oo[s], wm_mu, wm_sd) + ras_oo[s] for s in v7.SETS})}")

        # Linear comparison: Concat_Maha on weighted normalized multi-layer stack.
        meds_c = [v7.med_sqdist(tr_g[l][fi], 40 + l) for l in range(3)]
        def cat_feat(xs):
            return torch.cat([xs[l] * math.sqrt(w1[l] / meds_c[l]) for l in range(3)], dim=1)
        st_cat = v7.fit_maha(cat_feat([tr_g[l][fi] for l in range(3)]), yf, cat_feat([tr_g[l][ci] for l in range(3)]), yc)
        cat_va = v7.znorm(v7.score_maha(cat_feat(va_g), st_cat["A"], st_cat["m"]), st_cat["mu"], st_cat["sd"])
        cat_oo = {s: v7.znorm(v7.score_maha(cat_feat(oo_g[s]), st_cat["A"], st_cat["m"]), st_cat["mu"], st_cat["sd"]) for s in v7.SETS}
        print(f"  {'Linear_Concat_Maha':28s} | {eval_scores(cat_va, cat_oo)} | rho={st_cat['rho']}")
        print(f"  {'Linear_Concat_Maha+RAS':28s} | {eval_scores(cat_va + ras_va, {s: cat_oo[s] + ras_oo[s] for s in v7.SETS})}")

        for alpha in [0.02, 0.05, 0.10, 0.25, 1.0]:
            sts = [fit_cs_orff(tr_g[l][fi], yf, tr_g[l][ci], yc, W0s[l], alpha, seed=40) for l in range(3)]
            c_va = [v7.znorm(score_cs_orff(va_g[l], sts[l]), sts[l]["mu"], sts[l]["sd"]) for l in range(3)]
            c_oo = {s: [v7.znorm(score_cs_orff(oo_g[s][l], sts[l]), sts[l]["mu"], sts[l]["sd"]) for l in range(3)] for s in v7.SETS}
            pl_va = sum(w1[l] * c_va[l] for l in range(3))
            pl_oo = {s: sum(w1[l] * c_oo[s][l] for l in range(3)) for s in v7.SETS}
            pl_cal = sum(w1[l] * v7.znorm(score_cs_orff(tr_g[l][ci], sts[l]), sts[l]["mu"], sts[l]["sd"]) for l in range(3))
            pmu, psd = float(pl_cal.mean()), float(pl_cal.std().clamp_min(1e-8))
            st_j = fit_cs_joint([tr_g[l][fi] for l in range(3)], yf, [tr_g[l][ci] for l in range(3)], yc, w1, W0s, alpha, seed=40)
            j_va = v7.znorm(score_cs_joint(va_g, st_j), st_j["mu"], st_j["sd"])
            j_oo = {s: v7.znorm(score_cs_joint(oo_g[s], st_j), st_j["mu"], st_j["sd"]) for s in v7.SETS}
            print(f"  {f'CS_a={alpha:.2f}_Single':28s} | {eval_scores(c_va[2], {s: c_oo[s][2] for s in v7.SETS})} | rho={[s['rho'] for s in sts]}")
            print(f"  {f'CS_a={alpha:.2f}_PerLayer':28s} | {eval_scores(pl_va, pl_oo)}")
            print(f"  {f'CS_a={alpha:.2f}_Joint':28s} | {eval_scores(j_va, j_oo)}")
            print(f"  {f'CS_a={alpha:.2f}_PL+RAS':28s} | {eval_scores(v7.znorm(pl_va, pmu, psd) + ras_va, {s: v7.znorm(pl_oo[s], pmu, psd) + ras_oo[s] for s in v7.SETS})}")
            print(f"  {f'CS_a={alpha:.2f}_Jt+RAS':28s} | {eval_scores(j_va + ras_va, {s: j_oo[s] + ras_oo[s] for s in v7.SETS})}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch")
    ap.add_argument("--D", type=int, default=2048)
    a = ap.parse_args()
    run_probe(a.arch, ("sph", "raw"), a.D)
