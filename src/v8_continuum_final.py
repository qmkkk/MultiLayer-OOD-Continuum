"""Seven-backbone evaluation, common-ridge Schur scores and clustered paired bootstrap."""
import argparse
import gzip
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv

import v7_multivit_gate as v7

OUT_V8 = v7.OUTPUT / "v8_final"


def load_multilayer_model_v8(arch: str):
    """Extend v7's controlled hooks with the untouched 7th confirmation backbone: vitl16."""
    if arch != "vitl16":
        return v7.load_multilayer_model(arch)
    T = tv.transforms
    buf = [[], [], []]
    net = tv.models.vit_l_16(weights=tv.models.ViT_L_16_Weights.IMAGENET1K_V1)
    W = net.heads.head.weight.detach().clone()
    b = net.heads.head.bias.detach().clone()
    # 24-layer ViT-L/16: 1/3 depth = block 7, 2/3 depth = block 15, final = head input (after ln)
    net.encoder.layers[7].register_forward_hook(lambda m, i, o: buf[0].append(o[:, 0]))
    net.encoder.layers[15].register_forward_hook(lambda m, i, o: buf[1].append(o[:, 0]))
    net.heads.head.register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
    tf = T.Compose([T.Resize(242, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])
    return net.eval().cuda(), buf, W.cuda().float(), b.cuda().float(), tf, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 256, [1024, 1024, 1024]


def extract_arch_v8(arch: str, workers: int = 8):
    if arch != "vitl16":
        return v7.extract_arch_shm(arch, workers=workers)
    orig_loader = v7.load_multilayer_model
    v7.load_multilayer_model = load_multilayer_model_v8
    try:
        v7.extract_arch_shm(arch, workers=workers)
    finally:
        v7.load_multilayer_model = orig_loader


# ---------------- EXACT CONSISTENTLY-REGULARIZED SCHUR DECOMPOSITION (THEOREM 2) ----------------

@torch.no_grad()
def fit_exact_schur(xs_f, y_f, xs_c, y_c, rhos=v7.RHOS, *, score_dtype=torch.float32):
    """Exact block Schur-complement precision under ONE consistently regularized covariance Sigma_tau = Sigma + tau*I.

    Guarantees exact mathematical identity (Theorem 2):
      (h - mu_c)^T (Sigma + tau I)^{-1} (h - mu_c) == D_3^2(c) + D_{2|3}^2(c) + D_{1|23}^2(c)
    for EVERY sample h and EVERY common class c!
    """
    dims = [x.size(1) for x in xs_f]
    d1, d2, d3 = dims
    s1, s2, s3 = slice(0, d1), slice(d1, d1 + d2), slice(d1 + d2, d1 + d2 + d3)
    s23 = slice(d1, d1 + d2 + d3)

    X_f = torch.cat(xs_f, dim=1)
    X_c = torch.cat(xs_c, dim=1)
    N, D = X_f.shape
    sums = torch.zeros((1000, D), device=X_f.device, dtype=torch.float64)
    cnts = torch.zeros(1000, device=X_f.device, dtype=torch.float64)
    for i in range(0, N, 8192):
        xb = X_f[i:i + 8192].double()
        yb = y_f[i:i + 8192]
        sums.index_add_(0, yb, xb)
        cnts.index_add_(0, yb, torch.ones(len(yb), device=X_f.device, dtype=torch.float64))
    mus = sums / cnts[:, None]

    cov = torch.zeros((D, D), device=X_f.device, dtype=torch.float64)
    for i in range(0, N, 8192):
        r = X_f[i:i + 8192].double() - mus[y_f[i:i + 8192]]
        cov.addmm_(r.T, r)
    cov /= N
    cov = 0.5 * (cov + cov.T)

    # Select ONE global shrinkage rho* via joint held-out Gaussian NLL on X_c.
    v_all, u_all = torch.linalg.eigh(cov)
    v_all = v_all.clamp_min(0.0)
    h_all = torch.zeros(D, device=X_f.device, dtype=torch.float64)
    for i in range(0, len(X_c), 4096):
        h_all += ((X_c[i:i + 4096].double() - mus[y_c[i:i + 4096]]) @ u_all).square().sum(0)
    h_all /= len(X_c)
    vmean = v_all.mean()
    best_rho, best_nll = rhos[0], 1e30
    for r in rhos:
        e = v_all + r * vmean
        nll = float(0.5 * (e.log() + h_all / e).sum().item())
        if nll < best_nll:
            best_nll, best_rho = nll, r
    tau = best_rho * vmean
    Sigma_tau = cov + tau * torch.eye(D, device=X_f.device, dtype=torch.float64)

    # Exact block factorization of Sigma_tau:
    #   S33_tau = Sigma_tau[s3, s3]
    #   B2_3    = Sigma_tau[s2, s3] @ S33_tau^{-1}
    #   S2_3    = Sigma_tau[s2, s2] - B2_3 @ Sigma_tau[s3, s2]
    #   B1_23   = Sigma_tau[s1, s23] @ S23_tau^{-1}
    #   S1_23   = Sigma_tau[s1, s1] - B1_23 @ Sigma_tau[s23, s1]
    def sym_inv_sqrt_and_inv(M):
        M = 0.5 * (M + M.T)
        ev, ec = torch.linalg.eigh(M)
        ev = ev.clamp_min(1e-12)
        return (ec * ev.rsqrt()), (ec * ev.reciprocal()) @ ec.T

    A3_d, S33_inv = sym_inv_sqrt_and_inv(Sigma_tau[s3, s3])
    B2_3_d = Sigma_tau[s2, s3] @ S33_inv
    S2_3_d = Sigma_tau[s2, s2] - B2_3_d @ Sigma_tau[s3, s2]
    A2_3_d, _ = sym_inv_sqrt_and_inv(S2_3_d)

    _, S23_inv = sym_inv_sqrt_and_inv(Sigma_tau[s23, s23])
    B1_23_d = Sigma_tau[s1, s23] @ S23_inv
    S1_23_d = Sigma_tau[s1, s1] - B1_23_d @ Sigma_tau[s23, s1]
    A1_23_d, _ = sym_inv_sqrt_and_inv(S1_23_d)

    # Verify Theorem 2 exact identity on first 256 cal samples in FP64.
    A_joint_d = (u_all * (v_all + tau).rsqrt())
    r_chk = X_c[:256].double() - mus[y_c[:256]]
    lhs = (r_chk @ A_joint_d).square().sum(1)
    r3_chk = r_chk[:, s3]
    r2_chk = r_chk[:, s2] - r3_chk @ B2_3_d.T
    r1_chk = r_chk[:, s1] - r_chk[:, s23] @ B1_23_d.T
    rhs = (r3_chk @ A3_d).square().sum(1) + (r2_chk @ A2_3_d).square().sum(1) + (r1_chk @ A1_23_d).square().sum(1)
    max_id_err = float((lhs - rhs).abs().max().item())
    assert max_id_err < 1e-6, f"Theorem 2 Schur identity failed: {max_id_err}"

    mu1, mu2, mu3 = mus[:, s1].to(score_dtype), mus[:, s2].to(score_dtype), mus[:, s3].to(score_dtype)
    mu23 = mus[:, s23].to(score_dtype)
    A3, A2_3, A1_23 = A3_d.to(score_dtype), A2_3_d.to(score_dtype), A1_23_d.to(score_dtype)
    B2_3, B1_23 = B2_3_d.to(score_dtype), B1_23_d.to(score_dtype)
    m3 = mu3 @ A3
    m2_3 = (mu2 - mu3 @ B2_3.T) @ A2_3
    m1_23 = (mu1 - mu23 @ B1_23.T) @ A1_23

    return dict(A3=A3, A2_3=A2_3, A1_23=A1_23, B2_3=B2_3, B1_23=B1_23,
                m3=m3, m2_3=m2_3, m1_23=m1_23, rho=best_rho, tau=float(tau),
                max_id_err=max_id_err)


@torch.no_grad()
def score_exact_schur(xs, st, cstar_override=None, bs=2048):
    """Score exact Schur blocks using matched class c* (from final layer OR override)."""
    A3, A2_3, A1_23 = st["A3"], st["A2_3"], st["A1_23"]
    B2_3, B1_23 = st["B2_3"], st["B1_23"]
    m3, m2_3, m1_23 = st["m3"], st["m2_3"], st["m1_23"]
    m3_sq, m2_sq, m1_sq = m3.square().sum(1), m2_3.square().sum(1), m1_23.square().sum(1)
    N = len(xs[0])
    s3 = torch.empty(N, device=xs[0].device, dtype=A3.dtype)
    s2 = torch.empty(N, device=xs[0].device, dtype=A3.dtype)
    s1 = torch.empty(N, device=xs[0].device, dtype=A3.dtype)
    c_out = torch.empty(N, device=xs[0].device, dtype=torch.long)
    for i in range(0, N, bs):
        x1, x2, x3 = xs[0][i:i + bs], xs[1][i:i + bs], xs[2][i:i + bs]
        x23 = torch.cat([x2, x3], dim=1)
        z3 = x3 @ A3
        z2 = (x2 - x3 @ B2_3.T) @ A2_3
        z1 = (x1 - x23 @ B1_23.T) @ A1_23
        d3 = (z3.square().sum(1, keepdim=True) + m3_sq - 2.0 * (z3 @ m3.T)).clamp_min_(0.0)
        d2 = (z2.square().sum(1, keepdim=True) + m2_sq - 2.0 * (z2 @ m2_3.T)).clamp_min_(0.0)
        d1 = (z1.square().sum(1, keepdim=True) + m1_sq - 2.0 * (z1 @ m1_23.T)).clamp_min_(0.0)
        if cstar_override is None:
            min3, cs = d3.min(1)
        else:
            cs = cstar_override[i:i + bs]
            min3 = d3[torch.arange(len(x3), device=x3.device), cs]
        rows = torch.arange(len(x3), device=x3.device)
        s3[i:i + bs] = -min3
        s2[i:i + bs] = -d2[rows, cs]
        s1[i:i + bs] = -d1[rows, cs]
        c_out[i:i + bs] = cs
    return s3, s2, s1, c_out


# ---------------- PHASE-FREE [cos, sin] SMOOTH ORFF (D=2048, alpha=0.05) ----------------

@torch.no_grad()
def fit_pf_orff(x_fit, y_fit, x_cal, y_cal, W0_half, alpha=0.05, seed=40):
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
def score_pf_orff(x, st, bs=4096):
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
def fit_pf_joint(xs_f, y_fit, xs_c, y_cal, weights, W0s_half, alpha=0.05, seed=40):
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
def score_pf_joint(xs, st, bs=4096):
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


# ---------------- 10,000-REP DUPLICATE-CLUSTERED PAIRED POISSON BOOTSTRAP ----------------

def run_paired_bootstrap(scores_40: dict, uniq_masks: dict, clusters: dict, pairs: list, B: int = 10000):
    """GPU-accelerated 10,000-replicate duplicate-clustered paired Poisson bootstrap on seed 40."""
    # Evaluate paired M7 AUROC differences under BOTH `full` and `full-unique`.
    rng = np.random.default_rng(2026)
    # Build split slices in flat [val] + SETS layout
    split_names = ["val"] + v7.SETS
    lengths = [len(scores_40["RAS"][0])] + [len(scores_40["RAS"][1][s]) for s in v7.SETS]
    offsets = np.cumsum([0] + lengths)
    N_tot = int(offsets[-1])

    def flatten(mname):
        v, oo = scores_40[mname]
        return np.concatenate([v] + [oo[s] for s in v7.SETS]).astype(np.float64)

    # Approximate each weighted AUROC with shared quantile bins for the two populations.
    def boot_protocol(proto: str):
        if proto == "full":
            keep_val = np.arange(lengths[0], dtype=np.int64)
            keep_oo = {s: np.arange(offsets[i + 1], offsets[i + 2], dtype=np.int64) for i, s in enumerate(v7.SETS)}
        else:
            ru = uniq_masks["full-unique"]
            keep_val = ru["val"]
            keep_oo = {s: ru[s] for s in v7.SETS}

        # Duplicate cluster IDs for all flat indices
        cid = np.asarray(clusters, dtype=np.int64)
        assert len(cid) == N_tot, f"Cluster array mismatch: {len(cid)} vs {N_tot}"
        uniq_c, inv_c = np.unique(cid, return_inverse=True)
        n_cl = len(uniq_c)

        # Pre-generate B Poisson(1) cluster weights in chunks on GPU.
        needed = sorted(set(m for p in pairs for m in p))
        flat_m = {m: flatten(m) for m in needed}

        # Use 2048 quantile edges per (method, split).
        NB = 2048
        # Compute binned weighted AUROC over B replicates on GPU
        m_aucs = {m: np.zeros((B, len(v7.SETS)), dtype=np.float64) for m in needed}
        inv_c_t = torch.from_numpy(inv_c).cuda()
        kv_t = torch.from_numpy(keep_val).cuda()
        ko_t = {s: torch.from_numpy(keep_oo[s]).cuda() for s in v7.SETS}

        # Pre-bin each (method, dataset) on GPU
        bins_cache = {}
        for m in needed:
            fm = flat_m[m]
            v_s = fm[keep_val]
            bins_cache[m] = {}
            for s in v7.SETS:
                o_s = fm[keep_oo[s]]
                comb = np.concatenate([v_s, o_s])
                edges = np.quantile(comb, np.linspace(0.0, 1.0, NB + 1))[1:-1]
                vb = np.searchsorted(edges, v_s, side="right").astype(np.int64)
                ob = np.searchsorted(edges, o_s, side="right").astype(np.int64)
                bins_cache[m][s] = (torch.from_numpy(vb).cuda(), torch.from_numpy(ob).cuda())

        chunk = 500
        g = torch.Generator(device="cuda").manual_seed(2026)
        for b0 in range(0, B, chunk):
            bc = min(chunk, B - b0)
            # Poisson(1) weights per cluster: (bc, n_cl)
            w_cl = torch.poisson(torch.ones((bc, n_cl), device="cuda", dtype=torch.float32), generator=g)
            wv = w_cl[:, inv_c_t[kv_t]]  # (bc, n_val)
            wv_sum = wv.sum(1).clamp_min(1e-8)
            for si, s in enumerate(v7.SETS):
                wo = w_cl[:, inv_c_t[ko_t[s]]]  # (bc, n_oo)
                wo_sum = wo.sum(1).clamp_min(1e-8)
                for m in needed:
                    vb, ob = bins_cache[m][s]
                    hv = torch.zeros((bc, NB), device="cuda", dtype=torch.float32)
                    ho = torch.zeros((bc, NB), device="cuda", dtype=torch.float32)
                    hv.scatter_add_(1, vb.unsqueeze(0).expand(bc, -1), wv)
                    ho.scatter_add_(1, ob.unsqueeze(0).expand(bc, -1), wo)
                    cum_o = torch.cumsum(ho, dim=1) - 0.5 * ho
                    auc = (hv * cum_o).sum(1) / (wv_sum * wo_sum)
                    m_aucs[m][b0:b0 + bc, si] = (auc * 100.0).cpu().numpy()

        out = {}
        for m1, m2 in pairs:
            d_m7 = m_aucs[m1].mean(1) - m_aucs[m2].mean(1)
            d_far = m_aucs[m1][:, :4].mean(1) - m_aucs[m2][:, :4].mean(1)
            d_near = m_aucs[m1][:, 4:6].mean(1) - m_aucs[m2][:, 4:6].mean(1)
            out[f"{m1} vs {m2}"] = dict(
                m7=[float(np.quantile(d_m7, 0.025)), float(np.quantile(d_m7, 0.975)), float(d_m7.mean())],
                far=[float(np.quantile(d_far, 0.025)), float(np.quantile(d_far, 0.975)), float(d_far.mean())],
                near=[float(np.quantile(d_near, 0.025)), float(np.quantile(d_near, 0.975)), float(d_near.mean())],
            )
        return out

    return dict(full=boot_protocol("full"), full_unique=boot_protocol("full-unique"))


# ---------------- MAIN EVALUATION PER ARCHITECTURE ----------------

def gaussian_auroc(delta, pool, w):
    """Theorem 1 AUROC in percent for independent Gaussian InD and OOD draws."""
    z = float((w @ delta) / torch.sqrt((w @ pool @ w).clamp_min(1e-12)))
    return 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))


def strict_gain(q, rho_pool, t):
    """Two-score test for t > 0 and a positive reference signal."""
    return 1 + t * q > 0 and q > rho_pool + 0.5 * t * (1 - q**2)


def pearson_corr(a: torch.Tensor, b: torch.Tensor):
    a0, b0 = a - a.mean(), b - b.mean()
    return float((a0 * b0).sum() / (a0.norm() * b0.norm()).clamp_min(1e-8))


@torch.no_grad()
def eval_arch_v8(arch: str):
    t0 = v7.now()
    base_d = v7.CACHE / arch
    raw_tr = [torch.from_numpy(np.load(base_d / "train" / f"{l}.npy")).cuda().float() for l in range(3)]
    y_tr_np = np.load(base_d / "train/y.npy")
    y_tr = torch.from_numpy(y_tr_np).cuda().long()
    raw_val = [torch.from_numpy(np.load(base_d / "val" / f"{l}.npy")).cuda().float() for l in range(3)]
    oods = {s: [torch.from_numpy(np.load(base_d / s / f"{l}.npy")).cuda().float() for l in range(3)] for s in v7.SETS}
    hd = torch.load(base_d / "head.pt", map_location="cpu", weights_only=True)
    W_h, b_h = hd["W"].cuda().float(), hd["b"].cuda().float()

    uniq_masks, clusters = v7.get_unique_eval_masks(base_d)
    train_hashes = v7.train_digests(base_d)

    dims = [x.size(1) for x in raw_tr]
    results_per_seed = {}
    meta_seeds = {}
    scores_40 = {}

    for seed in v7.SEEDS:
        fi_np, ci_np = v7.hash_grouped_80_20_split(y_tr_np, seed, train_hashes)
        fi, ci = torch.from_numpy(fi_np).cuda(), torch.from_numpy(ci_np).cuda()
        yf, yc = y_tr[fi], y_tr[ci]

        # Cosine prototypes & accuracy weights w1, sqrt(w1) strictly on InD fit/cal.
        protos = []
        accs = []
        for l in range(3):
            uf, uc = F.normalize(raw_tr[l][fi], dim=1), F.normalize(raw_tr[l][ci], dim=1)
            pr_sum = torch.zeros((1000, dims[l]), device="cuda")
            pr_cnt = torch.zeros(1000, device="cuda")
            pr_sum.index_add_(0, yf, uf)
            pr_cnt.index_add_(0, yf, torch.ones(len(yf), device="cuda"))
            pr = F.normalize(pr_sum / pr_cnt[:, None], dim=1)
            protos.append(pr)
            accs.append(float(((uc @ pr.T).argmax(1) == yc).float().mean().item()))
        w1 = [(ac / accs[-1]) ** 2 for ac in accs]
        sw = [ac / accs[-1] for ac in accs]

        # RAS baseline (strictly InD fit/cal)
        z_sort = raw_tr[2][fi].sort(1).values.mean(0)
        def ras_fn(z):
            out = torch.empty(len(z), device=z.device, dtype=torch.float32)
            for i in range(0, len(z), 1024):
                h = z[i:i + 1024].float()
                out[i:i + 1024] = F.linear(torch.empty_like(h).scatter_(1, h.sort(1).indices, z_sort.expand_as(h)), W_h, b_h).logsumexp(1)
            return out
        rc = ras_fn(raw_tr[2][ci])
        rmu, rsd = float(rc.mean()), float(rc.std().clamp_min(1e-8))
        ras_v = v7.znorm(ras_fn(raw_val[2]), rmu, rsd)
        ras_o = {s: v7.znorm(ras_fn(oods[s][2]), rmu, rsd) for s in v7.SETS}

        cand = {"RAS": (ras_v, ras_o)}

        def add_with_ras(name, cal_t, val_t, oo_map):
            mu, sd = float(cal_t.mean()), float(cal_t.std().clamp_min(1e-8))
            zv = v7.znorm(val_t, mu, sd)
            zo = {s: v7.znorm(oo_map[s], mu, sd) for s in v7.SETS}
            cand[name] = (zv, zo)
            cand[f"{name}+RAS"] = (zv + ras_v, {s: zo[s] + ras_o[s] for s in v7.SETS})

        # Non-Mahalanobis Multi-Layer Cosine Prototype Baselines
        p_c, p_v, p_o = [], [], {s: [] for s in v7.SETS}
        for l in range(3):
            pr = protos[l]
            sc_c = (F.normalize(raw_tr[l][ci], dim=1) @ pr.T).max(1).values
            pm, ps = float(sc_c.mean()), float(sc_c.std().clamp_min(1e-8))
            p_c.append(v7.znorm(sc_c, pm, ps))
            p_v.append(v7.znorm((F.normalize(raw_val[l], dim=1) @ pr.T).max(1).values, pm, ps))
            for s in v7.SETS:
                p_o[s].append(v7.znorm((F.normalize(oods[s][l], dim=1) @ pr.T).max(1).values, pm, ps))
        add_with_ras("Single_Proto", p_c[2], p_v[2], {s: p_o[s][2] for s in v7.SETS})
        add_with_ras("Unif_ML_Proto", p_c[0] + p_c[1] + p_c[2], p_v[0] + p_v[1] + p_v[2], {s: sum(p_o[s]) for s in v7.SETS})
        add_with_ras("W1_ML_Proto", sum(w1[l] * p_c[l] for l in range(3)), sum(w1[l] * p_v[l] for l in range(3)),
                     {s: sum(w1[l] * p_o[s][l] for l in range(3)) for s in v7.SETS})

        # Matched ORFF base frequencies (D=2048 -> m_half=1024 per layer, identical across sph & raw!)
        W0s_half = [v7.sample_base_freq(dims[l], 1024, seed * 100 + l, orthogonal=True)[0] for l in range(3)]
        geom_meta = {}

        for geom in ("sph", "raw"):
            prep = (lambda x: F.normalize(x, dim=1)) if geom == "sph" else (lambda x: x)
            tr_g = [prep(raw_tr[l]) for l in range(3)]
            va_g = [prep(raw_val[l]) for l in range(3)]
            oo_g = {s: [prep(oods[s][l]) for l in range(3)] for s in v7.SETS}

            # 1) Linear Multi-Layer Precision (Single, Additive-W1, Additive-SqrtW1, Additive-Eq)
            m_sts = [v7.fit_maha(tr_g[l][fi], yf, tr_g[l][ci], yc) for l in range(3)]
            m_c = [v7.znorm(v7.score_maha(tr_g[l][ci], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)]
            m_v = [v7.znorm(v7.score_maha(va_g[l], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)]
            m_o = {s: [v7.znorm(v7.score_maha(oo_g[s][l], m_sts[l]["A"], m_sts[l]["m"]), m_sts[l]["mu"], m_sts[l]["sd"]) for l in range(3)] for s in v7.SETS}
            add_with_ras(f"{geom}_Single_Maha", m_c[2], m_v[2], {s: m_o[s][2] for s in v7.SETS})
            add_with_ras(f"{geom}_Additive_W1", sum(w1[l] * m_c[l] for l in range(3)), sum(w1[l] * m_v[l] for l in range(3)),
                         {s: sum(w1[l] * m_o[s][l] for l in range(3)) for s in v7.SETS})
            add_with_ras(f"{geom}_Additive_SqrtW1", sum(sw[l] * m_c[l] for l in range(3)), sum(sw[l] * m_v[l] for l in range(3)),
                         {s: sum(sw[l] * m_o[s][l] for l in range(3)) for s in v7.SETS})
            add_with_ras(f"{geom}_Additive_Eq", sum(m_c), sum(m_v), {s: sum(m_o[s]) for s in v7.SETS})

            # Also matched-class Additive control (evaluating L1/L2 Mahalanobis at final-layer c*!)
            # Compute final-layer c* from m_sts[2]
            def get_cstar_maha(x3, st3):
                A3, m3 = st3["A"], st3["m"]
                m3_sq = m3.square().sum(1)
                out = torch.empty(len(x3), device=x3.device, dtype=torch.long)
                for i in range(0, len(x3), 4096):
                    xw = x3[i:i + 4096] @ A3
                    d2 = (xw.square().sum(1, keepdim=True) + m3_sq - 2.0 * (xw @ m3.T)).clamp_min_(0.0)
                    out[i:i + 4096] = d2.argmin(1)
                return out

            def score_maha_at_c(x, st, cs):
                A, m = st["A"], st["m"]
                out = torch.empty(len(x), device=x.device)
                for i in range(0, len(x), 4096):
                    xw = x[i:i + 4096] @ A
                    mc = m[cs[i:i + 4096]]
                    out[i:i + 4096] = -(xw - mc).square().sum(1)
                return out

            cs_c = get_cstar_maha(tr_g[2][ci], m_sts[2])
            cs_v = get_cstar_maha(va_g[2], m_sts[2])
            cs_o = {s: get_cstar_maha(oo_g[s][2], m_sts[2]) for s in v7.SETS}
            mc_c, mc_v, mc_o = [m_c[2]], [m_v[2]], {s: [m_o[s][2]] for s in v7.SETS}
            for l in (1, 0):
                sc_c = score_maha_at_c(tr_g[l][ci], m_sts[l], cs_c)
                mm, ms = float(sc_c.mean()), float(sc_c.std().clamp_min(1e-8))
                mc_c.insert(0, v7.znorm(sc_c, mm, ms))
                mc_v.insert(0, v7.znorm(score_maha_at_c(va_g[l], m_sts[l], cs_v), mm, ms))
                for s in v7.SETS:
                    mc_o[s].insert(0, v7.znorm(score_maha_at_c(oo_g[s][l], m_sts[l], cs_o[s]), mm, ms))
            add_with_ras(f"{geom}_Additive_SqrtW1_cstar", sum(sw[l] * mc_c[l] for l in range(3)),
                         sum(sw[l] * mc_v[l] for l in range(3)), {s: sum(sw[l] * mc_o[s][l] for l in range(3)) for s in v7.SETS})

            # 2) Exact Consistently-Regularized Schur-Complement Precision (Theorem 2, matched class c*!)
            st_sc = fit_exact_schur([tr_g[l][fi] for l in range(3)], yf, [tr_g[l][ci] for l in range(3)], yc)
            c3, c2, c1, _ = score_exact_schur([tr_g[l][ci] for l in range(3)], st_sc)
            v3, v2, v1, _ = score_exact_schur(va_g, st_sc)
            o_sc = {s: score_exact_schur(oo_g[s], st_sc) for s in v7.SETS}

            def std_sc(ct, vt, om):
                mu, sd = float(ct.mean()), float(ct.std().clamp_min(1e-8))
                return v7.znorm(ct, mu, sd), v7.znorm(vt, mu, sd), {s: v7.znorm(om[s], mu, sd) for s in v7.SETS}
            zc3, zv3, zo3 = std_sc(c3, v3, {s: o_sc[s][0] for s in v7.SETS})
            zc2, zv2, zo2 = std_sc(c2, v2, {s: o_sc[s][1] for s in v7.SETS})
            zc1, zv1, zo1 = std_sc(c1, v1, {s: o_sc[s][2] for s in v7.SETS})
            add_with_ras(f"{geom}_Schur_W1", zc3 + w1[1] * zc2 + w1[0] * zc1, zv3 + w1[1] * zv2 + w1[0] * zv1,
                         {s: zo3[s] + w1[1] * zo2[s] + w1[0] * zo1[s] for s in v7.SETS})
            add_with_ras(f"{geom}_Schur_SqrtW1", zc3 + sw[1] * zc2 + sw[0] * zc1, zv3 + sw[1] * zv2 + sw[0] * zv1,
                         {s: zo3[s] + sw[1] * zo2[s] + sw[0] * zo1[s] for s in v7.SETS})
            add_with_ras(f"{geom}_Schur_Eq", zc3 + zc2 + zc1, zv3 + zv2 + zv1, {s: zo3[s] + zo2[s] + zo1[s] for s in v7.SETS})
            cand[f"{geom}_Schur_D2_3"] = (zv2, zo2)
            cand[f"{geom}_Schur_D1_23"] = (zv1, zo1)

            # 3) Nonlinear Phase-Free [cos, sin] Smooth-Bandwidth ORFF (D=2048, alpha=0.05)
            pf_sts = [fit_pf_orff(tr_g[l][fi], yf, tr_g[l][ci], yc, W0s_half[l], alpha=0.05, seed=seed + l) for l in range(3)]
            pf_c = [v7.znorm(score_pf_orff(tr_g[l][ci], pf_sts[l]), pf_sts[l]["mu"], pf_sts[l]["sd"]) for l in range(3)]
            pf_v = [v7.znorm(score_pf_orff(va_g[l], pf_sts[l]), pf_sts[l]["mu"], pf_sts[l]["sd"]) for l in range(3)]
            pf_o = {s: [v7.znorm(score_pf_orff(oo_g[s][l], pf_sts[l]), pf_sts[l]["mu"], pf_sts[l]["sd"]) for l in range(3)] for s in v7.SETS}
            add_with_ras(f"{geom}_PF_Single_ORFF", pf_c[2], pf_v[2], {s: pf_o[s][2] for s in v7.SETS})
            add_with_ras(f"{geom}_PF_PerLayer_W1", sum(w1[l] * pf_c[l] for l in range(3)), sum(w1[l] * pf_v[l] for l in range(3)),
                         {s: sum(w1[l] * pf_o[s][l] for l in range(3)) for s in v7.SETS})
            add_with_ras(f"{geom}_PF_PerLayer_SqrtW1", sum(sw[l] * pf_c[l] for l in range(3)), sum(sw[l] * pf_v[l] for l in range(3)),
                         {s: sum(sw[l] * pf_o[s][l] for l in range(3)) for s in v7.SETS})
            st_j = fit_pf_joint([tr_g[l][fi] for l in range(3)], yf, [tr_g[l][ci] for l in range(3)], yc, w1, W0s_half, alpha=0.05, seed=seed)
            jc = v7.znorm(score_pf_joint([tr_g[l][ci] for l in range(3)], st_j), st_j["mu"], st_j["sd"])
            jv = v7.znorm(score_pf_joint(va_g, st_j), st_j["mu"], st_j["sd"])
            jo = {s: v7.znorm(score_pf_joint(oo_g[s], st_j), st_j["mu"], st_j["sd"]) for s in v7.SETS}
            add_with_ras(f"{geom}_PF_Joint_ORFF", jc, jv, jo)

            # Seed-40 exact Theorem 1 Gaussian AUROC prediction + Theorem 2 rho_quad diagnostics + latency.
            if seed == 40:
                thm1_diag = {}
                id_stack = torch.stack(m_v, dim=1)  # (N_val, 3)
                mu_I = id_stack.mean(0)
                S_I = torch.cov(id_stack.T)
                w_vec = torch.tensor(sw, device="cuda", dtype=torch.float32)
                e3 = torch.tensor([0.0, 0.0, 1.0], device="cuda", dtype=torch.float32)
                for s in v7.SETS:
                    oo_stack = torch.stack(m_o[s], dim=1)
                    mu_O = oo_stack.mean(0)
                    S_O = torch.cov(oo_stack.T)
                    Delta = mu_I - mu_O
                    S_pool = S_I + S_O
                    # Theorem 1 Gaussian predicted AUROCs: Phi(w^T Delta / sqrt(w^T (S_I + S_O) w))
                    z_single = float((e3 @ Delta) / torch.sqrt((e3 @ S_pool @ e3).clamp_min(1e-12)))
                    phi_single = gaussian_auroc(Delta, S_pool, e3)
                    phi_sw = gaussian_auroc(Delta, S_pool, w_vec)
                    # Exact pooled correlation rho_23 and SNR ratio q_23
                    sd2 = math.sqrt(max(float(S_pool[1, 1]), 1e-12))
                    sd3 = math.sqrt(max(float(S_pool[2, 2]), 1e-12))
                    q23 = float((Delta[1] / sd2) / max(float(Delta[2] / sd3), 1e-8))
                    rho23 = float(S_pool[1, 2] / (sd2 * sd3))
                    thm1_diag[s] = dict(phi_single=phi_single, phi_sw=phi_sw, pred_gain=phi_sw - phi_single,
                                        q23=q23, rho23=rho23, snr3=z_single)
                # Latency benchmark (B1 and B512) for Schur_SqrtW1, PF_Joint_ORFF
                lat = {}
                if geom == "raw":
                    for bsz in (1, 512):
                        bx = [va_g[l][:bsz].contiguous() for l in range(3)]
                        torch.cuda.synchronize()
                        for _ in range(5):
                            _ = score_exact_schur(bx, st_sc, bs=bsz)
                            _ = score_pf_joint(bx, st_j, bs=bsz)
                        torch.cuda.synchronize()
                        ts = time.perf_counter()
                        for _ in range(50):
                            _ = score_exact_schur(bx, st_sc, bs=bsz)
                        torch.cuda.synchronize()
                        lat[f"schur_b{bsz}_ms"] = (time.perf_counter() - ts) * 1000.0 / (50.0 * bsz)
                        ts = time.perf_counter()
                        for _ in range(50):
                            _ = score_pf_joint(bx, st_j, bs=bsz)
                        torch.cuda.synchronize()
                        lat[f"pfjoint_b{bsz}_ms"] = (time.perf_counter() - ts) * 1000.0 / (50.0 * bsz)
                geom_meta[geom] = dict(
                    maha_rhos=[s["rho"] for s in m_sts],
                    schur_rho=st_sc["rho"],
                    schur_max_id_err=st_sc["max_id_err"],
                    rho_quad_3_2=pearson_corr(c3, c2),
                    rho_quad_3_1=pearson_corr(c3, c1),
                    rho_quad_2_1=pearson_corr(c2, c1),
                    thm1_diag=thm1_diag,
                    lat=lat,
                )

        # Evaluate all candidates on both `full` and `full-unique`
        seed_res = {}
        for name, (vt, omap) in cand.items():
            seed_res[name] = v7.summarize(vt, omap, uniq_masks=uniq_masks)
            if seed == 40:
                scores_40[name] = (vt.cpu().numpy().astype(np.float32),
                                   {s: omap[s].cpu().numpy().astype(np.float32) for s in v7.SETS})
        results_per_seed[str(seed)] = seed_res
        meta_seeds[str(seed)] = dict(accs=accs, w1=w1, sw=sw, geom=geom_meta)
        print(f"  [{arch}] seed {seed} done | accs={[round(x*100,1) for x in accs]} "
              f"sph_S={seed_res['sph_Single_Maha']['m7']:.2f} sph_SW={seed_res['sph_Additive_SqrtW1']['m7']:.2f} "
              f"raw_S={seed_res['raw_Single_Maha']['m7']:.2f} raw_SW={seed_res['raw_Additive_SqrtW1']['m7']:.2f} "
              f"raw_Sc={seed_res['raw_Schur_SqrtW1']['m7']:.2f} raw_PFJ={seed_res['raw_PF_Joint_ORFF']['m7']:.2f}", flush=True)

    # Aggregate 5-seed mean +/- sd
    agg = {}
    for m in results_per_seed["40"]:
        m7s = [results_per_seed[str(s)][m]["m7"] for s in v7.SEEDS]
        fprs = [results_per_seed[str(s)][m]["fpr"] for s in v7.SEEDS]
        fars = [results_per_seed[str(s)][m]["far"] for s in v7.SEEDS]
        nears = [results_per_seed[str(s)][m]["near"] for s in v7.SEEDS]
        ffprs = [results_per_seed[str(s)][m]["far_fpr"] for s in v7.SEEDS]
        nfprs = [results_per_seed[str(s)][m]["near_fpr"] for s in v7.SEEDS]
        um7s = [results_per_seed[str(s)][m]["unique_m7"] for s in v7.SEEDS]
        ufprs = [results_per_seed[str(s)][m]["unique_fpr"] for s in v7.SEEDS]
        per_ds = {ds: [float(np.mean([results_per_seed[str(s)][m]["per"][ds][0] for s in v7.SEEDS])),
                       float(np.mean([results_per_seed[str(s)][m]["per"][ds][1] for s in v7.SEEDS]))] for ds in v7.SETS}
        agg[m] = dict(
            m7_mean=float(np.mean(m7s)), m7_sd=float(np.std(m7s, ddof=1)),
            fpr_mean=float(np.mean(fprs)), fpr_sd=float(np.std(fprs, ddof=1)),
            far_mean=float(np.mean(fars)), far_fpr_mean=float(np.mean(ffprs)),
            near_mean=float(np.mean(nears)), near_fpr_mean=float(np.mean(nfprs)),
            unique_m7_mean=float(np.mean(um7s)), unique_fpr_mean=float(np.mean(ufprs)),
            per_ds=per_ds,
        )

    # 10,000-replicate duplicate-clustered paired Poisson bootstrap on seed 40.
    boot_pairs = [
        ("sph_Additive_W1", "sph_Single_Maha"),
        ("sph_Additive_SqrtW1", "sph_Single_Maha"),
        ("sph_Schur_SqrtW1", "sph_Additive_SqrtW1_cstar"),
        ("sph_PF_Single_ORFF", "sph_Single_Maha"),
        ("sph_PF_Joint_ORFF", "sph_PF_Single_ORFF"),
        ("sph_Additive_SqrtW1+RAS", "RAS"),
        ("raw_Additive_W1", "raw_Single_Maha"),
        ("raw_Additive_SqrtW1", "raw_Single_Maha"),
        ("raw_Schur_SqrtW1", "raw_Additive_SqrtW1_cstar"),
        ("raw_PF_Joint_ORFF", "raw_PF_Single_ORFF"),
        ("raw_PF_Joint_ORFF", "raw_Additive_W1"),
        ("raw_Additive_SqrtW1+RAS", "RAS"),
        ("raw_Schur_SqrtW1+RAS", "RAS"),
        ("raw_PF_Joint_ORFF+RAS", "RAS"),
        ("W1_ML_Proto", "Single_Proto"),
    ]
    boot = run_paired_bootstrap(scores_40, uniq_masks, clusters, boot_pairs, B=10000)

    payload = dict(arch=arch, dims=dims, agg=agg, seeds=results_per_seed, meta=meta_seeds,
                   bootstrap=boot, seconds=v7.now() - t0)
    OUT_V8.mkdir(parents=True, exist_ok=True)
    out_p = OUT_V8 / f"{arch}-v8.gz"
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"SAVED {out_p} ({payload['seconds']:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["rn", "conv", "swin", "deit3", "timm", "swag", "vitl16"])
    a = ap.parse_args()
    extract_arch_v8(a.arch)
    eval_arch_v8(a.arch)


if __name__ == "__main__":
    main()
