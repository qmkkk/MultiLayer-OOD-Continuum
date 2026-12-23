"""Multi-layer extraction, grouped splits and five-seed random-feature ablations."""
import argparse
import gc
import gzip
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA = Path(os.environ.get("MLOOD_DATA_DIR", "./data"))
OUTPUT = Path(os.environ.get("MLOOD_OUTPUT_DIR", "./outputs"))
CACHE = OUTPUT / "features"
OUT = OUTPUT / "v7_continuum"
SETS = "inaturalist sun places texture ssb_hard ninco openimage_o".split()
FAR = SETS[:4]
NEAR = SETS[4:6]
MAC6 = [s for s in SETS if s != "texture"]
ALL_SPLITS = ["train", "val"] + SETS
SEEDS = (40, 41, 42, 43, 44)
RHOS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)

def train_digests(base):
    return json.loads((base / "train" / "hashes.json").read_text())


def get_unique_eval_masks(base):
    """Use global content clusters and flat indices in validation/OOD split order."""
    clusters, ids, rows = [], {}, {}
    for split in ["val"] + SETS:
        folder = base / split
        hashes = json.loads((folder / "hashes.json").read_text())
        keep = json.loads((folder / "keep.json").read_text())
        indices = []
        for digest, selected in zip(hashes, keep, strict=True):
            if selected:
                indices.append(len(clusters))
            clusters.append(ids.setdefault(digest, len(ids)))
        if not indices:
            raise ValueError(f"Empty unique evaluation split {split}")
        rows[split] = np.asarray(indices, dtype=np.int64)
    return {"full-unique": rows}, np.asarray(clusters, dtype=np.int64)


def now():
    torch.cuda.synchronize()
    return time.monotonic()


def auroc_fpr95_np(y_id: np.ndarray, y_oo: np.ndarray):
    scores = np.concatenate([y_id, y_oo])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    s_sorted = scores[order]
    diff = np.concatenate([[True], s_sorted[1:] != s_sorted[:-1], [True]])
    idx = np.flatnonzero(diff)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1:
            ranks[order[a:b]] = 0.5 * (a + 1 + b)
    n1, n0 = len(y_id), len(y_oo)
    auroc = (ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    thresh = np.quantile(y_id, 0.05)
    fpr = float((y_oo >= thresh).mean())
    return float(auroc * 100.0), float(fpr * 100.0)


def summarize(id_t: torch.Tensor, ood_dict: dict, uniq_masks: dict = None):
    y_id = id_t.detach().float().cpu().numpy()
    y_oos = {k: ood_dict[k].detach().float().cpu().numpy() for k in SETS}

    def _agg(id_arr, oo_map):
        res = {k: auroc_fpr95_np(id_arr, oo_map[k]) for k in SETS}
        return dict(
            m7=float(np.mean([res[k][0] for k in SETS])),
            fpr=float(np.mean([res[k][1] for k in SETS])),
            m6=float(np.mean([res[k][0] for k in MAC6])),
            far=float(np.mean([res[k][0] for k in FAR])),
            far_fpr=float(np.mean([res[k][1] for k in FAR])),
            near=float(np.mean([res[k][0] for k in NEAR])),
            near_fpr=float(np.mean([res[k][1] for k in NEAR])),
            tex=float(res["texture"][0]),
            per=res,
        )

    out = _agg(y_id, y_oos)
    if uniq_masks is not None:
        # masks['full-unique'] is a dict {split: np.ndarray(flat_indices)} over [val] + SETS.
        flat = np.concatenate([y_id] + [y_oos[k] for k in SETS])
        rows_u = uniq_masks["full-unique"]
        id_u = flat[rows_u["val"]]
        oo_u = {k: flat[rows_u[k]] for k in SETS}
        u_res = _agg(id_u, oo_u)
        out["unique_m7"] = u_res["m7"]
        out["unique_near"] = u_res["near"]
        out["unique_far"] = u_res["far"]
        out["unique_fpr"] = u_res["fpr"]
    return out


# ---------------- MULTI-LAYER MODEL HOOKS (CONTROLLED ACROSS ALL 6 ARCHES!) ----------------

def load_multilayer_model(arch: str):
    """Return (net, hooks_buf_list_of_3, head_W, head_b, transform, mean, std, batch_size, expected_dims)."""
    T = tv.transforms
    buf = [[], [], []]
    if arch == "rn":
        net = tv.models.resnet50()
        d = torch.load(DATA / "weights/rn.pth", map_location="cpu", weights_only=True)
        net.load_state_dict(d)
        W, b = d["fc.weight"].clone(), d["fc.bias"].clone()
        net.layer2.register_forward_hook(lambda m, i, o: buf[0].append(o.mean(dim=(2, 3))))
        net.layer3.register_forward_hook(lambda m, i, o: buf[1].append(o.mean(dim=(2, 3))))
        net.fc.register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
        tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BILINEAR), T.CenterCrop(224), T.PILToTensor()])
        return net.eval().cuda().to(memory_format=torch.channels_last), buf, W.cuda().float(), b.cuda().float(), tf, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 512, [512, 1024, 2048]
    elif arch == "conv":
        net = tv.models.convnext_base()
        d = torch.load(DATA / "weights/convnext_base-6075fbad.pth", map_location="cpu", weights_only=True)
        net.load_state_dict(d)
        W, b = d["classifier.2.weight"].clone(), d["classifier.2.bias"].clone()
        net.features[3].register_forward_hook(lambda m, i, o: buf[0].append(o.mean(dim=(2, 3))))
        net.features[5].register_forward_hook(lambda m, i, o: buf[1].append(o.mean(dim=(2, 3))))
        net.classifier[2].register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
        tf = T.Compose([T.Resize(232, interpolation=T.InterpolationMode.BILINEAR), T.CenterCrop(224), T.PILToTensor()])
        return net.eval().cuda().to(memory_format=torch.channels_last), buf, W.cuda().float(), b.cuda().float(), tf, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 512, [256, 512, 1024]
    elif arch == "swin":
        net = tv.models.swin_b(weights=tv.models.Swin_B_Weights.IMAGENET1K_V1)
        W, b = net.head.weight.detach().clone(), net.head.bias.detach().clone()
        net.features[3].register_forward_hook(lambda m, i, o: buf[0].append(o.mean(dim=(1, 2))))
        net.features[5].register_forward_hook(lambda m, i, o: buf[1].append(o.mean(dim=(1, 2))))
        net.head.register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
        tf = T.Compose([T.Resize(238, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])
        return net.eval().cuda(), buf, W.cuda().float(), b.cuda().float(), tf, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 512, [256, 512, 1024]
    elif arch == "deit3":
        import timm
        net = timm.create_model("deit3_base_patch16_224.fb_in1k", pretrained=True)
        W, b = net.head.weight.detach().clone(), net.head.bias.detach().clone()
        net.blocks[3].register_forward_hook(lambda m, i, o: buf[0].append(o[:, 0]))
        net.blocks[7].register_forward_hook(lambda m, i, o: buf[1].append(o[:, 0]))
        net.head.register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
        tf = T.Compose([T.Resize(248, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])
        return net.eval().cuda(), buf, W.cuda().float(), b.cuda().float(), tf, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 512, [768, 768, 768]
    elif arch == "timm":
        # Fresh controlled CLS readout (B4 CLS, B8 CLS, Final CLS) matching DeiT-III & SWAG.
        import timm
        from safetensors.torch import load_file
        net = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
        d = load_file(str(DATA / "weights/timm.safetensors"))
        net.load_state_dict(d)
        W, b = d["head.weight"].clone(), d["head.bias"].clone()
        net.blocks[3].register_forward_hook(lambda m, i, o: buf[0].append(o[:, 0]))
        net.blocks[7].register_forward_hook(lambda m, i, o: buf[1].append(o[:, 0]))
        net.head.register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
        tf = T.Compose([T.Resize(248, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])
        return net.eval().cuda(), buf, W.cuda().float(), b.cuda().float(), tf, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], 512, [768, 768, 768]
    elif arch == "swag":
        net = tv.models.vit_b_16(image_size=384)
        d = torch.load(DATA / "weights/swag.pth", map_location="cpu", weights_only=True)
        net.load_state_dict(d)
        W, b = d["heads.head.weight"].clone(), d["heads.head.bias"].clone()
        net.encoder.layers[3].register_forward_hook(lambda m, i, o: buf[0].append(o[:, 0]))
        net.encoder.layers[7].register_forward_hook(lambda m, i, o: buf[1].append(o[:, 0]))
        net.heads.head.register_forward_pre_hook(lambda m, x: buf[2].append(x[0]))
        tf = T.Compose([T.Resize(384, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(384), T.PILToTensor()])
        return net.eval().cuda(), buf, W.cuda().float(), b.cuda().float(), tf, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 256, [768, 768, 768]
    raise ValueError(arch)


class AlignedStream(Dataset):
    """Read ordered image manifests and hash the original bytes before decoding."""

    def __init__(self, split, tf):
        self.tf = tf
        self.rows = []
        manifest = DATA / f"{split}.tsv"
        self.fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for line in manifest.read_text(encoding="utf-8").splitlines():
            label, path, *flag = line.split("\t")
            if flag not in ([], ["0"], ["1"]):
                raise ValueError(f"Invalid unique mask in {manifest}")
            self.rows.append((int(label), path, int(flag[0]) if flag else -1))
        self.n = len(self.rows)
        if not self.n:
            raise ValueError(f"Empty manifest {manifest}")

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        label, path, _ = self.rows[i]
        raw = (DATA / path).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            return self.tf(im.convert("RGB")), label, i, hashlib.sha256(raw).hexdigest()

    def unique_mask(self, hashes):
        # Supplied flags reproduce a fixed protocol. Otherwise keep first occurrences.
        seen = set()
        keep = []
        for (_, _, flag), digest in zip(self.rows, hashes, strict=True):
            keep.append(bool(flag) if flag >= 0 else digest not in seen)
            seen.add(digest)
        return keep


@torch.inference_mode()
def extract_arch_shm(arch: str, workers: int = 8):
    base = CACHE / arch
    t0 = now()
    net, buf, W, b, tf, mean, std, bs, exp_dims = load_multilayer_model(arch)
    mu = torch.tensor(mean, device="cuda")[None, :, None, None]
    sd = torch.tensor(std, device="cuda")[None, :, None, None]
    base.mkdir(parents=True, exist_ok=True)
    torch.save({"W": W.cpu(), "b": b.cpu()}, base / "head.pt")

    for split in ALL_SPLITS:
        sp = base / split
        ds = AlignedStream(split, tf)
        if (sp / "done.json").exists() and json.loads(
            (sp / "done.json").read_text()
        ).get("manifest") == ds.fingerprint:
            print(f"  [SKIP-EXT] {arch} {split} already done", flush=True)
            continue
        ts = now()
        sp.mkdir(parents=True, exist_ok=True)
        hashes = [None] * ds.n
        loader = DataLoader(ds, batch_size=bs, num_workers=workers, pin_memory=True)
        arrs = [np.empty((ds.n, d_l), dtype=np.float16) for d_l in exp_dims]
        y_arr = np.empty(ds.n, dtype=np.int32)
        filled = np.zeros(ds.n, dtype=np.bool_)
        checked_head = False
        for pix, y_b, indices, digests in loader:
            ix = indices.numpy()
            for i, digest in zip(ix, digests):
                hashes[i] = digest
            x = (pix.cuda(non_blocking=True).float() / 255.0 - mu) / sd
            if arch in ("rn", "conv"):
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_out = net(x)
            assert all(len(buf[l]) == 1 for l in range(3)), f"Hook count mismatch: {[len(buf[l]) for l in range(3)]}"
            feats = [buf[l].pop().float() for l in range(3)]
            if not checked_head:
                for l in range(3):
                    assert feats[l].size(1) == exp_dims[l], (arch, l, feats[l].size(1), exp_dims[l])
                rec = F.linear(feats[2], W, b)
                max_diff = float((rec - logits_out.float()).abs().max().item())
                assert max_diff < 0.25, f"Head logit parity failed for {arch}: {max_diff}"
                checked_head = True
            for l in range(3):
                arrs[l][ix] = feats[l].half().cpu().numpy()
            y_arr[ix] = y_b.numpy()
            assert not filled[ix].any(), f"Duplicate index written in {arch}/{split}"
            filled[ix] = True
        assert filled.all(), f"Missing indices in {arch}/{split}: {(~filled).sum()}"
        if split == "train":
            counts = np.bincount(y_arr, minlength=1000)
            assert (counts == 100).all(), f"Train class count mismatch: min={counts.min()} max={counts.max()}"
        for l in range(3):
            assert np.isfinite(arrs[l]).all(), f"Non-finite feature in {arch}/{split}/{l}"
            np.save(sp / f"{l}.npy", arrs[l])
        np.save(sp / "y.npy", y_arr)
        (sp / "hashes.json").write_text(json.dumps(hashes))
        (sp / "keep.json").write_text(json.dumps(ds.unique_mask(hashes)))
        (sp / "done.json").write_text(json.dumps(dict(manifest=ds.fingerprint, n=ds.n, dims=exp_dims, s=now() - ts)))
        print(f"  [EXT] {arch} {split:11s} n={ds.n:6d} dims={exp_dims} {now()-ts:.1f}s", flush=True)
    del net
    torch.cuda.empty_cache()
    print(f"[EXT-DONE] {arch} in {now()-t0:.1f}s", flush=True)


# ---------------- HIERORFF CORE OPERATORS ----------------

def apply_radtanh(x: torch.Tensor, r_mu: float, r_sd: float, beta: float = 0.25):
    """Bounded Radial-Tanh Compression: maps ||z|| into (1-beta, 1+beta) monotonically."""
    xf = x.float()
    nrm = xf.norm(dim=1, keepdim=True).clamp_min(1e-6)
    u = xf / nrm
    if beta == 0.0:
        return u
    scale = 1.0 + beta * torch.tanh((nrm.log() - r_mu) / (2.0 * r_sd))
    return u * scale


@torch.no_grad()
def fit_maha(x_fit, y_fit, x_cal, y_cal, rhos=RHOS):
    """Within-class Tikhonov Mahalanobis fit supporting variable class counts (exact hash-grouped 80/20 splits!)."""
    x_fit, x_cal = x_fit.float(), x_cal.float()
    D = x_fit.size(1)
    sums = torch.zeros((1000, D), device=x_fit.device, dtype=torch.float64)
    cnts = torch.zeros(1000, device=x_fit.device, dtype=torch.float64)
    for i in range(0, len(x_fit), 8192):
        xb = x_fit[i:i + 8192].double()
        yb = y_fit[i:i + 8192]
        sums.index_add_(0, yb, xb)
        cnts.index_add_(0, yb, torch.ones(len(yb), device=x_fit.device, dtype=torch.float64))
    centers = (sums / cnts[:, None]).float()
    cov = torch.zeros((D, D), device=x_fit.device, dtype=torch.float64)
    for i in range(0, len(x_fit), 8192):
        r = (x_fit[i:i + 8192] - centers[y_fit[i:i + 8192]]).double()
        cov.addmm_(r.T, r)
    cov /= len(x_fit)
    v, u = torch.linalg.eigh(cov)
    v = v.clamp_min(0.0)
    h = torch.zeros(D, device=x_fit.device, dtype=torch.float64)
    for i in range(0, len(x_cal), 4096):
        h += ((x_cal[i:i + 4096].double() - centers[y_cal[i:i + 4096]].double()) @ u).square().sum(0)
    h /= len(x_cal)
    vmean = v.mean()
    best_r, best_nll, best_i = rhos[0], 1e30, 0
    nll_curve = {}
    for i, r in enumerate(rhos):
        e = v + r * vmean
        nll = float(0.5 * (e.log() + h / e).sum().item())
        nll_curve[str(r)] = nll
        if nll < best_nll:
            best_nll, best_r, best_i = nll, r, i
    A = (u * (v + best_r * vmean).rsqrt()).float()
    m = centers @ A
    sc = score_maha(x_cal, A, m)
    return dict(A=A, m=m, rho=best_r, interior=(0 < best_i < len(rhos) - 1),
                nll_curve=nll_curve, mu=float(sc.mean()), sd=float(sc.std().clamp_min(1e-8)))


@torch.no_grad()
def score_maha(x, A, m, bs=4096):
    out = torch.empty(len(x), device=x.device, dtype=torch.float32)
    m_sq = m.square().sum(1)
    for i in range(0, len(x), bs):
        xw = x[i:i + bs].float() @ A
        d2 = (xw.square().sum(1, keepdim=True) + m_sq - 2.0 * (xw @ m.T)).clamp_min_(0.0)
        out[i:i + bs] = -d2.min(1).values
    return out


@torch.no_grad()
def sample_base_freq(d_in, d_out, seed, orthogonal=True, device="cuda"):
    """100% deterministic CPU-generator QR-chi ORFF / i.i.d. RFF base unit-scale matrix."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if orthogonal:
        blks = []
        for _ in range(math.ceil(d_out / d_in)):
            G = torch.randn(d_in, d_in, generator=g)
            Q, R = torch.linalg.qr(G)
            s = torch.sign(torch.diag(R))
            s[s == 0] = 1.0
            Q = Q * s[None, :]
            # Exact chi(d_in) using strictly seeded independent Gaussian rows.
            chi = torch.randn(d_in, d_in, generator=g).norm(dim=1)
            blks.append((Q * chi[:, None]).T)
        W0 = torch.cat(blks, dim=1)[:, :d_out].to(device)
    else:
        W0 = torch.randn(d_in, d_out, generator=g).to(device)
    b = (torch.rand(d_out, generator=g) * (2.0 * math.pi)).to(device)
    return W0, b


@torch.no_grad()
def med_sqdist(x, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    sub = x[torch.randperm(len(x), generator=g, device=x.device)[:2048]].float()
    d2 = torch.cdist(sub, sub).square()
    iu = torch.triu_indices(len(sub), len(sub), offset=1, device=x.device)
    return max(float(d2[iu[0], iu[1]].median().item()), 1e-6)


@torch.no_grad()
def fit_orff_from_base(x_fit, y_fit, x_cal, y_cal, W0, b, seed=42):
    D = W0.size(1)
    med = med_sqdist(x_fit, seed)
    W = W0 * math.sqrt(2.0 / med)
    coef = math.sqrt(2.0 / D)
    def fmap(x):
        out = torch.empty((len(x), D), device=x.device, dtype=torch.float32)
        for i in range(0, len(x), 4096):
            out[i:i + 4096] = torch.cos(x[i:i + 4096].float() @ W + b) * coef
        return out
    st = fit_maha(fmap(x_fit), y_fit, fmap(x_cal), y_cal)
    st.update(W=W, b=b, coef=coef, med=med)
    return st


@torch.no_grad()
def score_orff(x, st, bs=4096):
    W, b, coef, A, m = st["W"], st["b"], st["coef"], st["A"], st["m"]
    m_sq = m.square().sum(1)
    out = torch.empty(len(x), device=x.device, dtype=torch.float32)
    for i in range(0, len(x), bs):
        xw = (torch.cos(x[i:i + bs].float() @ W + b) * coef) @ A
        d2 = (xw.square().sum(1, keepdim=True) + m_sq - 2.0 * (xw @ m.T)).clamp_min_(0.0)
        out[i:i + bs] = -d2.min(1).values
    return out


@torch.no_grad()
def fit_ml_orff_joint(xs_f, y_fit, xs_c, y_cal, weights, W0s, b_joint, seed=42):
    D = W0s[0].size(1)
    meds = [med_sqdist(x, seed + l) for l, x in enumerate(xs_f)]
    Ws = [W0 * math.sqrt(2.0 * w / m) for W0, w, m in zip(W0s, weights, meds)]
    coef = math.sqrt(2.0 / D)
    def fmap(xs):
        n = len(xs[0])
        out = torch.empty((n, D), device=xs[0].device, dtype=torch.float32)
        for i in range(0, n, 4096):
            acc = b_joint.unsqueeze(0).expand(min(4096, n - i), D).clone()
            for x, W in zip(xs, Ws):
                acc.addmm_(x[i:i + 4096].float(), W)
            out[i:i + 4096] = torch.cos(acc) * coef
        return out
    st = fit_maha(fmap(xs_f), y_fit, fmap(xs_c), y_cal)
    st.update(Ws=Ws, b=b_joint, coef=coef, meds=meds, weights=weights)
    return st


@torch.no_grad()
def score_ml_orff_joint(xs, st, bs=4096):
    Ws, b, coef, A, m = st["Ws"], st["b"], st["coef"], st["A"], st["m"]
    m_sq = m.square().sum(1)
    n = len(xs[0])
    out = torch.empty(n, device=xs[0].device, dtype=torch.float32)
    for i in range(0, n, bs):
        acc = b.unsqueeze(0).expand(min(bs, n - i), len(b)).clone()
        for x, W in zip(xs, Ws):
            acc.addmm_(x[i:i + bs].float(), W)
        xw = (torch.cos(acc) * coef) @ A
        d2 = (xw.square().sum(1, keepdim=True) + m_sq - 2.0 * (xw @ m.T)).clamp_min_(0.0)
        out[i:i + bs] = -d2.min(1).values
    return out


def znorm(s, mu, sd):
    return (s - mu) / sd


def hash_grouped_80_20_split(y_np: np.ndarray, seed: int, train_hashes: list = None):
    """Stratified 80/20 split keeping duplicate content hashes together."""
    rng = np.random.default_rng(seed)
    fi_list, ci_list = [], []
    # Map hash -> all train indices if available
    if train_hashes is not None:
        h_to_split = {}
        for c in range(1000):
            ix = np.flatnonzero(y_np == c)
            # Group class indices by content hash
            groups = {}
            for i in ix:
                groups.setdefault(train_hashes[i], []).append(int(i))
            g_keys = list(groups.keys())
            rng.shuffle(g_keys)
            # Assign ~80% fit, ~20% cal respecting prior cross-class hash assignments
            n_fit_target = int(round(0.80 * len(ix)))
            c_fit, c_cal = [], []
            for hk in g_keys:
                if hk in h_to_split:
                    (c_fit if h_to_split[hk] == 0 else c_cal).extend(groups[hk])
                else:
                    if len(c_fit) < n_fit_target:
                        h_to_split[hk] = 0
                        c_fit.extend(groups[hk])
                    else:
                        h_to_split[hk] = 1
                        c_cal.extend(groups[hk])
            fi_list.extend(c_fit)
            ci_list.extend(c_cal)
        fi, ci = np.array(fi_list, dtype=np.int64), np.array(ci_list, dtype=np.int64)
        # Assert ZERO content hash overlap between fit and cal.
        h_fit = set(train_hashes[i] for i in fi)
        h_cal = set(train_hashes[i] for i in ci)
        assert not (h_fit & h_cal), "Content hash leakage across fit/cal!"
        return fi, ci
    else:
        for c in range(1000):
            ix = np.flatnonzero(y_np == c)
            rng.shuffle(ix)
            fi_list.append(ix[:80])
            ci_list.append(ix[80:])
        return np.concatenate(fi_list), np.concatenate(ci_list)


@torch.no_grad()
def eval_arch_continuum(arch: str):
    t0 = now()
    base_d = CACHE / arch
    raw_tr = [torch.from_numpy(np.load(base_d / "train" / f"{l}.npy")).cuda().float() for l in range(3)]
    y_tr_np = np.load(base_d / "train/y.npy")
    y_tr = torch.from_numpy(y_tr_np).cuda().long()
    raw_val = [torch.from_numpy(np.load(base_d / "val" / f"{l}.npy")).cuda().float() for l in range(3)]
    oods = {s: [torch.from_numpy(np.load(base_d / s / f"{l}.npy")).cuda().float() for l in range(3)] for s in SETS}
    hd = torch.load(base_d / "head.pt", map_location="cpu", weights_only=True)
    W, b = hd["W"].cuda().float(), hd["b"].cuda().float()

    uniq_masks, _ = get_unique_eval_masks(base_d)
    train_hashes = train_digests(base_d)

    dims = [x.size(1) for x in raw_tr]
    results_per_seed = {}
    meta_seeds = {}
    scores_40_save = {}

    for seed in SEEDS:
        fi_np, ci_np = hash_grouped_80_20_split(y_tr_np, seed, train_hashes)
        fi = torch.from_numpy(fi_np).cuda()
        ci = torch.from_numpy(ci_np).cuda()
        yf, yc = y_tr[fi], y_tr[ci]
        xf_raw = [x[fi] for x in raw_tr]
        xc_raw = [x[ci] for x in raw_tr]

        # W1 prototype accuracy weights (strictly InD fit/cal; compute all accs BEFORE dividing!)
        accs = []
        for l in range(3):
            uf, uc = F.normalize(xf_raw[l], dim=1), F.normalize(xc_raw[l], dim=1)
            pr_sum = torch.zeros((1000, dims[l]), device="cuda", dtype=torch.float32)
            pr_cnt = torch.zeros(1000, device="cuda", dtype=torch.float32)
            pr_sum.index_add_(0, yf, uf)
            pr_cnt.index_add_(0, yf, torch.ones(len(yf), device="cuda"))
            pr = F.normalize(pr_sum / pr_cnt[:, None], dim=1)
            accs.append(float(((uc @ pr.T).argmax(1) == yc).float().mean().item()))
        assert accs[-1] > 0.0
        w1 = [(a / accs[-1]) ** 2 for a in accs]

        # Radial log-norm stats strictly on fit split
        r_mus = [float(xf_raw[l].norm(dim=1).clamp_min(1e-6).log().mean().item()) for l in range(3)]
        r_sds = [float(xf_raw[l].norm(dim=1).clamp_min(1e-6).log().std().clamp_min(1e-6).item()) for l in range(3)]

        # RAS score (on same 80% fit split & 20% cal moments!)
        z_sort = xf_raw[2].sort(1).values.mean(0)
        def ras_fn(z):
            out = torch.empty(len(z), device=z.device, dtype=torch.float32)
            for i in range(0, len(z), 1024):
                h = z[i:i + 1024].float()
                out[i:i + 1024] = F.linear(torch.empty_like(h).scatter_(1, h.sort(1).indices, z_sort.expand_as(h)), W, b).logsumexp(1)
            return out
        rc = ras_fn(xc_raw[2])
        rmu, rsd = float(rc.mean()), float(rc.std().clamp_min(1e-8))
        ras_v = znorm(ras_fn(raw_val[2]), rmu, rsd)
        ras_o = {s: znorm(ras_fn(oods[s][2]), rmu, rsd) for s in SETS}

        cand = {"RAS": (ras_v, ras_o)}
        rhos_log = {}

        # Pre-sample matched deterministic ORFF base matrices ONCE per seed & reuse across sph / radtanh / raw / beta.
        W0_4k = [sample_base_freq(dims[l], 4096, seed + 100 * l, orthogonal=True) for l in range(3)]
        W0_joint = [W0_4k[l][0] for l in range(3)]
        b_joint = sample_base_freq(dims[2], 4096, seed + 999, orthogonal=False)[1]

        # 3 geometries + beta sensitivity (ALL 5 seeds so zero NaN SDs!)
        geom_grid = [("sph", 0.0), ("beta10", 0.10), ("radtanh", 0.25), ("beta40", 0.40), ("raw", -1.0)]
        for gname, beta in geom_grid:
            def tf(xs):
                if beta < 0:
                    return [x.float() for x in xs]
                return [apply_radtanh(xs[l], r_mus[l], r_sds[l], beta) for l in range(3)]
            xf, xc, xv = tf(xf_raw), tf(xc_raw), tf(raw_val)
            xo = {s: tf(oods[s]) for s in SETS}

            # Linear Mahalanobis baselines for sph, radtanh, raw (ALL 5 seeds!)
            if gname in ("sph", "radtanh", "raw"):
                st_m = [fit_maha(xf[l], yf, xc[l], yc) for l in range(3)]
                vm = [znorm(score_maha(xv[l], st_m[l]["A"], st_m[l]["m"]), st_m[l]["mu"], st_m[l]["sd"]) for l in range(3)]
                om = {s: [znorm(score_maha(xo[s][l], st_m[l]["A"], st_m[l]["m"]), st_m[l]["mu"], st_m[l]["sd"]) for l in range(3)] for s in SETS}
                cm = [znorm(score_maha(xc[l], st_m[l]["A"], st_m[l]["m"]), st_m[l]["mu"], st_m[l]["sd"]) for l in range(3)]
                cand[f"{gname}_Single_Maha"] = (vm[2], {s: om[s][2] for s in SETS})
                cand[f"{gname}_W1_Maha"] = (
                    sum(w * v for w, v in zip(w1, vm)) / sum(w1),
                    {s: sum(w * o for w, o in zip(w1, om[s])) / sum(w1) for s in SETS},
                )

            # Per-Layer HierORFF (using matched seeded W0_4k!)
            st_o = [fit_orff_from_base(xf[l], yf, xc[l], yc, W0_4k[l][0], W0_4k[l][1], seed=seed + 10 * l) for l in range(3)]
            vo = [znorm(score_orff(xv[l], st_o[l]), st_o[l]["mu"], st_o[l]["sd"]) for l in range(3)]
            oo = {s: [znorm(score_orff(xo[s][l], st_o[l]), st_o[l]["mu"], st_o[l]["sd"]) for l in range(3)] for s in SETS}
            co = [znorm(score_orff(xc[l], st_o[l]), st_o[l]["mu"], st_o[l]["sd"]) for l in range(3)]

            # Re-standardize the fused HierORFF score strictly on InD cal split before +RAS.
            c_pl_raw = sum(w * c_i for w, c_i in zip(w1, co)) / sum(w1)
            pl_mu, pl_sd = float(c_pl_raw.mean()), float(c_pl_raw.std().clamp_min(1e-8))
            v_pl = znorm(sum(w * v for w, v in zip(w1, vo)) / sum(w1), pl_mu, pl_sd)
            o_pl = {s: znorm(sum(w * o for w, o in zip(w1, oo[s])) / sum(w1), pl_mu, pl_sd) for s in SETS}

            cand[f"{gname}_PerLayer_ORFF"] = (v_pl, o_pl)

            if gname in ("sph", "radtanh", "raw"):
                # Joint Tensor-Product ML-ORFF
                st_j = fit_ml_orff_joint(xf, yf, xc, yc, w1, W0_joint, b_joint, seed=seed)
                v_j = znorm(score_ml_orff_joint(xv, st_j), st_j["mu"], st_j["sd"])
                o_j = {s: znorm(score_ml_orff_joint(xo[s], st_j), st_j["mu"], st_j["sd"]) for s in SETS}
                rhos_log[gname] = dict(
                    perlayer=[s["rho"] for s in st_o], joint=st_j["rho"],
                    int_pl=[s["interior"] for s in st_o], int_j=st_j["interior"],
                    nll_pl=[s["nll_curve"] for s in st_o] if seed == 40 else None,
                    nll_j=st_j["nll_curve"] if seed == 40 else None,
                )
                cand[f"{gname}_Single_ORFF"] = (vo[2], {s: oo[s][2] for s in SETS})
                cand[f"{gname}_Joint_ORFF"] = (v_j, o_j)
                cand[f"{gname}_Single_ORFF+RAS"] = (vo[2] + ras_v, {s: oo[s][2] + ras_o[s] for s in SETS})
                cand[f"{gname}_PerLayer_ORFF+RAS"] = (v_pl + ras_v, {s: o_pl[s] + ras_o[s] for s in SETS})
                cand[f"{gname}_Joint_ORFF+RAS"] = (v_j + ras_v, {s: o_j[s] + ras_o[s] for s in SETS})

            if gname == "radtanh":
                cand["radtanh_L1_ORFF"] = (vo[0], {s: oo[s][0] for s in SETS})
                cand["radtanh_L2_ORFF"] = (vo[1], {s: oo[s][1] for s in SETS})
                if seed == 40:
                    # Per-dataset SNR ratios (delta_l / delta_L) and per-dataset correlations rho(l, L) for Proposition 1.
                    def _corr(a, b):
                        a, b = a - a.mean(), b - b.mean()
                        return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-8))
                    per_ds_prop1 = {}
                    for s in SETS:
                        # Standardized mean shift (delta_l = mean_val - mean_ood) / pooled_sd
                        snrs = []
                        for l in range(3):
                            sd_p = float(torch.sqrt(0.5 * (vo[l].var() + oo[s][l].var())).clamp_min(1e-6))
                            snrs.append(float((vo[l].mean() - oo[s][l].mean()) / sd_p))
                        per_ds_prop1[s] = dict(
                            snr=snrs,
                            q13=snrs[0] / max(snrs[2], 1e-6),
                            q23=snrs[1] / max(snrs[2], 1e-6),
                            rho13=_corr(oo[s][0], oo[s][2]),
                            rho23=_corr(oo[s][1], oo[s][2]),
                        )
                    rhos_log["prop1_per_ds"] = per_ds_prop1
                    rhos_log["layer_corr_val"] = [_corr(vo[0], vo[2]), _corr(vo[1], vo[2]), _corr(vo[0], vo[1])]
                    rhos_log["layer_corr_ood"] = [
                        float(np.mean([per_ds_prop1[s]["rho13"] for s in SETS])),
                        float(np.mean([per_ds_prop1[s]["rho23"] for s in SETS])),
                        _corr(vo[0], vo[1]),
                    ]
                    # Full operator scoring latency (Radial-Tanh + ORFF + Maha + Standardization + Fusion!)
                    x1 = [raw_val[l][:1] for l in range(3)]
                    x5 = [raw_val[l][:512] for l in range(3)]
                    def full_op_score(xs_in):
                        zt = [apply_radtanh(xs_in[l], r_mus[l], r_sds[l], 0.25) for l in range(3)]
                        ds = [znorm(score_orff(zt[l], st_o[l]), st_o[l]["mu"], st_o[l]["sd"]) for l in range(3)]
                        return znorm(sum(w * d for w, d in zip(w1, ds)) / sum(w1), pl_mu, pl_sd)
                    for _ in range(5):
                        _ = full_op_score(x1)
                    t1 = now()
                    for _ in range(100):
                        _ = full_op_score(x1)
                    b1_ms = (now() - t1) * 1000.0 / 100.0
                    t5 = now()
                    for _ in range(30):
                        _ = full_op_score(x5)
                    b512_ms = (now() - t5) * 1000.0 / (30.0 * 512.0)
                    rhos_log["latency_b1_ms"] = b1_ms
                    rhos_log["latency_b512_ms_per_img"] = b512_ms

                # Dimension D & ORFF vs i.i.d. RFF variance ablation (ALL 5 seeds, deterministic!)
                for D_sub in (512, 1024, 2048):
                    for is_orth, tag in ((True, "ORFF"), (False, "RFF")):
                        W0_d = [sample_base_freq(dims[l], D_sub, seed + 100 * l, orthogonal=is_orth) for l in range(3)]
                        st_d = [fit_orff_from_base(xf[l], yf, xc[l], yc, W0_d[l][0], W0_d[l][1], seed=seed + 10 * l) for l in range(3)]
                        vd = [znorm(score_orff(xv[l], st_d[l]), st_d[l]["mu"], st_d[l]["sd"]) for l in range(3)]
                        od = {s: [znorm(score_orff(xo[s][l], st_d[l]), st_d[l]["mu"], st_d[l]["sd"]) for l in range(3)] for s in SETS}
                        cand[f"dim{D_sub}_{tag}"] = (
                            sum(w * v for w, v in zip(w1, vd)) / sum(w1),
                            {s: sum(w * o for w, o in zip(w1, od[s])) / sum(w1) for s in SETS},
                        )
                # i.i.d. RFF at full D=4096
                W0_r4 = [sample_base_freq(dims[l], 4096, seed + 100 * l, orthogonal=False) for l in range(3)]
                st_r4 = [fit_orff_from_base(xf[l], yf, xc[l], yc, W0_r4[l][0], W0_r4[l][1], seed=seed + 10 * l) for l in range(3)]
                vr4 = [znorm(score_orff(xv[l], st_r4[l]), st_r4[l]["mu"], st_r4[l]["sd"]) for l in range(3)]
                or4 = {s: [znorm(score_orff(xo[s][l], st_r4[l]), st_r4[l]["mu"], st_r4[l]["sd"]) for l in range(3)] for s in SETS}
                cand["dim4096_RFF"] = (
                    sum(w * v for w, v in zip(w1, vr4)) / sum(w1),
                    {s: sum(w * o for w, o in zip(w1, or4[s])) / sum(w1) for s in SETS},
                )

            del xf, xc, xv, xo, st_o
            torch.cuda.empty_cache()

        if seed == 40:
            # Save per-image seed-40 scores AFTER all geometries (sph, radtanh, raw) have run.
            for k_sv in ("RAS", "radtanh_Single_Maha", "radtanh_W1_Maha", "radtanh_Single_ORFF",
                         "radtanh_PerLayer_ORFF", "radtanh_Joint_ORFF", "radtanh_PerLayer_ORFF+RAS",
                         "radtanh_Single_ORFF+RAS", "raw_PerLayer_ORFF", "sph_PerLayer_ORFF"):
                vv, oo_m = cand[k_sv]
                scores_40_save[k_sv] = torch.cat([vv] + [oo_m[s] for s in SETS]).float().cpu().numpy()

        for k, (vv, oo) in cand.items():
            results_per_seed.setdefault(k, []).append(summarize(vv, oo, uniq_masks))
        meta_seeds[str(seed)] = dict(accs=accs, w1=w1, rhos=rhos_log, n_fit=int(len(fi_np)), n_cal=int(len(ci_np)))
        print(f"  [{arch}] seed {seed} done | accs={[round(a*100,1) for a in accs]} w1={[round(w,3) for w in w1]}", flush=True)

    # Aggregate 5-seed summary
    agg = {}
    print(f"\n================ {arch.upper()} CONTINUUM SUMMARY (5-SEED MEAN +/- SD, 80/20 HASH-GROUPED) ================", flush=True)
    for k, lst in results_per_seed.items():
        m7 = [r["m7"] for r in lst]
        fp = [r["fpr"] for r in lst]
        m6 = [r["m6"] for r in lst]
        fa = [r["far"] for r in lst]
        ne = [r["near"] for r in lst]
        u7 = [r.get("unique_m7", r["m7"]) for r in lst]
        sd_ddof = 1 if len(m7) > 1 else 0
        agg[k] = dict(
            m7_mean=float(np.mean(m7)), m7_sd=float(np.std(m7, ddof=sd_ddof)),
            fpr_mean=float(np.mean(fp)), fpr_sd=float(np.std(fp, ddof=sd_ddof)),
            m6_mean=float(np.mean(m6)), m6_sd=float(np.std(m6, ddof=sd_ddof)),
            far_mean=float(np.mean(fa)), near_mean=float(np.mean(ne)),
            unique_m7_mean=float(np.mean(u7)),
            seeds=lst,
        )
        print(f"{k:26s} | M7={np.mean(m7):6.2f}+/-{np.std(m7,ddof=sd_ddof):.2f} (uniq={np.mean(u7):6.2f}) FPR={np.mean(fp):5.2f} | Far={np.mean(fa):6.2f} Near={np.mean(ne):6.2f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / f"{arch}-v7.gz", "wt", encoding="utf-8") as f:
        json.dump(dict(arch=arch, dims=dims, agg=agg, meta=meta_seeds, seconds=now() - t0), f)
    np.savez_compressed(OUT / f"{arch}-v7-scores.npz", **scores_40_save)
    print(f"SAVED {OUT / f'{arch}-v7.gz'} + scores ({now()-t0:.1f}s)", flush=True)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    ap = argparse.ArgumentParser()
    ap.add_argument("arches", nargs="+", choices=["rn", "conv", "swin", "deit3", "timm", "swag"])
    args = ap.parse_args()
    for a in args.arches:
        extract_arch_shm(a, workers=16)
        eval_arch_continuum(a)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
