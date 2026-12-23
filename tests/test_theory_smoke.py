"""CPU-only checks of the released estimators on deterministic synthetic data."""
import json
import py_compile
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import v7_multivit_gate as v7
import v8_continuum_final as v8
from check_math import opposite_shifts
from v8_ext_baselines import finite_tau_null


def test_gaussian_auroc():
    delta = torch.tensor([0.4, -0.1, 1.2], dtype=torch.double)
    w = torch.tensor([0.8, 0.2, 1.0], dtype=torch.double)
    A = torch.tensor([[1., 0., 0.], [.4, .8, 0.], [.1, -.3, .9]], dtype=torch.double)
    B = torch.diag(torch.tensor([.5, 1., .8], dtype=torch.double))
    pool = A @ A.T + B @ B.T
    sd = np.hypot(np.linalg.norm(w @ A), np.linalg.norm(w @ B))
    expected = ndtr(float(w @ delta) / sd)
    assert abs(v8.gaussian_auroc(delta, pool, w) / 100 - expected) < 1e-13
    rng = np.random.default_rng(17)
    scores = [(rng.normal(size=(30000, 3)) @ M.numpy().T + mu) @ w.numpy()
              for M, mu in ((A, delta.numpy()), (B, 0.))]
    observed = roc_auc_score(np.repeat([1, 0], 30000), np.concatenate(scores))
    assert abs(observed - expected) < .01


def test_strict_gain_boundary():
    # Unequal pooled scales make t different from the raw auxiliary weight.
    for t in (.25, 1., 2.):
        w = torch.tensor([t / 2, 1.], dtype=torch.double)
        for q in (-4., -1., -.2, 0., .5, 1., 2.):
            delta = torch.tensor([2 * q, 1.], dtype=torch.double)
            for rho in (-.75, 0., .5, .875):
                pool = torch.tensor([[4., 2*rho], [2*rho, 1.]], dtype=torch.double)
                diff = v8.gaussian_auroc(delta, pool, w) - 100 * ndtr(1.)
                expected = 1 + t*q > 0 and q > rho + .5*t*(1 - q*q)
                assert v8.strict_gain(q, rho, t) == expected == (diff > 1e-12)
    assert not v8.strict_gain(-4, 0, 1)  # Squaring alone would give a false gain.
    assert not v8.strict_gain(0, -.5, 1)  # Equality is not strict.
    assert v8.strict_gain(0, -.5 - 1e-8, 1)
    assert not v8.strict_gain(0, -.5 + 1e-8, 1)


def test_common_class_schur():
    g = torch.Generator().manual_seed(7)
    dims = (2, 3, 4)
    d = sum(dims)
    labels = torch.arange(1000).repeat_interleave(3)
    x = torch.randn(len(labels), d, generator=g, dtype=torch.double)
    x[:, :3] += .7 * x[:, -3:]
    cal = torch.randn(32, d, generator=g, dtype=torch.double)
    classes = torch.arange(32) * 17
    blocks = cal.split(dims, dim=1)
    st = v8.fit_exact_schur(x.split(dims, dim=1), labels, blocks, classes,
                            score_dtype=torch.double)
    means = x.reshape(1000, 3, d).mean(1)
    r = x - means[labels]
    cov = r.T @ r / len(r) + st["tau"] * torch.eye(d, dtype=torch.double)
    errors = [st["max_id_err"]]
    for override in (classes, None):
        s3, s2, s1, chosen = v8.score_exact_schur(blocks, st, override, bs=7)
        if override is not None:
            assert torch.equal(chosen, override)
        residual = cal - means[chosen]
        joint = (residual * torch.linalg.solve(cov, residual.T).T).sum(1)
        errors.append(float((joint + s3 + s2 + s1).abs().max()))
    print(f"Maximum FP64 Schur error {max(errors):.3e}")
    assert max(errors) < 1e-10


def test_finite_tau_null():
    # Independently express both quadratics in the original coordinates.
    rng = np.random.default_rng(40)
    L = rng.normal(size=(5, 5))
    cov = L @ L.T + np.eye(5)
    s = torch.from_numpy(cov)
    for tau in (0., .3, 2.):
        result = finite_tau_null(s[:2, :2], s[:2, 2:], s[2:, 2:], tau)
        reg = cov + tau * np.eye(5)
        B = cov[:2, 2:] @ np.linalg.inv(reg[2:, 2:])
        np.testing.assert_allclose(result["cross"], tau * B, atol=1e-12, rtol=0)
        assert result["sign_error"] < 1e-12
        R = np.column_stack((np.eye(2), -B))
        F = np.eye(5)[2:]
        U = R.T @ np.linalg.inv(R @ reg @ R.T) @ R
        V = F.T @ np.linalg.inv(F @ reg @ F.T) @ F
        M, N = U @ cov, V @ cov
        rho = np.trace(M @ N) / np.sqrt(np.trace(M @ M) * np.trace(N @ N))
        assert abs(result["rho"] - rho) < 1e-12
        if tau:
            assert rho > 0
    x = rng.multivariate_normal(np.zeros(5), cov, size=60000)
    a, b = [(x @ mat * x).sum(1) for mat in (U, V)]
    assert abs(np.corrcoef(a, b)[0, 1] - rho) < .015


def test_ind_only_nonidentifiability():
    plus, ref_plus, minus, ref_minus = opposite_shifts()
    np.testing.assert_allclose([plus, ref_plus, minus, ref_minus],
                               100 * ndtr([1.5, 1 / np.sqrt(2), -.5, 1 / np.sqrt(2)]))
    assert plus > ref_plus == ref_minus > minus


def test_grouping_and_masks():
    labels = np.repeat([0, 1], 100)
    hashes = list(range(200))
    hashes[100] = hashes[1] = hashes[0]
    fit, cal = v7.hash_grouped_80_20_split(labels, 40, hashes)
    assert sorted(np.r_[fit, cal]) == list(range(200))
    assert set(np.take(hashes, fit)).isdisjoint(np.take(hashes, cal))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for split in ["val"] + v7.SETS:
            folder = Path(tmp) / split
            folder.mkdir()
            (folder / "hashes.json").write_text(json.dumps([split, split, "common"]))
            (folder / "keep.json").write_text(json.dumps([True, False, True]))
        masks, clusters = v7.get_unique_eval_masks(Path(tmp))
        assert clusters[0] == clusters[1] and clusters[2] == clusters[-1]
        assert masks["full-unique"][v7.SETS[0]].tolist() == [3, 5]


def test_manifest_loader(monkeypatch):
    from PIL import Image

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        data = Path(tmp)
        monkeypatch.setattr(v7, "DATA", data)
        Image.new("RGB", (4, 4), color="red").save(data / "sample.png")
        manifest = data / "val.tsv"
        manifest.write_text("7\tsample.png\n7\tsample.png\n", encoding="utf-8")
        ds = v7.AlignedStream("val", v7.tv.transforms.PILToTensor())
        image, label, index, digest = ds[0]
        assert image.shape == (3, 4, 4) and (label, index) == (7, 0)
        hashes = [digest, ds[1][-1]]
        assert ds.unique_mask(hashes) == [True, False]
        manifest.write_text("7\tsample.png\t0\n7\tsample.png\t1\n", encoding="utf-8")
        assert v7.AlignedStream("val", ds.tf).unique_mask(hashes) == [False, True]


def test_compile_all():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for i, path in enumerate(ROOT.rglob("*.py")):
            if any(part in {".git", ".venv", "venv"} for part in path.relative_to(ROOT).parts):
                continue
            py_compile.compile(str(path), cfile=str(Path(tmp) / f"{i}.pyc"), doraise=True)
