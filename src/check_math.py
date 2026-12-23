"""Small CPU-only checks on generated data. No input files."""
import numpy as np
import torch
from torch.nn.functional import normalize
from sklearn.metrics import roc_auc_score

from v3_metrics import placement
from v7_multivit_gate import sample_base_freq
from v8_continuum_final import gaussian_auroc, strict_gain
from v8_ext_baselines import finite_tau_null


def opposite_shifts():
    """AUROCs for a common isotropic InD law and two equally dispersed alternatives.

    InD mean is zero. Both alternatives lower the final score by one unit,
    but the auxiliary mean moves in opposite directions. Larger scores favor InD.
    """
    pool = 2 * torch.eye(2, dtype=torch.double)
    final = torch.tensor([0., 1.], dtype=torch.double)
    fused = torch.ones_like(final)
    plus = torch.tensor([2., 1.], dtype=torch.double)
    minus = torch.tensor([-2., 1.], dtype=torch.double)
    return (gaussian_auroc(plus, pool, fused), gaussian_auroc(plus, pool, final),
            gaussian_auroc(minus, pool, fused), gaussian_auroc(minus, pool, final))


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    a = np.array([3, 5, 8, 2, 2])
    b = np.array([1, 2, 2, 1, 7])
    assert abs(placement(a,b).mean() - roc_auc_score([1]*5+[0]*5, np.r_[a,b])) < 1e-10

    w, _ = sample_base_freq(16, 32, 40, device="cpu")
    for block in w.split(16, dim=1):
        unit = normalize(block, dim=0)
        torch.testing.assert_close(unit.T @ unit, torch.eye(16), atol=1e-6, rtol=1e-5)

    eye = torch.eye(2, dtype=torch.double)
    null = finite_tau_null(eye, 0.5 * eye, eye, 0.25)
    assert null["sign_error"] < 1e-12 and 0 < null["rho"] < 1
    plus, ref, minus, other_ref = opposite_shifts()
    assert ref == other_ref and plus > ref > minus
    assert strict_gain(2, 0, 1) and not strict_gain(-2, 0, 1)
    print(f"OK | ties, ORFF, finite-ridge null | AUROC (%) {plus:.3f} > {ref:.3f} > {minus:.3f}")


if __name__ == "__main__":
    main()
