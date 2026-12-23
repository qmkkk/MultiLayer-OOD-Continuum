# When Does Multi-Layer Feature Fusion Help Out-of-Distribution Detection? Gaussian Fusion Theory, Receptive-Field Continuum Analysis, and Cross-Layer Precision Operators

This repository studies when intermediate features improve a final-layer OOD detector. It compares three depth readouts across seven frozen backbones, from local convolutions through windowed attention to global transformers. Higher scores indicate in-distribution (InD) inputs.

## Quickstart

Use Python 3.10 or newer. The synthetic checks run on CPU without images or pretrained weights.

```bash
python -m pip install -r requirements.txt
python src/check_math.py
python -m pytest -q tests/test_theory_smoke.py
```

## Theory

**Theorem 1 · Gaussian fusion.** For independent Gaussian score vectors, let $\Delta=\mu_I-\mu_O$ and $V=\Sigma_I+\Sigma_O$. The exact AUROC is

$$
\Phi\left(\frac{w^\top\Delta}{\sqrt{w^\top Vw}}\right).
$$

With positive reference signal and positive weights, let $q$ be the auxiliary-to-reference ratio of standardized mean gaps, $t$ the ratio of weights times their respective pooled standard deviations, and $\rho_{\rm pool}$ the correlation from $V$. Strict gain requires and is implied by both $1+tq>0$ and $q>\rho_{\rm pool}+t(1-q^2)/2$. OOD moments enter this diagnostic only after fitting.

**Theorem 2 · Common-class Schur factorization.** For one class and one ridge $\tau$, the joint squared Mahalanobis distance under $\Sigma+\tau I$ equals $D_3^2+D_{2\mid3}^2+D_{1\mid23}^2$. Under the original covariance, $\operatorname{Cov}(r_{2\mid3},r_3)=+\tau B_{2\mid3}$. The analytical Gaussian null $\rho_{\rm null}(\tau)$ accounts for this dependence. A 20,000-draw Monte Carlo check accompanies the seed-40 diagnostics. The identity precedes score standardization and reweighting.

**Theorem 3 · InD-only non-identifiability.** Keep the InD law fixed at $N(0,I_2)$ and use two OOD laws with identity covariance and means $(-2,-1)$ and $(2,-1)$. The final score $S_2$ has the same AUROC in both cases. Adding $S_1$ improves one AUROC and lowers the other. InD observations alone cannot determine the sign of the gain.

## Controlled comparisons

| Family | Comparison |
| --- | --- |
| Additive-W1, Additive-SqrtW1, Additive-Equal | Sum standardized marginal scores. For prototype accuracy $a_\ell$ on InD calibration data, the weights are $(a_\ell/a_3)^2$, $a_\ell/a_3$, or 1. |
| Schur-W1, Schur-SqrtW1, Schur-Equal | Fuse standardized conditional blocks at the final block's class. A shared-assignment control evaluates additive scores at that same class. |
| PF-ORFF | Compare final, per-layer and joint phase-free cosine/sine features with 1,024 orthogonal frequencies and bandwidth multiplier 0.05. |
| RAS coupling | Match final activation ranks to the mean sorted fit activations. Add the standardized log-sum-exp score to a calibration-standardized detector. |
| External baselines | Energy, MaxLogit, ReAct, ViM, cosine k-NN, KPCA-RFF and adapted three-layer X-Maha\*. |

The continuum evaluation covers raw and unit-normalized features. Seeds 40–44 target class-stratified 80/20 fit/calibration splits with identical content hashes kept together. M7 averages AUROC over seven OOD datasets. The scripts also report FPR at 95% InD recall. Seed 40 uses 10,000 paired Poisson bootstrap replicates with a common weight per duplicate cluster and a 2,048-bin approximation to weighted AUROC.

## Run the image experiments

Use a CUDA build of PyTorch with BF16 support. Supply your own ImageNet-1K subset, validation images, OOD images and model weights. Set `MLOOD_DATA_DIR` to the input directory (default `./data`). Create one UTF-8, headerless TSV per split there.

- `train.tsv` contains 100 images per class, with zero-based ImageNet labels. Use the same ordered 100,000 examples across architectures.
- `val.tsv` contains the 50,000 ImageNet validation images.
- The OOD splits are `inaturalist.tsv`, `sun.tsv`, `places.tsv`, `texture.tsv`, `ssb_hard.tsv`, `ninco.tsv` and `openimage_o.tsv`. Use label `-1`.

Each row contains an integer label and an image path relative to the input directory, separated by a tab. An optional third column specifies inclusion in `full-unique` (1 or 0). For example, a validation row could read

```text
42	images/val/example.JPEG	1
```

Without flags, the loader keeps the first occurrence of each SHA-256 image digest per evaluation split. Bootstrap clusters span all evaluation splits. Exact replication requires matching image bytes, row order, inclusion masks and checkpoints.

| CLI key | Backbone | Checkpoint source |
| --- | --- | --- |
| `rn` | ResNet-50 | `weights/rn.pth` |
| `conv` | ConvNeXt-B | `weights/convnext_base-6075fbad.pth` |
| `swin` | Swin-B | torchvision ImageNet-1K V1 |
| `deit3` | DeiT-III-B/16 | timm `deit3_base_patch16_224.fb_in1k` |
| `timm` | ViT-B/16, 224 px | `weights/timm.safetensors` for `vit_base_patch16_224.augreg2_in21k_ft_in1k` |
| `swag` | SWAG ViT-B/16, 384 px | `weights/swag.pth` |
| `vitl16` | ViT-L/16 confirmation backbone | torchvision ImageNet-1K V1 |

Local checkpoints are state dictionaries under the input directory. Library-managed checkpoints may download on first use. Run one backbone at a time from the repository root.

```bash
python src/v8_continuum_final.py rn
python src/v8_ext_baselines.py rn
python src/v7_multivit_gate.py rn
```

The two v8 scripts support all seven keys. The v7 ablations and probes support the first six. Results go to `v8_final/`, `v8_ext/` and `v7_continuum/` under `MLOOD_OUTPUT_DIR` (default `./outputs`). Features are cached by architecture and split. Use a fresh output directory after changing a checkpoint or replacing images in place.

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/v8_continuum_final.py` | Main evaluation, Gaussian diagnostics, exact Schur factors, PF-ORFF and bootstrap |
| `src/v8_ext_baselines.py` | External detectors, shared assignment and finite-ridge null |
| `src/v7_multivit_gate.py` | Extraction, splits, radial-tanh compression and block-QR ORFF versus i.i.d. RFF at dimensions 512–4,096 |
| `src/probe_schur.py`, `src/probe_smooth_orff.py` | Exploratory block-specific regularization and bandwidth sweeps |
| `src/v3_schur.py`, `src/v3_metrics.py` | Earlier conditional precision, placement and paired comparison helpers |
| `src/check_math.py`, `tests/test_theory_smoke.py` | Synthetic checks and Python compilation |

## License

[MIT License](LICENSE) · Copyright (c) 2026 The Authors
