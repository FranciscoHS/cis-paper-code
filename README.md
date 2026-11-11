# Compressed computation under L⁴ loss: code & data

Anonymous companion repository for the paper *Compressed Computation under L⁴
Loss is likely Computation in Superposition*. It contains the code, trained
checkpoints, and cached experiment data needed to reproduce every figure and
number in the paper.

## Paper figures → scripts

| Paper | Figure | How to produce |
|---|---|---|
| Fig 1 | `architecture.png` | hand-drawn schematic (no script) |
| Fig 2 | `per_feature_violin.png` | `python plot_perfeature_violin.py` |
| Fig 3 | `encoder_value_hist.png` | `python plot_encoder_hist.py --mode valuedots --weights weights/codeword_100f_50n_L4_100000steps.pt --out figures/encoder_value_hist.png` |
| Fig 4 | `encoder_code_hist.png` | `python plot_encoder_hist.py --mode kdist --axis both --weights weights/codeword_100f_50n_L4_100000steps.pt --out figures/encoder_code_hist.png` |
| Fig 5 | `swap.png` | schematic (no script); the 100% swap statistic comes from `swap_test.py` |
| Fig 6 | `mechanism.png` | hand-drawn schematic (no script) |
| Fig 7 | `synthetic_codes.png` | `python plot_K_sweep.py --noswap-data data/sweep_K_codes_noswap.json --out figures/synthetic_codes.png` |
| Fig 8 | `sweep_count.png` | `python plot_sweep_count.py --ref data/linear_ref.json --surrogate data/affine_surrogate.npz` |
| App. (attenuation) | `io_response.png` | `python plot_io_response.py` |
| App. (interference) | `interference.png` | `python interference_curve.py` |

The embedded-model appendix figures (`*_embedded.png`) are produced by the same
plot scripts pointed at the embedded weights
(`weights/embedded_100f_50n_d1000_L4_100000steps.pt`) and the `*_embedded`
data files, with a matching `--out`.

## Numbers in the paper

- **Per-feature CV / loss spread, swap rate, decoder–pinv cosine, on/off-code
  values** — `recompute_mechanism_numbers.py` and `feedback_experiments.py`.
- **Impact table (§5)** — the rows come from `feedback_experiments.py`
  (baselines, free-per-entry, trained-decoder), `sweep_K_codes.py` (designed
  codes, with and without edge swaps), and `train_tied_pinv.py` (decoder tied
  to a pseudoinverse during training).
- **Swap test (§4)** — `python swap_test.py weights/codeword_100f_50n_L4_100000steps.pt`.
- **Threshold robustness (§4.3)** — `ansatz_threshold_sweep.py`: refit the
  3-scalar ansatz with the on-code threshold varied from 0.02 to 0.2 over the
  10 headline seeds → `data/ansatz_threshold_sweep.json`
  (log: `logs/ansatz_threshold_sweep.log`).
- **Computed-features count (§4.4)** — `plot_sweep_count.py` implements the
  thresholded-count criterion over the `(p, N)` sweep
  (`data/sweep_sparsity_ratio.npz`, produced by `sweep_sparsity_ratio.py`).
  The zero-computation reference is the strongest of three terms: the best
  constant predictor (closed form in the script), the best width-realizable
  (rank-⌊N/2⌋, bias-free) linear map, fit per cell by `fit_linear_ref.py` →
  `data/linear_ref.json`, and the affine part of each trained network's own
  input–output function, computed per seed by `compute_affine_surrogate.py`
  → `data/affine_surrogate.npz`.
- **Dense-regime affine emulation (App.)** — `fit_affine_ref.py` fits the
  general rank-min(N,F)+offset affine family per cell
  (`data/affine_ref.json`, MSE variant `data/affine_ref_mse.json`,
  rank/offset ablations `data/affine_variants.json`); it backs the appendix
  claims that dense networks emulate affine maps and that this family is
  stronger than anything width-realizable in the mid-sparsity band.
- **Squared-error re-scoring (App.)** — `mse_ref_check.py` plus the MSE
  outputs of the scripts above.

## Experiments / training

- `train_from_scratch.py` — train a single F=100, N=50, p=0.02 model for 100k
  steps (`--loss-exp 2` or `4`).
- `run_seed_experiments.py` — train multiple seeds for each loss exponent in
  `{1, 2, 2.5, 3, 4, 6, 8}` (vectorized over seeds), dump per-feature MSE to
  `data/seed_experiments.npz`. GPU recommended.
- `train_with_embedding.py` — Braun et al.'s embedded variant (fixed random
  `W_E` into ℝ¹⁰⁰⁰); verifies the CiS solution survives the embedding.
- `train_tied_pinv.py` — train with `W_out` tied to a scaled pseudoinverse of
  `W_in`, recomputed each step (isolates how much the freely-trained decoder
  buys over an exact pseudoinverse). → impact-table row.
- `train_dim.py` — does CiS survive other `(F, N, d_embed)` regimes? Tests a
  tight `d=50` bottleneck and a scaled-up `F=1000, d=500, N=500` config
  (Appendix: Other model sizes).
- `sweep_K_codes.py` — fit the 3-parameter ansatz to synthetic biregular/random
  codes across codeword length `K`; `--swaps 0` for the no-edge-swap variant.
  Writes `data/sweep_K_codes.json` (and `_noswap.json`).
- `biregular_value_variation.py` — do on-code encoder values still vary under a
  *designed* biregular code? (open-questions discussion in §5).
- `ablation_pinv_embedding.py` — transpose vs pseudoinverse unembedding
  (Appendix).
- `sweep_sparsity_ratio.py` — train the `(p, N)` sweep grid behind Fig 8
  (117 cells: p from 0.005 to 1, N from 200 to 20, 5 seeds per cell) and
  dump per-feature L⁴ losses.
- `fit_linear_ref.py` — fit the best rank-⌊N/2⌋ linear map per sweep cell
  under L⁴ (the linear term of the Fig 8 reference).
- `compute_affine_surrogate.py` — least-squares affinization of every trained
  sweep network, scored per feature on the task (the affine-part term of the
  Fig 8 reference).
- `fit_affine_ref.py` — general affine fits per cell (appendix evidence; not
  part of the criterion).
- `sweep_scale_r2.py` — fixed-ratio scale sweep (`F = 2N`, `N` from 12 to
  200); `plot_sweep_scale_count.py` renders the count heatmap over it.

## Modules

- `small_models.py` — `SimpleMLP`, `generate_batch`, `DEVICE`.
- `codes.py` — binary code generators (`regular_code`, `random_code`) and the
  overlap-reduction edge swaps (`reduce_overlap`).

## Setup

```
pip install -r requirements.txt
```

## What ships in the repo

Trained checkpoints (`weights/codeword_100f_50n_L{2,4}_100000steps.pt`,
`weights/embedded_100f_50n_d1000_L4_100000steps.pt`,
`weights/tied_pinv_100f_50n_L4_100000steps.pt`, the 10-seed tied-pinv runs
`weights/tied_pinv_s{0..9}.pt`), the seed sweep
(`data/seed_experiments.npz`), the codeword sweeps
(`data/sweep_K_codes.json`, `data/sweep_K_codes_noswap.json`), the dim
sweeps (`data/dim_*.npz`), the threshold sweep
(`data/ansatz_threshold_sweep.json`), the `(p, N)` sweep
(`data/sweep_sparsity_ratio.npz`; per-cell checkpoints in `weights/sweep/`),
the linear-reference fits (`data/linear_ref.json`), and the scale sweep
(`data/sweep_scale_r2.npz`), so the plot scripts above run without
retraining. `logs/` holds the raw run logs from the training machines
(tied-pinv seeds, ansatz fits, biregular value variation, threshold sweep,
linear-reference and scale-sweep runs).

## Mechanism across operating points and model sizes (Appendix G)

- `rebuttal/train_cells.py` — retrain sweep cells with 10 seeds, same recipe
  as the headline model (`p=0.08, N=50`; `p=0.02, N=25`; `p=0.005, N=50`;
  `p=0.32, N=50`), and an axis-aligned `F=1000, N=500` model
  (`--cells 0.02:500 --f 1000 --seeds 3`) → `weights/rebuttal/`.
- `rebuttal/mechanism_checks.py` — codeword statistics, swap test and null,
  decoder–pseudoinverse cosine, pseudoinverse-swap and 3-scalar ansatz ratios,
  baselines → `data/rebuttal_mechanism_checks.json`.
- `rebuttal/swap_thresholded.py` — swap test with codewords defined as encoder
  entries above 0.05 (the paper's codeword definition) →
  `data/rebuttal_swap_thresholded.json`. At the headline operating point this
  matches `swap_test.py`; elsewhere small positive off-code entries make the
  `>0` definition unreliable.
