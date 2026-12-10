# bio_uot: biology-regularised unbalanced optimal transport on UCSD-PTGBM

This folder holds the code and results of the **combined bio-UOT run** (November 2026). It asks whether imaging maps predict how glioblastoma cell density moves and grows between MRI visits.

**Data and model**
- **Data:** 14 UCSD-PTGBM patients. A is the first visit and B is the last. Any visits in between are held out and used only for testing.
- **Model:** Wasserstein–Fisher–Rao (WFR) dynamic optimal transport from A to B. It has a linear prior on speed and growth:
  - speed = outward × exp(θ0 + Σ θk Fk)
  - growth = b0 + Σ bj Gj
- **Maps used:**
  - Speed maps Fk: free water, CBV, infiltration, and free water × infiltration.
  - Growth maps Gj: supply and leak.
- **Fitting:** the weights are shared across patients. They are fitted on one half of the cohort and frozen. The other half is then scored. There are 2 folds, the split seed is 20261107, and the ridge is κ = 0.1 × curvature.

**Primary score:** A is pushed forward with the frozen weights and compared with B and with each middle scan. The comparison uses rel L1 (lower is better) and Dice95 (higher is better). The models compared are:
- outward only (no rules)
- full (rules)
- shuffled maps
- rotated maps
- no change (B = A)
- Fisher–KPP

## Files

| File | Role |
|---|---|
| `_ucsd_bio_uot.py` | Data loading (NIfTI, clinical CSV, cohort, densities) and the `BioUOT` Douglas–Rachford WFR solver; `forward()` push. Stage 1 per-patient fits. |
| `_ucsd_supply_uot.py` | Supply map (`supply_maps`) used as a growth map. Stage 2 supply-only fits. |
| `_ucsd_combined_uot.py` | The combined model: maps, placebos, shared-weight training, positive control, score validation, real run, primary score. |
| `_ucsd_combined_positive_summary.py` | Pass/fail table for the positive control. |
| `_ucsd_fkpp_baseline.py` | Fisher–KPP baseline on the same primary score. |
| `_ucsd_combined_voxel_export.py` | Exports the forward predictions and the saved UOT paths for the 3D viewer, and checks them against the stored scores. |
| `viewer/` | `voxel_template.html` and `build_viewer.py`, which build the self-contained 3D viewer. |
| `make_results.py` | Builds `results/` (tables, figures, RESULTS.md) from `results/raw/`. |
| `results/` | Results: see `results/RESULTS.md`. |

## Data

These scripts need the UCSD-PTGBM collection from TCIA, with the per-visit NIfTIs and `clinical_data_TCIA.csv`. Point them at it with:

```
set UCSD_PTGBM_DIR=C:\path\to\UCSD-PTGBM        (Windows)
export UCSD_PTGBM_DIR=/path/to/UCSD-PTGBM       (Linux/macOS)
```

If the variable is not set, the scripts look in `data/UCSD-PTGBM`. Outputs go to `outputs/`. Solver checkpoints are large (about 16 GB for the full run), so they go to `%LOCALAPPDATA%/gbm_combined_uot_ckpt`, falling back to `~/gbm_combined_uot_ckpt` where `LOCALAPPDATA` isn't set.

## Run order

```
pip install -r requirements.txt
python _ucsd_combined_uot.py --treatment                 # per-interval treatment record
python _ucsd_combined_uot.py --corr                      # map collinearity -> drop rule (hind dropped)
python _ucsd_combined_uot.py --positive --strengths 0,0.25,0.5,1 --kappas 0.1 -P 8
python _ucsd_combined_uot.py --positive --strengths 0,0.25,0.5,1 --kappas 0,1 -P 8    # side check
python _ucsd_combined_positive_summary.py
python _ucsd_combined_uot.py --validate_score -P 8       # primary score must PASS before the real run scores
python _ucsd_combined_uot.py --real -P 8                 # kappa 0.1 only
python _ucsd_fkpp_baseline.py -P 8
python _ucsd_combined_voxel_export.py --out voxel_data.json -P 8
python viewer/build_viewer.py --data voxel_data.json --out results/combined_uot_voxel_viewer.html
python make_results.py --src outputs/ucsd_combined_uot --voxel voxel_data.json
```

The real run takes many hours. Every step saves checkpoints and resumes after a restart.

## Headline results

- **The score works.** On fake patients with planted rules, the planted model beats the shuffled and rotated placebos on 6/6 fakes at each tested strength.
- **Recovering rules needs a strong effect.** The fitted model recovers the planted rule only from strength 0.5. The positive control passes at strength 1 for κ = 0.1.
- **On real last scans the rules don't help** (14 patients):
  - The full model loses to outward-only: 3/14 wins on rel L1, p = 0.004.
  - It ties the rotated placebo (7/14).
  - It is no better than "no change": 6/14 wins, p = 0.049, i.e. full is worse.
  - Dice shows no significant differences.
- **On middle scans the rules don't help either** (7 scans): the full model beats outward-only on only 1 of 7. In the median, neither forward model beats "no change".
- **The UOT paths sit closer to the middle scans,** but they are solved knowing B, so they are not a prediction.
- **Fisher–KPP fits no growth (r = 0)** and ties "no change".
- **Some weights are stable, one is not.** The free (+), CBV (−), infiltration (−) and leak (−) weights keep their sign across folds. Supply flips sign, and the rotated placebo gets supply +1.2 to +1.5.

**Limitations:**
- The ROI is (A>0 | B>0) dilated by 2 cells, so every ROI-confined model gets B's rough footprint. The Fisher–KPP brain-mask check shows this has a small effect.
- Three trainings are flagged as not converged:
  - fold 0 shuffled and fold 0 rotated, which hit the 12-round cap;
  - fold 1 outward, which stopped after 8 rounds with some per-patient solves unconverged.
- Several held-out UOT solves stopped at the iteration cap.
