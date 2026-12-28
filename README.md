# Imaging-Informed Unbalanced Optimal Transport Between Serial Scans of Treated Glioblastoma

**Author:** Chitransh Dave  
**Research Area:** Computational Oncology · Mathematical Modeling · Medical Imaging · Optimal Transport  
**Date:** November 2026

---

## Overview

Glioblastoma (GBM) is an aggressive brain tumor characterized by spatially heterogeneous growth, infiltration, and treatment response. Longitudinal MRI captures tumor distributions at separate time points, often weeks or months apart. However, the biological processes connecting these observations remain unobserved.

This project develops an **imaging-guided Unbalanced Optimal Transport (UOT) framework**, based on Wasserstein–Fisher–Rao (WFR) geometry, to investigate whether MRI-derived biological features can constrain the inferred evolution of glioblastoma between serial scans.

Unlike conventional optimal transport, which assumes mass conservation, unbalanced optimal transport allows mass to be created or removed. This makes it suitable for representing tumor processes involving both spatial movement and local proliferation or regression.

The framework incorporates multiparametric MRI features as spatially varying biological priors governing tumor spreading and growth.

The central research question is:

> Can biological information extracted from an initial MRI scan provide transferable constraints on the spatial and temporal evolution of glioblastoma?

---

## Research Objectives

The project investigates four main questions:

1. Can MRI-derived biological features be incorporated into a mathematically consistent unbalanced optimal transport framework?
2. Can shared biological relationships governing tumor spreading and growth be estimated across patients?
3. Can synthetic validation experiments establish whether these relationships are identifiable and recoverable?
4. Do imaging-informed biological priors improve forward prediction of subsequent tumor distributions in held-out patients?

---

## Mathematical Framework

The tumor is represented by a spatial density field:

\[
\rho(x,t)
\]

where:

- \(\rho\) represents the normalized tumor cellularity distribution.
- \(v(x,t)\) represents the tumor transport velocity.
- \(g(x,t)\) represents the local per-capita growth or regression rate.

The evolution is governed by the continuity equation with a source term:

\[
\frac{\partial \rho}{\partial t}
+\nabla\cdot(\rho v)=g\rho
\]

Positive values of \(g\) represent local tumor growth, while negative values represent local mass loss.

### Biological priors

The framework introduces two spatially varying reference fields:

- \(v_{\mathrm{bio}}\): biologically informed velocity prior.
- \(g_{\mathrm{bio}}\): biologically informed growth prior.

The optimization problem is:

\[
\min_{\rho,v,g}
\int_0^1\int_\Omega
\left[
\rho|v-v_{\mathrm{bio}}|^2
+
\alpha\rho(g-g_{\mathrm{bio}})^2
\right]dx\,dt
\]

Subject to:

\[
\frac{\partial \rho}{\partial t}
+\nabla\cdot(\rho v)=g\rho
\]

\[
\rho(0)=A,\qquad \rho(1)=B
\]

Here, \(A\) and \(B\) represent the observed tumor distributions at the initial and final imaging visits.

When both biological priors are zero, the formulation reduces to the dynamic Wasserstein–Fisher–Rao framework.

### Convex reformulation

For numerical optimization, the momentum and scaled source variables are introduced:

\[
m=\rho v,\qquad n=\sqrt{\alpha}\rho g
\]

This reformulation expresses the transport objective using a convex perspective function, with the biological-prior contributions linear in the optimization variables for fixed prior fields.

The resulting problem is solved using Douglas–Rachford splitting.

---

## MRI-Derived Biological Features

The framework investigates six retained imaging features, divided into two functional groups.

### 1. Speed-related features

These features modulate the local outward spreading velocity.

| Feature | Symbol | Biological interpretation |
|---|---|---|
| Free water fraction | \(F_{\mathrm{free}}\) | Tissue water environment and potential facilitation of infiltration |
| Cerebral blood volume | \(F_{\mathrm{cbv}}\) | Local vascular blood volume |
| Non-enhancing infiltrative zone | \(F_{\mathrm{infl}}\) | Spatial distribution of non-enhancing cellular tumor |
| Free water × infiltration | \(F_{\mathrm{free}\times\mathrm{infl}}\) | Interaction between free water and infiltrative tissue |

### 2. Growth-related features

These features modulate local tumor expansion or regression.

| Feature | Symbol | Biological interpretation |
|---|---|---|
| Supply per cell | \(G_{\mathrm{supply}}\) | Relative vascular supply compared with cellular demand |
| Contrast leakage | \(G_{\mathrm{leak}}\) | Imaging-derived indicator of blood–brain barrier disruption |

All imaging features are derived from the initial visit and standardized within the computational region of interest.

The model estimates shared weights across training patients rather than fitting independent biological rules for each individual.

---

## Dataset and Cohort

The study uses the **UCSD-PTGBM longitudinal glioblastoma MRI dataset**.

| Characteristic | Description |
|---|---|
| Patients with at least two visits | 37 |
| Patients with non-empty tumor masks at both endpoints | 21 |
| Patients included in the dated analysis | 14 |
| Intermediate scans | 7 |
| Imaging interval | 44–614 days |
| Computational resolution | 3 mm isotropic |
| Temporal discretization | 16 time steps |

The transported tumor density is derived from restriction spectrum imaging (RSI) cellularity within the total cellular tumor mask, including enhancing and non-enhancing tumor regions.

The cohort includes substantial treatment heterogeneity. Eleven of the fourteen analyzed intervals included radiation, chemotherapy, surgery, or bevacizumab.

---

## Computational Methodology

The project follows a multi-stage computational pipeline:

1. **MRI preprocessing:** Registration, tumor masking, cropping, smoothing, and spatial downsampling.
2. **Tumor density construction:** RSI cellularity normalization using the brain-wide median at the initial visit.
3. **Feature extraction:** Construction and standardization of MRI-derived biological maps.
4. **Unbalanced optimal transport:** Reconstruction of tumor trajectories between observed distributions.
5. **Joint parameter estimation:** Alternating optimization of shared speed and growth weights across training patients.
6. **Synthetic validation:** Recovery of planted biological relationships using synthetic tumors generated on real anatomical backgrounds.
7. **Held-out evaluation:** Forward prediction using frozen biological rules.
8. **Baseline comparison:** Evaluation against alternative transport models, spatial placebos, persistence, and Fisher–KPP.

### Model validation and comparison

The imaging-guided model is evaluated against:

- **Uniform outward spreading:** A model without spatial contributions from imaging features.
- **Shuffled spatial maps:** Imaging values are permuted within the region of interest.
- **Rotated spatial maps:** Imaging maps retain their smoothness but lose their original anatomical alignment.
- **Persistence model:** Assumes no change between the initial and subsequent scans.
- **Fisher–KPP model:** A reaction–diffusion baseline incorporating diffusion and logistic growth.

### Evaluation metrics

Two complementary metrics are used:

- **Relative L1 error:** Measures differences in predicted and observed tumor distributions, including total mass.
- **Dice95:** Measures spatial overlap between the smallest regions containing 95% of the tumor mass.

Importantly, the primary evaluation is based on forward prediction rather than transport objective values alone.

---

## Key Results

### 1. Synthetic validation

The framework demonstrated different levels of sensitivity to growth and speed effects.

- Growth effects were detectable down to approximately \(0.25\ \mathrm{yr}^{-1}\) per standard deviation.
- Speed effects were detected only at the strongest tested setting, corresponding to approximately a 65% increase in spreading speed per standard deviation of free water.
- The method recovered planted effects without substantial weights being assigned to features with no underlying effect.

These experiments established that the framework could recover sufficiently strong planted biological relationships, while also exposing limitations in identifying transport effects.

### 2. Biological priors did not improve real-patient prediction

In the held-out UCSD-PTGBM cohort:

- The imaging-guided model outperformed uniform outward spreading in only 3 of 14 patients.
- Its median relative L1 error difference was +0.105 compared with outward spreading (\(p=0.004\)).
- It did not outperform spatially rotated imaging maps on relative L1 error (\(p=0.39\)) or Dice95 (\(p=0.21\)).
- The model also failed to improve prediction over the no-change assumption.

### 3. Treatment-related heterogeneity

The cohort included both substantial tumor progression and regression.

A shared, constant growth rule struggled to represent these differences. In particular, the model substantially overestimated tumor mass in several regressing cases.

This highlights the limitations of applying static biological priors across long imaging intervals affected by treatment.

### 4. Transport cost versus predictive validity

An important methodological finding was that a lower transport objective does not necessarily imply a more accurate prediction.

Spatially shuffled maps could achieve favorable transport costs while producing poor forward predictions.

This demonstrates why agreement with a prescribed biological prior should not be interpreted as evidence of predictive validity.

---

## Main Conclusions

The study demonstrates that MRI-derived biological features can be incorporated into a convex unbalanced optimal transport framework and evaluated through synthetic and real-data experiments.

However, the spatial biological rules inferred from the initial MRI did not provide transferable predictive improvements in the predominantly treated cohort.

The findings do not establish that the investigated MRI features lack biological relevance. Rather, they indicate that their initial spatial arrangement, combined with shared constant-rate biological rules, was insufficient to predict subsequent tumor evolution under the conditions examined.

The work also emphasizes three important methodological considerations:

1. Biological parameters must be tested for identifiability using synthetic positive controls.
2. Spatial placebos are necessary to distinguish anatomical information from spatial smoothness.
3. Forward prediction is essential for evaluating biological priors; transport cost alone is insufficient.

---

## Limitations and Future Directions

The current framework has several limitations:

- Relatively small evaluation cohort (14 patients).
- Limited intermediate imaging observations (7 scans).
- Substantial treatment heterogeneity across imaging intervals.
- Constant biological rules derived exclusively from the initial scan.
- Limited identifiability of velocity effects relative to local mass creation and removal.
- RSI cellularity represents normalized imaging signal rather than calibrated absolute cell number.

Future extensions could investigate:

- Treatment-dependent and time-varying growth and regression mechanisms.
- Patient-specific growth and velocity intercepts.
- Additional temporal constraints from intermediate MRI acquisitions.
- Evaluation in treatment-naive and more densely imaged cohorts.
- Improved separation of biological proliferation, regression, and spatial transport.

---

## Technologies and Mathematical Concepts

**Research areas**
- Computational Oncology
- Mathematical Oncology
- Glioblastoma Modeling
- Medical Image Analysis
- Optimal Transport
- Wasserstein–Fisher–Rao Geometry
- Reaction–Diffusion Models
- Inverse Problems and Parameter Estimation

**Methods**
- Convex Optimization
- Douglas–Rachford Splitting
- L-BFGS-B
- Synthetic Positive Controls
- Spatial Permutation and Rotation Controls
- Forward PDE Simulation
- Held-out Patient Validation

---

## Repository Structure

The repository is intended to contain the computational implementation, analysis scripts, and supporting documentation.

A suggested organization is:

```text
Bio-UOT-GBM/
│
├── README.md
│
├── data/
│   └── README.md
│
├── src/
│   ├── preprocessing/
│   ├── feature_extraction/
│   ├── optimal_transport/
│   ├── parameter_estimation/
│   ├── forward_prediction/
│   └── validation/
│
├── experiments/
│   ├── synthetic_validation/
│   ├── held_out_evaluation/
│   └── baseline_comparison/
│
├── results/
│   ├── figures/
│   └── tables/
│
└── docs/
    └── methodology.md
```

*Note: This is a suggested structure, not a description of an existing verified repository layout.*

---

## Data Availability

The study uses the UCSD-PTGBM dataset. The dataset is not redistributed as part of this repository.

Researchers should obtain the original imaging data through the dataset's designated access and usage procedures.

Patient-level MRI data, clinical information, and derived imaging features should be handled in accordance with the dataset's access conditions and applicable data-sharing requirements.

---

## Citation

If you use this framework or refer to this work, please cite:

**Dave, C. (2026).** *Imaging-informed unbalanced optimal transport between serial scans of treated glioblastoma.* November 2026.

---

## Author

**Chitransh Dave, M.S. Pharmacology and Toxicology**

Research interests:
- Computational Oncology
- Mathematical Modeling of Cancer
- Glioblastoma and Tumor Microenvironment
- Optimal Transport and Mathematical Biology
- Imaging-Informed Predictive Modeling

---

