"""
_ucsd_combined_uot.py  --  outward spreading modulated by MRI maps, weights SHARED across patients
================================================================================================
Nov 2026. Uses the WFR solver and data helpers of _ucsd_bio_uot.py (same staggered-grid Douglas-Rachford,
h = 3 mm, T = 16, delta = 6 mm). Inputs are only the raw UCSD-PTGBM NIfTIs + clinical CSV.

Model (per day; dt = days between visit A and visit B)
    v_bio(x) = outward(x) * speed(x),   speed(x) = exp(th0 + sum_k thk Fk(x))     [mm/day, always > 0]
    g_bio(x) = (b0 + sum_j bj Gj(x)) / 365                                         [per day; b in per YEAR]
  outward = unit radial field from the density-weighted centroid of A (direction given, not fitted).
  Over one interval the prior is  vb = (dt/h) v_bio  [cells/interval],  gb = dt g_bio  [per interval].
  exp(.) makes the movement prior non-linear in th: for fixed paths the weights are refit by a small
  pooled Gauss-Newton problem (closed form for b). The transport solver itself is unchanged.

Maps (visit A only, 1 mm, Gaussian sigma 3 mm, block-averaged to 3 mm, z-scored inside the ROI)
  speed  F_free  RSI_Free           F_hind RSI_Hindered      F_cbv log(CBV_LC / healthy median)
         F_infl non_enhancing_cellular_tumor_seg (smoothed fraction)
         F_free_x_infl  z(F_free) * z(F_infl), re-z-scored   (the one interaction term)
  growth G_supply log(S), S = (CBF_svd/healthy)/(RSI_Cell/healthy) normalised to healthy median (as _ucsd_supply_uot)
         G_cell   RSI_Cell          G_leak log((T1post/healthy)/(T1pre/healthy))
  ROI = coarse (A>0 | B>0) dilated by 2 cells. Every z-scored map is WINSORISED at +-3 SD (planting and fitting).
  Drop rule fixed before the correlation check (DROP_RULE): |r(free,hind)| > 0.7 -> drop hind;
  |r(supply,cell)| > 0.7 -> drop cell; any other pair > 0.7 -> stop for a decision.
  Ridge: separate lambda for the speed and the growth block (they share no parameters), each by LOPO.

Patients: eligible for cellular_total (RSI_Cell inside total_cellular_tumor_seg) AND known scan dates (14).
Each patient's record notes whether treatment (radiation, chemo start, surgery, bevacizumab) falls inside
each interval, from the clinical CSV (dates relative to each scan -> day since visit A).

Stages
  --corr      map correlations within the ROI, per patient and median
  --positive  plant shared weights on 6 patients' real anatomy (+ outward), add noise, refit pooled;
              strengths 0.25/0.5/1 (theta_free 0.125-0.5). Gate: must recover signs/sizes and keep the zero-weight map near 0.
  --real      random half/half split (seed recorded), both folds. Models trained per fold:
                outward  (th0, b0 only)  baseline
                full     all maps
                shuffled all maps, each permuted within the ROI (EASY placebo: speckle)
                rotated  all maps, each rotated >= 60 deg about the A centroid (HARD placebo: keeps smoothness)
              Frozen weights -> UOT on the held-out half; held-out middle scans scored.
Checkpoints: every DR state and every outer iteration are saved (resumable: rerun the same command).

PRIMARY SCORE (user, 7 Nov 2026, fixed BEFORE any result under it; replaces held-out V/V0, which a speckled
placebo games: the transport is never charged for growth that the prior itself asks for, so large weights on a
salt-and-pepper map make mass creation/destruction nearly free):
  for each held-out patient, push A forward with forward() (_ucsd_bio_uot) under the FROZEN weights:
  vb, gb = Model.fields(D, th, b, day) with day = that scan's own day since A (B: last day; each middle scan: its day).
  No transport freedom: the prediction is the prior alone. Score each prediction against the real scan with
  rel L1 = sum|pred - true| / sum(true)  (lower better) and mass-matched Dice (higher better).
  Dice definition CHANGED after the first validation run (7 Nov 2026), before any real-data score, because the
  support version was degenerate: forward() leaves a trace of mass in every voxel, so the fake B fills the box and
  "top-k of pred, k = support of true" selects every voxel for every forward model (Dice = 1.000 for all). Now:
  true mask = the fewest voxels holding 95% of the true mass (k of them); pred mask = the k highest voxels of pred;
  Dice = |overlap| / k. Same definition on fakes and real data. The old support Dice is still stored (dice_support). Models compared: outward, full, shuffled, rotated, and "B = A" (pred = A, no change).
  Held-out V/V0 is kept as a secondary diagnostic only.
  Validation first (--validate_score) on the positive-control fakes: the PLANTED model must beat both placebos.
"""
import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ucsd_bio_uot as base                       # noqa: E402
from _ucsd_bio_uot import (BioUOT, coarsen, converge, crop_box, density, frame, mass_matched_time,  # noqa: E402
                           nii, score, forward)
import _ucsd_supply_uot as sup                     # noqa: E402

OUT = base.REPO / "outputs" / "ucsd_combined_uot"
CKPT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "gbm_combined_uot_ckpt"   # large, not in OneDrive
SPECIES = "cellular_total"
SPEED = ["free", "hind", "cbv", "infl", "free_x_infl"]
GROWTH = ["supply", "cell", "leak"]
FLOOR = 0.01
H, TT, DELTA = 3, 16, 6.0


# =============================================================================== cohort + treatment
def cohort():
    clin = base.clinical_table()
    allv = base.multi_visit_patients()
    out = {}
    for p in sorted(allv):
        if base.eligibility(p, allv[p], SPECIES):
            continue
        d = base.acquisition_days(p, allv[p], clin)
        if d is not None:
            out[p] = dict(visits=allv[p], days=d)
    return out, clin


def treatment_record(pid, visits, days, clin):
    """Treatment events as day since visit A, and for each interval whether any falls inside it.
    CSV fields are 'days from acquisition to date of X' (negative = X before that scan)."""
    rows = clin[0]
    keys = list(next(iter(rows.values())).keys())
    K = {n: [k for k in keys if k.startswith(p)][0] for n, p in [
        ("radiation_first", "Days from Acquistion to Date of first radiation"),
        ("radiation_last", "Days from Acquistion to Date of last radiation"),
        ("chemo_start", "Days from Acquisition to Date of 1st chemo"),
        ("bevacizumab_last", "Days from Acquisition to Date of last Avastin"),
        ("surgery_last", "Days from Acquisition to Date of last surgery"),
        ("other", "Days from Acquisition to Other treatment dates")]}
    ev = {n: set() for n in K}
    unknown = set()
    for v, dv in zip(visits, days):
        r = rows[f"UCSD-PTGBM-{pid}_{v}"]
        for n, k in K.items():
            x = r[k].strip()
            if x.lower() == "unknown":
                unknown.add(n)
            o = base.as_float(x)
            if o is not None:
                ev[n].add(dv + o)
    ev = {n: sorted(s) for n, s in ev.items()}
    rad = (min(ev["radiation_first"]), max(ev["radiation_last"])) if ev["radiation_first"] and ev["radiation_last"] else None

    def inside(t0, t1):
        hits = []
        if rad and rad[0] <= t1 and rad[1] > t0:
            hits.append(f"radiation days {rad[0]:.0f}-{rad[1]:.0f}")
        for n in ("chemo_start", "surgery_last", "bevacizumab_last", "other"):
            hits += [f"{n} day {d:.0f}" for d in ev[n] if t0 < d <= t1]
        return hits

    iv = []
    pts = list(zip(visits, days))
    pairs = [(pts[0], pts[-1])] + (list(zip(pts[:-1], pts[1:])) if len(pts) > 2 else [])
    for (va, a), (vb, b) in pairs:
        h = inside(a, b)
        iv.append(dict(interval=f"{va}->{vb}", days=[a, b], treatment_inside=bool(h), events=h))
    chemo_before = any(d <= 0 for d in ev["chemo_start"])
    return dict(events_day_since_A=ev, unknown_fields=sorted(unknown), intervals=iv,
                chemo_started_before_A_maybe_ongoing=chemo_before,
                note="Temodar end dates are not in the CSV; chemo started before A may continue inside the interval.")


# =============================================================================== maps
ZCAP = 3.0                     # every z-scored map is winsorised at +-3 SD inside the ROI (planting AND fitting)
MAPS_VERSION = "v2-winsor3"    # bump whenever map construction changes; --corr must be rerun for the drop rule
RAWMAPS = ["free", "hind", "cbv", "infl", "supply", "cell", "leak"]


def zscore(x, roi):
    m, s = float(x[roi].mean()), float(x[roi].std())
    return np.where(roi, np.clip((x - m) / (s if s > 0 else 1.0), -ZCAP, ZCAP), 0.0)


def build_maps(raw, roi):
    """z-score (winsorised) each raw map inside the ROI; interaction = z(free)*z(infl), re-z-scored + capped."""
    Z = {k: zscore(raw[k], roi) for k in RAWMAPS}
    Z["free_x_infl"] = zscore(Z["free"] * Z["infl"], roi)
    return {**{f"F_{k}": Z[k] for k in SPEED}, **{f"G_{k}": Z[k] for k in GROWTH}}


def patient_data(pid, info):
    """Densities, ROI, outward field and z-scored maps on the coarse grid (cached)."""
    cf = CKPT / f"data_{pid}.npz"
    if cf.exists():
        z = np.load(cf, allow_pickle=True)
        if str(z["maps_version"]) == MAPS_VERSION:
            return {k: z[k] for k in z.files}
    visits = info["visits"]
    vA, vB, mids = visits[0], visits[-1], visits[1:-1]
    rsiA = nii(pid, vA, "RSI_Cell")
    ref = float(np.median(rsiA[rsiA > 0]))
    A1, B1 = density(pid, vA, ref, SPECIES), density(pid, vB, ref, SPECIES)
    M1 = [density(pid, v, ref, SPECIES) for v in mids]
    box = crop_box([A1 > 0, B1 > 0] + [m > 0 for m in M1], margin=12, f=H, shape=A1.shape)
    A, B = coarsen(A1[box], H), coarsen(B1[box], H)
    M = np.stack([coarsen(m[box], H) for m in M1]) if M1 else np.zeros((0,) + A.shape)
    roi = ndimage.binary_dilation((A > 0) | (B > 0), iterations=2)

    # outward: unit radial from the density-weighted centroid of A, renormalised after coarsening
    c = np.asarray(ndimage.center_of_mass(A1), float).reshape(3, 1, 1, 1)
    g = np.stack(np.meshgrid(*[np.arange(b.start, b.stop) + 0.0 for b in box], indexing="ij"))
    d = g - c
    u = np.stack([coarsen(x, H) for x in d / np.maximum(np.sqrt((d ** 2).sum(0)), 1.0)])
    nu = np.sqrt((u ** 2).sum(0))
    u = np.where(nu > 1e-6, u / np.maximum(nu, 1e-6), 0.0)

    brats = nii(pid, vA, "BraTS_tumor_seg")
    brain = (nii(pid, vA, "T1pre") > 0) | (rsiA > 0)
    sm = lambda x: ndimage.gaussian_filter(np.clip(x, 0, None).astype(np.float64), 3.0)
    co = lambda x: coarsen(x[box], H)

    def lognorm(x):
        h = brain & (brats == 0) & (x > 0)
        return np.log(np.maximum(x / float(np.median(x[h])), FLOOR))

    raw = {}
    raw["free"] = co(sm(nii(pid, vA, "RSI_Free")))
    raw["hind"] = co(sm(nii(pid, vA, "RSI_Hindered")))
    raw["cbv"] = co(lognorm(sm(nii(pid, vA, "CBV_LC"))))
    raw["infl"] = co(sm((nii(pid, vA, "non_enhancing_cellular_tumor_seg") > 0).astype(np.float64)))
    raw["supply"] = sup.supply_maps(pid, vA, box, H)["supply"]
    raw["cell"] = co(sm(rsiA))
    t1c, t1 = sm(nii(pid, vA, "T1post")), sm(nii(pid, vA, "T1pre"))
    raw["leak"] = co(np.clip(lognorm(t1c) - lognorm(t1), -3, 3))
    c_coarse = (c.ravel() - np.array([b.start for b in box]) - (H - 1) / 2) / H      # A centroid, coarse index units
    out = dict(A=A, B=B, M=M, roi=roi, u=u, box=np.array([[b.start, b.stop] for b in box]), centroid=c_coarse,
               maps_version=np.array(MAPS_VERSION), **{f"R_{k}": raw[k] for k in RAWMAPS}, **build_maps(raw, roi))
    CKPT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf, **out)
    return out


def raw_of(D):
    return {k: D[f"R_{k}"] for k in RAWMAPS}


def shuffled(D, pid):
    """EASY placebo: each map permuted within the ROI (values kept, positions random -> speckle).
    Seed fixed per patient and map. The interaction is rebuilt from the shuffled free/infl maps."""
    idx = np.where(D["roi"].ravel())[0]
    raw = {}
    for k in RAWMAPS:
        rng = np.random.default_rng(zlib.crc32(f"shuffle:{pid}:{k}".encode()))
        x = D[f"R_{k}"].ravel().copy()
        x[idx] = x[rng.permutation(idx)]
        raw[k] = x.reshape(D[f"R_{k}"].shape)
    return {**D, **build_maps(raw, D["roi"])}


def rotated(D, pid, min_angle_deg=60.0, max_abs_r=0.3, tries=200):
    """HARD placebo: each map rotated about the A centroid by its own random 3-D rotation (seed fixed per patient
    and map). Keeps each map's smoothness and blob size, moves the blobs relative to the tumour and to the outward
    field. Rule fixed in advance: draw rotations of >= 60 deg until |r(real, rotated)| inside the ROI < 0.3 (radial,
    shell-like maps survive many rotations); after 200 draws keep the least-correlated one and RECORD its r.
    Linear interpolation, edge values held outside the box; then z-scored in the ROI as usual."""
    from scipy.spatial.transform import Rotation
    c = D["centroid"].reshape(3, 1)
    roi = D["roi"]
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in D["A"].shape], indexing="ij")).reshape(3, -1)
    raw, info = {}, {}
    for k in RAWMAPS:
        rng = np.random.default_rng(zlib.crc32(f"rotate:{pid}:{k}".encode()))
        x0 = D[f"R_{k}"][roi]
        best = None
        for i in range(tries):
            Rm = Rotation.random(random_state=rng)
            ang = float(np.degrees(Rm.magnitude()))
            if ang < min_angle_deg:
                continue
            src = Rm.as_matrix().T @ (grid - c) + c              # value at x comes from R^-1 (x - c) + c
            y = ndimage.map_coordinates(D[f"R_{k}"], src, order=1, mode="nearest").reshape(D["A"].shape)
            r = float(np.corrcoef(x0, y[roi])[0, 1]) if np.std(y[roi]) > 0 and np.std(x0) > 0 else 0.0
            if best is None or abs(r) < abs(best[1]):
                best = (y, r, ang, i + 1)
            if abs(r) < max_abs_r:
                break
        raw[k] = best[0]
        info[k] = dict(angle_deg=best[2], r_real_vs_rotated=best[1], draws=best[3], met_rule=abs(best[1]) < max_abs_r)
    E = {**D, **build_maps(raw, roi)}
    E["rotation_info"] = info
    return E


PLACEBO = {"shuffled": shuffled, "rotated": rotated}


# =============================================================================== parameters
class Model:
    """th = [th0, th_k for k in speed], b = [b0, b_j for j in growth]; speed/growth = active lists."""

    def __init__(self, speed, growth):
        self.speed, self.growth = list(speed), list(growth)

    def n(self):
        return 1 + len(self.speed), 1 + len(self.growth)

    def fields(self, D, th, b, dt):
        eta = th[0] + sum(t * D[f"F_{k}"] for t, k in zip(th[1:], self.speed))
        eta = np.clip(eta, -60, 20)          # overflow guard only; never active with maps capped at +-3
        vb = (dt / H) * np.exp(eta) * D["u"] * D["roi"]
        g = (b[0] + sum(c * D[f"G_{k}"] for c, k in zip(b[1:], self.growth))) / 365.0
        gb = dt * g * D["roi"]
        return vb, gb


MAX_FWD_STEPS = 20000   # forward() takes ceil(max|vb| / 0.15) steps; above this the speed is > 3000 cells per
                        # interval (mass thrown far past the box) -> not simulated, scored as the worst possible


def predict(model, D, th, b, day):
    """PRIMARY-score prediction: A pushed forward by the prior alone over `day` days (no transport freedom).
    Returns None when the prior's speed needs more than MAX_FWD_STEPS steps (recorded as skipped / worst)."""
    if model is None:                                    # "B = A": no change
        return D["A"].copy()
    vb, gb = model.fields(D, np.asarray(th, float), np.asarray(b, float), day)
    if float(np.abs(vb).max()) / 0.15 > MAX_FWD_STEPS:
        return None
    return forward(D["A"], vb, gb)


DICE_MASS_FRAC = 0.95


def dice95(pred, true, frac=DICE_MASS_FRAC):
    """Mass-matched Dice: true mask = fewest voxels holding `frac` of true mass (k); pred mask = top-k of pred."""
    t, q = true.ravel(), pred.ravel()
    order = np.argsort(t)[::-1]
    c = np.cumsum(t[order])
    k = int(np.searchsorted(c, frac * c[-1])) + 1
    top_t = np.zeros(t.size, bool); top_t[order[:k]] = True
    top_p = np.zeros(t.size, bool); top_p[np.argsort(q)[::-1][:k]] = True
    return float((top_t & top_p).sum() / k), k


def score2(pred, true):
    """rel L1 (lower better) and mass-matched Dice at 95% of true mass (higher better); also the mass ratio.
    pred None (speed beyond MAX_FWD_STEPS) -> worst possible scores, flagged."""
    if pred is None:
        return dict(rel_L1=float("inf"), dice=0.0, dice_k=None, dice_support=0.0, mass_ratio=None, skipped="speed too large")
    sc = score(pred, true)
    d, k = dice95(pred, true)
    return dict(rel_L1=sc["rel_L1"], dice=d, dice_k=k, dice_support=sc["dice_mass_matched"], mass_ratio=sc["mass_ratio"])


def paired(x, y, lower_better):
    """x vs y over the same items: wins of x, median paired difference (x - y), Wilcoxon p (n >= 5)."""
    from scipy.stats import wilcoxon
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    wins = int((d < 0).sum() if lower_better else (d > 0).sum())
    pv = float(wilcoxon(x, y).pvalue) if len(d) >= 5 and np.any(d != 0) else float("nan")
    return dict(n=len(d), wins=wins, median_diff=float(np.median(d)) if len(d) else float("nan"), p=pv)


def pooled_fit(model, stats, data, lam, alpha, th_init):
    """Shared weights minimising sum_p J_p / V0_p (+ ridge on non-intercept terms) for FIXED paths.
    J_p speed part:  sum_x  rs (dt/h)^2 |u|^2 e^{2 eta} - 2 (dt/h) e^{eta} (ms . u)
    J_p growth part: sum_x  alpha rs (dt q)^2 - 2 sqrt(alpha) ns (dt q),  q = (b0 + sum b G)/365
    The two parts share no parameters, so they are fitted separately with their own ridge:
    lam = (lam_speed, lam_growth)."""
    lam_s, lam_g = lam
    sa = np.sqrt(alpha)
    P = []
    for p, s in stats.items():
        D, dt = data[p]
        roi = D["roi"]
        k = dt / H
        X = np.stack([np.ones(roi.sum())] + [D[f"F_{f}"][roi] for f in model.speed], 1)
        a = s["rs"][roi] * (D["u"] ** 2).sum(0)[roi] * k * k / TT / s["V0"]
        bb = k * (s["ms"] * D["u"]).sum(0)[roi] / TT / s["V0"]
        Gm = np.stack([np.ones(roi.sum())] + [D[f"G_{g}"][roi] for g in model.growth], 1) * dt / 365.0
        ga = alpha * s["rs"][roi] / TT / s["V0"]
        gbv = sa * s["ns"][roi] / TT / s["V0"]
        P.append((X, a, bb, Gm, ga, gbv))
    ns, ng = model.n()
    R_t = np.r_[0.0, np.ones(ns - 1)] * lam_s
    R_b = np.r_[0.0, np.ones(ng - 1)] * lam_g

    def f(th):
        val, gr = (R_t * th ** 2).sum(), (2 * R_t * th)
        for X, a, bb, *_ in P:
            e = np.exp(np.clip(X @ th, -60, 20))
            val += (a * e * e - 2 * bb * e).sum()
            gr += X.T @ (2 * a * e * e - 2 * bb * e)
        return val, gr

    r = minimize(f, th_init, jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1e-10, ftol=1e-14))
    Hm = np.diag(2 * R_b)
    rhs = np.zeros(ng)
    for *_, Gm, ga, gbv in P:
        Hm += 2 * (Gm * ga[:, None]).T @ Gm
        rhs += 2 * Gm.T @ gbv
    b = np.linalg.solve(Hm, rhs)
    return r.x, b, bool(r.success)


LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def choose_lambda(model, stats, data, alpha, grid=LAMBDA_GRID):
    """Leave-one-patient-out on fixed paths, SEPARATELY for the speed and the growth block (they share no
    parameters): pick each block's ridge strength with the lowest held-out objective of that block."""
    if len(stats) < 3:
        return (0.0, 0.0), {}
    th0 = np.r_[np.log(0.02), np.zeros(len(model.speed))]
    sc = {"speed": {}, "growth": {}}
    for lam in grid:
        tot = np.zeros(2)
        for p in stats:
            tr = {q: s for q, s in stats.items() if q != p}
            th, b, _ = pooled_fit(model, tr, data, (lam, lam), alpha, th0)
            tot += objective_parts(model, stats[p], data[p], th, b, alpha)
        sc["speed"][lam], sc["growth"][lam] = float(tot[0]), float(tot[1])
    pick = lambda d: min(d, key=d.get)
    lam_s = pick(sc["speed"]) if model.speed else 0.0
    lam_g = pick(sc["growth"]) if model.growth else 0.0
    sc["edge"] = {"speed": lam_s in (grid[0], grid[-1]) and bool(model.speed),
                  "growth": lam_g in (grid[0], grid[-1]) and bool(model.growth)}
    return (lam_s, lam_g), sc


KAPPA = 0.1   # MAIN analysis: ridge = KAPPA x mean curvature of the block's non-intercept weights, fixed in advance
KAPPAS_ALLOWED = (0.0, 0.1, 1.0)   # user, 7 Nov 2026: sensitivity at 0 and 1 x curvature only; no other values


def kname(base, kappa):
    """Model name for a ridge setting; the main analysis (kappa 0.1) keeps the plain name."""
    return base if kappa == KAPPA else f"{base}_k{kappa:g}"


def curvature_fit(model, stats, data, alpha, th_init, kappa=KAPPA):
    """Ridge set from the curvature of the fit, not by leave-one-out (the positive control showed LOPO with 6-7
    patients is noise-dominated at realistic effect sizes and drifts to maximal shrinkage, which then feeds on
    itself through the paths). Step 1: unpenalised pooled fit. Step 2: lambda_block = KAPPA * mean diagonal of
    that block's Hessian (non-intercept terms) at the unpenalised optimum. Step 3: refit with (lam_s, lam_g)."""
    th_u, b_u, _ = pooled_fit(model, stats, data, (0.0, 0.0), alpha, th_init)
    sa = np.sqrt(alpha)
    Hs = np.zeros((1 + len(model.speed),) * 2)
    Hg = np.zeros((1 + len(model.growth),) * 2)
    for p, s in stats.items():
        D, dt = data[p]
        roi = D["roi"]
        k = dt / H
        X = np.stack([np.ones(roi.sum())] + [D[f"F_{f}"][roi] for f in model.speed], 1)
        a = s["rs"][roi] * (D["u"] ** 2).sum(0)[roi] * k * k / TT / s["V0"]
        bb = k * (s["ms"] * D["u"]).sum(0)[roi] / TT / s["V0"]
        e = np.exp(np.clip(X @ th_u, -60, 20))
        wv = np.maximum(4 * a * e * e - 2 * bb * e, 0.0)          # exact 2nd derivative, negative parts dropped
        Hs += (X * wv[:, None]).T @ X
        Gm = np.stack([np.ones(roi.sum())] + [D[f"G_{g}"][roi] for g in model.growth], 1) * dt / 365.0
        Hg += 2 * (Gm * (alpha * s["rs"][roi] / TT / s["V0"])[:, None]).T @ Gm
    lam_s = kappa * float(np.mean(np.diag(Hs)[1:])) if model.speed else 0.0
    lam_g = kappa * float(np.mean(np.diag(Hg)[1:])) if model.growth else 0.0
    th, b, ok = pooled_fit(model, stats, data, (lam_s, lam_g), alpha, th_u)
    return th, b, ok, (lam_s, lam_g), dict(th=th_u.tolist(), b=b_u.tolist())


def objective_parts(model, s, dd, th, b, alpha):
    """(speed part, growth part) of the theta-dependent violation, divided by V0."""
    D, dt = dd
    vb, gb = model.fields(D, th, b, dt)
    sp = (-2 * (s["ms"] * vb).sum() + (s["rs"] * (vb ** 2).sum(0)).sum()) / TT
    gr = (-2 * np.sqrt(alpha) * (s["ns"] * gb).sum() + (s["rs"] * alpha * gb ** 2).sum()) / TT
    return np.array([sp, gr]) / s["V0"]


# =============================================================================== worker (one DR solve)
_cache = {}


def _load(job):
    key = (job["pid"], job["data_tag"])
    if key not in _cache:
        if job["data_tag"].startswith("syn"):
            z = np.load(CKPT / f"{job['data_tag']}_{job['pid']}.npz")
            _cache[key] = {k: z[k] for k in z.files}
        else:
            D = patient_data(job["pid"], job["info"])
            _cache[key] = PLACEBO[job["data_tag"]](D, job["pid"]) if job["data_tag"] in PLACEBO else D
    return _cache[key]


def run_job(job):
    """job: pid, info, data_tag, key (ckpt name), start (ckpt to warm-start from or None), th, b, model, dt, a."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    a = job["a"]
    t0 = time.time()
    D = _load(job)
    A, B = D["A"], D["Bsyn"] if "Bsyn" in D else D["B"]
    alpha = (DELTA / H) ** 2
    S = BioUOT(A, B, TT, alpha)
    plain = job["th"] is None
    if not plain:
        m = Model(*job["model"])
        S.set_prior(*m.fields(D, np.array(job["th"]), np.array(job["b"]), job["dt"]))
    src = job["start"]
    if src and (CKPT / f"{src}.npz").exists():
        z = np.load(CKPT / f"{src}.npz")
        w = tuple(z[f"w{i}"].astype(np.float64) for i in range(10))
    else:
        w = S.init_state()
    if plain:
        w, Uy, Vy, cur, it, rel = converge(S, w, a["tol"], a["it_first"], a["it_max"])
        ok = rel < a["tol"]
        V0 = cur
    else:
        V0 = job["V0"]
        w, Uy, Vy, cur, it, rel = converge(S, w, a["tol_inner"], a["it_inner"], a["it_max"], scale=V0)
        ok = rel < a["tol_inner"]
    tmp = CKPT / f"{job['key']}.tmp.npz"
    np.savez(tmp, **{f"w{i}": x.astype(np.float32) for i, x in enumerate(w)})
    os.replace(tmp, CKPT / f"{job['key']}.npz")
    r, m1, m2, m3, n = Vy
    st = dict(rs=r.sum(0), ms=np.stack([m1.sum(0), m2.sum(0), m3.sum(0)]), ns=n.sum(0),
              V=cur, V0=V0, it=it, rel=rel, converged=ok, secs=time.time() - t0)
    np.savez(CKPT / f"{job['key']}.stats.npz", path=Uy[0].astype(np.float32),
             **{k: v for k, v in st.items() if isinstance(v, np.ndarray)})
    return job["pid"], {k: v for k, v in st.items()}, Uy[0].astype(np.float32)


# =============================================================================== coordinator
class Runner:
    def __init__(self, a, log):
        self.a, self.log = a, log
        self.pool = get_context("spawn").Pool(a.P, maxtasksperchild=4)
        self.ja = dict(tol=a.tol, it_first=a.it_first, it_max=a.it_max, tol_inner=a.tol_inner, it_inner=a.it_inner)

    def stream(self, jobs):
        """Yield (pid, stats, path) as each solve finishes, so callers can save results one by one."""
        yield from self.pool.imap_unordered(run_job, [dict(j, a=self.ja) for j in jobs])

    def batch(self, jobs):
        return {pid: (st, path) for pid, st, path in self.stream(jobs)}

    def plain(self, pids, info, data_tag, prefix):
        """Plain WFR (theta = 0) for each patient; reused across models. Cached by checkpoint + stats."""
        out, todo = {}, []
        for p in pids:
            sf = CKPT / f"{prefix}_{p}_plain.json"
            if sf.exists():
                out[p] = json.load(open(sf))
            else:
                todo.append(dict(pid=p, info=info[p], data_tag=data_tag, key=f"{prefix}_{p}_plain", start=None,
                                 th=None, b=None, model=None, dt=None, V0=None))
        if todo:
            self.log(f"   plain solves: {[j['pid'] for j in todo]}")
        for p, st, _ in self.stream(todo):           # saved as each finishes (restart-safe)
            rec = dict(V0=float(st["V"]), it=int(st["it"]), rel=float(st["rel"]), converged=bool(st["converged"]))
            json.dump(rec, open(CKPT / f"{prefix}_{p}_plain.json", "w"))
            out[p] = rec
            self.log(f"   plain {p}: V0={rec['V0']:.3f} it={rec['it']} rel={rec['rel']:.1e} "
                     f"{'ok' if rec['converged'] else 'NOT CONVERGED'} {st['secs']:.0f}s")
        return out

    def train(self, name, model, pids, info, data, data_tag, prefix, plain, kappa=KAPPA):
        """Block-coordinate descent with SHARED weights. State saved after every outer iteration."""
        a, log = self.a, self.log
        stf = CKPT / f"{prefix}_{name}_train.json"
        alpha = (DELTA / H) ** 2
        if stf.exists():
            state = json.load(open(stf))
            if state.get("done"):
                return state
        else:
            # outer 0: fit from the plain paths; ridge chosen once here by leave-one-patient-out
            stats = {}
            for p in pids:
                z = np.load(CKPT / f"{prefix}_{p}_plain.stats.npz")
                stats[p] = dict(rs=z["rs"], ms=z["ms"], ns=z["ns"], V0=plain[p]["V0"])
            _, lam_scores = choose_lambda(model, stats, data, alpha)       # logged for information only
            th, b, ok, lam, unpen = curvature_fit(model, stats, data, alpha,
                                                  np.r_[np.log(0.02), np.zeros(len(model.speed))], kappa)
            state = dict(model=[model.speed, model.growth], ridge_rule=f"curvature, kappa={kappa}", kappa=kappa, lam=list(lam),
                         unpenalised=[unpen], lam_scores_LOPO_info_only={b: ({str(k): v for k, v in d.items()} if b != "edge" else d) for b, d in lam_scores.items()},
                         trace=[dict(th=th.tolist(), b=b.tolist(), fit_ok=ok)], start={p: f"{prefix}_{p}_plain" for p in pids},
                         done=False)
            json.dump(state, open(stf, "w"), indent=1)
            log(f"   [{prefix} {name}] ridge (curvature, kappa={kappa}) speed={lam[0]:.3g} growth={lam[1]:.3g} | outer 0 "
                f"th={np.round(th, 3).tolist()} b/yr={np.round(b, 3).tolist()} (unpenalised th="
                f"{np.round(unpen['th'], 3).tolist()} b/yr={np.round(unpen['b'], 3).tolist()})")
        th, b = np.array(state["trace"][-1]["th"]), np.array(state["trace"][-1]["b"])
        while len(state["trace"]) <= a.n_outer:
            k = len(state["trace"])
            jobs = [dict(pid=p, info=info[p], data_tag=data_tag, key=f"{prefix}_{name}_{p}_o{k}", start=state["start"][p],
                         th=th.tolist(), b=b.tolist(), model=[model.speed, model.growth], dt=data[p][1],
                         V0=plain[p]["V0"]) for p in pids]
            res = self.batch(jobs)
            stats = {p: dict(rs=st["rs"], ms=st["ms"], ns=st["ns"], V0=plain[p]["V0"]) for p, (st, _) in res.items()}
            conv = {p: bool(st["converged"]) for p, (st, _) in res.items()}
            Vrel = {p: float(st["V"] / plain[p]["V0"]) for p, (st, _) in res.items()}
            th_new, b_new, ok, lam_k, unpen = curvature_fit(model, stats, data, alpha, th, state.get("kappa", KAPPA))
            state["lam"] = list(lam_k)
            state.setdefault("unpenalised", []).append(unpen)
            step = float(max(np.abs(th_new - th).max(), np.abs(b_new - b).max()))
            for p in pids:
                state["start"][p] = f"{prefix}_{name}_{p}_o{k}"
            state["trace"].append(dict(th=th_new.tolist(), b=b_new.tolist(), fit_ok=ok, step=step, inner_converged=conv,
                                       V_over_V0=Vrel, mean_V_over_V0=float(np.mean(list(Vrel.values())))))
            th, b = th_new, b_new
            log(f"   [{prefix} {name}] outer {k}: th={np.round(th, 3).tolist()} b/yr={np.round(b, 3).tolist()} "
                f"lam=({lam_k[0]:.3g},{lam_k[1]:.3g}) step={step:.2e} "
                f"mean V/V0={state['trace'][-1]['mean_V_over_V0']:.4f} inner ok {sum(conv.values())}/{len(conv)}")
            json.dump(state, open(stf, "w"), indent=1)
            if step < a.w_tol * (1 + max(np.abs(th[1:]).max(initial=0), np.abs(b).max())):
                break
        last = state["trace"][-1]
        state["converged"] = bool(last.get("step", np.inf) < a.w_tol * (1 + max(np.abs(th[1:]).max(initial=0), np.abs(b).max()))
                                  and all(last.get("inner_converged", {}).values()))
        state["done"] = True
        json.dump(state, open(stf, "w"), indent=1)
        return state

    def test(self, name, model, state, pids, info, data, data_tag, prefix, plain):
        """Frozen weights -> UOT on held-out patients (warm start from their plain solve)."""
        th, b = state["trace"][-1]["th"], state["trace"][-1]["b"]
        out, todo = {}, []
        for p in pids:
            sf = CKPT / f"{prefix}_{name}_{p}_test.json"
            if sf.exists():
                out[p] = json.load(open(sf))
            else:
                todo.append(dict(pid=p, info=info[p], data_tag=data_tag, key=f"{prefix}_{name}_{p}_test",
                                 start=f"{prefix}_{p}_plain", th=th, b=b, model=[model.speed, model.growth],
                                 dt=data[p][1], V0=plain[p]["V0"]))
        for p, st, path in self.stream(todo):
            rec = dict(V_over_V0=float(st["V"] / plain[p]["V0"]), converged=bool(st["converged"]), it=int(st["it"]))
            json.dump(rec, open(CKPT / f"{prefix}_{name}_{p}_test.json", "w"))
            out[p] = rec
        return out


# =============================================================================== stages
def stage_corr(coh, log):
    names = SPEED + GROWTH
    mats = {}
    for p, info in coh.items():
        D = patient_data(p, info)
        roi = D["roi"]
        X = np.stack([(D[f"F_{k}"] if k in SPEED else D[f"G_{k}"])[roi] for k in names])
        mats[p] = np.corrcoef(X)
        log(f"   {p}: ROI {int(roi.sum())} cells")
    C = np.stack(list(mats.values()))
    med = np.median(C, 0)
    log("\nMEDIAN Pearson r within ROI across patients (min..max in brackets):")
    log("            " + " ".join(f"{n:>14s}" for n in names))
    for i, n in enumerate(names):
        log(f"{n:>12s}" + " ".join(f"{med[i, j]:+.2f}[{C[:, i, j].min():+.2f},{C[:, i, j].max():+.2f}]" for j in range(len(names))))
    flag = [(names[i], names[j], float(med[i, j])) for i in range(len(names)) for j in range(i + 1, len(names))
            if abs(med[i, j]) > 0.7]
    log(f"\npairs with |median r| > 0.7: {flag or 'none'}")
    frac = {f"{names[i]}~{names[j]}": float((np.abs(C[:, i, j]) > 0.7).mean())
            for i in range(len(names)) for j in range(i + 1, len(names))}
    json.dump(dict(maps_version=MAPS_VERSION, drop_rule=DROP_RULE, names=names, median=med.tolist(), per_patient={p: m.tolist() for p, m in mats.items()},
                   flagged=flag, frac_patients_abs_r_gt_0_7=frac), open(OUT / "correlations.json", "w"), indent=1)


# Drop rule, fixed IN WRITING before the correlation check on the current maps (user, 7 Nov 2026):
#   |median r(free, hind)|   > 0.7  -> drop hind   (RSI signal fractions; free + hind + cell ~ 1)
#   |median r(supply, cell)| > 0.7  -> drop cell   (supply = log CBF/cellularity already contains cellularity)
#   any OTHER pair with |median r| > 0.7 -> stop: needs a decision before fitting
DROP_RULE = [("free", "hind", "hind"), ("supply", "cell", "cell")]


def drop_decision():
    f = OUT / "correlations.json"
    if not f.exists():
        raise SystemExit("run --corr first: the drop rule needs correlations.json")
    C = json.load(open(f))
    if C.get("maps_version") != MAPS_VERSION:
        raise SystemExit(f"correlations.json is for maps {C.get('maps_version')}, not {MAPS_VERSION}: rerun --corr")
    names, med = C["names"], np.array(C["median"])
    r = lambda x, y: float(med[names.index(x), names.index(y)])
    drop, covered = [], set()
    for x, y, d in DROP_RULE:
        covered.add(frozenset((x, y)))
        if abs(r(x, y)) > 0.7:
            drop.append(d)
    other = [(x, y, r(x, y)) for i, x in enumerate(names) for y in names[i + 1:]
             if abs(r(x, y)) > 0.7 and frozenset((x, y)) not in covered and not {x, y} & set(drop)]
    if other:
        raise SystemExit(f"pairs above 0.7 not covered by the pre-set drop rule: {other} -> decide before fitting")
    return drop


# POST-HOC change (user, 7 Nov 2026), made AFTER the first positive control and recorded as such: that control
# failed in the growth block at every strength because G_cell took credit for the planted supply effect (do-nothing
# cell weight -0.14 / -0.19 / -0.31 at strengths 0.25 / 0.5 / 1 vs a strength-0 floor of 0.08). supply =
# log(CBF / cellularity) already contains cellularity, so cell is dropped (not residualised: residualising would
# hand all shared variance to supply by construction). The v1 results are kept in outputs/ucsd_combined_uot/v1_growth_with_cell/.
POSTHOC_DROP = ["cell"]


def active_model(a):
    drop = drop_decision() + POSTHOC_DROP
    return Model([s for s in SPEED if s not in drop], [g for g in GROWTH if g not in drop])


def stage_positive(coh, a, log):
    R = Runner(a, log)
    full = active_model(a)
    pids = [p for p in a.pos_pids.split(",") if p]
    zero_map, pos_map = "cbv", "free"
    if zero_map not in full.speed or pos_map not in full.speed:
        raise SystemExit(f"positive control needs speed maps {pos_map} and {zero_map} in the model")
    results = {}
    for strength in [float(s) for s in a.strengths.split(",")]:
        th_true = np.r_[np.log(a.base_speed), [0.5 * strength if k == pos_map else 0.0 for k in full.speed]]
        b_true = np.r_[a.base_growth, [1.0 * strength if g == "supply" else 0.0 for g in full.growth]]
        tag = f"syn{strength:g}"
        info, data = {}, {}
        for p in pids:
            D = patient_data(p, coh[p])
            dt = coh[p]["days"][-1]
            sf = CKPT / f"{tag}_{p}.npz"
            if not sf.exists():
                vb, gb = full.fields(D, th_true, b_true, dt)
                Bs = forward(D["A"], vb, gb)
                rng = np.random.default_rng(zlib.crc32(f"noise:{p}:{strength}".encode()))
                Bs = Bs * np.exp(a.noise * rng.standard_normal(Bs.shape)) * (Bs > 0)
                np.savez_compressed(sf, **{**D, "Bsyn": Bs})
            info[p] = coh[p]
            data[p] = (patient_data(p, coh[p]), dt)
            log(f"   {tag} {p}: dt={dt:.0f}d  mass A={D['A'].sum():.1f}  B_syn={np.load(sf)['Bsyn'].sum():.1f}  (real B {D['B'].sum():.1f})")
        prefix = f"pos_{tag}"
        plain = R.plain(pids, info, tag, prefix)
        for kappa in a.kappas:
            st = R.train(kname("full", kappa), full, pids, info, data, tag, prefix, plain, kappa)
            th, b = np.array(st["trace"][-1]["th"]), np.array(st["trace"][-1]["b"])
            names = dict(th=["log_base_speed"] + full.speed, b=["base"] + full.growth)
            ratio = {n: (float(r / t) if t != 0 else None) for n, t, r in
                     list(zip(names["th"][1:], th_true[1:], th[1:])) + list(zip(names["b"], b_true, b))}
            ratio["base_speed_exp"] = float(np.exp(th[0]) / np.exp(th_true[0]))
            res = dict(strength=strength, kappa=kappa, planted=dict(th=th_true.tolist(), b=b_true.tolist()),
                       recovered=dict(th=th.tolist(), b=b.tolist()), recovered_over_planted=ratio,
                       zero_weight_recovered={n: float(r) for n, t, r in
                                              list(zip(names["th"][1:], th_true[1:], th[1:])) + list(zip(names["b"][1:], b_true[1:], b[1:]))
                                              if t == 0},
                       lam=st["lam"], converged=st["converged"], n_outer=len(st["trace"]) - 1, names=names)
            results[f"{strength:g}|k{kappa:g}"] = res
            log("")
            log(f"   STRENGTH {strength} kappa {kappa}: lambda={st['lam']}  converged={st['converged']}")
            for nm, t, r in zip(names["th"], th_true, th):
                log(f"      speed  {nm:>14s} planted {t:+.3f}  recovered {r:+.3f}"
                    + (f"  ratio {r / t:.2f}" if t != 0 and nm != "log_base_speed" else ""))
            for nm, t, r in zip(names["b"], b_true, b):
                log(f"      growth {nm:>14s} planted {t:+.3f}/yr recovered {r:+.3f}/yr" + (f"  ratio {r / t:.2f}" if t != 0 else ""))
            json.dump(results, open(OUT / f"positive_control_s{a.strengths.replace(',', '_')}{ktag(a)}.json", "w"), indent=1)


VAL_PASS_WINS = 5      # of 6 fake patients, fixed before validation: planted beats the BEST variant of each placebo
VAL_SCALES = (0.5, 1.0, 2.0, 4.0, 8.0)   # placebo map weights = scale x planted map weights (intercepts as planted)


def stage_validate_score(coh, a, log):
    """Validate the PRIMARY score on the positive-control fakes (B_syn = forward(A, planted) x 10% noise).
    Placebo maps (shuffled / rotated) get every advantage: their score is the BEST over weight variants
      scale x planted map weights (VAL_SCALES), the recovered (kappa 0.1) weights, and the weights the
      real-data fold-0 kappa=0 placebo fits actually reached (the ones that gamed V/V0).
    PASS at strength s > 0: planted (true maps, true weights) beats the best shuffled AND the best rotated
      variant on rel L1 in >= 5/6 patients AND on mass-matched Dice in >= 5/6."""
    full = active_model(a)
    pids = [p for p in a.pos_pids.split(",") if p]
    gaming = {}
    for pl in PLACEBO:
        f = CKPT / f"real_f0_{pl}_k0_train.json"
        if f.exists():
            st = json.load(open(f))
            gaming[pl] = (st["trace"][-1]["th"], st["trace"][-1]["b"])
    log(f"   placebo 'gaming' weights from real fold-0 kappa=0 fits: "
        + "; ".join(f"{k}: th={np.round(v[0], 3).tolist()} b={np.round(v[1], 3).tolist()}" for k, v in gaming.items()))
    outward = Model([], [])
    summary = {}
    for strength in (0.0, 0.25, 0.5, 1.0):
        rf = OUT / f"positive_control_s{strength:g}.json"
        r = json.load(open(rf))[f"{strength:g}|k0.1"]
        th_t, b_t = np.array(r["planted"]["th"]), np.array(r["planted"]["b"])
        th_r, b_r = np.array(r["recovered"]["th"]), np.array(r["recovered"]["b"])
        rows = {}
        for p in pids:
            z = np.load(CKPT / f"syn{strength:g}_{p}.npz", allow_pickle=True)
            D = {k: z[k] for k in z.files if k != "Bsyn"}
            Bs, dt = z["Bsyn"], coh[p]["days"][-1]
            pm = {k: fn(D, p) for k, fn in PLACEBO.items()}
            sc = {"B=A": score2(predict(None, D, None, None, dt), Bs),
                  "outward(planted b0,th0)": score2(predict(outward, D, th_t[:1], b_t[:1], dt), Bs),
                  "planted": score2(predict(full, D, th_t, b_t, dt), Bs),
                  "recovered": score2(predict(full, D, th_r, b_r, dt), Bs)}
            for k, E in pm.items():
                var = {}
                if np.any(th_t[1:] != 0) or np.any(b_t[1:] != 0):
                    for c in VAL_SCALES:
                        var[f"x{c:g}"] = (np.r_[th_t[0], c * th_t[1:]], np.r_[b_t[0], c * b_t[1:]])
                var["recovered"] = (th_r, b_r)
                if k in gaming:
                    var["gaming"] = gaming[k]
                vs = {vn: score2(predict(full, E, th, b, dt), Bs) for vn, (th, b) in var.items()}
                sc[f"{k}:variants"] = vs
                sc[f"{k}:best"] = dict(rel_L1=min(v["rel_L1"] for v in vs.values()),
                                       dice=max(v["dice"] for v in vs.values()),
                                       best_L1_variant=min(vs, key=lambda q: vs[q]["rel_L1"]),
                                       best_dice_variant=max(vs, key=lambda q: vs[q]["dice"]))
            rows[p] = sc
        names = ["B=A", "outward(planted b0,th0)", "planted", "recovered", "shuffled:best", "rotated:best"]
        log("")
        log(f"  STRENGTH {strength:g}: rel L1 | Dice per fake patient (placebo = best of its variants)")
        log(f"   {'pid':>5s} " + " ".join(f"{n[:16]:>17s}" for n in names))
        for p, sc in rows.items():
            log(f"   {p:>5s} " + " ".join(f"{sc[n]['rel_L1']:7.3f}|{sc[n]['dice']:.3f}  " for n in names))
        for k in PLACEBO:
            curve = {vn: float(np.median([rows[p][f"{k}:variants"][vn]["rel_L1"] for p in pids]))
                     for vn in rows[pids[0]][f"{k}:variants"]}
            log(f"   {k} placebo, median rel L1 by weight variant (does inflating the weights help?): "
                + "  ".join(f"{vn} {v:.3f}" for vn, v in curve.items()))
        res = dict(rows=rows)
        if strength > 0:
            verdict = True
            for k in PLACEBO:
                for who in ("planted", "recovered"):
                    L = paired([rows[p][who]["rel_L1"] for p in pids], [rows[p][f"{k}:best"]["rel_L1"] for p in pids], True)
                    Dc = paired([rows[p][who]["dice"] for p in pids], [rows[p][f"{k}:best"]["dice"] for p in pids], False)
                    res[f"{who}_vs_{k}"] = dict(rel_L1=L, dice=Dc)
                    ok = L["wins"] >= VAL_PASS_WINS and Dc["wins"] >= VAL_PASS_WINS
                    if who == "planted":
                        verdict &= ok
                    log(f"   {who} vs best {k}: rel L1 wins {L['wins']}/{L['n']} (median diff {L['median_diff']:+.4f}), "
                        f"Dice wins {Dc['wins']}/{Dc['n']} (median diff {Dc['median_diff']:+.4f})"
                        + ("" if who == "planted" else "   [information]"))
            res["verdict"] = "PASS" if verdict else "FAIL"
            log(f"   STRENGTH {strength:g} SCORE VALIDATION: {res['verdict']}  (planted must win >= {VAL_PASS_WINS}/6 on both)")
        summary[f"{strength:g}"] = res
    allpass = all(summary[k]["verdict"] == "PASS" for k in summary if k != "0")
    summary["overall"] = "PASS" if allpass else "FAIL"
    log("")
    log(f"  SCORE VALIDATION OVERALL: {summary['overall']}")
    json.dump(summary, open(OUT / "score_validation.json", "w"), indent=1, default=float)


def stage_real(coh, a, log):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if a.kappas != [KAPPA]:
        raise SystemExit("real data runs at kappa 0.1 only (user, 7 Nov 2026)")
    pids = sorted(coh)
    # Split rule (user, 7 Nov 2026, fixed before any real-data fit): random, but STRATIFIED so the patients with a
    # held-out middle scan (>= 3 visits) are spread across both halves. Within each stratum the order is a seeded
    # permutation; half 1 takes ceil(n3/2) of the 3+-visit patients and is topped up to floor(N/2) from the rest.
    rng = np.random.default_rng(a.seed)
    many = [str(p) for p in rng.permutation([p for p in pids if len(coh[p]["visits"]) >= 3])]
    two = [str(p) for p in rng.permutation([p for p in pids if len(coh[p]["visits"]) < 3])]
    k3 = (len(many) + 1) // 2
    k2 = len(pids) // 2 - k3
    halves = [sorted(many[:k3] + two[:k2]), sorted(many[k3:] + two[k2:])]
    log(f"   stratified split (seed {a.seed}): half1={halves[0]}  half2={halves[1]}  "
        f"(3+-visit patients: {sorted(set(many) & set(halves[0]))} | {sorted(set(many) & set(halves[1]))})")
    full = active_model(a)
    models = {"outward": Model([], []), "full": full, "shuffled": full, "rotated": full}
    dtag_of = {"outward": "real", "full": "real", "shuffled": "shuffled", "rotated": "rotated"}
    info = {p: coh[p] for p in pids}
    data = {"real": {p: (patient_data(p, coh[p]), coh[p]["days"][-1]) for p in pids}}
    for k, fn in PLACEBO.items():
        data[k] = {p: (fn(data["real"][p][0], p), data["real"][p][1]) for p in pids}
    treat = {p: treatment_record(p, coh[p]["visits"], coh[p]["days"], base.clinical_table()) for p in pids}
    folds = [(halves[0], halves[1]), (halves[1], halves[0])]

    # ---- up front: how many held-out middle frames each fold can actually score
    frames = {}
    for fi, (tr, te) in enumerate(folds):
        lst = []
        for p in te:
            D = data["real"][p][0]
            mA, mB = float(D["A"].sum()), float(D["B"].sum())
            for i, v in enumerate(coh[p]["visits"][1:-1]):
                mv = float(D["M"][i].sum())
                lst.append(dict(pid=p, visit=v, day=coh[p]["days"][i + 1], mass=mv, has_mass=mv > 0,
                                inside_AB_mass_range=bool(min(mA, mB) <= mv <= max(mA, mB))))
        frames[fi] = lst
        log(f"   fold {fi} test half {te}: {len(lst)} middle frames, {sum(x['has_mass'] for x in lst)} with tumour mass, "
            f"{sum(x['inside_AB_mass_range'] for x in lst)} with mass inside the A-B range "
            f"({', '.join(x['pid'] + ' v' + x['visit'] for x in lst) or 'none'})")
    R = Runner(a, log)
    plain = R.plain(pids, info, "real", "real")
    for fi in range(len(folds)):                       # plain solves are shared: link names
        prefix = f"real_f{fi}"
        for p in pids:
            for ext in (".npz", ".stats.npz", ".json"):
                src, dst = CKPT / f"real_{p}_plain{ext}", CKPT / f"{prefix}_{p}_plain{ext}"
                if src.exists() and not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        import shutil
                        shutil.copy(src, dst)
    out = dict(seed=a.seed, kappa=KAPPA, halves=halves, model_maps=dict(speed=full.speed, growth=full.growth),
               middle_frames=frames, folds={str(fi): {} for fi in range(len(folds))}, treatment=treat,
               rotation_placebo={p: data["rotated"][p][0]["rotation_info"] for p in pids},
               score_rule="PRIMARY: forward(A) under frozen weights, rel L1 + mass-matched Dice vs B and each middle "
                          "scan at its own day; V/V0 secondary (user, 7 Nov 2026)")

    # ---- every (fold, model) training runs concurrently on the one worker pool
    def job(fi, name):
        tr, te = folds[fi]
        prefix, dtag, m = f"real_f{fi}", dtag_of[name], models[name]
        st = R.train(name, m, tr, info, data[dtag], dtag, prefix, plain, KAPPA)
        te_res = R.test(name, m, st, te, info, data[dtag], dtag, prefix, plain)     # V/V0: secondary only
        return fi, name, st, te_res

    with ThreadPoolExecutor(len(folds) * len(models)) as ex:
        futs = [ex.submit(job, fi, n) for fi in range(len(folds)) for n in models]
        for f in as_completed(futs):
            fi, name, st, te_res = f.result()
            m = models[name]
            out["folds"][str(fi)][name] = dict(
                weights=dict(th=st["trace"][-1]["th"], b=st["trace"][-1]["b"],
                             names_th=["log_base_speed"] + m.speed, names_b=["base"] + m.growth),
                trace=[dict(th=t["th"], b=t["b"], step=t.get("step"), mean_V_over_V0=t.get("mean_V_over_V0"))
                       for t in st["trace"]],
                lam=st["lam"], train_converged=st["converged"], n_outer=len(st["trace"]) - 1, test_V_over_V0=te_res)
            log(f"   DONE fold {fi} {name}: th={np.round(st['trace'][-1]['th'], 3).tolist()} "
                f"b/yr={np.round(st['trace'][-1]['b'], 3).tolist()} converged={st['converged']}")
            json.dump(out, open(OUT / "real_results.json", "w"), indent=1)

    # ---- PRIMARY: forward predictions of B and of every middle scan, frozen weights, each patient held out once
    # Gate (order fixed by the user): no real-data primary score until the score passed on the fakes.
    vf = OUT / "score_validation.json"
    if not vf.exists() or json.load(open(vf)).get("overall") != "PASS":
        log("  primary scoring NOT run: score_validation.json missing or not PASS (training saved; rerun --real later)")
        return
    NAMES = ["B=A", "outward", "full", "shuffled", "rotated"]
    prim = {}
    for fi, (tr, te) in enumerate(folds):
        F = out["folds"][str(fi)]
        for p in te:
            vis, days = coh[p]["visits"], coh[p]["days"]
            Dr = data["real"][p][0]
            targets = [("B", vis[-1], days[-1], Dr["B"])] + [("mid", v, days[i + 1], Dr["M"][i]) for i, v in enumerate(vis[1:-1])]
            prim[p] = []
            for kind, v, day, Y in targets:
                if Y.sum() == 0:
                    prim[p].append(dict(kind=kind, visit=v, day=day, status="no tumour mass at this visit"))
                    continue
                sc = {"B=A": score2(predict(None, Dr, None, None, day), Y)}
                for n in NAMES[1:]:
                    w = F[n]["weights"]
                    sc[n] = score2(predict(models[n], data[dtag_of[n]][p][0], w["th"], w["b"], day), Y)
                prim[p].append(dict(kind=kind, visit=v, day=day, fold=fi, scores=sc))
    out["primary"] = prim

    def items(kind):
        return [(p, r) for p, lst in prim.items() for r in lst if r.get("kind") == kind and "scores" in r]

    for kind, title in (("B", "LAST SCAN B"), ("mid", "HELD-OUT MIDDLE SCANS (each at its own day)")):
        its = items(kind)
        log("")
        log(f"  PRIMARY: {title} -- forward(A) under frozen weights; rel L1 (lower better) | Dice (higher better)")
        log(f"   {'pid':>5s} {'visit':>5s} {'day':>4s} {'fold':>4s} " + " ".join(f"{n:>14s}" for n in NAMES) + "  treated-inside")
        for p, r in its:
            iv = treat[p]["intervals"][0]
            log(f"   {p:>5s} {r['visit']:>5s} {r['day']:4.0f} {r['fold']:>4d} "
                + " ".join(f"{r['scores'][n]['rel_L1']:7.3f}|{r['scores'][n]['dice']:.3f}" for n in NAMES)
                + f"  {'YES' if iv['treatment_inside'] else 'no'}")
        for p, lst in prim.items():
            for r in lst:
                if r.get("kind") == kind and "status" in r:
                    log(f"   {p:>5s} {r['visit']:>5s}: {r['status']}, not scorable")
        comp = {}
        for x, y in [("full", "outward"), ("full", "shuffled"), ("full", "rotated"), ("full", "B=A"),
                     ("outward", "B=A"), ("shuffled", "outward"), ("rotated", "outward")]:
            L = paired([r["scores"][x]["rel_L1"] for _, r in its], [r["scores"][y]["rel_L1"] for _, r in its], True)
            Dc = paired([r["scores"][x]["dice"] for _, r in its], [r["scores"][y]["dice"] for _, r in its], False)
            comp[f"{x}_vs_{y}"] = dict(rel_L1=L, dice=Dc)
            log(f"   {x:>8s} vs {y:<8s}: rel L1 wins {L['wins']}/{L['n']} median diff {L['median_diff']:+.4f} p={L['p']:.3f}"
                f" | Dice wins {Dc['wins']}/{Dc['n']} median diff {Dc['median_diff']:+.4f} p={Dc['p']:.3f}")
        out[f"primary_comparisons_{kind}"] = comp

    # ---- weights per refit round (growth and speed), full vs the placebos
    log("")
    log("  WEIGHTS PER REFIT ROUND (outer 0 = fit on the plain paths):")
    for fi in range(len(folds)):
        for n in ("full", "shuffled", "rotated"):
            F = out["folds"][str(fi)][n]
            log(f"   fold {fi} {n}: growth {F['weights']['names_b']} | speed {F['weights']['names_th']}")
            for k, t in enumerate(F["trace"]):
                log(f"      round {k:2d}: b/yr={np.round(t['b'], 3).tolist()}  th={np.round(t['th'], 3).tolist()}"
                    + (f"  mean V/V0={t['mean_V_over_V0']:.4f}" if t.get("mean_V_over_V0") is not None else ""))

    # ---- SECONDARY: held-out V/V0 (diagnostic only)
    log("")
    log("  SECONDARY (diagnostic only): held-out V/V0 under frozen weights")
    log(f"   {'pid':>5s} {'fold':>4s} " + " ".join(f"{n:>9s}" for n in models))
    for fi, (tr, te) in enumerate(folds):
        for p in te:
            log(f"   {p:>5s} {fi:>4d} " + " ".join(f"{out['folds'][str(fi)][n]['test_V_over_V0'][p]['V_over_V0']:9.4f}"
                                                  for n in models))
    out["verification"] = "primary forward scores complete"
    json.dump(out, open(OUT / "real_results.json", "w"), indent=1, default=float)


def ktag(a):
    """'' for the main analysis alone (kappa 0.1), else e.g. '_k0_1'."""
    return "" if a.kappas == [KAPPA] else "_k" + "_".join(f"{k:g}" for k in a.kappas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr", action="store_true")
    ap.add_argument("--positive", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--validate_score", action="store_true", help="validate the primary forward score on the fakes")
    ap.add_argument("--treatment", action="store_true", help="write the per-interval treatment record only")
    ap.add_argument("-P", type=int, default=4, help="parallel DR solves")
    ap.add_argument("--pos_pids", default="0007,0032,0036,0047,0124,0155")
    ap.add_argument("--strengths", default="0.25,0.5,1")
    ap.add_argument("--kappas", default="0.1", help="ridge = kappa x curvature; allowed 0, 0.1 (main), 1")
    ap.add_argument("--base_speed", type=float, default=0.04, help="planted outward speed exp(th0), mm/day")
    ap.add_argument("--base_growth", type=float, default=0.5, help="planted baseline growth b0, per year")
    ap.add_argument("--noise", type=float, default=0.10, help="multiplicative log-normal noise on synthetic B")
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--it_first", type=int, default=1500)
    ap.add_argument("--it_inner", type=int, default=300)
    ap.add_argument("--it_max", type=int, default=6000)
    ap.add_argument("--tol_inner", type=float, default=2e-4)
    ap.add_argument("--n_outer", type=int, default=12)
    ap.add_argument("--w_tol", type=float, default=1e-2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    a.kappas = [float(k) for k in a.kappas.split(",") if k]
    if any(k not in KAPPAS_ALLOWED for k in a.kappas):
        ap.error(f"--kappas must be from {KAPPAS_ALLOWED}")
    stage = ("corr" if a.corr else "positive" if a.positive else "real" if a.real
             else "validate_score" if a.validate_score else "treatment")
    logname = (f"positive_s{a.strengths.replace(',', '_')}{ktag(a)}" if stage == "positive"
               else f"{stage}{ktag(a)}" if stage == "real" else stage)
    logf = open(OUT / f"{logname}.log", "a", encoding="utf-8")

    def log(x):
        print(x, flush=True); logf.write(x + "\n"); logf.flush()

    coh, clin = cohort()
    log(f"=== {time.ctime()} stage={stage} cohort ({len(coh)} dated, eligible): {sorted(coh)}  maps={MAPS_VERSION}")
    if stage == "treatment" or stage == "corr":
        tr = {p: treatment_record(p, i["visits"], i["days"], clin) for p, i in coh.items()}
        json.dump(tr, open(OUT / "treatment_by_interval.json", "w"), indent=1)
        for p, r in tr.items():
            log(f"   {p}: " + " | ".join(f"{iv['interval']} {'TREATED' if iv['treatment_inside'] else 'untreated'}"
                                       f"{(' ' + '; '.join(iv['events'])) if iv['events'] else ''}" for iv in r["intervals"])
                + ("  [chemo started before A]" if r["chemo_started_before_A_maybe_ongoing"] else ""))
    if stage == "corr":
        stage_corr(coh, log)
    elif stage == "positive":
        stage_positive(coh, a, log)
    elif stage == "real":
        stage_real(coh, a, log)
    elif stage == "validate_score":
        stage_validate_score(coh, a, log)


if __name__ == "__main__":
    main()
