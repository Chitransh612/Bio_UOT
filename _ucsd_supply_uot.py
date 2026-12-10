"""
_ucsd_supply_uot.py  --  one-rule unbalanced dynamic OT: growth follows supply per cell
=======================================================================================
Replaces the four-rule prior of _ucsd_bio_uot.py (necrosis escape, crowding, vessel
attraction, logistic source) with ONE rule and ONE parameter:

    min_{rho,v,g,theta}  int_0^1 int  rho|v|^2 + alpha rho (g - theta L)^2
    s.t.  d_t rho + div(rho v) = g rho,   rho(0) = A,  rho(1) = B
    L(x) = log S(x),   S = [perf(x)/perf_healthy] / [cell(x)/cell_healthy]  /  median_healthy(same ratio)

i.e. v_bio = 0 and g_bio = theta log S. theta > 0: cells grow faster where supply per cell is
higher (dense tissue -> many cells share the supply -> hypoxia -> slow growth). theta = 0 is plain
Wasserstein-Fisher-Rao OT. S = 1 means "supply per cell equal to this patient's healthy brain"
(same definition as RPMETHOD.md section 6.6).

Imported unchanged from _ucsd_bio_uot.py: data loaders, density/mask definitions, crop and
coarsening, the Douglas-Rachford solver (BioUOT), the convergence loop, and held-out scoring.
Nothing from the four old rules is used.

Perfusion. Supply is carried by blood flow, not by barrier leak, so perfusion = CBF.
  main            : DSC CBF (CBF_svd), available for every patient at visit A
  supply_asl      : ASL CBF, sensitivity, only where ASL exists at visit A (14 of 37); not substituted
Per patient, after ONE plain-UOT solve, these one-parameter fits are run, each warm-started from it:
  supply          : L = log S (DSC)                                   <- the hypothesis
  mirrored        : L flipped superior-inferior (array axis 0; volumes are I-L-A)   wrong-anatomy null
  density_only    : L = -log(cell/cell_healthy)   (perfusion held at healthy)  plain logistic crowding
  perfusion_only  : L = log(perf/perf_healthy)    (cellularity held at healthy)
  supply_asl      : L = log S with ASL perfusion (if available)
Both maps are smoothed (Gaussian sigma 3 mm) at 1 mm, normalised by their healthy-brain medians
(brain, outside all BraTS labels, both maps > 0), floored at 0.01 of healthy, and log S is clipped
to [-3, 3] (S in [0.05, 20]); the clipped fraction inside the ROI is reported. L is computed at
visit A only and block-averaged to the 3 mm solver grid.

Intercept pass (Nov 2026 review): with g_bio = theta L and no intercept, theta also absorbs the patient's net
growth/shrinkage times the mean of L. Variants with an intercept, g_bio = b0 + theta L, fitted by 2x2 closed-form
weighted least squares (b0-only for the baseline), warm-started from the SAVED plain solve:
  b0_only, supply_b0, density_only_b0, perfusion_only_b0
  shuffled_b0 : supply L permuted within the ROI (speckle; easy null)
  rotated_b0  : supply L rotated about the A centroid (>= 60 deg, redrawn until |r(real, rotated)| < 0.3 in the
                ROI, at most 200 draws; the achieved r is recorded) -- replaces the mirrored null
  (no-intercept "shuffled" and "rotated" also exist.) Plain DR states are saved to %LOCALAPPDATA%/gbm_supply_uot_ckpt.
  python _ucsd_supply_uot.py --species cellular_total --tag _intercept --variants b0_only,supply_b0,...

Run:  python _ucsd_supply_uot.py --species cellular_total --pids 0025
      python _ucsd_supply_uot.py --species cellular_total --summarise
"""
import argparse
import json
import os
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage

import _ucsd_bio_uot as base
from _ucsd_bio_uot import (BioUOT, SPECIES, UCSD, acquisition_days, clinical_table, coarsen, converge,
                           crop_box, density, frame, mass_matched_time, multi_visit_patients, nii, score,
                           species_mask, treatment_flags)

OUT = base.REPO / "outputs" / "ucsd_supply_uot"
NEEDED = ["RSI_Cell", "BraTS_tumor_seg", "T1pre", "CBF_svd"]
VARIANTS = ["supply", "mirrored", "density_only", "perfusion_only", "supply_asl"]
NULLS = ["shuffled", "rotated"]                                   # no-intercept placebos for supply
B0_VARIANTS = ["b0_only", "supply_b0", "density_only_b0", "perfusion_only_b0", "shuffled_b0", "rotated_b0"]
B0_SOURCE = {"b0_only": "supply", "supply_b0": "supply", "density_only_b0": "density_only",
             "perfusion_only_b0": "perfusion_only", "shuffled_b0": "shuffled", "rotated_b0": "rotated"}
ALL_VARIANTS = VARIANTS + NULLS + B0_VARIANTS
CKPT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "gbm_supply_uot_ckpt"
LCLIP = 3.0
VERIFY_KEYS = ("supply", "supply_asl", "density_only", "b0_only", "supply_b0", "rotated_b0")
FLOOR = 0.01


def has(pid, v, mod):
    return (UCSD / f"UCSD-PTGBM-{pid}_{v}" / f"UCSD-PTGBM-{pid}_{v}_{mod}.nii.gz").exists()


def eligibility(pid, visits, species):
    for m in NEEDED:
        if not has(pid, visits[0], m):
            return f"missing {m} at visit A ({visits[0]})"
    for v in visits:
        for m in ("RSI_Cell", SPECIES[species][1]):
            if not has(pid, v, m):
                return f"missing {m} at visit {v}"
    for v in (visits[0], visits[-1]):
        if not species_mask(pid, v, species).any():
            _, mf, lab = SPECIES[species]
            return f"empty {mf}{'' if lab is None else f' label {lab}'} ({species}) at endpoint visit {v}"
    return None


def supply_maps(pid, vA, box, f):
    """log-maps at visit A on the coarse grid: supply (DSC), supply (ASL or None), density, perfusion."""
    rsi = nii(pid, vA, "RSI_Cell")
    brats = nii(pid, vA, "BraTS_tumor_seg")
    brain = (nii(pid, vA, "T1pre") > 0) | (rsi > 0)
    cell = ndimage.gaussian_filter(np.clip(rsi, 0, None), 3.0)

    def norm(x, healthy):
        return np.maximum(x / float(np.median(x[healthy])), FLOOR)

    def perf_map(mod):
        return ndimage.gaussian_filter(np.clip(nii(pid, vA, mod), 0, None), 3.0)

    out, info = {}, {}
    dsc = perf_map("CBF_svd")
    hD = brain & (brats == 0) & (dsc > 0) & (cell > 0)
    c, p = norm(cell, hD), norm(dsc, hD)
    S = p / c
    S = S / float(np.median(S[hD]))
    out["supply"] = np.log(S)
    out["density_only"] = -np.log(c)
    out["perfusion_only"] = np.log(p)
    if has(pid, vA, "ASL_CBF"):
        asl = perf_map("ASL_CBF")
        hA = brain & (brats == 0) & (asl > 0) & (cell > 0)
        SA = norm(asl, hA) / norm(cell, hA)
        out["supply_asl"] = np.log(SA / float(np.median(SA[hA])))
    else:
        out["supply_asl"] = None
    for k in list(out):
        if out[k] is not None:
            out[k] = coarsen(np.clip(out[k], -LCLIP, LCLIP)[box], f)
    return out


def shuffle_within(L, roi, pid):
    rng = np.random.default_rng(zlib.crc32(f"supply-shuffle:{pid}".encode()))
    idx = np.where(roi.ravel())[0]
    x = L.ravel().copy()
    x[idx] = x[rng.permutation(idx)]
    return x.reshape(L.shape)


def rotate_about(L, roi, c, pid, min_angle_deg=60.0, max_abs_r=0.3, tries=200):
    """Random 3-D rotation about c (coarse index units); redraw until |r(real, rotated)| < max_abs_r in the ROI."""
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(zlib.crc32(f"supply-rotate:{pid}".encode()))
    c = np.asarray(c, float).reshape(3, 1)
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in L.shape], indexing="ij")).reshape(3, -1)
    best = None
    for i in range(tries):
        R = Rotation.random(random_state=rng)
        ang = float(np.degrees(R.magnitude()))
        if ang < min_angle_deg:
            continue
        y = ndimage.map_coordinates(L, R.as_matrix().T @ (grid - c) + c, order=1, mode="nearest").reshape(L.shape)
        r = float(np.corrcoef(L[roi], y[roi])[0, 1]) if np.std(y[roi]) > 0 else 0.0
        if best is None or abs(r) < abs(best[1]):
            best = (y, r, ang, i + 1)
        if abs(r) < max_abs_r:
            break
    return best[0], dict(angle_deg=best[2], r_real_vs_rotated=best[1], draws=best[3], met_rule=abs(best[1]) < max_abs_r)


def clipped_in_tumour(pid, vA, A1, B1):
    """Fraction of L clipped at +-LCLIP INSIDE the tumour mass, at 1 mm before coarsening:
    voxel fraction over (A>0 | B>0), and mass-weighted by A+B."""
    rsi = nii(pid, vA, "RSI_Cell")
    brats = nii(pid, vA, "BraTS_tumor_seg")
    brain = (nii(pid, vA, "T1pre") > 0) | (rsi > 0)
    cell = ndimage.gaussian_filter(np.clip(rsi, 0, None), 3.0)
    dsc = ndimage.gaussian_filter(np.clip(nii(pid, vA, "CBF_svd"), 0, None), 3.0)
    hD = brain & (brats == 0) & (dsc > 0) & (cell > 0)
    c = np.maximum(cell / float(np.median(cell[hD])), FLOOR)
    p = np.maximum(dsc / float(np.median(dsc[hD])), FLOOR)
    S = p / c
    raw = dict(supply=np.log(S / float(np.median(S[hD]))), density_only=-np.log(c), perfusion_only=np.log(p))
    m = (A1 > 0) | (B1 > 0)
    w = (A1 + B1)[m]
    out = {}
    for k, L in raw.items():
        cl = np.abs(L[m]) >= LCLIP
        out[k] = dict(voxel_fraction=float(cl.mean()), mass_weighted=float((w * cl).sum() / w.sum()),
                      fraction_high=float((L[m] >= LCLIP).mean()), fraction_low=float((L[m] <= -LCLIP).mean()))
    return out


def fit_b0_theta(V, L, sa, with_theta=True):
    """Closed-form weighted LS for g_bio = b0 + theta L on a fixed path (2x2; 1x1 when with_theta=False)."""
    r, n = V[0].sum(0), V[4].sum(0) / sa
    if not with_theta:
        return float(n.sum() / r.sum()), 0.0
    G = np.array([[r.sum(), (r * L).sum()], [(r * L).sum(), (r * L * L).sum()]])
    rhs = np.array([n.sum(), (n * L).sum()])
    b0, th = np.linalg.solve(G, rhs)
    return float(b0), float(th)


def fit_intercept_variant(S, w0, V0, Vy0, L, a, log, name, with_theta=True):
    """Block-coordinate descent on (path, b0, theta) for g_bio = b0 + theta L, warm-started from the plain solve."""
    t0 = time.time()
    w, Vy, b0, th, Vk = w0, Vy0, 0.0, 0.0, V0
    trace = [dict(b0=0.0, theta=0.0, violation=V0)]
    step, ok_inner = np.inf, False

    def small():
        return step < a.theta_tol * (1 + max(abs(th), abs(b0)))
    for k in range(a.n_outer):
        b_new, th_new = fit_b0_theta(Vy, L, S.sa, with_theta)
        step = max(abs(b_new - b0), abs(th_new - th))
        b0, th = b_new, th_new
        S.set_prior(np.zeros((3,) + S.N), b0 + th * L)
        w, Uy, Vy, Vk, it, rel = converge(S, w, a.tol_inner, a.it_inner, a.it_max, scale=V0)
        ok_inner = rel < a.tol_inner
        trace.append(dict(b0=b0, theta=th, violation=Vk, iters=it, rel_change=rel))
        log(f"    [{name}] outer {k}: b0={b0:+.4f} theta={th:+.4f} violation={Vk:.4f} step={step:.2e} iters={it} "
            f"rel={rel:.1e} {time.time()-t0:.0f}s")
        if small():
            break
    conv = small()
    mono = all(trace[i + 1]["violation"] <= trace[i]["violation"] + 10 * a.tol_inner * V0 for i in range(len(trace) - 1))
    status = "ok" if (conv and ok_inner and mono and Vk <= V0) else (
        f"NOT CONVERGED (params_converged={conv}, final_solve={ok_inner}, monotone={mono}, Vhat<=V0={Vk <= V0})")
    S.set_prior(np.zeros((3,) + S.N), np.zeros(S.N))
    return dict(b0=b0, theta=th, Vhat=Vk, fraction_explained=1 - Vk / V0, status=status, trace=trace,
                path=Uy[0].copy())


def fit_theta(V, L, sa):
    r, n = V[0], V[4]
    return float(((n.sum(0) / sa) * L).sum() / (r.sum(0) * L ** 2).sum())


def fit_variant(S, w0, V0, Vy0, L, a, log, name):
    """Block-coordinate descent on (path, theta) for g_bio = theta L, warm-started from the plain solve."""
    t0 = time.time()
    w, Vy, th, Vk = w0, Vy0, 0.0, V0
    trace = [dict(theta=0.0, violation=V0)]
    step, ok_inner = np.inf, False
    for k in range(a.n_outer):
        th_new = fit_theta(Vy, L, S.sa)
        step, th = abs(th_new - th), th_new
        S.set_prior(np.zeros((3,) + S.N), th * L)
        w, Uy, Vy, Vk, it, rel = converge(S, w, a.tol_inner, a.it_inner, a.it_max, scale=V0)
        ok_inner = rel < a.tol_inner
        trace.append(dict(theta=th, violation=Vk, iters=it, rel_change=rel))
        log(f"    [{name}] outer {k}: theta={th:+.4f} violation={Vk:.4f} step={step:.2e} iters={it} "
            f"rel={rel:.1e} {time.time()-t0:.0f}s")
        if step < a.theta_tol * (1 + abs(th)):
            break
    conv = step < a.theta_tol * (1 + abs(th))
    mono = all(trace[i + 1]["violation"] <= trace[i]["violation"] + 10 * a.tol_inner * V0
               for i in range(len(trace) - 1))
    status = "ok" if (conv and ok_inner and mono and Vk <= V0) else (
        f"NOT CONVERGED (theta_converged={conv}, final_solve={ok_inner}, monotone={mono}, Vhat<=V0={Vk <= V0})")
    S.set_prior(np.zeros((3,) + S.N), np.zeros(S.N))
    return dict(theta=th, Vhat=Vk, fraction_explained=1 - Vk / V0, status=status, trace=trace,
                path=Uy[0].copy())


def run_patient(pid, visits, clin, a, log):
    f, T = a.h, a.T
    vA, vB, mids = visits[0], visits[-1], visits[1:-1]
    days = acquisition_days(pid, visits, clin)
    flags = treatment_flags(pid, visits, days, clin)
    log(f"[{pid}] visits={visits} days={days} flags={flags}")

    rsiA = nii(pid, vA, "RSI_Cell")
    ref = float(np.median(rsiA[rsiA > 0]))
    A1, B1 = density(pid, vA, ref, a.species), density(pid, vB, ref, a.species)
    M1 = [density(pid, v, ref, a.species) for v in mids]
    box = crop_box([A1 > 0, B1 > 0] + [m > 0 for m in M1], margin=12, f=f, shape=A1.shape)
    A, B = coarsen(A1[box], f), coarsen(B1[box], f)
    M = [coarsen(m[box], f) for m in M1]
    Lmaps = supply_maps(pid, vA, box, f)
    Lmaps["mirrored"] = Lmaps["supply"][::-1].copy()
    roi = ndimage.binary_dilation((A > 0) | (B > 0), iterations=2)
    rot_info = None
    if any(v in a.variants for v in ("shuffled", "rotated", "shuffled_b0", "rotated_b0")):
        c1 = np.asarray(ndimage.center_of_mass(A1), float)
        cc = (c1 - np.array([b.start for b in box]) - (f - 1) / 2) / f        # A centroid in coarse index units
        Lmaps["shuffled"] = shuffle_within(Lmaps["supply"], roi, pid)
        Lmaps["rotated"], rot_info = rotate_about(Lmaps["supply"], roi, cc, pid)
    w_roi = (A + B)[roi]
    L_stats = {k: (None if L is None else dict(
        mass_weighted_mean=float((L[roi] * w_roi).sum() / w_roi.sum()), roi_mean=float(L[roi].mean()),
        roi_sd=float(L[roi].std()), clipped_fraction=float((np.abs(L[roi]) >= LCLIP - 1e-9).mean())))
        for k, L in Lmaps.items()}
    log(f"   grid {A.shape} x T={T}; mass A={A.sum()*f**3:.0f} B={B.sum()*f**3:.0f}; "
        f"log S (DSC) on ROI: mean {L_stats['supply']['roi_mean']:+.2f} sd {L_stats['supply']['roi_sd']:.2f}, "
        f"tumour-mass-weighted {L_stats['supply']['mass_weighted_mean']:+.2f}; ASL "
        f"{'available' if Lmaps['supply_asl'] is not None else 'NOT available'}")

    alpha = (a.delta / f) ** 2
    S = BioUOT(A, B, T, alpha)
    t0 = time.time()
    ck = CKPT / f"{a.species}_{pid}_plain_h{f}_T{T}_d{a.delta:g}.npz"
    if ck.exists():                      # warm start from the SAVED plain solve (same species, grid, T, delta)
        z = np.load(ck)
        if tuple(z["shape"]) != A.shape:
            raise RuntimeError(f"saved plain solve for {pid} has grid {tuple(z['shape'])}, expected {A.shape}")
        w0 = tuple(z[f"w{i}"].astype(np.float64) for i in range(10))
        w0, U0, Vy0 = S.iterate(w0, 1)
        V0, it, rel = S.violation(Vy0), int(z["it"]), float(z["rel"])
        log(f"    plain UOT LOADED from {ck.name}: violation={V0:.4f} (saved {float(z['V0']):.4f}) iters={it} "
            f"rel_change={rel:.1e}")
    else:
        w0, U0, Vy0, V0, it, rel = converge(S, S.init_state(), a.tol, a.it_first, a.it_max)
        CKPT.mkdir(parents=True, exist_ok=True)
        tmp = CKPT / (ck.stem + ".tmp.npz")
        np.savez(tmp, shape=np.array(A.shape), V0=V0, it=it, rel=rel,
                 **{f"w{i}": x.astype(np.float32) for i, x in enumerate(w0)})
        os.replace(tmp, ck)
        log(f"    plain UOT (theta=0): violation={V0:.4f} iters={it} rel_change={rel:.1e} "
            f"|div|={np.abs(S.div(U0)).mean():.1e} {time.time()-t0:.0f}s  (state saved)")
    plain_ok = rel < a.tol
    path0 = U0[0].copy()

    unit = f ** 2 * f ** 3
    rec = dict(visits=visits, days=days, flags=flags, grid=list(A.shape), box=[[b.start, b.stop] for b in box],
               mass_A=float(A.sum() * f ** 3), mass_B=float(B.sum() * f ** 3),
               log_mass_ratio=float(np.log(B.sum() / A.sum())), L_stats=L_stats,
               violation_plain_uot=V0 * unit, plain_status="ok" if plain_ok else f"NOT CONVERGED (rel={rel:.1e})",
               fits={})
    if rot_info is not None:
        rec["rotation_placebo"] = rot_info
    if any(v in a.variants for v in B0_VARIANTS):
        rec["clipped_in_tumour"] = clipped_in_tumour(pid, vA, A1, B1)
    paths = {}
    for name in a.variants:
        if name in B0_VARIANTS:
            r = fit_intercept_variant(S, w0, V0, Vy0, Lmaps[B0_SOURCE[name]], a, log, name,
                                      with_theta=(name != "b0_only"))
            paths[name] = r.pop("path")
            dl = days[-1] if days else None
            r["b0_per_day"] = r["b0"] / dl if dl else None
            r["theta_per_day"] = r["theta"] / dl if dl else None
            r["violation"] = r["Vhat"] * unit
            rec["fits"][name] = r
            log(f"   [{name}] b0={r['b0']:+.4f} theta={r['theta']:+.4f} explained={r['fraction_explained']:.4f} "
                f"status={r['status']}")
            continue
        L = Lmaps[name]
        if L is None:
            rec["fits"][name] = dict(status="not available: no ASL_CBF at visit A")
            log(f"   [{name}] not available (no ASL at visit A)")
            continue
        r = fit_variant(S, w0, V0, Vy0, L, a, log, name)
        paths[name] = r.pop("path")
        r["theta_per_day"] = r["theta"] / days[-1] if days else None
        r["violation"] = r["Vhat"] * unit
        rec["fits"][name] = r
        log(f"   [{name}] theta={r['theta']:+.4f} explained={r['fraction_explained']:.4f} status={r['status']}")

    rec["verification"] = []
    for v, Mv in zip(mids, M):
        if days is None:
            rec["verification"].append(dict(visit=v, status="not verifiable: acquisition days unknown")); continue
        if Mv.sum() == 0:
            rec["verification"].append(dict(visit=v, status=f"held-out visit has no {a.species} mass")); continue
        t = days[visits.index(v)] / days[-1]
        preds = dict(plain_uot=frame(path0, t), linear_interp=(1 - t) * A + t * B, A_unchanged=A, B_already=B)
        for k in VERIFY_KEYS:
            if k in paths:
                preds[k] = frame(paths[k], t)
        sc = {k: score(p, Mv) for k, p in preds.items()}
        P = dict(plain_uot=path0, linear_interp=np.stack([(1 - u) * A + u * B for u in np.linspace(0, 1, T + 1)]),
                 **{k: paths[k] for k in VERIFY_KEYS if k in paths})
        mm = {}
        for k, p in P.items():
            tm = mass_matched_time(p, Mv.sum())
            mm[k] = dict(t=tm, **score(frame(p, tm), Mv)) if tm is not None else dict(
                t=None, status="path mass never reaches true mass")
        rec["verification"].append(dict(visit=v, day=days[visits.index(v)], t=t, mass_true=float(Mv.sum() * f ** 3),
                                        scores=sc, mass_matched=mm))
        np.savez_compressed(OUT / f"p{pid}_v{v}_frames{a.tag}.npz", true=Mv, **preds)
        log(f"   VERIFY v{v} day {days[visits.index(v)]:.0f} (t={t:.3f}): " + "  ".join(
            f"{k}: Dice={x['dice_mass_matched']:.3f} L1={x['rel_L1']:.3f} mass={x['mass_ratio']:.2f}"
            for k, x in sc.items()))
    np.savez_compressed(OUT / f"p{pid}_paths{a.tag}.npz", plain=path0, **paths,
                        **{f"L_{k}": L for k, L in Lmaps.items() if L is not None})
    return rec


def confound_section(ok, tag):
    """No-intercept theta vs net growth: with g_bio = theta L and no intercept, uniform net growth G
    (= log mass ratio per interval) alone gives theta_uniform = G * sum(r L) / sum(r L^2), r = time-mean plain path.
    Report corr(theta, G * mass-weighted mean L) as asked, theta_uniform, and the clipped fraction of L in the tumour."""
    from scipy.stats import pearsonr, spearmanr
    L = ["NO-INTERCEPT CONFOUND: theta (no intercept) vs net growth x mean L", "",
         f"{'pid':5} {'variant':>15} {'theta':>8} {'G=logB/A':>9} {'Lbar_w':>7} {'G*Lbar':>8} {'theta_unif':>10} "
         f"{'clip%vox':>8} {'clip%mass':>9}"]
    rows = defaultdict(list)
    for p, r in ok.items():
        if "clipped_in_tumour" not in r:
            vA, vB = r["visits"][0], r["visits"][-1]
            rsiA = nii(p, vA, "RSI_Cell")
            ref = float(np.median(rsiA[rsiA > 0]))
            sp = r["config"]["species"]
            r["clipped_in_tumour"] = clipped_in_tumour(p, vA, density(p, vA, ref, sp), density(p, vB, ref, sp))
        pf = OUT / f"p{p}_paths{tag}.npz"
        z = np.load(pf) if pf.exists() else None
        for v in ("supply", "density_only", "perfusion_only"):
            x = r["fits"].get(v, {})
            if "theta" not in x:
                continue
            G = r["log_mass_ratio"]
            Lb = r["L_stats"][v]["mass_weighted_mean"]
            tu = float("nan")
            if z is not None and f"L_{v}" in z.files:
                rr, Lm = z["plain"].mean(0), z[f"L_{v}"]
                tu = G * float((rr * Lm).sum() / (rr * Lm ** 2).sum())
            c = r["clipped_in_tumour"][v]
            rows[v].append((x["theta"], G * Lb, tu))
            L.append(f"{p:5} {v:>15} {x['theta']:+8.3f} {G:+9.3f} {Lb:+7.2f} {G * Lb:+8.3f} {tu:+10.3f} "
                     f"{100 * c['voxel_fraction']:7.1f}% {100 * c['mass_weighted']:8.1f}%")
    L.append("")
    for v, xs in rows.items():
        a = np.array(xs)
        if len(a) >= 4:
            pr, ps = pearsonr(a[:, 0], a[:, 1]), spearmanr(a[:, 0], a[:, 1])
            ok_u = np.isfinite(a[:, 2])
            pu = pearsonr(a[ok_u, 0], a[ok_u, 2]) if ok_u.sum() >= 4 else None
            L.append(f"{v}: n={len(a)}  corr(theta, G*Lbar) Pearson r={pr[0]:+.2f} (p={pr[1]:.3f}) Spearman "
                     f"rho={ps[0]:+.2f} (p={ps[1]:.3f})"
                     + (f"  | corr(theta, theta_uniform) r={pu[0]:+.2f} (p={pu[1]:.3f})" if pu else ""))
    L.append("  theta_uniform = the no-intercept theta that UNIFORM growth alone would produce; if theta tracks it,")
    L.append("  theta mostly measures net growth, not where growth happens.")
    L.append("")
    return L


def intercept_section(ok, ex):
    """g_bio = b0 + theta L. The question is whether theta adds anything beyond b0 (uniform growth)."""
    from scipy.stats import binomtest, wilcoxon
    L = ["INTERCEPT FITS: g_bio = b0 + theta L  (b0, theta per interval / explained; * = not converged)", "",
         f"{'pid':5} {'days':>5} " + " ".join(f"{v[:17]:>22}" for v in B0_VARIANTS)]
    for p, r in ok.items():
        cells = []
        for v in B0_VARIANTS:
            x = r["fits"].get(v)
            cells.append(f"{'n/a':>22}" if x is None else
                         f"{x['b0']:+.2f},{x['theta']:+.2f}/{x['fraction_explained']:.3f}{'' if x['status'] == 'ok' else '*'}")
        L.append(f"{p:5} {(r['days'] or [0, float('nan')])[-1]:5.0f} " + " ".join(f"{c:>22}" for c in cells))
    L.append("")
    for v1, v2 in [("supply_b0", "b0_only"), ("supply_b0", "rotated_b0"), ("supply_b0", "shuffled_b0"),
                   ("supply_b0", "density_only_b0"), ("supply_b0", "perfusion_only_b0"),
                   ("density_only_b0", "b0_only"), ("perfusion_only_b0", "b0_only")]:
        for conv in (False, True):
            ps = [p for p in ok if ex(p, v1)[0] is not None and ex(p, v2)[0] is not None
                  and (not conv or (ex(p, v1)[1] and ex(p, v2)[1]))]
            if not ps:
                continue
            a1 = np.array([ex(p, v1)[0] for p in ps]); a2 = np.array([ex(p, v2)[0] for p in ps])
            pv = wilcoxon(a1, a2).pvalue if len(ps) >= 5 and np.any(a1 != a2) else float("nan")
            L.append(f"{v1} vs {v2}{' (both converged)' if conv else ''}: n={len(ps)} first better {int((a1 > a2).sum())} "
                     f"median gain {np.median(a1 - a2):+.4f} p={pv:.3f}")
    for v in B0_VARIANTS[1:]:
        th = [ok[p]["fits"][v]["theta"] for p in ok if v in ok[p]["fits"]]
        if th:
            L.append(f"theta {v}: n={len(th)} positive {sum(t > 0 for t in th)} "
                     f"p={binomtest(sum(t > 0 for t in th), len(th)).pvalue:.4f} median {np.median(th):+.3f}/interval")
    rp = [ok[p]["rotation_placebo"] for p in ok if "rotation_placebo" in ok[p]]
    if rp:
        L.append(f"rotation placebo: |r(real, rotated)| < 0.3 met in {sum(x['met_rule'] for x in rp)}/{len(rp)}; "
                 f"worst r {max(rp, key=lambda x: abs(x['r_real_vs_rotated']))['r_real_vs_rotated']:+.2f}")
    L.append("")
    return L


def summarise(pids, tag, log):
    from scipy.stats import binomtest, wilcoxon
    recs, missing = {}, []
    for p in pids:
        fp = OUT / f"p{p}{tag}.json"
        (recs.__setitem__(p, json.load(open(fp))) if fp.exists() else missing.append(p))
    ok = {p: r for p, r in recs.items() if "excluded" not in r}
    L = [f"patients: {len(pids)}; fitted: {len(ok)}; excluded: {len(recs) - len(ok)}; NOT RUN: {missing}"]
    L += [f"  excluded {p}: {r['excluded']}" for p, r in recs.items() if "excluded" in r]
    L.append("")
    hdr = f"{'pid':5} {'days':>5} {'logS_w':>7} " + " ".join(f"{v[:10]:>11}" for v in VARIANTS) + "   (theta / explained)"
    L.append(hdr)
    for p, r in ok.items():
        cells = []
        for v in VARIANTS:
            x = r["fits"].get(v)
            cells.append(f"{'n/a':>11}" if x is None or "theta" not in x else
                         f"{x['theta']:+5.2f}/{x['fraction_explained']:.2f}{'' if x['status'] == 'ok' else '*'}")
        L.append(f"{p:5} {(r['days'] or [0, float('nan')])[-1]:5.0f} {r['L_stats']['supply']['mass_weighted_mean']:+7.2f} "
                 + " ".join(f"{c:>11}" for c in cells))
    L.append("  * = fit NOT CONVERGED")
    L.append("")

    def ex(p, v):
        x = ok[p]["fits"].get(v, {})
        return x.get("fraction_explained"), x.get("status") == "ok"

    def pair(v1, v2, conv_only=False):
        ps = [p for p in ok if ex(p, v1)[0] is not None and ex(p, v2)[0] is not None
              and (not conv_only or (ex(p, v1)[1] and ex(p, v2)[1]))]
        a1 = np.array([ex(p, v1)[0] for p in ps]); a2 = np.array([ex(p, v2)[0] for p in ps])
        pv = wilcoxon(a1, a2).pvalue if len(ps) >= 5 and np.any(a1 != a2) else float("nan")
        return f"{v1} vs {v2}{' (both converged)' if conv_only else ''}: n={len(ps)} first better {int((a1 > a2).sum())} " \
               f"median {np.median(a1):.3f} vs {np.median(a2):.3f} p={pv:.3f}"
    for v2 in ("mirrored", "density_only", "perfusion_only"):
        L.append(pair("supply", v2)); L.append(pair("supply", v2, True))
    L.append(pair("supply_asl", "supply"))
    L.append("")
    for v in VARIANTS:
        th = [ok[p]["fits"][v]["theta"] for p in ok if "theta" in ok[p]["fits"].get(v, {})]
        tpd = [ok[p]["fits"][v]["theta_per_day"] * 30 for p in ok
               if "theta" in ok[p]["fits"].get(v, {}) and ok[p]["fits"][v]["theta_per_day"] is not None]
        if th:
            L.append(f"theta {v}: n={len(th)} positive {sum(t > 0 for t in th)} "
                     f"p={binomtest(sum(t > 0 for t in th), len(th)).pvalue:.4f} median {np.median(th):+.3f}/interval; "
                     f"per 30 d n={len(tpd)} median {np.median(tpd) if tpd else float('nan'):+.4f}")
    L.append("")
    L += confound_section(ok, tag)
    if any(v in r["fits"] for r in ok.values() for v in B0_VARIANTS):
        L += intercept_section(ok, ex)
    L.append("")
    L.append("held-out verification at clock time (Dice mass-matched / rel L1 / mass ratio)")
    wins_L1, wins_D, n = defaultdict(int), defaultdict(int), 0
    for p, r in ok.items():
        for v in r["verification"]:
            if "scores" not in v:
                L.append(f"  {p} v{v['visit']}: {v['status']}"); continue
            n += 1
            sc = v["scores"]
            wins_L1[min(sc, key=lambda k: sc[k]["rel_L1"])] += 1
            wins_D[max(sc, key=lambda k: sc[k]["dice_mass_matched"])] += 1
            L.append(f"  {p} v{v['visit']} day {v['day']:.0f} t={v['t']:.2f}: " + " | ".join(
                f"{k} {x['dice_mass_matched']:.3f}/{x['rel_L1']:.3f}/{x['mass_ratio']:.2f}" for k, x in sc.items()))
    L.append(f"  best by L1 over {n} frames: {dict(wins_L1)}; best by Dice: {dict(wins_D)}")
    txt = "\n".join(L)
    log(txt)
    (OUT / f"summary{tag}.txt").write_text(txt, encoding="utf-8")
    json.dump(recs, open(OUT / f"results{tag}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", choices=["cellular_total", "cellular"], required=True)
    ap.add_argument("--pids", default="")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--h", type=int, default=3)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--it_first", type=int, default=1500)
    ap.add_argument("--it_inner", type=int, default=300)
    ap.add_argument("--it_max", type=int, default=6000)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--tol_inner", type=float, default=2e-4)
    ap.add_argument("--n_outer", type=int, default=15)
    ap.add_argument("--theta_tol", type=float, default=1e-2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    a.variants = [v for v in a.variants.split(",") if v]
    bad = set(a.variants) - set(ALL_VARIANTS)
    if bad:
        ap.error(f"unknown variants {bad}")

    global OUT
    OUT = OUT / a.species
    OUT.mkdir(parents=True, exist_ok=True)
    name = "summary" if a.summarise else ("run_" + "_".join(p for p in a.pids.split(",") if p) if a.pids else "run")
    logf = open(OUT / f"{name}{a.tag}.log", "w", encoding="utf-8")

    def log(x):
        print(x, flush=True); logf.write(x + "\n"); logf.flush()

    clin, allv = clinical_table(), multi_visit_patients()
    pids = [p for p in a.pids.split(",") if p] or sorted(allv)
    log(f"=== {time.ctime()} species={a.species} h={a.h} T={a.T} delta={a.delta} variants={a.variants} n={len(pids)}")
    if a.summarise:
        summarise(pids, a.tag, log); return
    for p in pids:
        r = eligibility(p, allv[p], a.species)
        if r:
            log(f"EXCLUDED {p}: {r}")
            json.dump({"excluded": r, "visits": allv[p]}, open(OUT / f"p{p}{a.tag}.json", "w"), indent=1)
            continue
        rec = run_patient(p, allv[p], clin, a, log)
        rec["config"] = vars(a)
        json.dump(rec, open(OUT / f"p{p}{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
