"""
_ucsd_bio_uot.py  --  biology-regularised unbalanced dynamic OT on UCSD-PTGBM
=============================================================================
Written from scratch (Nov 2026). Imports nothing from earlier UCSD scripts and
reads nothing they produced: inputs are only the raw UCSD-PTGBM NIfTIs and
clinical_data_TCIA.csv. No cached results, no silent fallbacks: eligibility is
checked up front, every exclusion is reported with its reason, and anything
unexpected raises.

Experiment (per patient with >= 2 visits)
  A = first visit, B = last visit, t in [0,1]. Intermediate visits are HELD OUT
  and used only to verify the path at their acquisition time t* = day/day_last.

    min_{rho,v,g,theta}  int_0^1 int  rho|v - v_bio|^2 + alpha rho (g - g_bio)^2
    s.t.  d_t rho + div(rho v) = g rho,   rho(0) = A,  rho(1) = B
    v_bio = th1 w_nec + th2 w_crowd + th3 w_vessel,      g_bio = th4 s

  theta = 0 is plain Wasserstein-Fisher-Rao (unbalanced) OT.

Numerics
  With m = rho v, n = sqrt(alpha) rho g:
      rho|v-w|^2 + alpha rho (g-q)^2 = (|m|^2+n^2)/rho - 2 m.w - 2 sqrt(alpha) n q + rho(|w|^2+alpha q^2)
  i.e. the prior adds a LINEAR term to the WFR functional. Solved with the
  staggered-grid Douglas-Rachford scheme of Papadakis, Peyre & Oudet (2014),
  prox of the perspective term in closed form (cubic root). For a fixed path the
  objective is quadratic in theta -> closed-form weighted least squares; theta is
  refit every `fit_every` DR iterations (block-coordinate descent), then held
  fixed for a final polish.

Inputs per visit
  Species, fitted separately (no coupling term, so the problems separate exactly):
    --species cellular_total : rho = RSI_Cell / median_brain(RSI_Cell at A) inside total_cellular_tumor_seg
                               (enhancing + non-enhancing cellular tumour; the dataset's tumour definition).
                               MAIN analysis. Patients whose mask is empty at an endpoint are excluded here
                               and form the negative-control group (fitted on enhancement via --species cellular).
    --species cellular       : rho = RSI_Cell inside BraTS label 3 (enhancing only). SENSITIVITY analysis:
                               misses the non-enhancing invasion front and includes treatment-related enhancement.
    --species oedema         : rho = RSI_Free / median_brain(RSI_Free at A) inside BraTS label 2 (oedema),
                               i.e. non-cellular (free-water) mass
  Controls: --null mirrors the rule fields superior-inferior (array axis 0; volumes are I-L-A);
            --outward refits with the necrosis field replaced by a generic radial field from the A centroid.
  (rule fields from visit A ONLY)
  w_nec    = grad min(dist to BraTS label 1, 30 mm)       away from necrosis
  w_crowd  = -grad G_3mm*RSI_Cell                          down cellularity
  w_vessel = +grad G_3mm*(CBV_LC / healthy median)         toward high CBV
  s        = 1 - clip(G_3mm*RSI_Cell / p99_brain, 0, 1)    logistic head-room
  Vector fields scaled to unit RMS (mm/interval) over the ROI, so th1..th3 are in
  mm per interval; th4 is per-capita log-growth per interval where s = 1.
  BraTS labels: 1 necrosis, 2 oedema, 3 enhancing, 4 resection cavity.

Run:  python _ucsd_bio_uot.py [--pids 0025,0036] [--h 3] [--T 16] [--delta 6]
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.fft import dctn, idctn

REPO = Path(__file__).resolve().parent                     # the bio_uot folder; outputs/ is written here
UCSD = Path(os.environ.get("UCSD_PTGBM_DIR", str(REPO / "data" / "UCSD-PTGBM")))   # raw TCIA NIfTIs + clinical CSV
OUT = REPO / "outputs" / "ucsd_bio_uot"

RULES = ["necrosis_escape", "crowding", "vessel_attraction", "source"]
MODS = ["RSI_Cell", "RSI_Free", "BraTS_tumor_seg", "CBV_LC", "T1pre"]
# (density map, mask file, label inside that mask file; None = any non-zero voxel)
SPECIES = {"cellular_total": ("RSI_Cell", "total_cellular_tumor_seg", None),   # main: dataset tumour definition
           "cellular": ("RSI_Cell", "BraTS_tumor_seg", 3),                      # sensitivity: enhancing only
           "oedema": ("RSI_Free", "BraTS_tumor_seg", 2)}
NEC_MIN_VOX = 27          # one 3 mm coarse cell; below this the necrosis field is not defined


# =============================================================================== data
def nii(pid, v, mod):
    return np.asarray(nib.load(str(UCSD / f"UCSD-PTGBM-{pid}_{v}" / f"UCSD-PTGBM-{pid}_{v}_{mod}.nii.gz")).dataobj,
                      dtype=np.float32)


def multi_visit_patients():
    v = defaultdict(list)
    for d in sorted(UCSD.iterdir()):
        if d.is_dir() and d.name.startswith("UCSD-PTGBM-"):
            v[d.name[11:15]].append(d.name[16:18])
    return {p: s for p, s in v.items() if len(s) >= 2}


def clinical_table():
    rows = {r["ID"]: r for r in csv.DictReader(open(UCSD / "clinical_data_TCIA.csv", encoding="utf-8-sig"))}
    keys = list(next(iter(rows.values())).keys())
    pick = lambda pre: [k for k in keys if k.startswith(pre)][0]
    return rows, pick("Days from Acquisition to Date of initial"), \
        pick("Days from Acquisition to Date of last surgery"), pick("Avastin")


def as_float(x):
    x = (x or "").strip()
    return float(x) if x.lstrip("-").replace(".", "", 1).isdigit() else None


def acquisition_days(pid, visits, clin):
    """Days of each visit after the first, from 'days to initial diagnosis'; None if any unknown."""
    rows, k_init, _, _ = clin
    offs = [as_float(rows[f"UCSD-PTGBM-{pid}_{v}"][k_init]) for v in visits]
    return None if any(o is None for o in offs) else [offs[0] - o for o in offs]


def treatment_flags(pid, visits, days, clin):
    rows, k_init, k_surg, k_bev = clin
    bev = any(rows[f"UCSD-PTGBM-{pid}_{v}"][k_bev].strip().lower().startswith("yes") for v in visits)
    surg = "unknown"
    if days is not None:
        known = []
        for v, d in zip(visits[1:], days[1:]):
            row = rows[f"UCSD-PTGBM-{pid}_{v}"]
            # column is "...last surgery prior to scan IF DIFFERENT": blank => last surgery = initial
            s = as_float(row[k_surg]) if row[k_surg].strip() else as_float(row[k_init])
            if s is not None:
                known.append(d + s > 0)            # surgery after the first scan
        if known:
            surg = any(known)
    return {"bevacizumab_any_visit": bev, "surgery_after_first_scan": surg}


def eligibility(pid, visits, species):
    """Return None if eligible, else the reason. Checks files and non-empty endpoints."""
    for v in visits:
        for m in MODS + [SPECIES[species][1]]:
            if not (UCSD / f"UCSD-PTGBM-{pid}_{v}" / f"UCSD-PTGBM-{pid}_{v}_{m}.nii.gz").exists():
                return f"missing {m} at visit {v}"
    for v in (visits[0], visits[-1]):
        if not species_mask(pid, v, species).any():
            _, mf, lab = SPECIES[species]
            return f"empty {mf}{'' if lab is None else f' label {lab}'} ({species}) at endpoint visit {v}"
    return None


def species_mask(pid, v, species):
    _, mf, lab = SPECIES[species]
    seg = nii(pid, v, mf)
    return seg > 0 if lab is None else seg == lab


def density(pid, v, ref, species):
    x = nii(pid, v, SPECIES[species][0])
    return np.where(species_mask(pid, v, species), np.clip(x, 0, None) / ref, 0.0)


# =============================================================================== grid
def crop_box(masks, margin, f, shape):
    u = np.logical_or.reduce(masks)
    idx = np.array(np.where(u))
    lo = np.maximum(idx.min(1) - margin, 0)
    ext = np.minimum(idx.max(1) + margin + 1, shape) - lo
    ext = ((ext + f - 1) // f) * f
    lo = np.maximum(np.minimum(lo, np.array(shape) - ext), 0)
    return tuple(slice(int(a), int(a + e)) for a, e in zip(lo, ext))


def coarsen(x, f):
    s = x.shape
    return x.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean(axis=(1, 3, 5))


def rule_fields(pid, vA, box, f, rsi_ref, centroid):
    """Rule fields from visit A only (1 mm), block-averaged to the coarse grid."""
    rsi = nii(pid, vA, "RSI_Cell")
    brats = nii(pid, vA, "BraTS_tumor_seg")
    cbv = nii(pid, vA, "CBV_LC")
    brain = (nii(pid, vA, "T1pre") > 0) | (rsi > 0)
    healthy = brain & (brats == 0) & (cbv > 0)

    cell = ndimage.gaussian_filter(np.clip(rsi, 0, None) / rsi_ref, 3.0)
    vess = ndimage.gaussian_filter(np.clip(cbv, 0, None) / float(np.median(cbv[healthy])), 3.0)
    nec = brats == 1
    n_nec = int(nec.sum())

    vec = {
        "necrosis_escape": np.stack(np.gradient(np.minimum(ndimage.distance_transform_edt(~nec), 30.0)))
        if n_nec >= NEC_MIN_VOX else None,
        "crowding": -np.stack(np.gradient(cell)),
        "vessel_attraction": np.stack(np.gradient(vess)),
    }
    src = 1.0 - np.clip(cell / float(np.percentile(cell[brain], 99)), 0, 1)
    out = {k: (None if w is None else np.stack([coarsen(c[box], f) for c in w])) for k, w in vec.items()}
    # generic-outward control for the necrosis rule: unit radial field away from the
    # density-weighted centroid of the species at A (no biology, no clip)
    g = np.stack(np.meshgrid(*[np.arange(b.start, b.stop) + 0.0 for b in box], indexing="ij"))
    d = g - np.asarray(centroid, float).reshape(3, 1, 1, 1)
    out["outward"] = np.stack([coarsen(c, f) for c in d / np.maximum(np.sqrt((d ** 2).sum(0)), 1.0)])
    out["source"] = coarsen(src[box], f)
    return out, n_nec


# =============================================================================== solver
class BioUOT:
    """Staggered-grid Douglas-Rachford for WFR with a linear biological prior.
    Units: lengths in coarse cells, time in whole intervals."""

    def __init__(self, A, B, T, alpha, gamma=1.0):
        self.A, self.B, self.T, self.al, self.sa, self.g = A, B, T, alpha, np.sqrt(alpha), gamma
        self.N = A.shape
        k = [np.arange(n) for n in (T,) + self.N]
        e = [2 - 2 * np.cos(np.pi * ki / len(ki)) for ki in k]
        self.lam = (T ** 2 * e[0][:, None, None, None] + e[1][None, :, None, None]
                    + e[2][None, None, :, None] + e[3][None, None, None, :] + 1.0 / alpha)
        self.Minv = {n: self._minv(n) for n in set((T,) + self.N)}
        self.set_prior(np.zeros((3,) + self.N), np.zeros(self.N))

    @staticmethod
    def _minv(n):                       # (Id + I^T I)^-1 on n+1 staggered points
        M = np.eye(n + 1)
        for i in range(n):
            M[i:i + 2, i:i + 2] += 0.25
        return np.linalg.inv(M)

    def set_prior(self, vb, gb):
        self.vb, self.gb = vb, gb                                   # static in time
        c = (vb ** 2).sum(0) + self.al * gb ** 2
        self.ell = (0.5 * c, -vb[0], -vb[1], -vb[2], -self.sa * gb)  # broadcast over t

    # ---- linear operators
    def interp(self, U):
        r, m1, m2, m3, n = U
        return (0.5 * (r[:-1] + r[1:]), 0.5 * (m1[:, :-1] + m1[:, 1:]),
                0.5 * (m2[:, :, :-1] + m2[:, :, 1:]), 0.5 * (m3[..., :-1] + m3[..., 1:]), n)

    @staticmethod
    def _interpT(x, ax):
        sh = list(x.shape); sh[ax] += 1
        y = np.zeros(sh)
        lo = [slice(None)] * 4; hi = [slice(None)] * 4
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        y[tuple(lo)] += 0.5 * x; y[tuple(hi)] += 0.5 * x
        return y

    def _minv_apply(self, x, ax):
        return np.moveaxis(np.tensordot(self.Minv[x.shape[ax] - 1], np.moveaxis(x, ax, 0), axes=1), 0, ax)

    def div(self, U):
        r, m1, m2, m3, n = U
        return (self.T * (r[1:] - r[:-1]) + np.diff(m1, axis=1) + np.diff(m2, axis=2)
                + np.diff(m3, axis=3) - n / self.sa)

    # ---- proximal maps
    def prox_G2(self, U, V):            # projection onto {V = I U}
        U2 = tuple(self._minv_apply(U[i] + self._interpT(V[i], i), i) for i in range(4)) + (0.5 * (U[4] + V[4]),)
        return U2, self.interp(U2)

    def proj_C(self, U):                # continuity equation + boundary data
        r, m1, m2, m3, n = [u.copy() for u in U]
        r[0], r[-1] = self.A, self.B
        m1[:, [0, -1]] = 0; m2[:, :, [0, -1]] = 0; m3[..., [0, -1]] = 0
        phi = -idctn(dctn(self.div((r, m1, m2, m3, n)), type=2, norm="ortho") / self.lam, type=2, norm="ortho")
        r[1:-1] += self.T * (phi[:-1] - phi[1:])
        m1[:, 1:-1] += phi[:, :-1] - phi[:, 1:]
        m2[:, :, 1:-1] += phi[:, :, :-1] - phi[:, :, 1:]
        m3[..., 1:-1] += phi[..., :-1] - phi[..., 1:]
        n -= phi / self.sa
        return (r, m1, m2, m3, n)

    def prox_J(self, V):
        """prox of g*[ (|p|^2)/(2 rho) + <ell,(rho,p)> ]: largest root of (x-r)(x+g)^2 = g|p|^2/2."""
        g = self.g
        y = [v - g * l for v, l in zip(V, self.ell)]
        c = 0.5 * g * (y[1] ** 2 + y[2] ** 2 + y[3] ** 2 + y[4] ** 2)
        a = y[0] + g                      # z = x+g solves z^3 - a z^2 - c = 0
        z = np.empty_like(a)
        D = c * (a ** 3 / 27 + c / 4)     # discriminant (>=0 => one real root)
        one = D >= 0
        q = a[one] ** 3 / 27 + c[one] / 2
        u = np.cbrt(q + np.sqrt(D[one]))
        z[one] = a[one] / 3 + u + np.where(u != 0, a[one] ** 2 / (9 * np.where(u != 0, u, 1)), 0)
        thr = ~one                        # three real roots (only when a < 0): take the largest
        if thr.any():
            aa, cc = a[thr], c[thr]
            R = -aa / 3
            arg = np.clip((2 * aa ** 3 / 27 + cc) / (2 * R ** 3), -1, 1)
            z[thr] = aa / 3 + 2 * R * np.cos(np.arccos(arg) / 3)
        for _ in range(2):                # Newton polish
            f = z ** 3 - a * z ** 2 - c
            df = 3 * z ** 2 - 2 * a * z
            ok = np.abs(df) > 1e-14
            z = np.where(ok, z - f / np.where(ok, df, 1), z)
        x = np.maximum(z - g, 0)
        s = x / (x + g)
        return (x, y[1] * s, y[2] * s, y[3] * s, y[4] * s)

    # ---- objective
    def violation(self, V):
        r, m1, m2, m3, n = V
        pos = r > 1e-10
        q = np.where(pos, (m1 ** 2 + m2 ** 2 + m3 ** 2 + n ** 2) / np.where(pos, r, 1), 0)
        lin = -2 * (m1 * self.vb[0] + m2 * self.vb[1] + m3 * self.vb[2]) - 2 * self.sa * n * self.gb
        quad = r * ((self.vb ** 2).sum(0) + self.al * self.gb ** 2)
        return float((q + lin + quad).sum() / self.T)

    # ---- driver
    def init_state(self):
        T, (N1, N2, N3) = self.T, self.N
        t = np.linspace(0, 1, T + 1)[:, None, None, None]
        U = ((1 - t) * self.A + t * self.B, np.zeros((T, N1 + 1, N2, N3)), np.zeros((T, N1, N2 + 1, N3)),
             np.zeros((T, N1, N2, N3 + 1)), np.zeros((T, N1, N2, N3)))
        return U + self.interp(U)

    def iterate(self, w, iters, refit=None, fit_every=20):
        U, V = self.prox_G2(w[:5], w[5:])
        for k in range(iters):
            Uy = self.proj_C(tuple(2 * a - b for a, b in zip(U, w[:5])))
            Vy = self.prox_J(tuple(2 * a - b for a, b in zip(V, w[5:])))
            w = tuple(wi + yi - zi for wi, yi, zi in zip(w, Uy + Vy, U + V))
            U, V = self.prox_G2(w[:5], w[5:])
            if refit is not None and (k + 1) % fit_every == 0:
                refit(Vy)
        return w, Uy, Vy


def fit_theta(V, W, s, sa, active, src=True):
    """Closed-form theta minimising the violation for a fixed path (src=False: source rule off, theta4 = 0)."""
    r, m1, m2, m3, n = V
    rs = r.sum(0)                                         # time-integrated (x T)
    ms = np.stack([m1.sum(0), m2.sum(0), m3.sum(0)])
    idx = [i for i in range(3) if active[i]]
    th = np.zeros(4)
    if idx:
        G = np.array([[(rs * (W[i] * W[j]).sum(0)).sum() for j in idx] for i in idx])
        b = np.array([(ms * W[i]).sum() for i in idx])
        th[idx] = np.linalg.solve(G, b)
    th[3] = ((n.sum(0) / sa) * s).sum() / (rs * s ** 2).sum() if src else 0.0
    return th


def prior(th, W, s, active):
    vb = sum(th[i] * W[i] for i in range(3) if active[i]) if any(active) else np.zeros_like(W[0])
    return vb, th[3] * s


def converge(S, w, tol, min_it, max_it, scale=None, chunk=100):
    """Iterate DR until the violation changes by < tol * scale over one chunk
    (scale = current violation for the theta=0 solve, V0 afterwards)."""
    it, prev, rel = 0, None, np.inf
    while it < max_it:
        w, Uy, Vy = S.iterate(w, chunk)
        it += chunk
        cur = S.violation(Vy)
        if prev is not None:
            rel = abs(cur - prev) / (abs(cur) if scale is None else scale)
            if it >= min_it and rel < tol:
                break
        prev = cur
    return w, Uy, Vy, cur, it, rel


def solve(A, B, W, s, active, alpha, T, a, log, src=True, base=None):
    """Block-coordinate descent: converged transport solve <-> closed-form theta.
    base = the 'base' entry of an earlier solve() on the same (A, B): reuse its converged plain solve."""
    t0 = time.time()
    if base is None:
        S = BioUOT(A, B, T, alpha)
        w, Uy, Vy, V0, it, rel = converge(S, S.init_state(), a.tol, a.it_first, a.it_max)
        log(f"    plain UOT (theta=0): violation={V0:.4f}  iters={it} rel_change={rel:.1e}  "
            f"|div|={np.abs(S.div(Uy)).mean():.1e}  {time.time()-t0:.0f}s")
    else:
        S, w, Uy, Vy, V0, it, rel = base
    base_out = (S, w, Uy, Vy, V0, it, rel)
    path0 = Uy[0].copy()
    th = np.zeros(4)
    trace = [dict(theta=th.tolist(), violation=V0, iters=it, rel_change=rel)]
    Vk, inner_ok, plain_ok = V0, rel < a.tol, rel < a.tol
    for k in range(a.n_outer):
        th_new = fit_theta(Vy, W, s, S.sa, active, src)
        step = float(np.abs(th_new - th).max())
        th = th_new
        S.set_prior(*prior(th, W, s, active))
        w, Uy, Vy, Vk, it, rel = converge(S, w, a.tol_inner, a.it_inner, a.it_max, scale=V0)
        inner_ok = rel < a.tol_inner           # the reported (final) solve must be converged
        trace.append(dict(theta=th.tolist(), violation=Vk, iters=it, rel_change=rel))
        log(f"    outer {k}: theta={np.round(th, 3).tolist()}  violation={Vk:.4f}  step={step:.2e}  "
            f"iters={it} rel_change={rel:.1e}  {time.time()-t0:.0f}s")
        if step < a.theta_tol * (1 + np.abs(th).max()):
            break
    theta_converged = step < a.theta_tol * (1 + np.abs(th).max())
    monotone = all(trace[i + 1]["violation"] <= trace[i]["violation"] + 10 * a.tol_inner * V0 for i in range(len(trace) - 1))
    status = "ok" if (theta_converged and inner_ok and plain_ok and monotone and Vk <= V0) else (
        f"NOT CONVERGED (theta_converged={theta_converged}, final_solve={inner_ok}, plain_solve={plain_ok}, "
        f"monotone={monotone}, Vhat<=V0={Vk <= V0})")
    log(f"    status: {status}")
    S.set_prior(np.zeros((3,) + S.N), np.zeros(S.N))
    return dict(theta=th, V0=V0, Vhat=Vk, path0=path0, path_hat=Uy[0].copy(), last_step=step,
                status=status, trace=trace, base=base_out)


# =============================================================================== verification
def frame(path, t):
    T = path.shape[0] - 1
    i = min(int(t * T), T - 1)
    a = t * T - i
    return (1 - a) * path[i] + a * path[i + 1]


def mass_matched_time(path, target):
    """Smallest t at which the path's total mass reaches target (linear in time between frames)."""
    ms = path.reshape(path.shape[0], -1).sum(1)
    T = len(ms) - 1
    for i in range(T):
        lo, hi = sorted((ms[i], ms[i + 1]))
        if lo <= target <= hi:
            a = 0.0 if ms[i + 1] == ms[i] else (target - ms[i]) / (ms[i + 1] - ms[i])
            return (i + a) / T
    return None


def score(pred, true):
    sup = true > 0
    k = int(sup.sum())
    thr = np.sort(pred.ravel())[-k]
    top = pred >= thr
    return dict(rel_L1=float(np.abs(pred - true).sum() / true.sum()),
                dice_mass_matched=float(2 * (top & sup).sum() / (top.sum() + sup.sum())),
                mass_ratio=float(pred.sum() / true.sum()),
                pearson=float(np.corrcoef(pred.ravel(), true.ravel())[0, 1]))


# =============================================================================== positive control
def forward(A, vb, gb):
    """Push A forward over one interval under v = vb (cells/interval), g = gb (per interval):
    conservative first-order upwind fluxes, zero flux at the box walls, exact exponential growth,
    time step at CFL 0.15. Used only to PLANT a known rule for the positive control."""
    vmax = max(float(np.abs(vb).max()), 1e-9)
    n = max(32, int(np.ceil(vmax / 0.15)))
    dt = 1.0 / n
    face = []
    for ax in range(3):
        v = vb[ax]
        sl = [slice(None)] * 3
        lo = list(sl); lo[ax] = slice(0, -1)
        hi = list(sl); hi[ax] = slice(1, None)
        face.append(0.5 * (v[tuple(lo)] + v[tuple(hi)]))       # interior faces
    rho = A.copy()
    for _ in range(n):
        d = np.zeros_like(rho)
        for ax in range(3):
            sl = [slice(None)] * 3
            lo = list(sl); lo[ax] = slice(0, -1)
            hi = list(sl); hi[ax] = slice(1, None)
            u = face[ax]
            F = np.where(u > 0, u * rho[tuple(lo)], u * rho[tuple(hi)])
            d[tuple(lo)] -= F
            d[tuple(hi)] += F
        rho = np.maximum(rho + dt * d, 0) * np.exp(gb * dt)
    return rho


# =============================================================================== main
def run_patient(pid, visits, clin, a, log):
    f, T = a.h, a.T
    vA, vB, mids = visits[0], visits[-1], visits[1:-1]
    days = acquisition_days(pid, visits, clin)
    flags = treatment_flags(pid, visits, days, clin)
    log(f"[{pid}] visits={visits} days={days} flags={flags}")

    rsiA = nii(pid, vA, "RSI_Cell")
    rsi_ref = float(np.median(rsiA[rsiA > 0]))            # for the crowding/source fields
    dA = nii(pid, vA, SPECIES[a.species][0])
    ref = float(np.median(dA[rsiA > 0]))                  # species density reference (brain median at A)
    A1, B1 = density(pid, vA, ref, a.species), density(pid, vB, ref, a.species)
    M1 = [density(pid, v, ref, a.species) for v in mids]
    box = crop_box([A1 > 0, B1 > 0] + [m > 0 for m in M1], margin=12, f=f, shape=A1.shape)
    A, B = coarsen(A1[box], f), coarsen(B1[box], f)
    M = [coarsen(m[box], f) for m in M1]
    centroid = ndimage.center_of_mass(A1)
    F, n_nec = rule_fields(pid, vA, box, f, rsi_ref, centroid)

    roi = ndimage.binary_dilation((A > 0) | (B > 0), iterations=2)
    unit_rms = lambda x: x / float(np.sqrt((x ** 2).sum(0)[roi].mean())) / f   # unit RMS mm/interval -> cells/interval
    W, active = [], []
    for k in RULES[:3]:
        if F[k] is None:
            W.append(np.zeros((3,) + A.shape)); active.append(False)
            continue
        W.append(unit_rms(F[k]))
        active.append(True)
    s = F["source"]
    mm3 = f ** 3
    log(f"   grid {A.shape} x T={T}; {a.species} mass A={A.sum()*mm3:.0f}, B={B.sum()*mm3:.0f} (rel. units x mm3); "
        f"necrosis at A={n_nec} vox{'' if active[0] else ' -> necrosis rule NOT estimable'}")

    alpha = (a.delta / f) ** 2

    def outward_check():
        """Necrosis field replaced by a generic radial field (same normalisation, other rules unchanged).
        If necrosis is specific, its fit should beat this one."""
        Wo = [unit_rms(F["outward"])] + W[1:]
        log("   outward control (necrosis field -> radial from A centroid):")
        o = solve(A, B, Wo, s, [True] + active[1:], alpha, T, a, log)
        return dict(outward_fraction_explained=1 - o["Vhat"] / o["V0"], outward_theta=o["theta"].tolist(),
                    outward_status=o["status"], outward_V0=o["V0"] * f ** 2 * mm3, outward_Vhat=o["Vhat"] * f ** 2 * mm3,
                    centroid_A_vox=[float(c) for c in centroid])

    if a.outward_only:
        rec = dict(visits=visits, days=days, flags=flags, necrosis_voxels_A=n_nec, necrosis_estimable=active[0],
                   **outward_check())
        log(f"   outward explained={rec['outward_fraction_explained']:.3f}  theta={np.round(rec['outward_theta'], 3).tolist()}")
        return rec

    Wn = [np.stack([-w[0][::-1], w[1][::-1], w[2][::-1]]) for w in W]      # mirrored (superior-inferior)
    sn = s[::-1].copy()
    estimable = [k for k in range(4) if k == 3 or active[k]]

    def one_rule(k, A_, B_, base=None, mirror=False):
        """Fit rule k ALONE (other three switched off)."""
        act = [i == k for i in range(3)]
        tag = f"{RULES[k]}{' MIRRORED' if mirror else ''}"
        log(f"   single rule: {tag}")
        r = solve(A_, B_, Wn if mirror else W, sn if mirror else s, act, alpha, T, a, log, src=(k == 3), base=base)
        return r, dict(theta=float(r["theta"][k]), fraction_explained=1 - r["Vhat"] / r["V0"], status=r["status"])

    if a.single:
        rec = dict(visits=visits, days=days, flags=flags, necrosis_voxels_A=n_nec, necrosis_estimable=active[0],
                   mass_A=float(A.sum() * mm3), mass_B=float(B.sum() * mm3), single={})
        base = None
        for k in estimable:
            r, real = one_rule(k, A, B, base)
            base = r["base"]
            _, mir = one_rule(k, A, B, base, mirror=True)
            real["theta_per_day"] = real["theta"] / days[-1] if days else None
            rec["single"][RULES[k]] = dict(real=real, mirrored=mir)
            log(f"   SINGLE {RULES[k]}: theta={real['theta']:+.3f} explained={real['fraction_explained']:.3f} "
                f"| mirrored theta={mir['theta']:+.3f} explained={mir['fraction_explained']:.3f}")
        rec["plain_status"] = "ok" if base[6] < a.tol else f"NOT CONVERGED (rel={base[6]:.1e})"
        return rec

    if a.positive:
        # plant ONE rule at a known strength on this patient's real anatomy, then try to recover it
        TRUE = {0: 3.0, 1: 3.0, 2: 3.0, 3: 1.0}       # mm/interval for th1-th3; per interval for th4
        rec = dict(visits=visits, necrosis_voxels_A=n_nec, necrosis_estimable=active[0], planted=TRUE, positive={})
        for k in estimable:
            vb = TRUE[k] * W[k] if k < 3 else np.zeros_like(W[0])
            gb = TRUE[k] * s if k == 3 else np.zeros_like(s)
            Bs = forward(A, vb, gb)
            log(f"   POSITIVE CONTROL: plant {RULES[k]} = {TRUE[k]}; synthetic B mass {Bs.sum()*mm3:.0f} "
                f"(A {A.sum()*mm3:.0f})")
            r, real = one_rule(k, A, Bs)
            _, mir = one_rule(k, A, Bs, r["base"], mirror=True)
            log("   joint fit, all rules:")
            j = solve(A, Bs, W, s, active, alpha, T, a, log, base=r["base"])
            joint = dict(theta={RULES[i]: (float(j["theta"][i]) if (i == 3 or active[i]) else None) for i in range(4)},
                         fraction_explained=1 - j["Vhat"] / j["V0"], status=j["status"])
            rec["positive"][RULES[k]] = dict(true=TRUE[k], single_real=real, single_mirrored=mir, joint=joint,
                                             mass_Bsyn=float(Bs.sum() * mm3))
            log(f"   PLANTED {RULES[k]}={TRUE[k]}: recovered {real['theta']:+.3f} (explained {real['fraction_explained']:.3f}) "
                f"| mirrored explained {mir['fraction_explained']:.3f} | joint {joint['theta']}")
        return rec
    sol = solve(A, B, W, s, active, alpha, T, a, log)
    unit = f ** 2 * mm3                           # cells^2 -> mm^2, coarse mass -> mm^3-weighted
    th = sol["theta"]
    theta = {RULES[i]: (float(th[i]) if i == 3 or active[i] else None) for i in range(4)}
    rec = dict(visits=visits, days=days, flags=flags, grid=list(A.shape), box=[[b.start, b.stop] for b in box],
               mass_A=float(A.sum() * mm3), mass_B=float(B.sum() * mm3), necrosis_voxels_A=n_nec,
               theta=theta,
               theta_per_day=({k: (v / days[-1] if v is not None else None) for k, v in theta.items()}
                              if days else None),
               violation_plain_uot=sol["V0"] * unit, violation_bio=sol["Vhat"] * unit,
               fraction_explained=1 - sol["Vhat"] / sol["V0"], status=sol["status"], fit_trace=sol["trace"],
               source_mass_weighted_mean=float((sol["path_hat"] * s).sum() / sol["path_hat"].sum()),
               effective_growth_rate=float(th[3] * (sol["path_hat"] * s).sum() / sol["path_hat"].sum()),
               log_mass_ratio=float(np.log(B.sum() / A.sum())))

    if a.null:
        # wrong-anatomy null: same fields mirrored along array axis 0 (sign of that component flipped).
        # UCSD-PTGBM volumes are oriented I-L-A, so axis 0 is SUPERIOR-INFERIOR: a top-bottom flip within
        # the crop, not left-right. The crop is centred on the tumour, so radial (outward) fields survive
        # the flip approximately -> weak null for the necrosis rule; see the outward control.
        Wn = [np.stack([-w[0][::-1], w[1][::-1], w[2][::-1]]) for w in W]
        log("   null (rule fields mirrored superior-inferior):")
        nul = solve(A, B, Wn, s[::-1].copy(), active, alpha, T, a, log)
        rec["null_fraction_explained"] = 1 - nul["Vhat"] / nul["V0"]
        rec["null_theta"] = nul["theta"].tolist()
        rec["null_status"] = nul["status"]
    if a.outward:
        rec.update(outward_check())

    rec["verification"] = []
    for v, Mv in zip(mids, M):
        if days is None:
            rec["verification"].append(dict(visit=v, status="not verifiable: acquisition days unknown"))
            log(f"   v{v}: not verifiable (acquisition days unknown)")
            continue
        if Mv.sum() == 0:
            rec["verification"].append(dict(visit=v, status=f"held-out visit has no {a.species} mass"))
            log(f"   v{v}: not verifiable (no {a.species} mass at this visit)")
            continue
        t = days[visits.index(v)] / days[-1]
        preds = dict(bio=frame(sol["path_hat"], t), plain_uot=frame(sol["path0"], t),
                     linear_interp=(1 - t) * A + t * B, A_unchanged=A, B_already=B)
        sc = {k: score(p, Mv) for k, p in preds.items()}
        # clock-free check: evaluate each path where ITS mass equals the true mass
        paths = dict(bio=sol["path_hat"], plain_uot=sol["path0"],
                     linear_interp=np.stack([(1 - u) * A + u * B for u in np.linspace(0, 1, T + 1)]))
        mm = {}
        for k, P in paths.items():
            tm = mass_matched_time(P, Mv.sum())
            mm[k] = dict(t=tm, **score(frame(P, tm), Mv)) if tm is not None else dict(
                t=None, status="path mass never reaches true mass")
        rec["verification"].append(dict(visit=v, day=days[visits.index(v)], t=t,
                                        mass_true=float(Mv.sum() * mm3), scores=sc, mass_matched=mm))
        np.savez_compressed(OUT / f"p{pid}_v{v}_frames{a.tag}.npz", true=Mv, **preds)
        log(f"   VERIFY v{v} day {days[visits.index(v)]:.0f} (t={t:.3f}):  " + "  ".join(
            f"{k}: L1={x['rel_L1']:.3f} Dice={x['dice_mass_matched']:.3f} mass={x['mass_ratio']:.2f}"
            for k, x in sc.items()))
        log("        mass-matched:  " + "  ".join(
            f"{k}: t={x['t']:.3f} L1={x['rel_L1']:.3f} Dice={x['dice_mass_matched']:.3f}" if x["t"] is not None
            else f"{k}: {x['status']}" for k, x in mm.items()))
    np.savez_compressed(OUT / f"p{pid}_paths{a.tag}.npz", bio=sol["path_hat"], plain=sol["path0"])
    log(f"   theta={theta}  explained={rec['fraction_explained']:.3f}"
        + (f"  null={rec['null_fraction_explained']:.3f}" if a.null else ""))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", default="")
    ap.add_argument("--h", type=int, default=3, help="coarse voxel (mm)")
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--delta", type=float, default=6.0, help="WFR length scale (mm); alpha = delta^2")
    ap.add_argument("--it_first", type=int, default=1500, help="min DR iterations for the theta=0 solve")
    ap.add_argument("--it_inner", type=int, default=300, help="min DR iterations per outer step (warm start)")
    ap.add_argument("--it_max", type=int, default=6000, help="max DR iterations per solve")
    ap.add_argument("--tol", type=float, default=1e-3, help="relative violation change per 100 iters")
    ap.add_argument("--tol_inner", type=float, default=2e-4, help="per-100-iter change / V0 for theta>0 solves")
    ap.add_argument("--n_outer", type=int, default=15)
    ap.add_argument("--theta_tol", type=float, default=1e-2)
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--outward", action="store_true", help="also fit with necrosis field -> generic radial field")
    ap.add_argument("--single", action="store_true", help="each rule fitted ALONE (+ its mirrored null); needs --tag")
    ap.add_argument("--positive", action="store_true",
                    help="positive control: plant each rule on the patient's anatomy, then recover it; needs --tag")
    ap.add_argument("--outward_only", action="store_true",
                    help="ONLY the outward-control fit (for adding the check to an existing run; use with --tag)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--species", choices=list(SPECIES), required=True)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()

    if (a.outward_only or a.single or a.positive) and not a.tag:
        ap.error("--outward_only / --single / --positive need --tag so they cannot overwrite the main results")
    global OUT
    OUT = OUT / a.species
    OUT.mkdir(parents=True, exist_ok=True)
    logname = "summary" if a.summarise else ("run_" + "_".join(p for p in a.pids.split(",") if p) if a.pids else "run")
    logf = open(OUT / f"{logname}{a.tag}.log", "w", encoding="utf-8")

    def log(x):
        print(x, flush=True); logf.write(x + "\n"); logf.flush()

    clin = clinical_table()
    allv = multi_visit_patients()
    pids = [p for p in a.pids.split(",") if p] or sorted(allv)
    log(f"=== {time.ctime()}  h={a.h}mm T={a.T} delta={a.delta}mm  null={a.null}  patients={len(pids)}")

    if a.summarise:
        summarise(pids, allv, a.tag, log)
        return
    for p in pids:
        r = eligibility(p, allv[p], a.species)
        if r:
            log(f"EXCLUDED {p}: {r}")
            json.dump({"excluded": r, "visits": allv[p]}, open(OUT / f"p{p}{a.tag}.json", "w"), indent=1)
            continue
        rec = run_patient(p, allv[p], clin, a, log)
        rec["config"] = vars(a)
        json.dump(rec, open(OUT / f"p{p}{a.tag}.json", "w"), indent=1)


def summarise(pids, allv, tag, log):
    """Combine per-patient JSONs. A patient with no JSON is reported as NOT RUN (never skipped silently)."""
    recs, missing = {}, []
    for p in pids:
        fp = OUT / f"p{p}{tag}.json"
        if fp.exists():
            recs[p] = json.load(open(fp))
        else:
            missing.append(p)
    ok = {p: r for p, r in recs.items() if "excluded" not in r}
    lines = [f"patients with >=2 visits: {len(pids)}; fitted: {len(ok)}; "
             f"excluded: {len(recs) - len(ok)}; NOT RUN: {missing}"]
    for p, r in recs.items():
        if "excluded" in r:
            lines.append(f"  excluded {p}: {r['excluded']}")
    lines.append("")
    lines.append(f"{'pid':5} {'vis':>3} {'days':>5} {'necr':>7} {'crowd':>7} {'vessel':>7} {'source':>7} "
                 f"{'expl':>6} {'null':>6}  flags")
    fmt = lambda x: f"{x:7.2f}" if x is not None else "    n/a"
    for p, r in ok.items():
        t = r["theta"]
        lines.append(f"{p:5} {len(r['visits']):3d} {(r['days'] or [0, float('nan')])[-1]:5.0f} "
                     f"{fmt(t['necrosis_escape'])} {fmt(t['crowding'])} {fmt(t['vessel_attraction'])} "
                     f"{fmt(t['source'])} {r['fraction_explained']:6.3f} "
                     f"{r.get('null_fraction_explained', float('nan')):6.3f}  "
                     f"{'SURG ' if r['flags']['surgery_after_first_scan'] is True else ''}"
                     f"{'BEV ' if r['flags']['bevacizumab_any_visit'] else ''}"
                     f"{'' if r['status'] == 'ok' else 'FIT:' + r['status']}"
                     f"{'' if r.get('null_status', 'ok') == 'ok' else ' NULL:' + r['null_status']}")
    lines.append("")
    lines.append("held-out verification (rel_L1 lower better | mass-matched Dice higher better | mass ratio)")
    methods = ["bio", "plain_uot", "linear_interp", "A_unchanged", "B_already"]
    wins = defaultdict(int); n_ver = 0
    for p, r in ok.items():
        for v in r["verification"]:
            if "scores" not in v:
                lines.append(f"  {p} v{v['visit']}: {v['status']}"); continue
            n_ver += 1
            sc = v["scores"]
            best = min(methods, key=lambda m: sc[m]["rel_L1"])
            wins[best] += 1
            lines.append(f"  {p} v{v['visit']} day {v['day']:.0f} t={v['t']:.2f}: " + " | ".join(
                f"{m} {sc[m]['rel_L1']:.3f}/{sc[m]['dice_mass_matched']:.3f}/{sc[m]['mass_ratio']:.2f}"
                for m in methods))
    lines.append(f"  best rel_L1 counts over {n_ver} held-out frames: {dict(wins)}")
    txt = "\n".join(lines)
    log(txt)
    (OUT / f"summary{tag}.txt").write_text(txt, encoding="utf-8")
    json.dump(recs, open(OUT / f"results{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
