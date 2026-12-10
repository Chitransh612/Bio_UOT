"""
_ucsd_fkpp_baseline.py  --  Fisher-KPP baseline on the combined model's PRIMARY score
=====================================================================================
Nov 2026. Rule fixed before any result:
  d rho / dt = D lap(rho) + r rho (1 - rho / K)      (no-flux at the mask boundary; homogeneous D, r >= 0)
  D [mm^2/day], r [/day] SHARED across patients, fitted on the TRAINING half of each fold (same stratified split
  as _ucsd_combined_uot.py --real, read from real_results.json) by grid search minimising the MEDIAN rel L1 of the
  predicted last scan B over the training patients; frozen; applied to the held-out half.
  K = 99th percentile of nonzero visit-A densities pooled over the training half (no held-out data, no B).
  Same coarse grid (h = 3 mm), same A, same targets (B at its day, each middle scan at its own day), same scores
  (rel L1, Dice95) as the primary score. Two masks:
    FK-roi    diffusion + growth confined to the combined model's ROI = (A>0 | B>0) dilated 2 cells  (like for like;
              NOTE this ROI is built with B, so every ROI-confined forward model is told where B roughly is)
    FK-brain  confined to the visit-A brain mask (T1pre > 0 | RSI_Cell > 0, coarse fraction >= 0.5)  (no B info)
  Explicit Euler diffusion (dt <= 0.9 h^2 / 6D, and <= 2 days), exact logistic step, operator splitting.
Compared with B=A, outward and full from real_results.json (paired, same held-out items).
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ucsd_combined_uot as cu                                   # noqa: E402
from _ucsd_bio_uot import coarsen, nii                            # noqa: E402

OUT = cu.OUT
H = float(cu.H)
D_GRID = np.round(np.logspace(-3, 0.5, 15), 6)                   # mm^2/day
R_GRID = np.r_[0.0, np.round(np.logspace(-4, -1, 13), 6)]        # /day
MASKS = ("roi", "brain")


def brain_mask(pid, info, D):
    vA = info["visits"][0]
    b = (nii(pid, vA, "T1pre") > 0) | (nii(pid, vA, "RSI_Cell") > 0)
    box = tuple(slice(int(a), int(c)) for a, c in D["box"])
    m = coarsen(b[box].astype(float), int(H)) >= 0.5
    return m | (D["A"] > 0)


def fk_run(A, mask, Dd, r, K, days):
    """Fisher-KPP from A; returns the density at each requested day."""
    T = float(max(days))
    dt_max = min(2.0, 0.9 * H * H / (6 * Dd) if Dd > 0 else 2.0)
    n = max(1, int(np.ceil(T / dt_max)))
    dt = T / n
    want = {int(round(d / dt)): d for d in days}
    m = mask.astype(float)
    cond = []
    for ax in range(3):
        lo = [slice(None)] * 3; lo[ax] = slice(0, -1)
        hi = [slice(None)] * 3; hi[ax] = slice(1, None)
        cond.append((tuple(lo), tuple(hi), m[tuple(lo)] * m[tuple(hi)]))
    rho = A * m
    e = np.exp(r * dt)
    out = {}
    if 0 in want:
        out[want[0]] = rho.copy()
    for k in range(1, n + 1):
        if Dd > 0:
            d = np.zeros_like(rho)
            for lo, hi, c in cond:
                f = c * (rho[hi] - rho[lo])
                d[lo] += f
                d[hi] -= f
            rho = rho + dt * Dd / (H * H) * d
        if r > 0:
            rho = K * rho * e / (K + rho * (e - 1.0))
        rho = rho * m
        if k in want:
            out[want[k]] = rho.copy()
    return [out[d] for d in days]


def _eval(job):
    """One (patient, mask, D, r): rel L1 + Dice95 for each target."""
    p, mk, Dd, r, K = job
    S = SHARED[p]
    preds = fk_run(S["A"], S[mk], Dd, r, K, [t[1] for t in S["targets"]])
    return p, mk, Dd, r, [cu.score2(q, t[2]) for q, t in zip(preds, S["targets"])]


SHARED = {}


def _init(shared):
    global SHARED
    SHARED = shared


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-P", type=int, default=4)
    a = ap.parse_args()
    logf = open(OUT / "fkpp.log", "a", encoding="utf-8")

    def log(x):
        print(x, flush=True); logf.write(x + "\n"); logf.flush()

    R = json.load(open(OUT / "real_results.json"))
    coh, _ = cu.cohort()
    halves = R["halves"]
    folds = [(halves[0], halves[1]), (halves[1], halves[0])]
    pids = sorted(coh)
    shared = {}
    for p in pids:
        D = cu.patient_data(p, coh[p])
        vis, days = coh[p]["visits"], coh[p]["days"]
        tg = [("B", days[-1], D["B"], vis[-1])] + [("mid", days[i + 1], D["M"][i], v) for i, v in enumerate(vis[1:-1])
                                                    if D["M"][i].sum() > 0]
        shared[p] = dict(A=D["A"], roi=D["roi"], brain=brain_mask(p, coh[p], D), targets=tg)
        log(f"   {p}: roi {int(D['roi'].sum())} cells, brain {int(shared[p]['brain'].sum())} cells, "
            f"A outside brain mask {float((D['A'] * ~shared[p]['brain']).sum()):.1f}")
    pool = get_context("spawn").Pool(a.P, initializer=_init, initargs=(shared,))
    res = dict(rule=__doc__.strip().split("\n")[2:16], halves=halves, folds={})
    for fi, (tr, te) in enumerate(folds):
        K = float(np.percentile(np.concatenate([shared[p]["A"][shared[p]["A"] > 0] for p in tr]), 99))
        jobs = [(p, mk, float(Dd), float(r), K) for p in tr for mk in MASKS for Dd in D_GRID for r in R_GRID]
        grid = {}
        for p, mk, Dd, r, sc in pool.imap_unordered(_eval, jobs, chunksize=8):
            grid.setdefault((mk, Dd, r), {})[p] = sc[0]["rel_L1"]
        fold = dict(K=K)
        for mk in MASKS:
            med = {(Dd, r): float(np.median(list(v.values()))) for (m_, Dd, r), v in grid.items() if m_ == mk}
            (Db, rb) = min(med, key=med.get)
            edge = (Db in (D_GRID[0], D_GRID[-1])) or (rb == R_GRID[-1])
            te_res = {}
            for p, mk2, Dd, r, sc in pool.imap_unordered(_eval, [(p, mk, Db, rb, K) for p in te]):
                te_res[p] = [dict(kind=t[0], day=t[1], visit=t[3], **s) for t, s in zip(shared[p]["targets"], sc)]
            fold[mk] = dict(D=Db, r=rb, train_median_rel_L1=med[(Db, rb)], at_grid_edge=bool(edge), test=te_res,
                            surface={f"{d:g}|{q:g}": v for (d, q), v in med.items()})
            log(f"  fold {fi} FK-{mk}: K={K:.2f}  D={Db:g} mm^2/day  r={rb:g}/day (doubling {np.log(2)/rb if rb else np.inf:.0f} d)"
                f"  train median rel L1 {med[(Db, rb)]:.3f}{'  AT GRID EDGE' if edge else ''}")
        res["folds"][str(fi)] = fold
        json.dump(res, open(OUT / "fkpp_results.json", "w"), indent=1, default=float)

    # ---- held-out comparison on the same items as the primary score
    NAMES = ["B=A", "outward", "full", "FK-roi", "FK-brain"]
    for kind, title in (("B", "LAST SCAN B"), ("mid", "MIDDLE SCANS")):
        rows = []
        for fi, (tr, te) in enumerate(folds):
            for p in te:
                prim = [x for x in R["primary"][p] if x.get("kind") == kind and "scores" in x]
                fk = {mk: [x for x in res["folds"][str(fi)][mk]["test"][p] if x["kind"] == kind] for mk in MASKS}
                for j, x in enumerate(prim):
                    sc = {n: x["scores"][n] for n in ("B=A", "outward", "full")}
                    sc["FK-roi"], sc["FK-brain"] = fk["roi"][j], fk["brain"][j]
                    rows.append((p, x["visit"], x["day"], fi, sc))
        log("")
        log(f"  {title}: rel L1 | Dice95, held-out, frozen parameters")
        log(f"   {'pid':>5s} {'visit':>5s} {'day':>4s} {'fold':>4s} " + " ".join(f"{n:>14s}" for n in NAMES))
        for p, v, d, fi, sc in rows:
            log(f"   {p:>5s} {v:>5s} {d:4.0f} {fi:>4d} " + " ".join(f"{sc[n]['rel_L1']:7.3f}|{sc[n]['dice']:.3f}" for n in NAMES))
        comp = {}
        for x, y in [("FK-roi", "B=A"), ("FK-roi", "outward"), ("FK-roi", "full"), ("FK-brain", "B=A"),
                     ("FK-brain", "outward"), ("FK-brain", "FK-roi")]:
            L = cu.paired([r[4][x]["rel_L1"] for r in rows], [r[4][y]["rel_L1"] for r in rows], True)
            Dc = cu.paired([r[4][x]["dice"] for r in rows], [r[4][y]["dice"] for r in rows], False)
            comp[f"{x}_vs_{y}"] = dict(rel_L1=L, dice=Dc)
            log(f"   {x:>8s} vs {y:<8s}: rel L1 wins {L['wins']}/{L['n']} median diff {L['median_diff']:+.4f} p={L['p']:.3f}"
                f" | Dice wins {Dc['wins']}/{Dc['n']} median diff {Dc['median_diff']:+.4f} p={Dc['p']:.3f}")
        res[f"comparisons_{kind}"] = comp
    json.dump(res, open(OUT / "fkpp_results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
