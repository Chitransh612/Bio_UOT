"""
_ucsd_fk_patient.py -- reviewer R4: patient-specific Fisher-KPP for the 5 patients with intermediate scans
=======================================================================================================
Dec 2026, added after the main analysis. Rule fixed before running:
  For each patient with at least one intermediate scan (0025, 0032, 0037, 0050, 0053), D and r of the
  population-level baseline (_ucsd_fkpp_baseline.py: same equation, solver, grid D x r, K rule, masks) are
  calibrated on THAT patient alone, from visit A to the FIRST intermediate scan (minimum rel L1 at that scan).
  The calibrated model then predicts every later scan of the patient (the second intermediate scan of
  0032 / 0050, and the last scan B) from A. No information from the later scans is used for calibration.
  K = 99th percentile of the patient's non-zero A densities. Masks: FK-brain (visit-A brain mask, primary,
  no information from B) and FK-roi (the transport models' ROI, for comparison).
  Secondary, descriptive: the same with r allowed negative (exponential loss, no logistic term), because
  two of these tumours regress; standard Fisher-KPP has r >= 0.
  Compared, on the same later scans, with B=A, the population-level FK-roi / FK-brain and the path-fitted
  outward and full models of the main analysis (results/tables/T04_primary_scores_per_patient.csv).
Outputs: outputs/ucsd_fk_patient/{fits.csv, scores.csv, RESULTS.md}.
"""
import csv, json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ucsd_combined_uot as cu
import _ucsd_fkpp_baseline as fb

REPO = Path(__file__).resolve().parent
OUT = REPO / "outputs" / "ucsd_fk_patient"
R_NEG = -fb.R_GRID[1:]                                   # secondary: loss rates (/day)


def run(A, mask, D, r, K, days):
    if r >= 0:
        return fb.fk_run(A, mask, D, r, K, days)
    # exponential loss: diffusion as in fk_run, reaction rho * e^{r dt}
    out = fb.fk_run(A, mask, D, 0.0, K, days)
    return [o * np.exp(r * d) for o, d in zip(out, days)]   # linear, so loss commutes with diffusion


def job(args):
    p, mk, D, r, K, A, mask, days, targets = args
    preds = run(A, mask, D, r, K, days)
    return p, mk, D, r, [cu.score2(q, t) for q, t in zip(preds, targets)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coh, _ = cu.cohort()
    pids = [p for p in sorted(coh) if len(coh[p]["visits"]) > 2]
    T04 = {(r["patient"], r["target"], r["visit"]): r for r in csv.DictReader(open(REPO / "results/tables/T04_primary_scores_per_patient.csv"))}
    jobs, meta = [], {}
    for p in pids:
        D_ = cu.patient_data(p, coh[p])
        vis, days = coh[p]["visits"], coh[p]["days"]
        scans = [("mid", vis[i + 1], days[i + 1], D_["M"][i]) for i in range(len(vis) - 2)] + [("B", vis[-1], days[-1], D_["B"])]
        K = float(np.percentile(D_["A"][D_["A"] > 0], 99))
        masks = {"brain": fb.brain_mask(p, coh[p], D_), "roi": D_["roi"]}
        meta[p] = dict(scans=[(k, v, d) for k, v, d, _ in scans], K=K)
        for mk, m in masks.items():
            for Dd in fb.D_GRID:
                for r in list(fb.R_GRID) + list(R_NEG):
                    jobs.append((p, mk, float(Dd), float(r), K, D_["A"], m, [s[2] for s in scans], [s[3] for s in scans]))
    res = {}
    with get_context("spawn").Pool(12) as pool:
        for p, mk, D, r, sc in pool.imap_unordered(job, jobs, chunksize=8):
            res[(p, mk, D, r)] = sc
    fits, rows = [], []
    for p in pids:
        sc_names = meta[p]["scans"]
        for mk in ("brain", "roi"):
            for variant, rs in (("FK (r>=0)", list(fb.R_GRID)), ("FK, loss allowed", list(fb.R_GRID) + list(R_NEG))):
                cand = [(res[(p, mk, float(D), float(r))][0]["rel_L1"], float(D), float(r)) for D in fb.D_GRID for r in rs]
                cal, D, r = min(cand)
                fits.append(dict(patient=p, mask=mk, variant=variant, D=D, r_per_day=r, K=meta[p]["K"],
                                 calib_scan=f"{sc_names[0][1]} (day {sc_names[0][2]:.0f})", calib_rel_L1=cal))
                for (kind, v, d), s in zip(sc_names[1:], res[(p, mk, D, r)][1:]):
                    t = T04[(p, kind, v)]
                    rows.append(dict(patient=p, mask=mk, variant=variant, scan=kind, visit=v, day=d,
                                     ps_rel_L1=s["rel_L1"], ps_dice=s["dice"], ps_mass=s["mass_ratio"],
                                     BA_rel_L1=float(t["B=A|rel_L1"]), BA_dice=float(t["B=A|dice"]),
                                     pop_rel_L1=float(t[f"FK-{mk}|rel_L1"]), pop_dice=float(t[f"FK-{mk}|dice"]),
                                     outward_rel_L1=float(t["outward|rel_L1"]), outward_dice=float(t["outward|dice"]),
                                     full_rel_L1=float(t["full|rel_L1"]), full_dice=float(t["full|dice"])))
    for name, L in (("fits", fits), ("scores", rows)):
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(L[0])); w.writeheader(); w.writerows(L)
    print(json.dumps(fits[:4], indent=0)[:1500])


if __name__ == "__main__":
    main()
