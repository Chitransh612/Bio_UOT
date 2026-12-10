"""
_ucsd_combined_voxel_export.py  --  data for the 3D voxel viewer of the combined UOT run (Nov 2026)
====================================================================================================
For each of the 14 held-out patients, on the h = 3 mm grid, at 17 evenly spaced times between A and B plus every
middle scan's own day:
  forward, with rules    A pushed forward by predict() with the FROZEN "full" weights of the fold that held it out
  forward, without rules same, "outward" model (base speed + base growth, no maps)
  UOT A->B, no rules     saved plain WFR path (real_{p}_plain.stats.npz), read at t = day / dt
  UOT A->B, with rules   saved held-out solve under the frozen full prior (real_f{f}_full_{p}_test.stats.npz)
Nothing is refitted or re-solved. The forward predictions are checked against real_results.json before writing.
UOT sees B, so its last frame equals B by construction; only its middle-scan frames are a test.

  python _ucsd_combined_voxel_export.py --out <file.json> -P 8
"""
import argparse
import base64
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import _ucsd_combined_uot as cu
from _ucsd_bio_uot import frame

N_UNIFORM = 17
SOURCES = ["fwd_rules", "fwd_none", "uot_none", "uot_rules"]
CHECK_TOL = 1e-6


def b64(a):
    return base64.b64encode(a.astype(np.uint8).tobytes()).decode("ascii")


def export(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p, info, fold, W = job
    D = cu.patient_data(p, info)
    vis, days = info["visits"], [float(x) for x in info["days"]]
    dt = days[-1]
    A, B, M = D["A"], D["B"], D["M"]
    scans = [("A", vis[0], 0.0, A)] + [("mid", v, days[i + 1], M[i]) for i, v in enumerate(vis[1:-1])] + [("B", vis[-1], dt, B)]
    grid = sorted({round(float(x), 4) for x in np.linspace(0, dt, N_UNIFORM)} | {round(d, 4) for _, _, d, _ in scans})

    model = {"fwd_rules": cu.Model(W["full"]["names_th"][1:], W["full"]["names_b"][1:]),
             "fwd_none": cu.Model([], [])}
    wname = {"fwd_rules": "full", "fwd_none": "outward"}
    paths = {"uot_none": np.load(cu.CKPT / f"real_{p}_plain.stats.npz")["path"],
             "uot_rules": np.load(cu.CKPT / f"real_f{fold}_full_{p}_test.stats.npz")["path"]}
    vol = {s: [] for s in SOURCES}
    for d in grid:
        for s in ("fwd_rules", "fwd_none"):
            if d == 0:
                vol[s].append(A.copy())
                continue
            q = cu.predict(model[s], D, W[wname[s]]["th"], W[wname[s]]["b"], d)
            assert q is not None, (p, s, d)
            vol[s].append(q)
        for s in ("uot_none", "uot_rules"):
            vol[s].append(frame(paths[s], d / dt).astype(np.float64))
    idx = {d: i for i, d in enumerate(grid)}

    out_scans = []
    for kind, v, d, Y in scans:
        f = idx[round(d, 4)]
        rec = dict(kind=kind, visit=v, day=d, frame=f, mass=float(Y.sum()), scores={})
        if kind != "A" and Y.sum() > 0:
            rec["scores"]["B=A"] = cu.score2(A, Y)
            for s in SOURCES:
                rec["scores"][s] = cu.score2(vol[s][f], Y)
        out_scans.append(rec)

    pos = np.concatenate([Y[Y > 0] for _, _, _, Y in scans])
    vmax = float(np.percentile(pos, 99.5))
    q8 = lambda x: np.clip(np.rint(x / vmax * 255), 0, 255).astype(np.uint8)
    meas8 = np.stack([q8(Y) for _, _, _, Y in scans])
    src8 = {s: np.stack([q8(x) for x in vol[s]]) for s in SOURCES}
    keep = (meas8.max(0) > 0)
    for s in SOURCES:
        keep |= src8[s].max(0) > 0
    keep &= D["roi"] | (A > 0) | (B > 0) | (M.sum(0) > 0 if len(M) else False)
    ijk = np.argwhere(keep)
    return dict(id=p, fold=fold, dims=list(A.shape), h=float(cu.H), vmax=vmax, days=grid, scans=out_scans,
                nvox=int(len(ijk)), ijk=base64.b64encode(ijk.astype(np.uint8).tobytes()).decode("ascii"),
                measured=b64(meas8[:, keep]), sources={s: b64(src8[s][:, keep]) for s in SOURCES})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("-P", type=int, default=8)
    a = ap.parse_args()
    R = json.load(open(cu.OUT / "real_results.json"))
    coh, _ = cu.cohort()
    jobs, notes = [], {}
    for p, lst in sorted(R["primary"].items()):
        f = lst[0]["fold"]
        F = R["folds"][str(f)]
        jobs.append((p, coh[p], f, {n: F[n]["weights"] for n in ("full", "outward")}))
        notes[p] = dict(full_converged=bool(F["full"]["train_converged"]), outward_converged=bool(F["outward"]["train_converged"]),
                        uot_rules_converged=bool(F["full"]["test_V_over_V0"][p]["converged"]))
    with get_context("spawn").Pool(a.P) as pool:
        res = []
        for r in pool.imap_unordered(export, jobs):
            print(r["id"], "voxels", r["nvox"], "frames", len(r["days"]), flush=True)
            res.append(r)
    res.sort(key=lambda r: r["id"])
    worst = 0.0
    for r in res:
        r.update(notes[r["id"]])
        stored = {(x["kind"], x["visit"]): x["scores"] for x in R["primary"][r["id"]] if "scores" in x}
        for s in r["scans"]:
            if s["kind"] == "A" or not s["scores"]:
                continue
            old = stored[(s["kind"], s["visit"])]
            for new, name in (("fwd_rules", "full"), ("fwd_none", "outward"), ("B=A", "B=A")):
                worst = max(worst, abs(s["scores"][new]["rel_L1"] - old[name]["rel_L1"]), abs(s["scores"][new]["dice"] - old[name]["dice"]))
    print(f"max |recomputed - stored| over forward and B=A scores: {worst:.2e}", flush=True)
    assert worst < CHECK_TOL, "forward predictions do not reproduce real_results.json"
    json.dump(dict(patients=res, model=R["model_maps"]), open(a.out, "w"), separators=(",", ":"))
    print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB", flush=True)


if __name__ == "__main__":
    main()
