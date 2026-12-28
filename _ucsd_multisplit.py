"""
_ucsd_multisplit.py  --  the paper's path fit on 10 more random 7/7 splits (Dec 2026)
==================================================================================
Plan, written before any fit: Archive/R4_multisplit_PLAN.md. No existing model file is changed: the split rule,
Runner, models, placebos, forward operator and scores are imported from _ucsd_combined_uot.py.

  --splits   draw the 10 splits (paper's stratified rule, seeds 1, 2, ...; duplicates and the paper's split skipped)
  --fit      path fit of outward / full / shuffled / rotated on both halves of every split (resumable)
  --score    held-out forward scores, B = A, and Fisher-KPP refitted per training half (paper's rule)
  --report   RESULTS.md and CSV files
"""
import argparse
import csv
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ucsd_combined_uot as cu                          # noqa: E402
import _ucsd_fkpp_baseline as fk                         # noqa: E402

OUT = cu.base.REPO / "outputs" / "ucsd_multisplit"
N_SPLITS = 10
NAMES = ("outward", "full", "shuffled", "rotated")
DTAG = {"outward": "real", "full": "real", "shuffled": "shuffled", "rotated": "rotated"}


def split_rule(pids, coh, seed):
    """Copy of the split in cu.stage_real (stratified by >= 3 visits)."""
    rng = np.random.default_rng(seed)
    many = [str(p) for p in rng.permutation([p for p in pids if len(coh[p]["visits"]) >= 3])]
    two = [str(p) for p in rng.permutation([p for p in pids if len(coh[p]["visits"]) < 3])]
    k3 = (len(many) + 1) // 2
    k2 = len(pids) // 2 - k3
    return [sorted(many[:k3] + two[:k2]), sorted(many[k3:] + two[k2:])]


def stage_splits(coh, a, log):
    pids = sorted(coh)
    paper = json.load(open(cu.OUT / "real_results.json"))["halves"]
    assert split_rule(pids, coh, 20261107) == paper, "split rule does not reproduce the paper's split"
    seen = {frozenset(map(tuple, paper))}
    out, seed = [], 0
    while len(out) < N_SPLITS:
        seed += 1
        h = split_rule(pids, coh, seed)
        key = frozenset(map(tuple, h))
        if key in seen:
            log(f"   seed {seed}: same as an earlier split, skipped")
            continue
        seen.add(key)
        out.append(dict(split=len(out) + 1, seed=seed, halves=h))
        log(f"   split {len(out)} (seed {seed}): {h[0]} | {h[1]}")
    json.dump(dict(rule="paper's stratified split (cu.stage_real), seeds 1, 2, ...", paper_split=paper, splits=out),
              open(OUT / "splits.json", "w"), indent=1)


# ------------------------------------------------------------------------------- path fits
def stage_fit(coh, a, log):
    S = json.load(open(OUT / "splits.json"))["splits"]
    pids = sorted(coh)
    full = cu.active_model(a)
    models = {"outward": cu.Model([], []), "full": full, "shuffled": full, "rotated": full}
    info = {p: coh[p] for p in pids}
    data = {"real": {p: (cu.patient_data(p, coh[p]), coh[p]["days"][-1]) for p in pids}}
    for k, fn in cu.PLACEBO.items():
        data[k] = {p: (fn(data["real"][p][0], p), data["real"][p][1]) for p in pids}
    R = cu.Runner(a, log)
    plain = R.plain(pids, info, "real", "real")                     # shared with the paper's run (cached)
    for s in S:
        for fi in (0, 1):
            prefix = f"ms{s['split']}_f{fi}"
            for p in pids:
                for ext in (".npz", ".stats.npz", ".json"):
                    src, dst = cu.CKPT / f"real_{p}_plain{ext}", cu.CKPT / f"{prefix}_{p}_plain{ext}"
                    if src.exists() and not dst.exists():
                        try:
                            os.link(src, dst)
                        except OSError:
                            import shutil
                            shutil.copy(src, dst)
    lock = threading.Lock()
    fits_f = OUT / "fits.json"
    fits = json.load(open(fits_f)) if fits_f.exists() else {}

    def job(s, fi, name):
        tr = s["halves"][fi]
        prefix = f"ms{s['split']}_f{fi}"
        st = cu.Runner.train(R, name, models[name], tr, info, data[DTAG[name]], DTAG[name], prefix, plain, cu.KAPPA)
        last = len(st["trace"]) - 1
        for p in tr:                                                # keep only the last round's checkpoint
            for k in range(1, last):
                for f in glob.glob(str(cu.CKPT / f"{prefix}_{name}_{p}_o{k}.*npz")):
                    os.remove(f)
        return s["split"], fi, name, st

    with ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(job, s, fi, n) for s in S for fi in (0, 1) for n in NAMES]
        for f in as_completed(futs):
            k, fi, name, st = f.result()
            with lock:
                fits[f"{k}|{fi}|{name}"] = dict(th=st["trace"][-1]["th"], b=st["trace"][-1]["b"], lam=st["lam"],
                                                converged=st["converged"], n_outer=len(st["trace"]) - 1)
                json.dump(fits, open(fits_f, "w"), indent=1)
            log(f"   DONE split {k} fold {fi} {name}: th={np.round(st['trace'][-1]['th'], 3).tolist()} "
                f"b/yr={np.round(st['trace'][-1]['b'], 3).tolist()} converged={st['converged']}  ({len(fits)}/{8 * len(S)})")


# ------------------------------------------------------------------------------- scoring
def fk_job(job):
    """All Fisher-KPP grid points for one patient and mask: scores for B (and each middle scan)."""
    p, info, mask_name, K = job
    D = cu.patient_data(p, info)
    mask = D["roi"] if mask_name == "roi" else fk.brain_mask(p, info, D)
    days, vis = info["days"], info["visits"]
    T = [("B", vis[-1], days[-1], D["B"])] + [("mid", v, days[i + 1], D["M"][i]) for i, v in enumerate(vis[1:-1])]
    out = {}
    for Dd in fk.D_GRID:
        for r in fk.R_GRID:
            preds = fk.fk_run(D["A"], mask, float(Dd), float(r), K, [t[2] for t in T])
            out[f"{Dd:g}|{r:g}"] = [dict(kind=t[0], visit=t[1], **cu.score2(q, t[3])) for q, t in zip(preds, T)]
    return p, mask_name, out


def score_job(job):
    p, info, W = job
    D = cu.patient_data(p, info)
    maps = {"real": D, "shuffled": cu.shuffled(D, p), "rotated": cu.rotated(D, p)}
    days, vis = info["days"], info["visits"]
    T = [("B", vis[-1], days[-1], D["B"])] + [("mid", v, days[i + 1], D["M"][i]) for i, v in enumerate(vis[1:-1])]
    rows = []
    for kind, v, day, Y in T:
        sc = {"B=A": cu.score2(D["A"].copy(), Y)}
        for n in NAMES:
            sc[n] = cu.score2(cu.predict(cu.Model([], []) if n == "outward" else cu.Model(*W["model"]),
                                         maps[DTAG[n]], W[n]["th"], W[n]["b"], day), Y)
        rows.append(dict(kind=kind, visit=v, day=day, scores=sc))
    return p, rows


def stage_score(coh, a, log):
    S = json.load(open(OUT / "splits.json"))["splits"]
    fits = json.load(open(OUT / "fits.json"))
    full = cu.active_model(a)
    pids = sorted(coh)
    res = {}
    with get_context("spawn").Pool(a.P) as pool:
        # Fisher-KPP: K depends on the training half, so the grid is run per (split, fold) K
        Ks = {}
        for s in S:
            for fi in (0, 1):
                tr = s["halves"][fi]
                v = np.concatenate([cu.patient_data(p, coh[p])["A"][cu.patient_data(p, coh[p])["A"] > 0] for p in tr])
                Ks[(s["split"], fi)] = float(np.percentile(v, 99))
        grid = {}
        todo = sorted({(p, m, K) for (k, fi), K in Ks.items() for p in pids for m in fk.MASKS})
        for (p, m, K), (pp, mm, out) in zip(todo, pool.map(fk_job, [(p, coh[p], m, K) for p, m, K in todo], chunksize=1)):
            grid[(p, m, K)] = out
        for s in S:
            k = s["split"]
            ok = all(f"{k}|{fi}|{n}" in fits for fi in (0, 1) for n in NAMES)
            if not ok:
                log(f"   split {k}: fits not finished, skipped")
                continue
            rows = {}
            fkfit = {}
            for fi in (0, 1):
                tr, te = s["halves"][fi], s["halves"][1 - fi]
                K = Ks[(k, fi)]
                for m in fk.MASKS:
                    keys = grid[(tr[0], m, K)].keys()
                    med = {g: float(np.median([grid[(p, m, K)][g][0]["rel_L1"] for p in tr])) for g in keys}
                    best = min(med, key=med.get)
                    fkfit[f"{fi}|{m}"] = dict(D=float(best.split("|")[0]), r=float(best.split("|")[1]), K=K, train_median_rel_L1=med[best])
                    for p in te:
                        rows.setdefault(p, {})[f"FK-{m}"] = grid[(p, m, K)][best]
                W = {n: fits[f"{k}|{fi}|{n}"] for n in NAMES}
                W["model"] = [full.speed, full.growth]
                for p, r in pool.map(score_job, [(p, coh[p], W) for p in te], chunksize=1):
                    rows.setdefault(p, {})["path"] = r
                    rows[p]["fold"] = fi
            res[str(k)] = dict(rows=rows, fk=fkfit)
            log(f"   split {k} scored")
    json.dump(res, open(OUT / "scores.json", "w"), indent=1)


# ------------------------------------------------------------------------------- tables
PAIRS = [("full", "outward"), ("full", "shuffled"), ("full", "rotated"), ("full", "B=A"), ("outward", "B=A"),
         ("shuffled", "outward"), ("rotated", "outward"), ("FK-roi", "B=A"), ("FK-roi", "outward"), ("FK-roi", "full"),
         ("FK-brain", "B=A"), ("FK-brain", "outward"), ("FK-brain", "FK-roi")]


def items(split_rows, kind):
    out = []
    for p, r in sorted(split_rows.items()):
        for j, x in enumerate(r["path"]):
            if x["kind"] != kind:
                continue
            sc = dict(x["scores"])
            for m in ("FK-roi", "FK-brain"):
                sc[m] = next(y for y in r[m] if y["kind"] == kind and y["visit"] == x["visit"])
            out.append((p, x["visit"], sc))
    return out


def stage_report():
    def table(name, head, rows):
        with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as g:
            csv.writer(g).writerows([head] + rows)
        return ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]

    S = {s["split"]: s for s in json.load(open(OUT / "splits.json"))["splits"]}
    fits = json.load(open(OUT / "fits.json")) if (OUT / "fits.json").exists() else {}
    res = json.load(open(OUT / "scores.json")) if (OUT / "scores.json").exists() else {}
    R0 = json.load(open(cu.OUT / "real_results.json"))
    FK0 = json.load(open(cu.OUT / "fkpp_results.json"))
    # the paper's split, in the same layout
    rows0 = {}
    for p, lst in R0["primary"].items():
        f = next(r["fold"] for r in lst if "fold" in r)
        rows0[p] = {"path": [dict(kind=r["kind"], visit=r["visit"], scores=r["scores"]) for r in lst if "scores" in r], "fold": f}
        for m in ("roi", "brain"):
            rows0[p][f"FK-{m}"] = FK0["folds"][str(f)][m]["test"][p]
    allres = {"paper": dict(rows=rows0)}
    allres.update(res)
    L = ["# The paper's fit on 10 more random 7/7 splits", "",
         "Written by `_ucsd_multisplit.py --report`. Plan: `Archive/R4_multisplit_PLAN.md`.",
         f"Fits finished: {len(fits)} of {8 * len(S)}. Splits scored: {len(res)} of {len(S)}.", ""]
    L += ["## Splits", ""] + table("splits", ["split", "seed", "half 1", "half 2"],
                                   [["paper", 20261107, " ".join(R0["halves"][0]), " ".join(R0["halves"][1])]]
                                   + [[k, s["seed"], " ".join(s["halves"][0]), " ".join(s["halves"][1])] for k, s in S.items()])
    thr, comp = [], []
    for k, v in allres.items():
        it = items(v["rows"], "B")
        g = lambda n, m: [x[2][n][m] for x in it]
        w = []
        for o in ("outward", "shuffled", "rotated"):
            w += [cu.paired(g("full", "rel_L1"), g(o, "rel_L1"), True)["wins"], cu.paired(g("full", "dice"), g(o, "dice"), False)["wins"]]
        conv = "-" if k == "paper" else all(fits.get(f"{k}|{fi}|{n}", {}).get("converged") for fi in (0, 1) for n in NAMES)
        thr.append([k, len(it), " / ".join(map(str, w)), "yes" if min(w) >= 8 else "no", conv])
        for kind in ("B", "mid"):
            itk = items(v["rows"], kind)
            for x, y in PAIRS:
                a_ = cu.paired([q[2][x]["rel_L1"] for q in itk], [q[2][y]["rel_L1"] for q in itk], True)
                b_ = cu.paired([q[2][x]["dice"] for q in itk], [q[2][y]["dice"] for q in itk], False)
                comp.append([k, "last" if kind == "B" else "middle", f"{x} vs {y}", f"{a_['wins']}/{a_['n']}", f"{a_['median_diff']:+.4f}",
                             f"{a_['p']:.3f}" if kind == "B" else "-", f"{b_['wins']}/{b_['n']}", f"{b_['median_diff']:+.4f}",
                             f"{b_['p']:.3f}" if kind == "B" else "-"])
    L += ["## Evidence threshold per split (last scan, n = 14)", "",
          "Wins of full: outward rel L1 / Dice95, shuffled rel L1 / Dice95, rotated rel L1 / Dice95. Threshold: at least 8 in all six.", ""]
    L += table("threshold", ["split", "held-out last scans", "wins of full", "threshold met", "all fits converged"], thr)
    new = [r for r in thr if r[0] != "paper"]
    L += [f"Threshold met in {sum(r[3] == 'yes' for r in new)} of {len(new)} new splits.", ""]
    # distribution of the key comparisons over the new splits
    dist = []
    for name in ("full vs outward", "full vs shuffled", "full vs rotated", "full vs B=A", "outward vs B=A", "FK-roi vs B=A", "FK-roi vs full"):
        q = [r for r in comp if r[0] != "paper" and r[1] == "last" and r[2] == name]
        if not q:
            continue
        wl = [int(r[3].split("/")[0]) for r in q]
        wd = [int(r[6].split("/")[0]) for r in q]
        dl = [float(r[4]) for r in q]
        p0 = next(r for r in comp if r[0] == "paper" and r[1] == "last" and r[2] == name)
        dist.append([name, f"{p0[3]}, {p0[6]}", f"{min(wl)}-{max(wl)} (median {np.median(wl):g})", f"{min(wd)}-{max(wd)} (median {np.median(wd):g})",
                     f"{min(dl):+.3f} to {max(dl):+.3f}", sum(x >= 8 for x in wl), sum(x >= 8 for x in wd)])
    L += ["## Key comparisons over the new splits (last scan, wins of 14)", ""]
    L += table("distribution", ["comparison", "paper's split (rel L1, Dice95)", "rel L1 wins: range", "Dice95 wins: range",
                                "rel L1 median difference: range", "splits with >= 8 rel L1 wins", "splits with >= 8 Dice95 wins"], dist)
    L += ["## Every paired comparison per split (p values descriptive; none for the middle scans)", ""]
    L += table("comparisons", ["split", "scan", "comparison", "rel L1 wins", "rel L1 median diff", "rel L1 p", "Dice95 wins", "Dice95 median diff", "Dice95 p"], comp)
    # per patient: median held-out score over the new splits
    pp = []
    for p in sorted(rows0):
        x = {n: [] for n in ("B=A", "outward", "full", "shuffled", "rotated", "FK-roi")}
        for k, v in res.items():
            sc = next(q[2] for q in items(v["rows"], "B") if q[0] == p)
            for n in x:
                x[n].append(sc[n]["rel_L1"])
        if x["full"]:
            pp.append([p, len(x["full"])] + [f"{np.median(x[n]):.3f}" for n in x] + [f"{sum(a < b for a, b in zip(x['full'], x['outward']))}/{len(x['full'])}"])
    L += ["## Per patient: median held-out rel L1 of the last scan over the new splits", ""]
    L += table("per_patient", ["patient", "splits", "B=A", "outward", "full", "shuffled", "rotated", "FK-roi", "full better than outward in"], pp)
    wrows = [[k.split("|")[0], k.split("|")[1], k.split("|")[2], f"{v['converged']}", v["n_outer"]] + [f"{x:+.3f}" for x in v["th"] + v["b"]] for k, v in sorted(fits.items())]
    L += ["## Fitted weights (th: log base speed, then maps; b: base, then maps, per year)", ""]
    L += table("weights", ["split", "fold", "model", "converged", "rounds", "values"], [r[:5] + [" ".join(r[5:])] for r in wrows])
    fkr = [[k, f, m, v["D"], v["r"], f"{v['K']:.3f}"] for k, x in res.items() for f_m, v in x["fk"].items() for f, m in [f_m.split("|")]]
    L += ["## Fisher-KPP refitted per training half", ""] + table("fk_fits", ["split", "fold", "mask", "D (mm^2/day)", "r (/day)", "K"], fkr)
    (OUT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    for s in ("splits", "fit", "score", "report"):
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("-P", type=int, default=20)
    ap.add_argument("--threads", type=int, default=16, help="(split, fold, model) trainings run at once")
    a = ap.parse_args()
    a.kappas = [cu.KAPPA]
    # the paper's fitting settings (defaults of _ucsd_combined_uot.py)
    a.tol, a.it_first, a.it_inner, a.it_max, a.tol_inner, a.n_outer, a.w_tol = 1e-3, 1500, 300, 6000, 2e-4, 12, 1e-2
    OUT.mkdir(parents=True, exist_ok=True)
    if a.splits or a.fit or a.score:
        coh, _ = cu.cohort()
        for s, fn in (("splits", stage_splits), ("fit", stage_fit), ("score", stage_score)):
            if getattr(a, s):
                with open(OUT / f"{s}.log", "a", encoding="utf-8") as lf:
                    def log(x):
                        print(x, flush=True); lf.write(x + "\n"); lf.flush()
                    log(f"=== {time.ctime()} {s}")
                    fn(coh, a, log)
                    log(f"=== {time.ctime()} done")
    if a.report:
        stage_report()


if __name__ == "__main__":
    main()
