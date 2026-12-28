"""
_ucsd_forward_fit.py  --  reviewer point R1: report and fit the shared weights by FORWARD-PREDICTION error
=====================================================================================================
Dec 2026. Adds to _ucsd_combined_uot.py without changing it: data, maps, placebos, split, Model.fields, the forward
operator F (predict -> forward) and the scores are all imported from there. Plan: Archive/R1_forward_fit_PLAN.md.

  --fakes   (a) forward score of the path-fitted rule at each planted strength (read from score_validation.json and
                recomputed here as a check), and the forward fit on the same fakes (gate for --real)
  --real    (b) per fold: guess weights -> push each training patient's A forward with F -> rel L1 against the real B
                -> adjust the weights to shrink it. No transport solve, no rounds. Freeze, score the other half.

  --report  readable tables (RESULTS.md and CSV files) from the two JSON files

Needs the data_*.npz / syn*_*.npz files and the results that _ucsd_combined_uot.py leaves behind.
"""
import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ucsd_combined_uot as cu                          # noqa: E402

SRC = cu.OUT                                             # path-fit results (read only)
OUT = cu.base.REPO / "outputs" / "ucsd_forward_fit"
FULL = cu.Model(["free", "cbv", "infl", "free_x_infl"], ["supply", "leak"])
MODELS = {"outward": cu.Model([], []), "full": FULL, "shuffled": FULL, "rotated": FULL}
MAPS_OF = {"outward": "real", "full": "real", "shuffled": "shuffled", "rotated": "rotated"}
NAMES_W = ["log_base_speed"] + FULL.speed + ["base"] + FULL.growth
LOSSES = ("primary", "ridge", "mean", "balanced")
N_RANDOM = 5
KAPPA = cu.KAPPA
FIT_MAX_STEPS = 2000      # during fitting only: > 300 cells per interval, far outside every box; given BAD instead
BAD = 1e6
FD = 1e-3


# ------------------------------------------------------------------------------- data (one copy per worker)
_D = {}


def fake(p, s):
    z = np.load(cu.CKPT / f"syn{s}_{p}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def data(tag, p):
    """tag = real | shuffled | rotated | syn<strength>. Returns the D dict; D['target'] is the scan fitted to."""
    if (tag, p) not in _D:
        if tag.startswith("syn"):
            D = fake(p, tag[3:])
            D["target"] = D["Bsyn"]
        else:
            z = np.load(cu.CKPT / f"data_{p}.npz", allow_pickle=True)
            D = {k: z[k] for k in z.files}
            if tag in cu.PLACEBO:
                D = cu.PLACEBO[tag](D, p)
            D["target"] = D["B"]
        _D[(tag, p)] = D
    return _D[(tag, p)]


# ------------------------------------------------------------------------------- loss
def split_w(m, w):
    n = 1 + len(m.speed)
    return w[:n], w[n:]


def patient_error(m, tag, p, day, w, balanced):
    D = data(tag, p)
    th, b = split_w(m, w)
    vb, gb = m.fields(D, th, b, day)
    if np.abs(vb).max() / 0.15 > FIT_MAX_STEPS:
        return 1.0 if balanced else BAD
    P = cu.forward(D["A"], vb, gb)
    Y = D["target"]
    den = Y.sum() + (P.sum() if balanced else 0.0)
    e = float(np.abs(P - Y).sum() / den)
    return e if np.isfinite(e) else (1.0 if balanced else BAD)


def loss(w, m, tag, train, kind, lam=None):
    e = np.array([patient_error(m, tag, p, d, w, kind == "balanced") for p, d in train])
    if kind in ("mean", "balanced"):
        return float(e.mean())
    v = float(np.log(np.maximum(e, 1e-12)).mean())
    if lam is not None:
        th, b = split_w(m, w)
        v += lam[0] * float((th[1:] ** 2).sum()) / 2 + lam[1] * float((b[1:] ** 2).sum()) / 2
    return v


def grad(w, *args):
    g = np.zeros(len(w))
    for i in range(len(w)):
        e = np.zeros(len(w)); e[i] = FD
        g[i] = (loss(w + e, *args) - loss(w - e, *args)) / (2 * FD)
    return g


def curvature_lambda(w, m, tag, train):
    """kappa x mean diagonal curvature of each block's non-intercept weights at w (negative parts dropped)."""
    h, f0, c = 0.05, loss(w, m, tag, train, "primary"), np.zeros(len(w))
    for i in range(len(w)):
        e = np.zeros(len(w)); e[i] = h
        c[i] = max((loss(w + e, m, tag, train, "primary") - 2 * f0 + loss(w - e, m, tag, train, "primary")) / h ** 2, 0)
    cs, cg = split_w(m, c)
    return [KAPPA * float(cs[1:].mean()), KAPPA * float(cg[1:].mean())]


def bounds(m):
    return ([(np.log(1e-4), np.log(1.0))] + [(-3, 3)] * len(m.speed) + [(-20, 20)] * (1 + len(m.growth)))


def run_start(job):
    m = MODELS[job["model"]]
    kind = job["kind"]
    args = (m, job["tag"], job["train"], "primary" if kind == "ridge" else kind, job.get("lam"))
    bd = bounds(m)
    w0 = np.clip(np.array(job["w0"], float), [b[0] for b in bd], [b[1] for b in bd])
    t = time.time()
    r = minimize(loss, w0, args=args, jac=grad, method="L-BFGS-B", bounds=bd,
                 options=dict(maxiter=300, ftol=1e-10, gtol=1e-6, maxls=30))
    return dict(id=job["id"], start=job["start"], loss0=loss(w0, *args), loss=float(r.fun), w=r.x.tolist(),
                nit=int(r.nit), ok=bool(r.success), sec=time.time() - t)


def starts(m, seed, outward=None, path=None):
    ns, ng = 1 + len(m.speed), 1 + len(m.growth)
    S = {"default": np.r_[np.log(0.02), np.zeros(ns - 1 + ng)]}
    if path is not None:
        S["path"] = np.array(path)
    if outward is not None and ns > 1:
        S["nested"] = np.r_[outward[0], np.zeros(ns - 1), outward[1], np.zeros(ng - 1)]
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    for i in range(N_RANDOM):
        S[f"random{i}"] = np.r_[rng.uniform(np.log(0.005), np.log(0.1)), rng.normal(0, 0.5, ns - 1), rng.normal(0, 1, ng)]
    return S


def fit_all(pool, specs, log):
    """specs: id -> dict(model, kind, tag, train, path, outward, lam). Best TRAINING loss over the starts."""
    jobs = [dict(id=i, start=sn, w0=w.tolist(), model=s["model"], kind=s["kind"], tag=s["tag"], train=s["train"], lam=s.get("lam"))
            for i, s in specs.items()
            for sn, w in starts(MODELS[s["model"]], s["seed"], s.get("outward"), s.get("path")).items()]
    res = {i: [] for i in specs}
    for r in pool.imap_unordered(run_start, jobs):
        res[r["id"]].append(r)
    out = {}
    for i, L in res.items():
        L.sort(key=lambda r: r["loss"])
        m = MODELS[specs[i]["model"]]
        bd = bounds(m)
        hit = [k for k, (x, b) in enumerate(zip(L[0]["w"], bd)) if min(x - b[0], b[1] - x) < 1e-6]
        out[i] = dict(w=L[0]["w"], loss=L[0]["loss"], best_start=L[0]["start"], ok=L[0]["ok"], nit=L[0]["nit"],
                      n_starts_within_1e3=sum(r["loss"] - L[0]["loss"] < 1e-3 for r in L), at_bound=hit, lam=specs[i].get("lam"),
                      starts=L)
        log(f"   {i:34s} loss {L[0]['loss']:+.4f} ({L[0]['start']}, {out[i]['n_starts_within_1e3']}/{len(L)} starts agree)"
            f"  w={np.round(L[0]['w'], 3).tolist()}" + (f"  AT BOUND {hit}" if hit else ""))
    return out


def sc(m, D, w, day, Y):
    th, b = split_w(m, np.asarray(w, float)) if m is not None else (None, None)
    return cu.score2(cu.predict(m, D, th, b, day), Y)


# ------------------------------------------------------------------------------- (a) + gate
def stage_fakes(pool, coh, log):
    V = json.load(open(SRC / "score_validation.json"))
    pids = ["0007", "0032", "0036", "0047", "0124", "0155"]
    train = [(p, coh[p]["days"][-1]) for p in pids]
    S = ("0", "0.25", "0.5", "1")
    pc = {s: json.load(open(SRC / f"positive_control_s{s}.json"))[f"{s}|k0.1"] for s in S}
    ow = fit_all(pool, {f"syn{s} outward": dict(model="outward", kind="primary", tag=f"syn{s}", train=train, seed=f"syn{s}:o")
                        for s in S}, log)
    fu = fit_all(pool, {f"syn{s} full": dict(model="full", kind="primary", tag=f"syn{s}", train=train, seed=f"syn{s}:f",
                                             outward=ow[f"syn{s} outward"]["w"],
                                             path=pc[s]["recovered"]["th"] + pc[s]["recovered"]["b"]) for s in S}, log)
    res, worst = {}, 0.0
    for s in S:
        planted = pc[s]["planted"]["th"] + pc[s]["planted"]["b"]
        path = pc[s]["recovered"]["th"] + pc[s]["recovered"]["b"]
        rows = {}
        for p, d in train:
            D = data(f"syn{s}", p)
            Y = D["target"]
            rows[p] = {"B=A": sc(None, D, None, d, Y), "outward_planted": sc(MODELS["outward"], D, [planted[0], planted[5]], d, Y),
                       "planted": sc(FULL, D, planted, d, Y), "path_fit": sc(FULL, D, path, d, Y),
                       "forward_fit": sc(FULL, D, fu[f"syn{s} full"]["w"], d, Y),
                       "outward_forward_fit": sc(MODELS["outward"], D, ow[f"syn{s} outward"]["w"], d, Y)}
            for mine, old in (("path_fit", "recovered"), ("planted", "planted"), ("B=A", "B=A")):
                worst = max(worst, abs(rows[p][mine]["rel_L1"] - V[s]["rows"][p][old]["rel_L1"]),
                            abs(rows[p][mine]["dice"] - V[s]["rows"][p][old]["dice"]))
        res[s] = dict(rows=rows, planted=planted, path_fit=path, forward_fit=fu[f"syn{s} full"], outward_forward_fit=ow[f"syn{s} outward"])
    log(f"   check: path-fit / planted / B=A scores recomputed here vs score_validation.json, max difference {worst:.1e}")
    w = np.array(res["1"]["forward_fit"]["w"])
    nul_s, nul_g = float(np.abs(w[[2, 3, 4]]).max()), float(abs(w[7]))
    gate = bool(w[1] > 0 and w[6] > 0 and w[1] >= 2 * nul_s and w[6] >= 2 * nul_g)
    log(f"   GATE (s=1): free {w[1]:+.3f} vs do-nothing {nul_s:.3f}; supply {w[6]:+.3f} vs do-nothing {nul_g:.3f} -> {'PASS' if gate else 'FAIL'}")
    json.dump(dict(strengths=res, names=NAMES_W, gate_pass=gate, recompute_max_diff=worst), open(OUT / "fakes.json", "w"), indent=1)


# ------------------------------------------------------------------------------- (b)
PAIRS = [("full", "outward"), ("full", "shuffled"), ("full", "rotated"), ("full", "B=A"), ("outward", "B=A")]


def stage_real(pool, coh, log):
    if not json.load(open(OUT / "fakes.json"))["gate_pass"]:
        raise SystemExit("gate on the fakes not passed; real patients not fitted (plan)")
    R = json.load(open(SRC / "real_results.json"))
    folds = [(R["halves"][0], R["halves"][1]), (R["halves"][1], R["halves"][0])]
    tr = [[(p, coh[p]["days"][-1]) for p in f[0]] for f in folds]
    pw = {(f, n): R["folds"][str(f)][n]["weights"]["th"] + R["folds"][str(f)][n]["weights"]["b"] for f in (0, 1) for n in MODELS}

    def spec(f, n, kind, **k):
        return dict(model=n, kind=kind, tag=MAPS_OF[n], train=tr[f], seed=f"real:{f}:{n}:{kind}", path=pw[f, n], **k)

    fits = {}
    for kind in LOSSES:
        log(f"\n  FIT, loss = {kind}")
        # outward has no map weights to penalise, so ridge = primary for it
        fits.update(fit_all(pool, {f"{kind}|f{f}|outward": spec(f, "outward", "primary" if kind == "ridge" else kind) for f in (0, 1)}, log))
        sp = {}
        for f in (0, 1):
            for n in ("full", "shuffled", "rotated"):
                k = dict(outward=fits[f"{kind}|f{f}|outward"]["w"])
                if kind == "ridge":
                    k["lam"] = curvature_lambda(np.array(fits[f"primary|f{f}|{n}"]["w"]), FULL, MAPS_OF[n], tr[f])
                sp[f"{kind}|f{f}|{n}"] = spec(f, n, kind, **k)
        fits.update(fit_all(pool, sp, log))
        json.dump(fits, open(OUT / "fits_partial.json", "w"))

    # ---- frozen weights -> the other half (B and every middle scan at its own day)
    FK = json.load(open(SRC / "fkpp_results.json"))
    rows, worst = [], 0.0
    for f, (_, te) in enumerate(folds):
        for p in te:
            D, days, vis = data("real", p), coh[p]["days"], coh[p]["visits"]
            T = [("B", vis[-1], days[-1], D["B"])] + [("mid", v, days[i + 1], D["M"][i]) for i, v in enumerate(vis[1:-1])]
            for kind, v, day, Y in T:
                old = next(r for r in R["primary"][p] if r["kind"] == kind and r["visit"] == v)
                s = {"path": {n: sc(MODELS[n], data(MAPS_OF[n], p), pw[f, n], day, Y) for n in MODELS}}
                s["path"]["B=A"] = sc(None, D, None, day, Y)
                worst = max([worst] + [max(abs(s["path"][n]["rel_L1"] - old["scores"][n]["rel_L1"]) / old["scores"][n]["rel_L1"],
                                           abs(s["path"][n]["dice"] - old["scores"][n]["dice"])) for n in s["path"]])
                for L in LOSSES:
                    s[L] = {n: sc(MODELS[n], data(MAPS_OF[n], p), fits[f"{L}|f{f}|{n}"]["w"], day, Y) for n in MODELS}
                    s[L]["B=A"] = s["path"]["B=A"]
                fk = next(r for r in FK["folds"][str(f)]["roi"]["test"][p] if r["kind"] == kind and r["visit"] == v)
                rows.append(dict(pid=p, kind=kind, visit=v, day=day, fold=f, scores=s, fk_roi=fk))
    log(f"\n   check: path-fitted scores recomputed here vs real_results.json, max difference {worst:.1e}")

    train_err = {i: {p: cu.score2(cu.predict(MODELS[i.split('|')[2]], data(MAPS_OF[i.split('|')[2]], p),
                                             *split_w(MODELS[i.split('|')[2]], np.array(fits[i]["w"])), d), data("real", p)["B"])
                     for p, d in tr[int(i.split('|')[1][1])]} for i in fits}
    comp = {}
    for L in ("path",) + LOSSES:
        for kind in ("B", "mid"):
            it = [r for r in rows if r["kind"] == kind]
            g = lambda n, k, LL=L: [r["scores"][LL][n][k] for r in it]
            c = {f"{x}_vs_{y}": dict(rel_L1=cu.paired(g(x, "rel_L1"), g(y, "rel_L1"), True), dice=cu.paired(g(x, "dice"), g(y, "dice"), False))
                 for x, y in PAIRS}
            if L != "path":
                for n in ("full", "outward"):
                    c[f"{n}_vs_path-fitted_{n}"] = dict(rel_L1=cu.paired(g(n, "rel_L1"), g(n, "rel_L1", "path"), True),
                                                        dice=cu.paired(g(n, "dice"), g(n, "dice", "path"), False))
            c["full_vs_FK-roi"] = dict(rel_L1=cu.paired(g("full", "rel_L1"), [r["fk_roi"]["rel_L1"] for r in it], True),
                                       dice=cu.paired(g("full", "dice"), [r["fk_roi"]["dice"] for r in it], False))
            comp[f"{L}|{kind}"] = c
    verdict = {L: bool(all(comp[f"{L}|B"][f"full_vs_{y}"][k]["wins"] >= 8 for y in ("outward", "shuffled", "rotated")
                           for k in ("rel_L1", "dice"))) for L in ("path",) + LOSSES}
    for L in ("path",) + LOSSES:
        log(f"\n  HELD-OUT last scan, weights from: {L}   maps informative under the decision rule: {verdict[L]}")
        for c, v in comp[f"{L}|B"].items():
            log(f"   {c:32s} rel L1 wins {v['rel_L1']['wins']:2d}/14 med {v['rel_L1']['median_diff']:+.3f} p={v['rel_L1']['p']:.3f} | "
                f"Dice wins {v['dice']['wins']:2d}/14 med {v['dice']['median_diff']:+.3f} p={v['dice']['p']:.3f}")
        it = [r for r in rows if r["kind"] == "B"]
        for n in ("B=A", "outward", "full", "shuffled", "rotated"):
            q = [r["scores"][L][n] for r in it]
            log(f"   {n:9s} median rel L1 {np.median([x['rel_L1'] for x in q]):.3f}  Dice {np.median([x['dice'] for x in q]):.3f}"
                f"  predicted/observed mass: median {np.median([x['mass_ratio'] for x in q]):.2f}, range {min(x['mass_ratio'] for x in q):.3g}-{max(x['mass_ratio'] for x in q):.3g}")
    json.dump(dict(halves=R["halves"], names=NAMES_W, fits=fits, rows=rows, train_scores=train_err, comparisons=comp,
                   maps_informative=verdict, recompute_max_diff=worst), open(OUT / "real.json", "w"), indent=1)
    (OUT / "fits_partial.json").unlink()


# ------------------------------------------------------------------------------- readable tables (no computation of fits)
def stage_report():
    import csv
    med = lambda v: float(np.median(v))
    A, R = json.load(open(OUT / "fakes.json")), json.load(open(OUT / "real.json"))

    def table(name, head, rows):
        with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)
        return ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]

    L = ["# R1 results: scoring and fitting the weights by forward prediction", "",
         "Tables written by `_ucsd_forward_fit.py --report` from `fakes.json` and `real.json`. Explanation: `Archive/R1_forward_fit_REPORT.md`.",
         "rel L1: lower is better; predicting no tumor at all scores exactly 1. Dice95: higher is better.", ""]
    FN = ("planted", "path_fit", "forward_fit", "outward_planted", "outward_forward_fit", "B=A")
    rows = []
    for s, v in A["strengths"].items():
        for n in FN:
            q = [r[n] for r in v["rows"].values()]
            rows.append([s, n, f"{med([x['rel_L1'] for x in q]):.3f}", f"{med([x['dice'] for x in q]):.3f}",
                         sum(r[n]["rel_L1"] < r["outward_planted"]["rel_L1"] for r in v["rows"].values()) if n not in ("outward_planted",) else "-",
                         sum(r[n]["rel_L1"] < r["B=A"]["rel_L1"] for r in v["rows"].values()) if n != "B=A" else "-"])
    L += ["## (a) Positive control: how well each rule predicts the fake B (median of 6 fakes, in-sample)", ""]
    L += table("a_positive_control_scores", ["strength s", "rule", "median rel L1", "median Dice95", "beats outward_planted (of 6, rel L1)", "beats B=A (of 6, rel L1)"], rows)
    rows = [[s, n] + [f"{x:+.3f}" for x in w] for s, v in A["strengths"].items()
            for n, w in (("planted", v["planted"]), ("path fit", v["path_fit"]), ("forward fit", v["forward_fit"]["w"]))]
    L += ["## (a) Positive control: planted and recovered weights", ""] + table("a_positive_control_weights", ["strength s", "rule"] + A["names"], rows)

    B = [r for r in R["rows"] if r["kind"] == "B"]
    M = ("B=A", "outward", "full", "shuffled", "rotated")
    ALL = ("path",) + LOSSES
    rows = []
    for k in ALL:
        for n in M:
            q = [r["scores"][k][n] for r in B]
            mr = [x["mass_ratio"] for x in q]
            rows.append([k, n, f"{med([x['rel_L1'] for x in q]):.3f}", f"{med([x['dice'] for x in q]):.3f}", f"{med(mr):.3f}",
                         f"{min(mr):.2g} to {max(mr):.2g}", sum(x < 0.2 for x in mr)])
    L += ["## (b) Held-out patients, last scan (n = 14)", "", "`path` is the fit in the paper. The other four are forward fits; `primary` is the planned one.", ""]
    L += table("b_heldout_scores", ["fit", "model", "median rel L1", "median Dice95", "median predicted/observed mass", "range", "patients with under 20% of the real mass"], rows)
    rows = []
    for k in ALL:
        for kind in ("B", "mid"):
            for c, v in R["comparisons"][f"{k}|{kind}"].items():
                rows.append([k, "last" if kind == "B" else "middle", c] + [x for m in ("rel_L1", "dice") for x in
                            (f"{v[m]['wins']}/{v[m]['n']}", f"{v[m]['median_diff']:+.4f}", f"{v[m]['p']:.3f}")])
    L += ["## (b) Paired comparisons (first model vs second; p values are descriptive)", ""]
    L += table("b_comparisons", ["fit", "scan", "comparison", "rel L1 wins", "rel L1 median diff", "rel L1 p", "Dice95 wins", "Dice95 median diff", "Dice95 p"], rows)
    L += ["Maps informative under the decision rule: " + ", ".join(f"{k} = {v}" for k, v in R["maps_informative"].items()), ""]
    rows = []
    for i, f in R["fits"].items():
        k, fold, n = i.split("|")
        w = f["w"] if n != "outward" else [f["w"][0]] + [None] * 4 + [f["w"][1]] + [None] * 2
        rows.append([k, fold[1], n, f"{f['loss']:+.4f}", f"{f['n_starts_within_1e3']}/{len(f['starts'])}"] + ["" if x is None else f"{x:+.3f}" for x in w]
                    + [", ".join((R["names"] if n != "outward" else ["log_base_speed", "base"])[j] for j in f["at_bound"])])
    L += ["## (b) Fitted weights", ""] + table("b_fitted_weights", ["fit", "fold", "model", "training loss", "starts agreeing"] + R["names"] + ["at its limit"], rows)
    with open(OUT / "b_per_patient.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["patient", "scan", "visit", "day", "fold", "fit", "model", "rel_L1", "dice95", "predicted_over_observed_mass"])
        c.writerows([r["pid"], r["kind"], r["visit"], r["day"], r["fold"], k, n, r["scores"][k][n]["rel_L1"], r["scores"][k][n]["dice"],
                     r["scores"][k][n]["mass_ratio"]] for r in R["rows"] for k in ALL for n in M)
    (OUT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fakes", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("-P", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        return stage_report()
    coh, _ = cu.cohort()
    with get_context("spawn").Pool(a.P) as pool:
        for on, name, fn in ((a.fakes, "fakes", stage_fakes), (a.real, "real", stage_real)):
            if on:
                with open(OUT / f"{name}.log", "w", encoding="utf-8") as lf:
                    def log(x):
                        print(x, flush=True); lf.write(x + "\n"); lf.flush()
                    log(f"=== {time.ctime()} stage={name}")
                    fn(pool, coh, log)
                    log(f"=== {time.ctime()} done")


if __name__ == "__main__":
    main()
