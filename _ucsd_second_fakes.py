"""
_ucsd_second_fakes.py  --  reviewer point R2: a second fake set made by a DIFFERENT model than the one being fitted
=================================================================================================================
Dec 2026. Plan: Archive/R2_second_fakes_PLAN.md. No existing model file is changed.

Set 1 (paper): fake B = forward operator F (outward advection + exponential growth, 3 mm), the operator the rule assumes.
Set 2 (here) : fake B = Fisher-KPP with map-dependent diffusion and growth, run at 1 mm, then block-averaged to 3 mm:
    d rho/dt = div( D(x) grad rho ) + r+(x) rho (1 - rho/K) - r-(x) rho
    D(x) = D0 exp(2 * 0.5 a F_free(x)),   r(x) = (1.0 + 1.0 c G_supply(x)) / 365     (r+ / r- = its positive / negative part)
  No outward direction, no centroid, no advection. A uniform front moves at 2 sqrt(D r), so D0 = 0.04^2 / (4 r0) gives the
  same base speed as set 1 and the factor 2 makes the front speed scale as exp(0.5 a F_free), as in set 1.

  --check    simulator tests (uniform 3 mm run against _ucsd_fkpp_baseline.fk_run; front speed; mass; time step)
  --make     write the fakes
  --fit      path fit of the paper (same Runner, same ridge rule) on the chosen arms
  --forward  forward-prediction fit (R1) and forward scores on every arm
  --report   RESULTS.md and CSV files
"""
import argparse
import csv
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
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ucsd_combined_uot as cu                          # noqa: E402
import _ucsd_combined_positive_summary as ps             # noqa: E402
import _ucsd_fkpp_baseline as fk                         # noqa: E402
import _ucsd_forward_fit as ff                           # noqa: E402

OUT = cu.base.REPO / "outputs" / "ucsd_second_fakes"
PIDS = ["0007", "0032", "0036", "0047", "0124", "0155"]          # the same six patients as set 1
ARMS = {"0": (0, 0), "0.25": (0.25, 0.25), "0.5": (0.5, 0.5), "1": (1, 1), "1D": (1, 0), "1r": (0, 1)}   # (a, c)
MAIN = ("0", "0.25", "0.5", "1")
R0, V_FRONT = 1.0 / 365.0, 0.04
D0 = V_FRONT ** 2 / (4 * R0)                                     # 0.146 mm^2/day
NOISE = 0.10
FULL, OUTW = ff.FULL, ff.MODELS["outward"]


# ------------------------------------------------------------------------------- simulator
def fk_maps_run(A, mask, D, r, K, T, h, dt_cap=0.5, safety=0.9):
    """div(D grad rho) with arithmetic-mean face diffusivity, no flux through the mask wall; exact reaction step."""
    n = max(1, int(np.ceil(T / min(dt_cap, safety * h * h / (6 * float(D[mask].max()))))))
    dt = T / n
    m = mask.astype(float)
    face = []
    for ax in range(3):
        lo = [slice(None)] * 3; lo[ax] = slice(0, -1)
        hi = [slice(None)] * 3; hi[ax] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        face.append((lo, hi, 0.5 * (D[lo] + D[hi]) * m[lo] * m[hi] * dt / (h * h)))
    e, pos = np.exp(r * dt), r > 0
    rho = A * m
    for _ in range(n):
        d = np.zeros_like(rho)
        for lo, hi, c in face:
            f = c * (rho[hi] - rho[lo])
            d[lo] += f
            d[hi] -= f
        rho = rho + d
        rho = np.where(pos, K * rho * e / (K + rho * (e - 1.0)), rho * e)
    return rho, n


def fine_data(p, info):
    """A, brain, ROI and the two planted maps at 1 mm. Maps use the 3 mm ROI mean and SD, so they are the fitted maps."""
    D = cu.patient_data(p, info)
    vA = info["visits"][0]
    box = tuple(slice(int(a), int(b)) for a, b in D["box"])
    rsi = cu.nii(p, vA, "RSI_Cell")
    A1 = cu.density(p, vA, float(np.median(rsi[rsi > 0])), cu.SPECIES)[box].astype(float)
    brain = ((cu.nii(p, vA, "T1pre") > 0) | (rsi > 0))[box]
    roi = np.kron(D["roi"], np.ones((cu.H,) * 3)).astype(bool)
    free = ndimage.gaussian_filter(np.clip(cu.nii(p, vA, "RSI_Free"), 0, None).astype(np.float64), 3.0)[box]
    supply = cu.sup.supply_maps(p, vA, box, 1)["supply"]

    def z(x, k):
        R = D[f"R_{k}"][D["roi"]]
        return np.clip((x - R.mean()) / R.std(), -cu.ZCAP, cu.ZCAP)
    return D, A1, roi & (brain | (A1 > 0)), z(free, "free"), z(supply, "supply")


def make_one(job):
    p, info, arm, K = job
    a, c = ARMS[arm]
    D, A1, mask, Ff, Gs = fine_data(p, info)
    T = info["days"][-1]
    t = time.time()
    rho, n = fk_maps_run(A1, mask, D0 * np.exp(2 * 0.5 * a * Ff), R0 * (1.0 + 1.0 * c * Gs), K, T, 1.0)
    clean = cu.coarsen(rho, cu.H)
    rng = np.random.default_rng(zlib.crc32(f"noiseFK:{p}:{arm}".encode()))
    B = clean * np.exp(NOISE * rng.standard_normal(clean.shape)) * (clean > 0)
    np.savez_compressed(cu.CKPT / f"synfk{arm}_{p}.npz", **{**D, "Bsyn": B, "Bclean": clean})
    roi = D["roi"]
    return dict(arm=arm, pid=p, days=T, steps=n, secs=time.time() - t, mass_A=float(D["A"].sum()), mass_B=float(B.sum()),
                A_coarse_err=float(np.abs(cu.coarsen(A1, cu.H) - D["A"]).max()),
                r_free_1mm_vs_3mm=float(np.corrcoef(cu.coarsen(Ff, cu.H)[roi], D["F_free"][roi])[0, 1]),
                r_supply_1mm_vs_3mm=float(np.corrcoef(cu.coarsen(Gs, cu.H)[roi], D["G_supply"][roi])[0, 1]))


def pooled_K(coh):
    v = [fine_data(p, coh[p])[1] for p in PIDS]
    return float(np.percentile(np.concatenate([x[x > 0] for x in v]), 99))


def stage_make(coh, a, log):
    K = pooled_K(coh)
    log(f"   K = {K:.3f} (99th percentile of nonzero 1 mm density at A, six patients)   D0 = {D0:.4f} mm^2/day   r0 = 1/yr")
    with get_context("spawn").Pool(a.P) as pool:
        rows = pool.map(make_one, [(p, coh[p], arm, K) for arm in ARMS for p in PIDS], chunksize=1)
    for p in PIDS:                                       # size of the planted signal, before noise
        z0 = np.load(cu.CKPT / f"synfk0_{p}.npz")["Bclean"]
        for r in rows:
            if r["pid"] == p:
                z = np.load(cu.CKPT / f"synfk{r['arm']}_{p}.npz")["Bclean"]
                r["rel_L1_from_s0"] = float(np.abs(z - z0).sum() / z0.sum())
                S1 = cu.CKPT / f"syn{r['arm']}_{p}.npz"
                r["rel_L1_from_set1_fake"] = float(np.abs(np.load(S1)["Bsyn"] - np.load(cu.CKPT / f"synfk{r['arm']}_{p}.npz")["Bsyn"]).sum()
                                                   / np.load(S1)["Bsyn"].sum()) if r["arm"] in MAIN else None
    for r in rows:
        log("   " + "  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    json.dump(dict(K=K, D0=D0, r0_per_year=1.0, noise=NOISE, arms=ARMS, rows=rows), open(OUT / "fakes_made.json", "w"), indent=1)


def stage_check(coh, a, log):
    D = cu.patient_data("0036", coh["0036"])
    roi = D["roi"]
    one = np.ones(D["A"].shape)
    x = fk.fk_run(D["A"], roi, 0.146, 0.00274, 1.6, [47.0])[0]
    y, _ = fk_maps_run(D["A"], roi, 0.146 * one, 0.00274 * one, 1.6, 47.0, 3.0, dt_cap=2.0)
    log(f"   uniform maps, 3 mm, vs fk_run of the paper's baseline: max |difference| {np.abs(x - y).max():.2e}")
    y, _ = fk_maps_run(D["A"], roi, 0.146 * np.exp(D["F_free"]), 0 * one, 1.6, 47.0, 3.0)
    log(f"   no growth, map-dependent D: mass change {y.sum() / D['A'].sum() - 1:+.1e}")
    for Dv, rv in ((1.0, 0.04), (0.146, 0.04)):          # front speed in a long thin bar, after the start-up phase
        bar = np.zeros((400, 3, 3)); bar[:20] = 1.0
        pos = []
        for T in (300.0, 600.0) if Dv == 1.0 else (1000.0, 2000.0):
            q, _ = fk_maps_run(bar, bar >= 0, np.full(bar.shape, Dv), np.full(bar.shape, rv), 1.0, T, 1.0)
            i = int(np.argmax(q[:, 1, 1] < 0.5)); v = q[:, 1, 1]
            pos.append(i - 1 + (v[i - 1] - 0.5) / (v[i - 1] - v[i]))
        dT = 300.0 if Dv == 1.0 else 1000.0
        log(f"   front speed D={Dv} r={rv}: {(pos[1] - pos[0]) / dT:.4f} mm/day, theory 2 sqrt(D r) = {2 * np.sqrt(Dv * rv):.4f}")
    _, A1, mask, Ff, Gs = fine_data("0036", coh["0036"])
    k = dict(A=A1, mask=mask, D=D0 * np.exp(Ff), r=R0 * (1 + Gs), K=1.6, T=47.0, h=1.0)
    q1, n1 = fk_maps_run(**k)
    q2, n2 = fk_maps_run(**k, safety=0.45, dt_cap=0.25)
    log(f"   time step halved ({n1} -> {n2} steps): rel L1 change {np.abs(q1 - q2).sum() / q1.sum():.1e}")


# ------------------------------------------------------------------------------- path fit (the paper's procedure)
def stage_fit(coh, a, log):
    R = cu.Runner(a, log)
    for arm in a.arms.split(","):
        tag, prefix = f"synfk{arm}", f"pos_synfk{arm}"
        data = {p: (cu.patient_data(p, coh[p]), coh[p]["days"][-1]) for p in PIDS}
        plain = R.plain(PIDS, coh, tag, prefix)
        for name, m, kappa in [("full", FULL, 0.1), ("outward", OUTW, 0.1)] + [("full", FULL, k) for k in a.kappas]:
            st = R.train(cu.kname(name, kappa), m, PIDS, coh, data, tag, prefix, plain, kappa)
            t = st["trace"][-1]
            s, c = ARMS[arm]
            json.dump(dict(arm=arm, model=name, kappa=kappa, strength=max(s, c), names=dict(th=["log_base_speed"] + m.speed, b=["base"] + m.growth),
                           planted=dict(th=[float(np.log(V_FRONT))] + [0.5 * s if k == "free" else 0.0 for k in m.speed],
                                        b=[1.0] + [1.0 * c if g == "supply" else 0.0 for g in m.growth]),
                           recovered=dict(th=t["th"], b=t["b"]), lam=st["lam"], converged=st["converged"], n_outer=len(st["trace"]) - 1),
                      open(OUT / f"fit_{arm}_{cu.kname(name, kappa)}.json", "w"), indent=1)
            log(f"   FIT arm {arm} {name} kappa {kappa}: th={np.round(t['th'], 3).tolist()} b={np.round(t['b'], 3).tolist()} converged={st['converged']}")


# ------------------------------------------------------------------------------- forward fit + forward scores
def stage_forward(coh, a, log):
    train = [(p, coh[p]["days"][-1]) for p in PIDS]
    pf = {(arm, n): json.load(open(OUT / f"fit_{arm}_{n}.json"))["recovered"] for arm in ARMS for n in ("full", "outward")}
    flat = lambda r: r["th"] + r["b"]
    with get_context("spawn").Pool(a.P) as pool:
        ow = ff.fit_all(pool, {arm: dict(model="outward", kind=a.loss, tag=f"synfk{arm}", train=train, seed=f"fk{arm}:o",
                                         path=flat(pf[arm, "outward"])) for arm in ARMS}, log)
        fu = ff.fit_all(pool, {arm: dict(model="full", kind=a.loss, tag=f"synfk{arm}", train=train, seed=f"fk{arm}:f",
                                         outward=ow[arm]["w"], path=flat(pf[arm, "full"])) for arm in ARMS}, log)
    res = {}
    for arm in ARMS:
        rows = {}
        for p, d in train:
            D = ff.data(f"synfk{arm}", p)
            Y = D["target"]
            rows[p] = {"noise_floor": cu.score2(D["Bclean"], Y), "B=A": ff.sc(None, D, None, d, Y),
                       "path_full": ff.sc(FULL, D, flat(pf[arm, "full"]), d, Y), "path_outward": ff.sc(OUTW, D, flat(pf[arm, "outward"]), d, Y),
                       "forward_full": ff.sc(FULL, D, fu[arm]["w"], d, Y), "forward_outward": ff.sc(OUTW, D, ow[arm]["w"], d, Y)}
        res[arm] = dict(rows=rows, forward_full=fu[arm], forward_outward=ow[arm])
    json.dump(res, open(OUT / f"forward_{a.loss}.json", "w"), indent=1)


# ------------------------------------------------------------------------------- tables (formatting of saved results only)
def stage_report():
    med = lambda v: float(np.median(v))
    yn = lambda x: "yes" if x else "no"

    def table(name, head, rows):
        with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)
        return ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]

    set1 = ps.load()

    def record(fset, arm, k):
        if fset == 1:
            return set1.get((float(arm), k))
        f = OUT / f"fit_{arm}_{cu.kname('full', k)}.json"
        return json.load(open(f)) if f.exists() else None

    def verdicts(r, r0):
        j = ps.judge(r, r0)
        sp, gr = j["found_speed"] and j["nothing_invented_speed"], j["found_growth"] and j["nothing_invented_growth"]
        return j, sp, gr

    W = ("free", "cbv", "infl", "free_x_infl", "supply", "leak")
    det, zero = [], []
    for k in (0.1, 0.0, 1.0):
        for fset in (1, 2):
            for arm in (ARMS if fset == 2 else MAIN):
                r = record(fset, arm, k)
                if r is None:
                    continue
                th, b = ps.weights(r)
                w = {**th, **b}
                a, c = ARMS[arm]
                planted = {"free": 0.5 * a, "supply": 1.0 * c}
                zero.append([k, fset, arm] + [f"{w[n]:+.3f}" + ("" if planted.get(n) else " (0)") for n in W])
                j, sp, gr = verdicts(r, record(fset, "0", k))
                row = [k, fset, arm, f"{0.5 * a:g}", f"{j['free']:+.3f}", f"{j['max_null_speed']:.3f}", f"{1.5 * j['D0_speed']:.3f}",
                       f"{1.0 * c:g}", f"{j['supply']:+.3f}", f"{j['max_null_growth']:.3f}", f"{1.5 * j['D0_growth']:.3f}"]
                if arm == "0":
                    # nothing is planted: the size conditions alone, to show whether they would already fire
                    row += [f"baseline (size test alone: {yn(j['found_speed'])})", f"baseline (size test alone: {yn(j['found_growth'])})", "-", "-"]
                else:
                    other = "-"
                    if fset == 2:
                        _, s1, g1 = verdicts(r, record(1, "0", k))
                        other = f"{yn(s1)} / {yn(g1)}"
                    row += [yn(sp) + (" (nothing planted)" if not a else ""), yn(gr) + (" (nothing planted)" if not c else ""), yn(sp and gr), other]
                det.append(row + [yn(r.get("converged"))])
    L = ["# R2 results: a second fake set made by a different model", "",
         "Tables written by `_ucsd_second_fakes.py --report` from saved fits. Explanation: `Archive/R2_second_fakes_REPORT.md`.",
         "Fake set 1 = made with the fitted model's own operator (the paper). Fake set 2 = Fisher-KPP at 1 mm, averaged to 3 mm.",
         "Arms: s = 0, 0.25, 0.5, 1 have both effects; 1D = only diffusion mapped (s = 1); 1r = only growth mapped (s = 1).", "",
         "## Detection, speed and growth separately (path fit, the paper's procedure)", "",
         "Detected = planted weight > 0, at least 2 x the largest zero-effect weight of its block, and that zero-effect weight within its limit (1.5 x D0).", ""]
    L += table("detection", ["kappa", "fake set", "arm", "free planted", "free found", "largest zero-effect speed weight", "its limit", "supply planted",
                             "supply found", "abs(leak)", "its limit", "speed detected", "growth detected", "both", "speed / growth using set 1's D0", "converged"], det)
    L += ["## Every map weight at every strength; (0) marks a weight whose planted value is zero", ""]
    L += table("map_weights", ["kappa", "fake set", "arm"] + list(W), zero)

    f = OUT / "forward_primary.json"
    if f.exists():
        F = json.load(open(f))
        N = ("noise_floor", "path_full", "path_outward", "forward_full", "forward_outward", "B=A")
        rows, per = [], []
        for arm, v in F.items():
            R = list(v["rows"].values())
            for n in N:
                q = [r[n] for r in R]
                wins = lambda ref, m, sg: "-" if n == ref else sum(sg * (r[n][m] - r[ref][m]) > 0 for r in R)
                rows.append([arm, n, f"{med([x['rel_L1'] for x in q]):.3f}", f"{med([x['dice'] for x in q]):.3f}", f"{med([x['mass_ratio'] for x in q]):.2f}",
                             wins("path_outward", "rel_L1", -1), wins("path_outward", "dice", 1), wins("B=A", "rel_L1", -1), wins("B=A", "dice", 1)])
            per += [[arm, p, n, r[n]["rel_L1"], r[n]["dice"], r[n]["mass_ratio"]] for p, r in v["rows"].items() for n in N]
        L += ["## How well each rule predicts the second fakes (median of 6, in-sample)", "",
              "noise_floor = the noise-free simulated B against the noisy B, the best possible score.", ""]
        L += table("forward_scores", ["arm", "rule", "median rel L1", "median Dice95", "median predicted/true mass", "beats path_outward (rel L1, of 6)",
                                      "beats path_outward (Dice95)", "beats B=A (rel L1)", "beats B=A (Dice95)"], rows)
        with open(OUT / "forward_per_patient.csv", "w", newline="", encoding="utf-8") as g:
            csv.writer(g).writerows([["arm", "patient", "rule", "rel_L1", "dice95", "predicted_over_true_mass"]] + per)
        nm = ["log_base_speed"] + FULL.speed + ["base"] + FULL.growth
        rows = []
        for arm, v in F.items():
            x = v["forward_full"]
            rows.append([arm, f"{x['loss']:+.4f}", f"{x['n_starts_within_1e3']}/{len(x['starts'])}"] + [f"{u:+.3f}" for u in x["w"]]
                        + [", ".join(nm[i] for i in x["at_bound"])])
        L += ["## Weights of the forward-prediction fit (R1 method) on the second fakes", ""]
        L += table("forward_weights", ["arm", "training loss", "starts agreeing"] + nm + ["at its limit"], rows)
    (OUT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    for s in ("check", "make", "fit", "forward", "report"):
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("-P", type=int, default=6)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--kappas", default="", help="extra ridge settings for the full model, e.g. 0,1")
    ap.add_argument("--loss", default="primary")
    a = ap.parse_args()
    a.kappas = [float(k) for k in a.kappas.split(",") if k]
    # the fitting settings of the paper's positive control (defaults of _ucsd_combined_uot.py)
    a.tol, a.it_first, a.it_inner, a.it_max, a.tol_inner, a.n_outer, a.w_tol = 1e-3, 1500, 300, 6000, 2e-4, 12, 1e-2
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        return stage_report()
    coh, _ = cu.cohort()
    for s, fn in (("check", stage_check), ("make", stage_make), ("fit", stage_fit), ("forward", stage_forward)):
        if getattr(a, s):
            name = s + (f"_{a.arms.replace(',', '_')}" if s == "fit" else f"_{a.loss}" if s == "forward" else "")
            with open(OUT / f"{name}.log", "a", encoding="utf-8") as lf:
                def log(x):
                    print(x, flush=True); lf.write(x + "\n"); lf.flush()
                log(f"=== {time.ctime()} {name}")
                fn(coh, a, log)
                log(f"=== {time.ctime()} done")


if __name__ == "__main__":
    main()
