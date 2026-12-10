"""
_ucsd_combined_positive_summary.py  --  pass/fail table for the combined-model positive control
================================================================================================
Strength sweep 0, 0.25, 0.5, 1 (planted: free-water speed weight 0.5 x s, supply growth 1 x s per year; every other
map weight 0). One question per strength: did the model find what we planted, and nothing we did not plant?

Criterion, FIXED before any strength finished (7 Nov 2026):
  do-nothing maps : every map planted at 0, read from the results (v2: speed cbv, infl, free_x_infl; growth leak;
                    cell was dropped after the v1 control failed -- see POSTHOC_DROP in _ucsd_combined_uot.py)
  D0_block        : largest |weight| over ALL map weights of that block at strength 0 (same kappa)
  FOUND IT        : free > 0 and |free| >= 2 x max|do-nothing speed|, AND supply > 0 and |supply| >= 2 x max|do-nothing growth|
  NOTHING INVENTED: max|do-nothing speed| <= 1.5 x D0_speed, AND max|do-nothing growth| <= 1.5 x D0_growth
  PASS            : FOUND IT and NOTHING INVENTED (speed and growth both)
Headline: kappa = 0.1 x curvature (main ridge). kappa 0 and 1 are a side check, same rule.
The smallest passing strength is the smallest effect the model can see; anything smaller is invisible on real data.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "outputs" / "ucsd_combined_uot"
STRENGTHS = [0.0, 0.25, 0.5, 1.0]
KAPPAS = [0.1, 0.0, 1.0]
FOUND_X, INVENT_X = 2.0, 1.5


def load():
    """All finished results as {(strength, kappa): record}; handles both file formats."""
    res = {}
    for f in sorted(OUT.glob("positive_control_s*.json")):
        if f.name.startswith("positive_control_summary"):
            continue
        for key, r in json.load(open(f)).items():
            k = float(r.get("kappa", 0.1))
            res[(float(r["strength"]), k)] = r
    return res


def weights(r):
    th = dict(zip(r["names"]["th"], r["recovered"]["th"]))
    b = dict(zip(r["names"]["b"], r["recovered"]["b"]))
    return th, b


def nulls(r):
    """Map weights planted at 0 (intercepts excluded)."""
    sp = [n for n, t in zip(r["names"]["th"][1:], r["planted"]["th"][1:]) if n != "free"]
    gr = [n for n, t in zip(r["names"]["b"][1:], r["planted"]["b"][1:]) if n != "supply"]
    return sp, gr


def judge(r, r0):
    th, b = weights(r)
    SPEED_NULL, GROWTH_NULL = nulls(r)
    ns = max(abs(th[m]) for m in SPEED_NULL)
    ng = max(abs(b[m]) for m in GROWTH_NULL)
    out = dict(free=th["free"], supply=b["supply"], max_null_speed=ns, max_null_growth=ng,
               converged=r.get("converged"), lam=r.get("lam"))
    pl_th = dict(zip(r["names"]["th"], r["planted"]["th"]))
    pl_b = dict(zip(r["names"]["b"], r["planted"]["b"]))
    out["ratio_free"] = th["free"] / pl_th["free"] if pl_th["free"] else None
    out["ratio_supply"] = b["supply"] / pl_b["supply"] if pl_b["supply"] else None
    if r0 is None:
        out["verdict"] = "no strength-0 baseline yet"
        return out
    th0, b0 = weights(r0)
    d0s = max(abs(th0[m]) for m in ["free"] + SPEED_NULL)
    d0g = max(abs(b0[m]) for m in ["supply"] + GROWTH_NULL)
    found_s = th["free"] > 0 and abs(th["free"]) >= FOUND_X * ns
    found_g = b["supply"] > 0 and abs(b["supply"]) >= FOUND_X * ng
    inv_s = ns <= INVENT_X * d0s
    inv_g = ng <= INVENT_X * d0g
    out.update(D0_speed=d0s, D0_growth=d0g, found_speed=found_s, found_growth=found_g,
               nothing_invented_speed=inv_s, nothing_invented_growth=inv_g)
    out["verdict"] = "PASS" if (found_s and found_g and inv_s and inv_g) else "FAIL"
    return out


def main():
    res = load()
    lines = [__doc__.strip().split("\n")[0], ""]
    table = {}
    for k in KAPPAS:
        r0 = res.get((0.0, k))
        row, det = [], []
        for s in STRENGTHS:
            r = res.get((s, k))
            if r is None:
                row.append("not done")
                continue
            if s == 0.0:
                th, b = weights(r)
                SPEED_NULL, GROWTH_NULL = nulls(r)
                row.append("(baseline)")
                det.append(f"  s=0: all map weights should be ~0 -> speed max|w| "
                           f"{max(abs(th[m]) for m in ['free'] + SPEED_NULL):.3f}, growth max|w| "
                           f"{max(abs(b[m]) for m in ['supply'] + GROWTH_NULL):.3f}/yr"
                           f"{'' if r.get('converged') else '  (NOT CONVERGED)'}")
                continue
            j = judge(r, r0)
            table[(s, k)] = j
            mark = {"PASS": "PASS", "FAIL": "FAIL"}.get(j["verdict"], j["verdict"])
            row.append(mark + ("" if j["converged"] else "*"))
            det.append(f"  s={s:g}: free {j['free']:+.3f} (x{j['ratio_free']:.2f} of planted) vs max do-nothing speed "
                       f"{j['max_null_speed']:.3f}; supply {j['supply']:+.3f}/yr (x{j['ratio_supply']:.2f}) vs max do-nothing "
                       f"growth {j['max_null_growth']:.3f}"
                       + (f" | found speed {j['found_speed']} growth {j['found_growth']}; nothing invented speed "
                          f"{j['nothing_invented_speed']} (<= {INVENT_X} x {j['D0_speed']:.3f}) growth "
                          f"{j['nothing_invented_growth']} (<= {INVENT_X} x {j['D0_growth']:.3f})" if "D0_speed" in j else ""))
        label = "MAIN kappa 0.1" if k == 0.1 else f"side kappa {k:g}"
        lines.append(f"{label:>15} | " + " | ".join(f"s={s:g}: {c}" for s, c in zip(STRENGTHS, row)))
        lines += det
        lines.append("")
    passing = [s for s in STRENGTHS[1:] if table.get((s, 0.1), {}).get("verdict") == "PASS"]
    lines.append("smallest passing strength (main kappa 0.1): "
                 + (f"{min(passing):g}" if passing else "none so far") + "   (* = training not converged)")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "positive_control_summary.txt").write_text(txt, encoding="utf-8")
    json.dump({f"{s:g}|k{k:g}": v for (s, k), v in table.items()}, open(OUT / "positive_control_summary.json", "w"),
              indent=1, default=str)


if __name__ == "__main__":
    main()
