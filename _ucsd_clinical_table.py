"""Exploratory: clinical and treatment table for the 14 held-out patients, and how growth and
prediction error relate to it. Post hoc and descriptive (14 patients); no model is refitted.

Inputs:  clinical_data_TCIA.csv (UCSD_PTGBM_DIR), results/tables/T01_cohort.csv,
         results/tables/T04_primary_scores_per_patient.csv, results/raw/treatment_by_interval.json
Outputs: outputs/ucsd_clinical_table/{patients.csv, associations.csv, groups.csv, RESULTS.md}

Survival is derived from the date columns (days from scan to death minus days from scan to
diagnosis; identical on every scan of a patient). The file's "Overall survival" and
"Progression Free survival" columns disagree with its own dates and are not used.

Run: .venv/Scripts/python.exe _ucsd_clinical_table.py
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent
UCSD = Path(os.environ.get("UCSD_PTGBM_DIR", str(ROOT / "data" / "UCSD-PTGBM")))
OUT = ROOT / "outputs" / "ucsd_clinical_table"
PSEUDO_DAYS = 90      # last scan within 90 days of the end of radiation: pseudoprogression window
BEV_BEFORE = 90       # bevacizumab counted if given from 90 days before A up to B


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def holm(p):
    idx = [i for i, x in enumerate(p) if x is not None]
    order = sorted(idx, key=lambda i: p[i])
    adj, run = [None] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(idx) - r) * p[i]))
        adj[i] = run
    return adj


def main():
    clin = list(csv.DictReader(open(UCSD / "clinical_data_TCIA.csv", encoding="utf-8-sig")))
    coh = {r["patient"]: r for r in csv.DictReader(open(ROOT / "results/tables/T01_cohort.csv"))}
    sc = {r["patient"]: r for r in csv.DictReader(open(ROOT / "results/tables/T04_primary_scores_per_patient.csv"))
          if r["target"] == "B"}
    trt = json.load(open(ROOT / "results/raw/treatment_by_interval.json"))

    rows = []
    for p in sorted(coh):
        c = coh[p]
        vA = c["visits"].split()[0]
        rA = next(r for r in clin if r["ID"] == f"UCSD-PTGBM-{p}_{vA}")
        allr = [r for r in clin if r["ID"].startswith(f"UCSD-PTGBM-{p}_")]
        dB = float(c["days"].split()[-1])
        ratio = float(c["mass_B"]) / float(c["mass_A"])
        diag = num(rA["Days from Acquisition to Date of initial surgery, treatment or diagnosis "])
        death = num(rA["Days from Acquisition to Date of death"])
        fu = num(rA["Days from Acquisition to Date of last follow-up"])
        os_dx = (death - diag) if (death is not None and diag is not None) else None
        cens = (fu - diag) if (os_dx is None and fu is not None and diag is not None) else None
        e = trt[p]["events_day_since_A"]
        surg_in = any(0 < d <= dB for d in e.get("surgery_last", []))
        bev = any(-BEV_BEFORE <= d <= dB for d in e.get("bevacizumab_last", []))
        rt_in = any(0 <= d <= dB for d in e.get("radiation_first", []))
        rt_end = max(e.get("radiation_last", []) or [None]) if e.get("radiation_last") else None
        pseudo = rt_end is not None and 0 <= dB - rt_end <= PSEUDO_DAYS
        s = lambda k: float(sc[p][k])
        rows.append(dict(
            patient=p, age=int(rA["Patient's Age"]), sex=rA["Sex at birth"], MGMT=rA["MGMT"] or "not recorded",
            IDH=rA["IDH"] or "not recorded", resection=rA["Surgery extend"] or "not recorded",
            chemo=next((r["1st Chemo type"] for r in allr if r["1st Chemo type"]), ""),
            dx_to_A_days=-diag if diag is not None else None, interval_days=dB,
            chemoradiation_started_in_interval=rt_in, surgery_in_interval=surg_in, bevacizumab_near_interval=bev,
            B_within_90d_of_radiation_end=pseudo,
            other_treatment=rA["Other treatment prior to scan"] or "",
            died=death is not None, OS_from_diagnosis_days=os_dx, alive_at_followup_days=cens,
            mass_ratio_B_over_A=round(ratio, 3), growth_per_year=round(np.log(ratio) / dB * 365, 3),
            relL1_outward=s("outward|rel_L1"), relL1_full=s("full|rel_L1"), relL1_noChange=s("B=A|rel_L1"),
            dice_outward=s("outward|dice"), dice_full=s("full|dice"),
            full_minus_outward_relL1=round(s("full|rel_L1") - s("outward|rel_L1"), 4),
            full_beats_outward=s("full|rel_L1") < s("outward|rel_L1")))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "patients.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    outcomes = ["growth_per_year", "relL1_outward", "relL1_full", "full_minus_outward_relL1", "dice_full"]
    cont = ["age", "interval_days", "dx_to_A_days", "OS_from_diagnosis_days"]
    binary = {"sex": ("Female", "Male"), "MGMT": ("Methylated", "Unmethylated"), "resection": ("GTR", "STR"),
              "chemoradiation_started_in_interval": (True, False), "surgery_in_interval": (True, False),
              "bevacizumab_near_interval": (True, False), "B_within_90d_of_radiation_end": (True, False)}
    assoc = []
    for x in cont:
        for y in outcomes:
            pr = [(r[x], r[y]) for r in rows if r[x] is not None]
            rho, pv = spearmanr([a for a, _ in pr], [b for _, b in pr])
            assoc.append(dict(factor=x, outcome=y, test="Spearman", n=len(pr), effect=f"rho={rho:+.2f}", p=pv))
    groups = []
    for x, (g1, g2) in binary.items():
        A = [r for r in rows if r[x] == g1]
        B = [r for r in rows if r[x] == g2]
        for y in outcomes:
            a, b = [r[y] for r in A], [r[y] for r in B]
            pv = mannwhitneyu(a, b).pvalue if a and b else None
            assoc.append(dict(factor=x, outcome=y, test="Mann-Whitney", n=f"{len(a)} vs {len(b)}",
                              effect=f"median {np.median(a):+.2f} ({g1}) vs {np.median(b):+.2f} ({g2})", p=pv))
            groups.append(dict(factor=x, group1=g1, n1=len(a), group2=g2, n2=len(b), outcome=y,
                               median1=round(float(np.median(a)), 3), median2=round(float(np.median(b)), 3)))
    adj = holm([a["p"] for a in assoc])
    for a, h in zip(assoc, adj):
        a["p_holm"] = h
    with open(OUT / "associations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["factor", "outcome", "test", "n", "effect", "p", "p_holm"])
        w.writeheader()
        for a in assoc:
            w.writerow({**a, "p": f"{a['p']:.3g}" if a["p"] is not None else "",
                        "p_holm": f"{a['p_holm']:.3g}" if a["p_holm"] is not None else ""})
    with open(OUT / "groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)

    # console summary
    for r in rows:
        print(r["patient"], r["age"], r["sex"][0], f"{r['MGMT']:13s}", f"{r['resection']:4s}",
              f"dx->A {r['dx_to_A_days']:>4}", f"int {r['interval_days']:>4.0f}",
              "CRT" if r["chemoradiation_started_in_interval"] else "   ",
              "SURG" if r["surgery_in_interval"] else "    ", "BEV" if r["bevacizumab_near_interval"] else "   ",
              "PSP" if r["B_within_90d_of_radiation_end"] else "   ",
              f"OS {r['OS_from_diagnosis_days'] or ('>' + str(r['alive_at_followup_days'])):>5}",
              f"B/A {r['mass_ratio_B_over_A']:6.2f} g/yr {r['growth_per_year']:+5.1f}",
              f"err out {r['relL1_outward']:6.2f} full {r['relL1_full']:7.2f}")
    print()
    for a in sorted(assoc, key=lambda a: a["p"] if a["p"] is not None else 9)[:12]:
        print(f"{a['factor']:36s} {a['outcome']:26s} {a['effect']:50s} p={a['p']:.3g} holm={a['p_holm']:.3g}")


if __name__ == "__main__":
    main()
