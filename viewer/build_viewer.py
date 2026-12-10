"""Inline voxel_data.json (from _ucsd_combined_voxel_export.py) into voxel_template.html -> one self-contained page.

  python viewer/build_viewer.py --data voxel_data.json --out results/combined_uot_voxel_viewer.html
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t = (Path(__file__).parent / "voxel_template.html").read_text(encoding="utf-8")
d = Path(a.data).read_text(encoding="utf-8")
assert "</script" not in d and t.count("/*__DATA__*/") == 1
html = t.replace("/*__DATA__*/", d)
Path(a.out).write_text('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">' + html,
                       encoding="utf-8")
print("wrote", a.out)
