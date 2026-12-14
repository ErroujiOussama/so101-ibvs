#!/usr/bin/env python3
"""Print the result CSVs as Markdown tables: python3 analysis/summarize.py results"""

import csv
import sys
from pathlib import Path

import numpy as np

SUCCESS_MM, SUCCESS_DEG = 2.0, 0.5

for path in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "results").glob("*.csv")):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    print(f"\n### {path.stem}\n\n| condition | success | position error, median [max] mm | rotation, median deg | settled to 1 px, median s |")
    print("|---|---|---|---|---|")
    for c in dict.fromkeys(r["condition"] for r in rows):
        mm, deg, t = (np.array([float(r[k]) for r in rows if r["condition"] == c])
                      for k in ("final_mm", "final_deg", "settle_s"))
        ok = int(((mm < SUCCESS_MM) & (deg < SUCCESS_DEG)).sum())
        n = np.isfinite(t).sum()
        settle = f"{np.nanmedian(t):.1f} ({n}/{len(t)})" if n else "never"
        print(f"| {c} | {ok}/{len(mm)} | {np.median(mm):.2f} [{mm.max():.2f}] | {np.median(deg):.2f} | {settle} |")
