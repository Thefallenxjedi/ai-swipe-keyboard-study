#!/usr/bin/env python3
"""Merge every runN/*/results_all.csv into results/all_models_results.csv.

Looks under research/experiments/kaggle_runs/results/run*/ for results_all.csv
(and run0's run0_classic_results_all.csv). Writes one row per model per test set.
"""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "all_models_results.csv"


def find_result_csvs():
    paths = []
    for run_dir in sorted(RESULTS.glob("run*")):
        if not run_dir.is_dir():
            continue
        preferred = run_dir / "results_all.csv"
        if preferred.exists():
            paths.append(preferred)
            continue
        # run0 ships as run0_classic_results_all.csv
        extras = sorted(run_dir.glob("*results_all.csv"))
        paths.extend(extras)
    return paths


def main():
    paths = find_result_csvs()
    if not paths:
        raise SystemExit(f"No results_all.csv files under {RESULTS}")
    rows = []
    fieldnames = None
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = list(reader.fieldnames or [])
            for row in reader:
                rows.append(row)
    if not fieldnames:
        raise SystemExit("Empty CSV headers")
    # stable order: by notebook/run folder order already from sorted paths; keep file order
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"Wrote {OUT} ({len(rows)} rows from {len(paths)} files)")
    for p in paths:
        print(" ", p.relative_to(HERE))


if __name__ == "__main__":
    main()
