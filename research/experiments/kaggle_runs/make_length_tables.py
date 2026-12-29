#!/usr/bin/env python3
"""Build per-length T1/T3 tables and charts for the 8 AI models.

Computes from results/runN/predictions_<model>_<test>.csv (exact word_len),
not the per_length_* files (which bucket 14+ as '>=14').

Writes:
  results/by_length/length_<test>.csv
  results/by_length/length_<test>.png
  results/by_length/README.md

Length 1 is omitted. Classic run0 has no per-length columns — shape-prior is
not added (noted in the README).

Also checks that lengths 2–13 match the old per_length_* files.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT_DIR = RESULTS / "by_length"

AI_MODELS = [
    "flan-t5-small",
    "smollm2-135m",
    "byt5-small",
    "flan-t5-base",
    "gemma-3-270m",
    "t5gemma-s",
    "smollm2-360m",
    "qwen3-0.6b",
]
TEST_SETS = ["real_user", "hws_test", "fake_test"]
TEST_LABELS = {
    "real_user": "Real-user test (454)",
    "hws_test": "How We Swipe test (17,954)",
    "fake_test": "Fake test (20,000)",
}


def classic_has_per_length() -> bool:
    """True only if run0 has real per-length columns (length 2, 3, …), not group scores."""
    path = RESULTS / "run0" / "run0_classic_results_all.csv"
    if not path.exists():
        return False
    with open(path, newline="", encoding="utf-8") as f:
        cols = next(csv.reader(f))
    return any(re.match(r"^(word_)?length_?\d+(_top[13]|_t[13])", c) for c in cols) or (
        "word_length" in cols and any("length" in c and "top1" in c for c in cols)
    )


def load_from_predictions():
    """model -> test_set -> word_len(int) -> {count, top1_pct, top3_pct}"""
    data = defaultdict(lambda: defaultdict(dict))
    found = set()
    for path in RESULTS.glob("run*/predictions_*_*.csv"):
        m = re.match(
            r"predictions_(.+)_(real_user|hws_test|fake_test)\.csv$", path.name
        )
        if not m:
            continue
        model, test = m.group(1), m.group(2)
        if model not in AI_MODELS:
            continue
        found.add((model, test))
        by_len = defaultdict(lambda: {"n": 0, "t1": 0, "t3": 0})
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                L = int(row["word_len"])
                if L < 2:
                    continue
                by_len[L]["n"] += 1
                by_len[L]["t1"] += int(row["top1_ok"])
                by_len[L]["t3"] += int(row["top3_ok"])
        for L, s in by_len.items():
            n = s["n"]
            data[model][test][L] = {
                "count": n,
                "top1_pct": round(100.0 * s["t1"] / n, 2) if n else "",
                "top3_pct": round(100.0 * s["t3"] / n, 2) if n else "",
            }
    missing = [
        (m, t)
        for m in AI_MODELS
        for t in TEST_SETS
        if (m, t) not in found
    ]
    if missing:
        raise SystemExit(f"Missing predictions files for: {missing[:5]}… ({len(missing)} total)")
    return data


def load_old_per_length():
    """For check only: model -> test -> length_str -> {count, top1_pct, top3_pct}"""
    old = defaultdict(lambda: defaultdict(dict))
    for path in RESULTS.glob("run*/per_length_*_*.csv"):
        m = re.match(
            r"per_length_(.+)_(real_user|hws_test|fake_test)\.csv$", path.name
        )
        if not m:
            continue
        model, test = m.group(1), m.group(2)
        if model not in AI_MODELS:
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wl = row["word_length"]
                if not wl.isdigit():
                    continue
                L = int(wl)
                if L < 2 or L > 13:
                    continue
                count = int(row["count"]) if row.get("count") not in (None, "") else 0
                old[model][test][L] = {
                    "count": count,
                    "top1_pct": row.get("top1_pct") or "",
                    "top3_pct": row.get("top3_pct") or "",
                }
    return old


def check_vs_per_length(data, old) -> tuple[bool, list[str]]:
    """Compare lengths 2–13 against old per_length files. Empty old cells with count 0 are OK."""
    mismatches = []
    for model in AI_MODELS:
        for test in TEST_SETS:
            for L in range(2, 14):
                new = data[model][test].get(L)
                prev = old[model][test].get(L)
                if prev is None:
                    continue
                if prev["count"] == 0:
                    if new is not None:
                        mismatches.append(
                            f"{model}/{test}/len{L}: old count 0 but new has {new}"
                        )
                    continue
                if new is None:
                    mismatches.append(f"{model}/{test}/len{L}: missing in predictions")
                    continue
                # count must match; pct may be float-string vs rounded
                if new["count"] != prev["count"]:
                    mismatches.append(
                        f"{model}/{test}/len{L}: count {new['count']} vs old {prev['count']}"
                    )
                    continue
                for key in ("top1_pct", "top3_pct"):
                    a, b = new[key], prev[key]
                    if a == "" or b == "":
                        if a != b:
                            mismatches.append(
                                f"{model}/{test}/len{L}: {key} {a!r} vs old {b!r}"
                            )
                        continue
                    if abs(float(a) - float(b)) > 0.011:  # allow 2-decimal rounding
                        mismatches.append(
                            f"{model}/{test}/len{L}: {key} {a} vs old {b}"
                        )
    return (len(mismatches) == 0), mismatches


def max_length(data, test: str) -> int:
    m = 1
    for model in AI_MODELS:
        if data[model][test]:
            m = max(m, max(data[model][test]))
    return m


def count_for_length(data, test: str, L: int) -> int:
    for model in AI_MODELS:
        rec = data[model][test].get(L)
        if rec and rec["count"]:
            return rec["count"]
    return 0


def write_csv(data, test: str, max_L: int) -> Path:
    cols = ["word_length", "count"]
    for model in AI_MODELS:
        cols += [f"{model}_T1", f"{model}_T3"]
    rows = []
    for L in range(2, max_L + 1):
        n = count_for_length(data, test, L)
        row = {"word_length": str(L), "count": n if n else ""}
        for model in AI_MODELS:
            rec = data[model][test].get(L)
            if not rec or rec["count"] == 0:
                row[f"{model}_T1"] = ""
                row[f"{model}_T3"] = ""
            else:
                row[f"{model}_T1"] = rec["top1_pct"]
                row[f"{model}_T3"] = rec["top3_pct"]
        rows.append(row)
    path = OUT_DIR / f"length_{test}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def write_chart(data, test: str, max_L: int) -> Path:
    lengths = list(range(2, max_L + 1))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = list(range(len(lengths)))
    for model in AI_MODELS:
        ys = []
        for L in lengths:
            rec = data[model][test].get(L)
            if not rec or rec["count"] == 0:
                ys.append(float("nan"))
            else:
                ys.append(float(rec["top1_pct"]))
        ax.plot(x, ys, marker="o", linewidth=1.5, markersize=4, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels([str(L) for L in lengths])
    ax.set_xlabel("Word length")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(f"Top-1 by word length — {TEST_LABELS[test]}")
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    path = OUT_DIR / f"length_{test}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def fmt_pct(v) -> str:
    if v == "" or v is None:
        return "—"
    return str(v)


def write_readme(data, max_by_test: dict, include_classic: bool, check_ok: bool):
    lines = []
    lines.append("# Accuracy by word length")
    lines.append("")
    lines.append(
        "Top-1 and top-3 (%) for each AI model, by exact word length, on the three test sets. "
        "Built from `predictions_<model>_<test>.csv` by `make_length_tables.py` "
        "(so lengths 14+ are separate rows, not one `>=14` bucket). Length 1 is left out."
    )
    lines.append("")
    if not include_classic:
        lines.append(
            "The classic (run0) summary CSV has only short/medium/long group scores, "
            "not a full per-length breakdown, so **shape-prior is not in these tables**."
        )
        lines.append("")
    lines.append(
        "Rows with **fewer than 20 words** are marked with † — those percentages jump around a lot and are less reliable."
    )
    lines.append("")
    if check_ok:
        lines.append(
            "Check: for lengths **2–13**, counts and T1/T3 match the older `per_length_*` files (within rounding)."
        )
    else:
        lines.append(
            "Check: lengths **2–13** vs older `per_length_*` files — **mismatch** (see script output)."
        )
    lines.append("")
    lines.append("Combined CSVs: `length_real_user.csv`, `length_hws_test.csv`, `length_fake_test.csv`.")
    lines.append("")

    short_names = {
        "flan-t5-small": "T5-sm",
        "smollm2-135m": "Smol135",
        "byt5-small": "ByT5",
        "flan-t5-base": "T5-base",
        "gemma-3-270m": "Gemma",
        "t5gemma-s": "T5Gemma",
        "smollm2-360m": "Smol360",
        "qwen3-0.6b": "Qwen",
    }

    for test in TEST_SETS:
        max_L = max_by_test[test]
        lines.append(f"## {TEST_LABELS[test]}")
        lines.append("")
        lines.append(f"![Top-1 by length — {test}](length_{test}.png)")
        lines.append("")
        hdr = ["Length", "Words"]
        for m in AI_MODELS:
            hdr.append(f"{short_names[m]} T1/T3")
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for L in range(2, max_L + 1):
            n = count_for_length(data, test, L)
            mark = "†" if 0 < n < 20 else ""
            cells = [f"{L}{mark}", str(n) if n else "—"]
            for m in AI_MODELS:
                rec = data[m][test].get(L)
                if not rec or rec["count"] == 0:
                    cells.append("—")
                else:
                    cells.append(f"{fmt_pct(rec['top1_pct'])} / {fmt_pct(rec['top3_pct'])}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(f"Longest word length in this set: **{max_L}**.")
        lines.append("")

    lines.append("Full model names: " + ", ".join(AI_MODELS) + ".")
    lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    include_classic = classic_has_per_length()
    data = load_from_predictions()
    old = load_old_per_length()
    check_ok, mismatches = check_vs_per_length(data, old)
    if check_ok:
        print("CHECK OK: lengths 2–13 match per_length_* files")
    else:
        print(f"CHECK FAIL: {len(mismatches)} mismatches")
        for line in mismatches[:20]:
            print(" ", line)

    max_by_test = {}
    for test in TEST_SETS:
        max_L = max_length(data, test)
        max_by_test[test] = max_L
        write_csv(data, test, max_L)
        write_chart(data, test, max_L)
        print(f"{test}: max_length={max_L}")

    write_readme(data, max_by_test, include_classic, check_ok)
    print(f"Wrote tables/charts under {OUT_DIR}")
    print("classic_has_per_length:", include_classic)
    print("check_ok:", check_ok)
    return 0 if check_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
