#!/usr/bin/env python3
"""Build per-length T1/T3 tables and charts for the 8 AI models.

Reads results/runN/per_length_<model>_<test>.csv and writes:
  results/by_length/length_<test>.csv
  results/by_length/length_<test>.png
  results/by_length/README.md

Length 1 is omitted. Classic run0 has no per-length columns — shape-prior is
not added (noted in the README).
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
    # Accept length_2_top1_pct / word_length_2_top1 — not len2_3_common_* group fields.
    return any(re.match(r"^(word_)?length_?\d+(_top[13]|_t[13])", c) for c in cols) or (
        "word_length" in cols and any("top1" in c for c in cols if "length" in c)
    )


def load_per_length():
    """model -> test_set -> word_length -> {count, top1_pct, top3_pct}"""
    data = defaultdict(lambda: defaultdict(dict))
    for path in RESULTS.glob("run*/per_length_*_*.csv"):
        name = path.name  # per_length_<model>_<test>.csv
        m = re.match(r"per_length_(.+)_(real_user|hws_test|fake_test)\.csv$", name)
        if not m:
            continue
        model, test = m.group(1), m.group(2)
        if model not in AI_MODELS:
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wl = row["word_length"]
                if wl in ("short_1_3", "medium_4_8", "long_9_plus") or wl == "1":
                    continue
                if wl.isdigit() and int(wl) < 2:
                    continue
                count = int(row["count"]) if row.get("count") not in (None, "") else 0
                data[model][test][wl] = {
                    "count": count,
                    "top1_pct": row.get("top1_pct") or "",
                    "top3_pct": row.get("top3_pct") or "",
                }
    return data


def lengths_for_test(data, test: str):
    """Integer lengths 2..max with any words, plus '>=14' if that bucket has words."""
    max_n = 1
    has_ge14 = False
    for model in AI_MODELS:
        for wl, rec in data[model][test].items():
            if wl.isdigit() and rec["count"] > 0:
                max_n = max(max_n, int(wl))
            if wl == ">=14" and rec["count"] > 0:
                has_ge14 = True
    lengths = [str(i) for i in range(2, max_n + 1)]
    if has_ge14:
        lengths.append(">=14")
    return lengths, max_n


def count_for_length(data, test: str, wl: str) -> int:
    for model in AI_MODELS:
        rec = data[model][test].get(wl)
        if rec and rec["count"]:
            return rec["count"]
    return 0


def write_csv(data, test: str, lengths: list[str]) -> Path:
    cols = ["word_length", "count"]
    for model in AI_MODELS:
        cols += [f"{model}_T1", f"{model}_T3"]
    rows = []
    for wl in lengths:
        row = {"word_length": wl, "count": count_for_length(data, test, wl) or ""}
        if row["count"] == 0:
            row["count"] = ""
        for model in AI_MODELS:
            rec = data[model][test].get(wl)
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


def write_chart(data, test: str, lengths: list[str]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = list(range(len(lengths)))
    for model in AI_MODELS:
        ys = []
        for wl in lengths:
            rec = data[model][test].get(wl)
            if not rec or rec["count"] == 0 or rec["top1_pct"] == "":
                ys.append(float("nan"))
            else:
                ys.append(float(rec["top1_pct"]))
        ax.plot(x, ys, marker="o", linewidth=1.5, markersize=4, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(lengths)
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


def fmt_pct(v: str) -> str:
    if v == "" or v is None:
        return "—"
    return v


def write_readme(data, length_info: dict, include_classic: bool):
    lines = []
    lines.append("# Accuracy by word length")
    lines.append("")
    lines.append(
        "Top-1 and top-3 (%) for each AI model, by word length, on the three test sets. "
        "Built from `per_length_<model>_<test>.csv` by `make_length_tables.py`. "
        "Length 1 is left out."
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
        lengths, max_n = length_info[test]
        lines.append(f"## {TEST_LABELS[test]}")
        lines.append("")
        lines.append(f"![Top-1 by length — {test}](length_{test}.png)")
        lines.append("")
        # header
        hdr = ["Length", "Words"]
        for m in AI_MODELS:
            hdr.append(f"{short_names[m]} T1/T3")
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for wl in lengths:
            n = count_for_length(data, test, wl)
            mark = "†" if 0 < n < 20 else ""
            cells = [f"{wl}{mark}", str(n) if n else "—"]
            for m in AI_MODELS:
                rec = data[m][test].get(wl)
                if not rec or rec["count"] == 0:
                    cells.append("—")
                else:
                    cells.append(f"{fmt_pct(rec['top1_pct'])} / {fmt_pct(rec['top3_pct'])}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(f"Longest length with words in this set (from the per-length files): **{max_n}**"
                     + (" (plus a **≥14** bucket)" if ">=14" in lengths else "") + ".")
        lines.append("")

    lines.append("Full model names: " + ", ".join(AI_MODELS) + ".")
    lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    include_classic = classic_has_per_length()
    data = load_per_length()
    missing = [m for m in AI_MODELS if m not in data]
    if missing:
        raise SystemExit(f"Missing per-length files for models: {missing}")

    length_info = {}
    for test in TEST_SETS:
        lengths, max_n = lengths_for_test(data, test)
        length_info[test] = (lengths, max_n)
        write_csv(data, test, lengths)
        write_chart(data, test, lengths)
        print(f"{test}: lengths={lengths} max_int={max_n}")

    write_readme(data, length_info, include_classic)
    print(f"Wrote tables/charts under {OUT_DIR}")
    print("classic_has_per_length:", include_classic)


if __name__ == "__main__":
    main()
