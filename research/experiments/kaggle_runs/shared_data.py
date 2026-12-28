"""Data loading, SCOWL common/rare rule, and shared metrics (same as step3)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import tarfile
import time
import urllib.request

SEED = 42
SCOWL_URL = "https://downloads.sourceforge.net/wordlist/scowl-2020.12.07.tar.gz"
SCOWL_SHA256 = "5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc"

RESULT_COLUMNS = [
    "model", "hf_id", "model_type", "fine_tune", "learning_rate", "precision",
    "train_data", "train_swipes", "epochs", "batch_size", "seed",
    "test_set", "n", "top1_pct", "top3_pct",
    "short_1_3_top1_pct", "short_1_3_top3_pct",
    "medium_4_8_top1_pct", "medium_4_8_top3_pct",
    "long_9_plus_top1_pct", "long_9_plus_top3_pct",
    "len2_3_common_n", "len2_3_common_top1_pct", "len2_3_common_top3_pct",
    "len2_3_rare_n", "len2_3_rare_top1_pct", "len2_3_rare_top3_pct",
    "short_word_top1_pct",
    "ms_per_word_greedy_bs1", "timing_device",
    "size_mb", "params_millions", "trainable_params_millions",
    "training_minutes", "training_hours", "eval_seconds",
    "device", "notebook", "saved_at", "settings_note",
]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pairs_of(rows):
    return [(r["letters32"], r["word"].strip().lower(), r.get("id", "")) for r in rows]


def resolve_research_paths(repo_dir):
    research = os.path.join(repo_dir, "research")
    train_dir = os.path.join(research, "training_data", "data")
    files = {
        "real": os.path.join(train_dir, "real_train_letters32.jsonl.gz"),
        "augmented": os.path.join(train_dir, "augmented_letters32.jsonl.gz"),
        "synthetic": os.path.join(train_dir, "synthetic_letters32.jsonl.gz"),
        "real_user": os.path.join(research, "real_user_test", "real_user_test_v1.jsonl"),
        "hws_test": os.path.join(research, "hws_test", "hws_test_letters32.jsonl.gz"),
        "fake_test": os.path.join(research, "fake_test", "fake_test_letters32.jsonl.gz"),
    }
    return research, files


def load_train_test(repo_dir, smoke=False, log=print):
    research, files = resolve_research_paths(repo_dir)
    missing = [k for k, p in files.items() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing data files: {missing}")

    for sums in [
        os.path.join(research, "training_data", "SHA256SUMS.txt"),
        os.path.join(research, "real_user_test", "SHA256SUMS.txt"),
        os.path.join(research, "hws_test", "SHA256SUMS.txt"),
        os.path.join(research, "fake_test", "SHA256SUMS.txt"),
    ]:
        if not os.path.exists(sums):
            continue
        base = os.path.dirname(sums)
        bad = 0
        for line in open(sums):
            parts = line.split()
            if len(parts) != 2:
                continue
            p = os.path.join(base, parts[1].lstrip("./"))
            if os.path.exists(p) and sha256_of(p) != parts[0]:
                bad += 1
                log("CHECKSUM MISMATCH:", p)
        log("Checksums OK:" if bad == 0 else f"Checksums: {bad} bad:", os.path.relpath(sums, repo_dir))

    train = {k: pairs_of(read_jsonl(files[k])) for k in ["real", "augmented", "synthetic"]}
    test = {
        "hws_test": pairs_of(read_jsonl(files["hws_test"])),
        "real_user": pairs_of(read_jsonl(files["real_user"])),
        "fake_test": pairs_of(read_jsonl(files["fake_test"])),
    }
    for name, pairs in list(train.items()) + list(test.items()):
        bad = sum(1 for k, _, _ in pairs if len(k) != 32)
        log(f"{name:10s}: {len(pairs):7,d} swipes" + (f"   WARNING {bad} not 32 letters" if bad else ""))

    if not smoke:
        assert len(train["real"]) == 71560, len(train["real"])
        assert len(train["augmented"]) == 71560, len(train["augmented"])
        assert len(train["synthetic"]) == 60000, len(train["synthetic"])
        assert len(test["hws_test"]) == 17954, len(test["hws_test"])
        assert len(test["real_user"]) == 454, len(test["real_user"])
        assert len(test["fake_test"]) == 20000, len(test["fake_test"])
    else:
        rs = random.Random(0)
        for k in train:
            train[k] = rs.sample(train[k], min(48, len(train[k])))
        for k in test:
            test[k] = rs.sample(test[k], min(12, len(test[k])))
        log("SMOKE mode: tiny subsets.")
    return train, test


def load_scowl35(work_dir, log=print):
    tar_path = os.path.join(work_dir, "scowl-2020.12.07.tar.gz")
    if not os.path.exists(tar_path):
        for _ in range(3):
            try:
                urllib.request.urlretrieve(SCOWL_URL, tar_path)
                break
            except Exception as e:
                log("SCOWL download failed:", type(e).__name__)
                time.sleep(5)
    if not os.path.exists(tar_path):
        return None, "SCOWL download failed"
    if sha256_of(tar_path) != SCOWL_SHA256:
        log("WARNING: SCOWL tarball checksum differs from the checked value.")
    words = set()
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            b = os.path.basename(m.name)
            if "/final/" not in m.name or "." not in b:
                continue
            stem, size = b.rsplit(".", 1)
            if size in ("10", "20", "35") and ("words" in stem or "contractions" in stem):
                for line in tf.extractfile(m).read().decode("latin-1").splitlines():
                    w = line.strip().lower()
                    if w.isascii() and w.isalpha():
                        words.add(w)
    return words, "SCOWL 2020.12.07 sizes 10+20+35 (words and contractions, all spellings)"


def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def len_label(w):
    return ">=14" if len(w) >= 14 else str(len(w))


def group_of(w):
    n = len(w)
    return "short_1_3" if n <= 3 else ("medium_4_8" if n <= 8 else "long_9_plus")


def analyse(run_name, test_name, pairs, preds, common_words):
    rows = []
    for (k, w, sid), c in zip(pairs, preds):
        g = [c[j] if j < len(c) else "" for j in range(3)]
        rows.append({
            "id": sid, "word": w, "letters32": k, "word_len": len(w),
            "guess_1": g[0], "guess_2": g[1], "guess_3": g[2],
            "top1_ok": int(g[0] == w), "top3_ok": int(w in [x for x in g if x]),
        })
    n = len(rows)
    summary = {
        "n": n,
        "top1_pct": pct(sum(r["top1_ok"] for r in rows), n),
        "top3_pct": pct(sum(r["top3_ok"] for r in rows), n),
    }
    short = [r for r in rows if r["word_len"] <= 3]
    summary["short_word_top1_pct"] = pct(sum(r["top1_ok"] for r in short), len(short))

    per_len = []
    for lab in [str(i) for i in range(1, 14)] + [">=14"]:
        sub = [r for r in rows if len_label(r["word"]) == lab]
        per_len.append({
            "run": run_name, "test_set": test_name, "word_length": lab, "count": len(sub),
            "top1_pct": pct(sum(r["top1_ok"] for r in sub), len(sub)),
            "top3_pct": pct(sum(r["top3_ok"] for r in sub), len(sub)),
        })
    for grp in ["short_1_3", "medium_4_8", "long_9_plus"]:
        sub = [r for r in rows if group_of(r["word"]) == grp]
        per_len.append({
            "run": run_name, "test_set": test_name, "word_length": grp, "count": len(sub),
            "top1_pct": pct(sum(r["top1_ok"] for r in sub), len(sub)),
            "top3_pct": pct(sum(r["top3_ok"] for r in sub), len(sub)),
        })
        summary[f"{grp}_n"] = len(sub)
        summary[f"{grp}_top1_pct"] = pct(sum(r["top1_ok"] for r in sub), len(sub))
        summary[f"{grp}_top3_pct"] = pct(sum(r["top3_ok"] for r in sub), len(sub))

    cr = []
    s23 = [r for r in rows if r["word_len"] in (2, 3)]
    for kind in ["common", "rare"]:
        if common_words is None:
            sub = []
        else:
            sub = [r for r in s23 if (r["word"] in common_words) == (kind == "common")]
        cr.append({
            "run": run_name, "test_set": test_name, "group": f"len2_3_{kind}", "count": len(sub),
            "top1_pct": pct(sum(r["top1_ok"] for r in sub), len(sub)),
            "top3_pct": pct(sum(r["top3_ok"] for r in sub), len(sub)),
        })
        summary[f"len2_3_{kind}_n"] = len(sub)
        summary[f"len2_3_{kind}_top1_pct"] = pct(sum(r["top1_ok"] for r in sub), len(sub))
        summary[f"len2_3_{kind}_top3_pct"] = pct(sum(r["top3_ok"] for r in sub), len(sub))
    return rows, summary, per_len, cr


def write_csv(path, rows, cols=None):
    if not rows:
        open(path, "w").close()
        return
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def append_result_row(results_csv, row):
    rows = []
    if os.path.exists(results_csv):
        with open(results_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if not (r.get("model") == row["model"] and r.get("test_set") == row["test_set"])]
    rows.append({c: row.get(c, "") for c in RESULT_COLUMNS})
    write_csv(results_csv, rows, RESULT_COLUMNS)
