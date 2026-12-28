"""Shared helpers for classic (non-AI) swipe baselines on the repo data layout."""
from __future__ import annotations

import gzip
import json
import os
import time
import urllib.request

import numpy as np

from .keyboard import (
    CHAR_IDX,
    KEY_CENTERS_NP,
    KEY_H,
    KEY_W,
    N,
    collapse_runs,
    ideal_path,
    letters32_to_points,
    points_to_key_sequence,
    resample_equidistant,
    shape_normalize,
)

SEED = 42
WORDLIST_URL = (
    "https://raw.githubusercontent.com/first20hours/google-10000-english/"
    "master/google-10000-english.txt"
)


def read_jsonl(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_word_rank(work_dir: str):
    path = os.path.join(work_dir, "google-10000-english.txt")
    if not os.path.exists(path):
        urllib.request.urlretrieve(WORDLIST_URL, path)
    word_rank = {}
    for line in open(path, encoding="utf-8"):
        w = line.strip().lower()
        if w.isalpha():
            word_rank.setdefault(w, len(word_rank))
    return word_rank


def _xy_from_points_field(points):
    """points: list of [x,y,t] or dicts with x,y."""
    if not points:
        return np.zeros((1, 2), dtype=np.float64)
    if isinstance(points[0], dict):
        arr = np.array([[p["x"], p["y"]] for p in points], dtype=np.float64)
    else:
        arr = np.array([[p[0], p[1]] for p in points], dtype=np.float64)
    return arr


def load_train_raw(research_dir: str):
    """Return list of dicts: id, word, letters32, pts32 (N,2)."""
    raw_path = os.path.join(research_dir, "training_data", "data", "real_train_raw_points.jsonl.gz")
    let_path = os.path.join(research_dir, "training_data", "data", "real_train_letters32.jsonl.gz")
    letters = {r["id"]: r for r in read_jsonl(let_path)}
    out = []
    for r in read_jsonl(raw_path):
        pts = resample_equidistant(_xy_from_points_field(r["points"]), N)
        meta = letters.get(r["id"], {})
        out.append({
            "id": r["id"],
            "word": r["word"].strip().lower(),
            "letters32": meta.get("letters32") or points_to_key_sequence(pts.astype(np.float32)),
            "pts32": pts,
            "source": "real_train",
        })
    return out


def load_test_sets(research_dir: str):
    """Load hws_test, real_user, fake_test with pts32 when possible."""
    tests = {}

    # How We Swipe test: letters32 only in the repo -> rebuild centres
    hws = []
    for r in read_jsonl(os.path.join(research_dir, "hws_test", "hws_test_letters32.jsonl.gz")):
        letters32 = r["letters32"]
        hws.append({
            "id": r.get("id", ""),
            "word": r["word"].strip().lower(),
            "letters32": letters32,
            "pts32": letters32_to_points(letters32),
            "source": "hws_test",
            "geometry": "letters32_key_centres",
        })
    tests["hws_test"] = hws

    # Real user: pixel swipe_path -> normalize by keyboard size, then resample
    ru = []
    for r in read_jsonl(os.path.join(research_dir, "real_user_test", "real_user_test_v1.jsonl")):
        kw = float(r.get("keyboard_width") or 1.0)
        kh = float(r.get("keyboard_height") or 1.0)
        raw = _xy_from_points_field(r["swipe_path"])
        raw[:, 0] /= max(kw, 1e-6)
        raw[:, 1] /= max(kh, 1e-6)
        pts = resample_equidistant(raw, N)
        ru.append({
            "id": f"{r.get('tester','')}:{r.get('session_id','')}:{r['word']}",
            "word": r["word"].strip().lower(),
            "letters32": r["letters32"],
            "pts32": pts,
            "source": "real_user",
            "geometry": "raw_path",
        })
    tests["real_user"] = ru

    # Fake test: raw points in normalized keyboard space
    fake_raw = {
        r["id"]: r
        for r in read_jsonl(os.path.join(research_dir, "fake_test", "fake_test_raw_points.jsonl.gz"))
    }
    fake = []
    for r in read_jsonl(os.path.join(research_dir, "fake_test", "fake_test_letters32.jsonl.gz")):
        raw_row = fake_raw.get(r["id"])
        if raw_row is not None:
            pts = resample_equidistant(_xy_from_points_field(raw_row["points"]), N)
            geom = "raw_path"
        else:
            pts = letters32_to_points(r["letters32"])
            geom = "letters32_key_centres"
        fake.append({
            "id": r.get("id", ""),
            "word": r["word"].strip().lower(),
            "letters32": r["letters32"],
            "pts32": pts,
            "source": "fake_test",
            "geometry": geom,
        })
    tests["fake_test"] = fake
    return tests


def time_per_word_cpu(fn, items, warmup=20, limit=300):
    """CPU timing, labelled as such by callers. Uses up to `limit` items after warmup."""
    if not items:
        return float("nan")
    warm = items[: min(warmup, len(items))]
    for it in warm:
        fn(it)
    timed = items[len(warm): len(warm) + limit]
    if not timed:
        timed = items[: min(limit, len(items))]
    t0 = time.perf_counter()
    for it in timed:
        fn(it)
    return 1000.0 * (time.perf_counter() - t0) / max(len(timed), 1)


def mb(path):
    return os.path.getsize(path) / (1024 ** 2)


__all__ = [
    "SEED",
    "CHAR_IDX",
    "KEY_CENTERS_NP",
    "KEY_W",
    "KEY_H",
    "N",
    "collapse_runs",
    "ideal_path",
    "letters32_to_points",
    "points_to_key_sequence",
    "resample_equidistant",
    "shape_normalize",
    "read_jsonl",
    "load_word_rank",
    "load_train_raw",
    "load_test_sets",
    "time_per_word_cpu",
    "mb",
]
