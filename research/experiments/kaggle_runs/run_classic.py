"""Run all classic (non-AI) baselines on CPU with the same metrics as the AI notebooks.

Baselines:
  - n-gram (word unigram + key-sequence alignment)  [primary]
  - n-gram (char 6-gram + alignment)                [variant]
  - n-gram (unigram + 0.25*char6 + alignment)       [variant]
  - shape matching (no frequency prior)
  - shape matching (+ train word-frequency prior)
  - decision tree (sklearn, depth=None, min_samples_leaf=2)

HWS test geometry: repo ships letters32 only, so shape/tree use key-centre
reconstruction from letters32 for that set (labelled in settings_note).
"""
from __future__ import annotations

import json
import os
import pickle
import time

from .classic.common import load_test_sets, load_train_raw, load_word_rank, mb, time_per_word_cpu
from .classic.decision_tree import TreeDecoder
from .classic.ngram import NgramDecoder
from .classic.shape_matching import (
    LAMBDA_PRIOR,
    PROX_R_NOPRIOR,
    PROX_R_PRIOR,
    ShapeMatcher,
)
from .shared_data import (
    RESULT_COLUMNS,
    analyse,
    append_result_row,
    load_scowl35,
    write_csv,
)


def _result_row(model, summary, ms, size_mb, train_seconds, test_name, notebook, note, train_swipes):
    return {
        "model": model,
        "hf_id": "-",
        "model_type": "classic (non-AI)",
        "fine_tune": "n/a",
        "learning_rate": "",
        "precision": "n/a",
        "train_data": "real",
        "train_swipes": train_swipes,
        "epochs": "",
        "batch_size": "",
        "seed": 42,
        "test_set": test_name,
        "n": summary["n"],
        "top1_pct": summary["top1_pct"],
        "top3_pct": summary["top3_pct"],
        "short_word_top1_pct": summary.get("short_word_top1_pct"),
        "short_1_3_top1_pct": summary.get("short_1_3_top1_pct"),
        "short_1_3_top3_pct": summary.get("short_1_3_top3_pct"),
        "medium_4_8_top1_pct": summary.get("medium_4_8_top1_pct"),
        "medium_4_8_top3_pct": summary.get("medium_4_8_top3_pct"),
        "long_9_plus_top1_pct": summary.get("long_9_plus_top1_pct"),
        "long_9_plus_top3_pct": summary.get("long_9_plus_top3_pct"),
        "len2_3_common_n": summary.get("len2_3_common_n"),
        "len2_3_common_top1_pct": summary.get("len2_3_common_top1_pct"),
        "len2_3_common_top3_pct": summary.get("len2_3_common_top3_pct"),
        "len2_3_rare_n": summary.get("len2_3_rare_n"),
        "len2_3_rare_top1_pct": summary.get("len2_3_rare_top1_pct"),
        "len2_3_rare_top3_pct": summary.get("len2_3_rare_top3_pct"),
        "ms_per_word_greedy_bs1": round(ms, 2),
        "timing_device": "CPU",
        "size_mb": round(size_mb, 2) if size_mb is not None else "",
        "params_millions": "",
        "trainable_params_millions": "",
        "training_minutes": round(train_seconds / 60, 2),
        "training_hours": round(train_seconds / 3600, 4),
        "eval_seconds": "",
        "device": "CPU",
        "notebook": notebook,
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "settings_note": note,
    }


def _eval_method(name, predict_fn, test_rows, common_words, results_dir, train_seconds,
                 size_mb, notebook, note, train_swipes, log, use_points=False):
    """predict_fn(row) -> list of up to 3 word guesses."""
    for test_name, rows in test_rows.items():
        done_path = os.path.join(results_dir, f"result_{name}_{test_name}.csv")
        if os.path.exists(done_path):
            log(f"{name} / {test_name}: already done — skip")
            continue
        log(f"{name} / {test_name}: {len(rows):,} swipes (CPU)")
        t0 = time.time()
        preds = [predict_fn(r) for r in rows]
        eval_s = time.time() - t0
        pairs = [(r["letters32"], r["word"], r.get("id", "")) for r in rows]
        pred_rows, summary, per_len, cr = analyse(name, test_name, pairs, preds, common_words)
        # timing sample
        sample = rows[:320]
        ms = time_per_word_cpu(predict_fn, sample, warmup=20, limit=300)
        note_full = note
        if test_name == "hws_test" and rows and rows[0].get("geometry") == "letters32_key_centres":
            note_full = note + " | HWS geometry: letters32 key-centre reconstruction (no raw points in repo)"
        row = _result_row(name, summary, ms, size_mb, train_seconds, test_name, notebook, note_full, train_swipes)
        row["eval_seconds"] = round(eval_s, 1)
        append_result_row(os.path.join(results_dir, "results_all.csv"), row)
        write_csv(done_path, [row], RESULT_COLUMNS)
        write_csv(os.path.join(results_dir, f"predictions_{name}_{test_name}.csv"), pred_rows)
        write_csv(os.path.join(results_dir, f"per_length_{name}_{test_name}.csv"), per_len)
        write_csv(os.path.join(results_dir, f"common_vs_rare_{name}_{test_name}.csv"), cr)
        log(f"  top1={summary['top1_pct']} top3={summary['top3_pct']} "
            f"ms/word(CPU)={ms:.2f} eval={eval_s:.1f}s")


def run_classic(repo_dir, work_dir, notebook_name="run0_classic", log=print):
    results_dir = os.path.join(work_dir, "results")
    models_dir = os.path.join(work_dir, "classic_models")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    research = os.path.join(repo_dir, "research")
    log("Loading train raw + test sets from", research)
    train = load_train_raw(research)
    tests = load_test_sets(research)
    word_rank = load_word_rank(work_dir)
    vocab = list(word_rank.keys())
    counts = {}
    for r in train:
        counts[r["word"]] = counts.get(r["word"], 0) + 1
    log(f"Train: {len(train):,} | vocab(10k): {len(vocab):,}")
    for k, v in tests.items():
        log(f"  test {k}: {len(v):,}")

    common_words, common_rule = load_scowl35(work_dir, log=log)
    log("Common/rare:", common_rule)

    # ---- n-gram ----
    t0 = time.perf_counter()
    ngram = NgramDecoder(vocab, counts)
    ngram_train = time.perf_counter() - t0
    ngram_path = os.path.join(models_dir, "ngram_final.pkl")
    pickle.dump({"vocab": vocab, "counts": counts, "ins": 1.0, "del": 2.0}, open(ngram_path, "wb"))
    ngram_mb = mb(ngram_path)
    log(f"n-gram trained in {ngram_train:.2f}s, {ngram_mb:.2f} MB")

    for variant, label, note in [
        ("unigram", "ngram-unigram", "ins=1 del=2 beta=3.0 word-unigram + key-seq alignment"),
        ("char6", "ngram-char6", "ins=1 del=2 beta=3.0 char-6gram + key-seq alignment"),
        ("combo", "ngram-combo", "ins=1 del=2 beta=3.5 unigram+0.25*char6 + key-seq alignment"),
    ]:
        _eval_method(
            label,
            lambda r, v=variant: ngram.predict(r["letters32"], variant=v),
            tests, common_words, results_dir, ngram_train, ngram_mb,
            notebook_name, note, len(train), log,
        )

    # ---- shape matching ----
    t0 = time.perf_counter()
    shape = ShapeMatcher(vocab, counts)
    shape_train = time.perf_counter() - t0
    shape_path = os.path.join(models_dir, "shape_matching.pkl")
    pickle.dump({"vocab": shape.vocab, "counts": counts}, open(shape_path, "wb"))
    shape_mb = mb(shape_path)
    log(f"shape matcher built in {shape_train:.2f}s, {shape_mb:.2f} MB")

    _eval_method(
        "shape-noprior",
        lambda r: shape.predict(r["pts32"], lam=0.0, prox_r=PROX_R_NOPRIOR),
        tests, common_words, results_dir, shape_train, shape_mb,
        notebook_name, f"SHARK2 loc+shape; prox_r={PROX_R_NOPRIOR}, lambda=0.0",
        len(train), log, use_points=True,
    )
    _eval_method(
        "shape-prior",
        lambda r: shape.predict(r["pts32"], lam=LAMBDA_PRIOR, prox_r=PROX_R_PRIOR),
        tests, common_words, results_dir, shape_train, shape_mb,
        notebook_name, f"SHARK2 loc+shape; prox_r={PROX_R_PRIOR}, lambda={LAMBDA_PRIOR}",
        len(train), log, use_points=True,
    )

    # ---- decision tree ----
    t0 = time.perf_counter()
    tree = TreeDecoder(train)
    tree_train = time.perf_counter() - t0
    tree_path = os.path.join(models_dir, "decision_tree.pkl")
    pickle.dump(tree.clf, open(tree_path, "wb"), protocol=5)
    tree_mb = mb(tree_path)
    note = (f"max_depth=None min_samples_leaf=2; depth={tree.depth} "
            f"leaves={tree.n_leaves} classes={tree.n_classes}")
    log(f"decision tree trained in {tree_train:.1f}s, {tree_mb:.1f} MB | {note}")
    _eval_method(
        "decision-tree",
        lambda r: tree.predict(r["pts32"]),
        tests, common_words, results_dir, tree_train, tree_mb,
        notebook_name, note, len(train), log, use_points=True,
    )

    combined = os.path.join(results_dir, "results_all.csv")
    log(f"Combined classic results: {combined}")
    meta = {"common_rare_rule": common_rule, "notebook": notebook_name}
    json.dump(meta, open(os.path.join(results_dir, "classic_meta.json"), "w"), indent=2)
    if os.path.exists(combined):
        log(open(combined).read()[:4000])
    return combined
