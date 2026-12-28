"""Check the training data: real train vs synthetic vs augmented.

For each group it reports:
- shape matcher top-1 / top-3 (a simple classic decoder; same settings as the tuning step,
  PROX_R = 1.2 and a small word-frequency bonus of 0.03)
- median number of raw points, median duration (ms)
- median path length and median path length ratio (swipe path length / straight path
  through the word's key centres; words whose straight path is longer than 0.5 key widths)
- first letter, last letter, and letters-in-order checks on the 32-letter string
It also checks the files: counts, ids, that augmented copies come only from TRAIN swipes,
and that the stored 32-letter strings match the raw points.

The shape matcher is scored on 2,000 swipes per group (same 2,000 real train swipes as the
tuning step, seed 7). The other stats use every swipe in each group.
"""
import os, sys, json, argparse
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swipe_helpers import *  # noqa

CB = "/workspace/slm-swipe-comparison/classic_baselines"


def ideal_len_kw(word):
    letters = []
    for ch in word:
        if not letters or letters[-1] != ch:
            letters.append(ch)
    ks = [np.asarray(CHAR_TO_CENTER[c]) / [KEY_W, KEY_H] for c in letters]
    return float(sum(np.hypot(*(b - a)) for a, b in zip(ks[:-1], ks[1:])))


def load(path):
    return list(read_jsonl_gz(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--aug-data", default=None, help="folder with augmented files if kept apart")
    ap.add_argument("--out", default=os.path.dirname(HERE))
    ap.add_argument("--n-eval", type=int, default=2000)
    a = ap.parse_args()
    aug_dir = a.aug_data or a.data

    real_l = load(os.path.join(a.data, "real_train_letters32.jsonl.gz"))
    real_r = load(os.path.join(a.data, "real_train_raw_points.jsonl.gz"))
    syn_l = load(os.path.join(a.data, "synthetic_letters32.jsonl.gz"))
    syn_r = load(os.path.join(a.data, "synthetic_raw_points.jsonl.gz"))
    aug_l = load(os.path.join(aug_dir, "augmented_letters32.jsonl.gz"))
    aug_r = load(os.path.join(aug_dir, "augmented_raw_points.jsonl.gz"))
    train_ids = [x.strip() for x in open(os.path.join(a.data, "split_train_ids.txt")) if x.strip()]
    test_ids = [x.strip() for x in open(os.path.join(a.data, "split_test_ids.txt")) if x.strip()]

    checks = {}
    checks["counts"] = {"real_train": len(real_r), "synthetic": len(syn_r), "augmented": len(aug_r),
                        "split_train_ids": len(train_ids), "split_test_ids": len(test_ids)}
    checks["letters_and_raw_same_length"] = all(len(x) == len(y) for x, y in
                                               [(real_l, real_r), (syn_l, syn_r), (aug_l, aug_r)])
    checks["real_ids_equal_train_ids"] = [r["id"] for r in real_r] == train_ids
    aug_src = [r["source_id"] for r in aug_r]
    checks["augmented_sources_are_train_only"] = set(aug_src) <= set(train_ids)
    checks["augmented_sources_touch_test"] = len(set(aug_src) & set(test_ids))
    checks["augmented_one_copy_per_train_swipe"] = Counter(aug_src) == Counter(train_ids)
    checks["augmented_word_same_as_source"] = all(
        x["word"] == y["word"] for x, y in zip(aug_r, real_r)) and [x["source_id"] for x in aug_r] == [y["id"] for y in real_r]
    checks["train_test_ids_disjoint"] = not (set(train_ids) & set(test_ids))

    # stored letters32 equal letters computed from stored raw points
    mism = {}
    for name, L, R in [("real_train", real_l, real_r), ("synthetic", syn_l, syn_r), ("augmented", aug_l, aug_r)]:
        bad = 0
        for l, r in zip(L, R):
            pts = np.array([[p[0], p[1]] for p in r["points"]], dtype=np.float32)
            if letters32_of(pts) != l["letters32"] or l["id"] != r["id"] or l["word"] != r["word"]:
                bad += 1
        mism[name] = bad
    checks["stored_letters32_mismatch_with_raw_points"] = mism

    groups = {"real_train": (real_l, real_r), "synthetic": (syn_l, syn_r), "augmented": (aug_l, aug_r)}
    stats = {}
    for name, (L, R) in groups.items():
        npts, dur, plen, ratio, fc = [], [], [], [], []
        for l, r in zip(L, R):
            P = np.array([[p[0], p[1]] for p in r["points"]], dtype=np.float64)
            T = [p[2] for p in r["points"]]
            npts.append(len(P))
            dur.append(T[-1] - T[0])
            pl = path_length_kw(P)
            plen.append(pl)
            il = ideal_len_kw(r["word"])
            if il > 0.5:
                ratio.append(pl / il)
            fc.append(letters_checks(l["letters32"], r["word"]))
        fc = np.array(fc, float)
        stats[name] = {
            "n": len(R),
            "median_points": float(np.median(npts)),
            "median_duration_ms": float(np.median(dur)),
            "median_path_length_kw": round(float(np.median(plen)), 2),
            "median_path_length_ratio": round(float(np.median(ratio)), 3),
            "path_length_ratio_p10_p90": [round(float(x), 3) for x in np.percentile(ratio, [10, 90])],
            "first_letter_ok": round(float(fc[:, 0].mean()), 3),
            "last_letter_ok": round(float(fc[:, 1].mean()), 3),
            "letters_in_order_ok": round(float(fc[:, 2].mean()), 3),
        }

    # shape matcher
    sys.path.insert(0, CB)
    from shape_matching import ShapeMatcher
    import shape_matching as sm
    counts = Counter(r["word"] for r in real_r)
    vocab = load_wordlist(find_file(None, DEFAULT_WORDLISTS, "google-10000-english.txt"))
    vocab = list(dict.fromkeys(w for w in vocab if w.isalpha()))
    model = ShapeMatcher(vocab, counts)
    sm.PROX_R = 1.2

    def pts32(r):
        return resample_equidistant(np.array([[p[0], p[1]] for p in r["points"]], dtype=np.float32), 32)

    def acc(rows):
        ok1 = ok3 = 0
        for r in rows:
            o = np.argsort(model.distances(pts32(r)) - 0.03 * model.logprior, kind="stable")[:3]
            top = [model.vocab[i] for i in o]
            ok1 += top[0] == r["word"]
            ok3 += r["word"] in top
        return round(100 * ok1 / len(rows), 1), round(100 * ok3 / len(rows), 1)

    rng = np.random.default_rng(7)
    idx = rng.choice(len(real_r), a.n_eval, replace=False)
    t1, t3 = acc([real_r[i] for i in idx])
    stats["real_train"]["shape_top1"], stats["real_train"]["shape_top3"] = t1, t3
    stats["real_train"]["shape_n"] = len(idx)
    t1, t3 = acc([aug_r[i] for i in idx])
    stats["augmented"]["shape_top1"], stats["augmented"]["shape_top3"] = t1, t3
    stats["augmented"]["shape_n"] = len(idx)
    # synthetic: same words as the 2,000 real swipes would be ideal, but synthetic words are drawn
    # on their own; use a random 2,000 synthetic swipes (seed 7)
    rng2 = np.random.default_rng(7)
    sidx = rng2.choice(len(syn_r), a.n_eval, replace=False)
    t1, t3 = acc([syn_r[i] for i in sidx])
    stats["synthetic"]["shape_top1"], stats["synthetic"]["shape_top3"] = t1, t3
    stats["synthetic"]["shape_n"] = len(sidx)
    # synthetic with the same words as the 2,000 real swipes (made fresh with the generator, seed 11),
    # the same check used while tuning
    import make_synthetic as ms
    r2 = np.random.default_rng(11)
    same = []
    for i in idx:
        w = real_r[i]["word"]
        p, t = ms.make_one(w, r2)
        same.append({"word": w, "points": [[float(x), float(y), float(tt)] for (x, y), tt in zip(p, t)]})
    t1, t3 = acc(same)
    stats["synthetic_same_words_as_real_sample"] = {"shape_top1": t1, "shape_top3": t3, "shape_n": len(same)}

    # synthetic word coverage
    sw = Counter(r["word"] for r in syn_r)
    stats["synthetic_words"] = {"unique_words": len(sw), "vocab_words_covered": len(set(sw) & set(vocab)),
                               "vocab_size": len(vocab)}

    out = {"checks": checks, "stats": stats}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "validation_stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
