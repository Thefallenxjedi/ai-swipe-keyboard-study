"""Make the fake (synthetic) TEST set: 2 synthetic swipes for every word of the 10,000-word list.

Uses the same generator as the synthetic training data (scripts/make_synthetic.py, make_one),
but with a NEW seed and a fixed word order (2 swipes per word, in word-list order).
This test set is only for testing. It is never used for training.

No duplicates of the synthetic training data: very short words (mostly 1-2 letters) can only
give a few different 32-letter strings, so a plain new seed still repeats some synthetic
training swipes (106 of 20,000 with seed 2027). So if a new swipe has the same word AND the
same letters32 as a swipe in data/synthetic_letters32.jsonl.gz, it is thrown away and drawn
again (the same random stream continues). The number of redraws is printed.
"""
import os, sys, argparse
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "training_data", "scripts")
sys.path.insert(0, SCRIPTS)
import make_synthetic as ms  # noqa: E402
from swipe_helpers import (load_wordlist, find_file, DEFAULT_WORDLISTS, letters32_of, write_jsonl_gz,  # noqa: E402
                           round_pts, read_jsonl_gz)  # noqa: E402

FAKE_TEST_SEED = 2027
PER_WORD = 2


def main():
    ap = argparse.ArgumentParser(description="Make the fake synthetic test set.")
    ap.add_argument("--wordlist", help="google-10000-english.txt")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--seed", type=int, default=FAKE_TEST_SEED)
    ap.add_argument("--per-word", type=int, default=PER_WORD)
    ap.add_argument("--avoid", default=os.path.join(os.path.dirname(HERE), "training_data", "data",
                                                    "synthetic_letters32.jsonl.gz"),
                    help="synthetic training letters32 file; swipes with the same word and letters32 are redrawn")
    a = ap.parse_args()

    avoid = set((r["word"], r["letters32"]) for r in read_jsonl_gz(a.avoid))
    vocab = load_wordlist(find_file(a.wordlist, DEFAULT_WORDLISTS, "google-10000-english.txt"))
    assert len(vocab) == 10000 and len(set(vocab)) == 10000, (len(vocab), len(set(vocab)))
    rng = np.random.default_rng(a.seed)

    rows, raw_rows = [], []
    i = 0
    redraws = 0
    for w in vocab:
        for _ in range(a.per_word):
            for _try in range(5000):
                pts, t = ms.make_one(w, rng)
                if (w, letters32_of(pts)) not in avoid:
                    break
                redraws += 1
            else:
                raise RuntimeError(f"could not find a new swipe for {w!r}")
            fid = f"fake_{i:06d}"
            rows.append({"id": fid, "source": "fake_test", "word": w, "letters32": letters32_of(pts),
                         "n_points": int(len(pts))})
            raw_rows.append({"id": fid, "source": "fake_test", "word": w, "points": round_pts(pts, t)})
            i += 1
    s1 = write_jsonl_gz(os.path.join(a.out, "fake_test_letters32.jsonl.gz"), rows)
    s2 = write_jsonl_gz(os.path.join(a.out, "fake_test_raw_points.jsonl.gz"), raw_rows)
    c = Counter(r["word"] for r in rows)
    print(f"Fake test swipes: {len(rows):,}  words: {len(c):,}  per word: {min(c.values())}-{max(c.values())}  "
          f"seed: {a.seed}  redraws: {redraws}")
    print(f"Wrote fake_test_letters32.jsonl.gz ({s1/1e6:.2f} MB), fake_test_raw_points.jsonl.gz ({s2/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
