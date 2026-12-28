# Fake (synthetic) test set

## What this is

A fixed test set of made-up swipes, in the same idea as the synthetic test in the CHI 2025 paper.
It is only for testing models. **It is never used for training.**

- 10,000 words (every word of the google-10000-english list)
- 2 swipes per word
- **20,000 swipes** in total
- Seed: **2027** (the synthetic training data used 20261229, so the seeds are different)

## Files

| File | What it has |
|---|---|
| fake_test_letters32.jsonl.gz | One swipe per line: `id`, `source` ("fake_test"), `word`, `letters32` (the 32-letter string), `n_points`. This is the file the models are tested on. |
| fake_test_raw_points.jsonl.gz | The same swipes with the finger path: `points` = list of `[x, y, t_ms]`, same coordinates as the training data. |
| make_fake_test.py | The code that makes these files. It uses `make_one` from `../training_data/scripts/make_synthetic.py` without changes. |
| SHA256SUMS.txt | Checksums, to confirm the files did not change. |

## How it is made

1. Go through the 10,000-word list in its own order. For each word, make 2 swipes with the same
   rule-based generator as the synthetic training data (no GAN, no taps).
2. If a new swipe has the same word AND the same `letters32` as any swipe in
   `../training_data/data/synthetic_letters32.jsonl.gz`, throw it away and draw again.
   Why: very short words (mostly 1-2 letters) can only give a few different 32-letter strings.
   With seed 2027 and no redraw, 106 of the 20,000 swipes were copies of synthetic training swipes.
   With the redraw rule, 832 draws were replaced and 0 copies are left.

## Checks (Dec 28, 2026)

- 20,000 rows, 10,000 words, exactly 2 per word. Every `letters32` has 32 letters a-z.
- Same word and same `letters32` as a synthetic training swipe: **0**.
- Same finger path as a synthetic training swipe: **0**.
- Running the script twice gives byte-identical files.
- Note: 9 swipes share word and `letters32` with a real train swipe, 10 with an augmented train swipe,
  and 7 with a How We Swipe test swipe. These are short words whose letter strings happen to match.
  They are not copies of the synthetic training data.

## How to rerun (to get identical files)

You need `google-10000-english.txt` and Python with numpy.

```
cd research/fake_test
python make_fake_test.py --wordlist /path/to/google-10000-english.txt --out .
sha256sum -c SHA256SUMS.txt
```
