# Training data: synthetic and augmented swipes

This folder holds extra training data for the swipe decoding study.
All data is made by code (the scripts in `scripts/`), with fixed seeds.
Running the scripts again gives exactly the same files.

There is no GAN and there are no tap swipes. The synthetic swipes are made by simple rules.

## Files

| File | What it is |
|---|---|
| `data/synthetic_raw_points.jsonl.gz` | 60,000 synthetic swipes. Each line: `id`, `source`, `word`, `points` = list of `[x, y, t_ms]`. |
| `data/synthetic_letters32.jsonl.gz` | The same 60,000 synthetic swipes as the 32-letter string (`letters32`) the training code uses. |
| `data/augmented_raw_points.jsonl.gz` | 71,560 augmented swipes: one changed copy of each real TRAIN swipe. Has `source_id` = the real swipe it came from. |
| `data/augmented_letters32.jsonl.gz` | The same 71,560 augmented swipes as `letters32`. |
| `data/real_train_raw_points.jsonl.gz` | The 71,560 real How We Swipe TRAIN swipes, raw points and times. |
| `data/real_train_letters32.jsonl.gz` | The same real train swipes as `letters32`. |
| `data/split_train_ids.txt` | Ids of the 71,560 train swipes (phrase-level split, seed 42, same as the training notebook). |
| `data/split_test_ids.txt` | Ids of the 17,954 test swipes. They are never used for synthetic or augmented data. |
| `study_wordlist.txt` | The 123 words used in our live study. Each gets at least a few synthetic swipes. |
| `validation_stats.json`, `validation_stats.md` | Checks comparing real train, synthetic and augmented swipes. |
| `examples_real_synthetic_augmented.png` | A few example swipes of each kind on the keyboard. |
| `SHA256SUMS.txt` | Checksums, to confirm files did not change. |
| `scripts/` | The code that makes everything. |

Every data file is gzip compressed and under 50 MB, so no file had to be split into parts.

Coordinates are the How We Swipe keyboard space used by our training notebook:
x and y are divided by the keyboard width and height. One key is 0.1 wide and 0.25 tall.
Times are in milliseconds from the start of the swipe.

Each line in a `*_letters32` file has `id`, `source`, `word`, `letters32`, `n_points`.
The `id` links it to the same swipe in the `*_raw_points` file.

## Scripts

| Script | What it does |
|---|---|
| `scripts/make_synthetic.py` | Makes the 60,000 synthetic swipes. |
| `scripts/make_augmented.py` | Exports the real train swipes and split id lists, and makes one augmented copy of each train swipe. |
| `scripts/swipe_helpers.py` | Shared code: loading How We Swipe, the split, the 32-letter conversion, file writing. |
| `scripts/validate_data.py` | Writes `validation_stats.json`. |
| `scripts/plot_examples.py` | Draws `examples_real_synthetic_augmented.png`. |

### How synthetic swipes are made

1. Take the word's letters. A double letter (like "ll") is one key visit, with a tiny loop.
2. Put a point near the centre of each letter's key, moved a little at random.
3. Sometimes add a small hook before the first key (20% chance) or slide past the last key
   (50% chance). After sliding past, the finger sometimes comes back to the last key (30%).
4. Draw a smooth curve through the points and add a small smooth bend.
5. Move along the curve: slow at the start, faster in the middle, slow at the end.
   Record a point every 17 ms, like a phone. Add a tiny shake.

The settings were tuned on real TRAIN swipes only, so a simple shape matcher finds the right
word about as often for synthetic swipes as for real ones (same words: 74.2% vs 74.0% top-1).

Words: every word of the 10,000-word list once, every study word two more times, and the rest
drawn from the 10,000-word list weighted by frequency (weight = 1 / sqrt(rank)).

### How augmented swipes are made

Each real train swipe gets small random changes, and keeps its word:
small shift, small scale (up to 5%), slight rotation (up to 4 degrees), small smooth shake,
small speed change (up to 12%, sometimes uneven), and sometimes a small trim at the start or end.
Only TRAIN swipes are used.

## How to rerun (to get identical data)

You need:
- `swipelogs.zip` from the How We Swipe dataset (https://osf.io/sj67f/)
- `google-10000-english.txt` (the 10,000-word list)
- Python with numpy (matplotlib only for the picture)

Seeds: split seed 42. Generation seed 20261228 (augmented uses 20261228, synthetic uses 20261229).

```
cd research/training_data
python scripts/make_augmented.py --zip /path/to/swipelogs.zip --wordlist /path/to/google-10000-english.txt --out data
python scripts/make_synthetic.py --wordlist /path/to/google-10000-english.txt --out data
python scripts/validate_data.py --data data --out .
python scripts/plot_examples.py --data data --out examples_real_synthetic_augmented.png
sha256sum -c SHA256SUMS.txt
```

The gzip files are written with a fixed timestamp, so the same data gives the same file bytes.

## License

The How We Swipe dataset on OSF (https://osf.io/sj67f/) is under the MIT License.
MIT allows copying, changing and sharing, as long as the copyright notice and license text
are kept. So the real train swipes and the augmented copies can be shared, with credit to:
L. A. Leiva, S. Kim, W. Cui, X. Bi, A. Oulasvirta. How We Swipe: A Large-scale Shape-writing
Dataset and Empirical Findings. Proc. MobileHCI, 2021.
The synthetic swipes are made by our own code and do not copy real swipes.
