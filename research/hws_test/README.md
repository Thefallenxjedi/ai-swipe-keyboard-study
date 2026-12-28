# How We Swipe test set (letters32)

## What this is

The **17,954** real How We Swipe test swipes from the phrase-level split (80/20, seed 42),
the same split used by our training notebook and listed in
`../training_data/data/split_test_ids.txt`.

The training data folder only stores the real TRAIN swipes. This file stores the TEST swipes
in the same `letters32` format, so a Kaggle notebook can download it from GitHub.

## Files

| File | What it has |
|---|---|
| hws_test_letters32.jsonl.gz | One swipe per line: `id` (real_<idx>, same ids as split_test_ids.txt), `source` ("real_test"), `word`, `letters32`, `n_points`. |
| build_hws_test.py | The code that builds the file from the cached parsed How We Swipe data. |
| SHA256SUMS.txt | Checksums. |

## Checks

- The ids are exactly the 17,954 ids in `split_test_ids.txt`, in the same order.
- Rebuilding the TRAIN swipes the same way gives exactly the stored `real_train_letters32.jsonl.gz`.

Credit: L. A. Leiva, S. Kim, W. Cui, X. Bi, A. Oulasvirta. How We Swipe: A Large-scale Shape-writing
Dataset and Empirical Findings. Proc. MobileHCI, 2021. (MIT License, https://osf.io/sj67f/)
