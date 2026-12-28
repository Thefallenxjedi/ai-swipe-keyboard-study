# Validation: real train vs synthetic vs augmented

Made by `scripts/validate_data.py`.

## Counts and file checks

| Check | Result |
|---|---|
| Real train swipes | 71,560 |
| Synthetic swipes | 60,000 |
| Augmented swipes | 71,560 (one copy of each train swipe) |
| Test swipes in the split (never used here) | 17,954 |
| Augmented copies that come from a test swipe | 0 |
| Every train swipe has exactly one augmented copy | yes |
| Augmented word is the same as its real source | yes |
| Train and test ids do not overlap | yes |
| Synthetic covers all 10,000 vocab words | yes (10,000 of 10,000) |

## Comparison

Shape matcher = a simple classic decoder (same settings as in tuning: PROX_R 1.2, small
word-frequency bonus 0.03). It is scored on 2,000 swipes per group.
The other numbers use every swipe in the group.

| | Real train | Synthetic | Augmented |
|---|---|---|---|
| Shape matcher top-1 (%) | 74.0 | 61.5 (random 2,000 synthetic) | 71.6 |
| Shape matcher top-3 (%) | 83.5 | 75.7 (random 2,000 synthetic) | 81.0 |
| Median raw points | 54 | 84 | 53 |
| Median duration (ms) | 962 | 1,411 | 935 |
| Median path length (key widths) | 11.81 | 16.70 | 11.95 |
| Median path length ratio | 1.120 | 1.054 | 1.137 |
| Path length ratio, 10% to 90% | 0.901 to 1.382 | 0.981 to 1.218 | 0.906 to 1.422 |
| First letter correct | 0.869 | 0.787 | 0.809 |
| Last letter correct | 0.720 | 0.658 | 0.696 |
| All letters in order | 0.680 | 0.747 | 0.629 |

Path length ratio = swipe path length / straight path through the word's key centres.

### Same words for real and synthetic

The random 2,000 synthetic swipes score lower (61.5 / 75.7) because the synthetic set has
longer and rarer words than real swipes: every vocab word is used at least once, and rare
words are usually longer. Median word length is 6 for synthetic and 4 for real train.

To compare fairly, synthetic swipes were made for the same 2,000 words as the real sample
(generator seed 11, the same check used while tuning):

| | Real train | Synthetic, same words |
|---|---|---|
| Shape matcher top-1 (%) | 74.0 | 74.2 |
| Shape matcher top-3 (%) | 83.5 | 84.7 |

So for the same words, the synthetic swipes are about as easy or hard to decode as real ones.

## Small note on the 32-letter strings

The stored `letters32` values are made from the full-precision points. The raw points are
saved rounded to 4 decimals. If you rebuild `letters32` from the rounded raw points, about
1% of swipes differ, usually by 1 letter of the 32 (a point that sits right between two keys).
Use the stored `letters32` files for training.
