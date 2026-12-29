# Kaggle run results

Finished Kaggle outputs for the classic baselines (run0) and the eight AI models (run1–run3).  
Combined table: [`all_models_results.csv`](all_models_results.csv) (built by [`../combine_results.py`](../combine_results.py)).

Every model used the **same phrase-level 80/20 train/test split** (seed 42) and the **same three test sets**: How We Swipe test (17,954), real-user (454), and fake test (20,000). AI models trained on the full mix (real + augmented + synthetic = 203,120). MobileLLM was dropped because the study Hugging Face account had **no gated access**.

**Note:** In `run3/results_all.csv` the `notebook` column says `run2` because that session was started from a copy of the run2 notebook. Those rows are still the run3 models (SmolLM2-360M and Qwen3-0.6B).

Top-1 / top-3 are percentages. **ms/word** is greedy decoding at batch 1 on the How We Swipe test (CPU for classic methods, GPU T4 for AI models). Parameters are millions (blank for classic methods).

| Model | Params (M) | real_user top-1 / top-3 | hws_test top-1 / top-3 | fake_test top-1 / top-3 | ms/word (HWS) |
|---|---:|---|---|---|---:|
| ngram-unigram | — | 67.18 / 82.38 | 60.18 / 74.73 | 50.01 / 67.92 | 69.72 |
| ngram-char6 | — | 70.04 / 81.94 | 59.46 / 73.69 | 46.49 / 64.51 | 70.97 |
| ngram-combo | — | 68.28 / 82.16 | 60.21 / 74.48 | 47.74 / 65.59 | 77.59 |
| shape-noprior | — | 76.21 / 89.87 | 56.49 / 65.6 | 63.46 / 74.22 | 33.0 |
| shape-prior | — | 86.78 / 93.17 | 71.53 / 81.71 | 61.01 / 76.26 | 32.63 |
| decision-tree | — | 65.64 / 68.06 | 40.26 / 43.06 | 8.16 / 10.88 | 0.25 |
| flan-t5-small | 77.0 | 93.17 / 96.26 | 78.97 / 86.09 | 73.25 / 83.96 | 46.0 |
| smollm2-135m | 134.5 | 89.65 / 94.93 | 81.65 / 89.12 | 82.07 / 91.63 | 81.4 |
| byt5-small | 299.6 | 92.73 / 95.37 | 79.71 / 86.19 | 77.37 / 87.48 | 59.9 |
| flan-t5-base | 247.6 | 92.73 / 96.48 | 79.79 / 86.63 | 75.43 / 85.22 | 62.6 |
| gemma-3-270m | 274.0 | 85.9 / 91.63 | 71.97 / 81.19 | 51.48 / 68.06 | 89.8 |
| t5gemma-s | 318.8 | 86.78 / 90.97 | 68.79 / 77.91 | 40.91 / 57.0 | 80.3 |
| smollm2-360m | 374.9 | 90.31 / 94.05 | 77.09 / 85.3 | 66.19 / 80.72 | 124.6 |
| qwen3-0.6b | 614.4 | 91.41 / 95.81 | 80.32 / 88.31 | 78.25 / 89.43 | 123.0 |

## Layout

```
results/
  README.md
  all_models_results.csv
  run0/   # classic baselines
  run1/   # flan-t5-small, smollm2-135m, byt5-small
  run2/   # flan-t5-base, gemma-3-270m, t5gemma-s
  run3/   # smollm2-360m, qwen3-0.6b
```

Each `runN/` folder has `results_all.csv` (run0: `run0_classic_results_all.csv`), plus per-model `result_*`, `per_length_*`, `common_vs_rare_*`, `predictions_*`, and `train_info_*` where applicable.
