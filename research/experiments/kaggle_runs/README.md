# Kaggle runs for the swipe-keyboard paper

Code-only notebooks that train/test **8 small AI models** (MobileLLM dropped: no HF access) plus **classic non-AI baselines**.
Do not train in CI; run these later on free Kaggle (T4 GPU, 12 h/session).

Data is pulled from this GitHub repo (`main`) at runtime — no Kaggle dataset upload.

If a model cannot be accessed at smoke-test time (gated / 401 / 403), it is **skipped** and the other models still run. Skips are logged to `results/skipped_models.csv`.

## Notebooks

| Notebook | Accelerator | What it runs | Est. wall time |
|---|---|---|---|
| `run0_classic.ipynb` | **CPU only** | n-gram (unigram / char6 / combo), shape (± prior), decision tree | ~1–3 h CPU |
| `run1.ipynb` | GPU T4 | FLAN-T5-small, SmolLM2-135M, ByT5-small | **~7–8 h** |
| `run2.ipynb` | GPU T4 | FLAN-T5-base, Gemma-3-270m, T5Gemma-S | **~8–9 h** |
| `run3.ipynb` | GPU T4 | SmolLM2-360M, Qwen3-0.6B | **~11–12 h** (may need 2 sessions; skip-done resumes) |

Estimates assume **full train** (real 71,560 + augmented 71,560 + synthetic 60,000 = 203,120) and eval on **HWS 17,954 + real-user 454 + fake 20,000**, fp32, batch 32, 3 epochs, seed 42. Scaled from `results_kaggle_v8_final.csv` (old 71k-train / 3k-test LoRA timings) with extra budget for full FT and larger eval.

### Model split detail

| # | Model | HF id | Fine-tune | LR | LR source | Est. h | Notebook |
|---|---|---|---|---|---|---|---|
| 1 | FLAN-T5-small | `google/flan-t5-small` | full | 1e-3 | old best | 2.0 | run1 |
| 2 | SmolLM2-135M | `HuggingFaceTB/SmolLM2-135M` | full | 1e-3 | same family as 360M best | 2.5 | run1 |
| 3 | ByT5-small | `google/byt5-small` | full | 1e-3 | sensible | 2.5 | run1 |
| 4 | FLAN-T5-base | `google/flan-t5-base` | full | 5e-4 | sensible | 3.5 | run2 |
| 5 | Gemma-3-270m | `google/gemma-3-270m` | LoRA r64/α128 | 1e-3 | old best | 3.5 | run2 |
| 6 | T5Gemma-S | `google/t5gemma-s-s-ul2` | LoRA r64/α128 | 2e-4 | old best | 2.0 | run2 |
| 7 | SmolLM2-360M | `HuggingFaceTB/SmolLM2-360M` | LoRA r64/α128 | 1e-3 | old best | 5.0 | run3 |
| 8 | Qwen3-0.6B | `Qwen/Qwen3-0.6B` | LoRA r64/α128 | 2e-4 | old best | 6.5 | run3 |

Not run (kept in `model_configs.py` only): MobileLLM-125M / MobileLLM-350M — gated, no access on the study HF account.

Gated models that *are* scheduled (need Hugging Face license click + Kaggle Secret **`HF_TOKEN`**): Gemma-3-270m, T5Gemma-S. **Never print the token.**

Shared training settings (all AI models): epochs=3, batch=32, seed=42, fp32, warmup_ratio=0.03, weight_decay=0.01, max input 96 / target 16 tokens, beam=5 top-3, greedy speed over ~300 words at batch 1.

## How to run on Kaggle

1. Create a new notebook; set accelerator (CPU for run0, GPU T4 for run1–3).
2. Add Secret `HF_TOKEN` (Settings → Secrets) for gated models / higher rate limits.
3. Copy the `.ipynb` from this folder (or File → Import).
4. Run all cells. The notebook clones `main`, smoke-tests every model in that notebook, then trains/evaluates.
5. Download `/kaggle/working/results/` when finished (especially `results_all.csv`).

Resume: re-run the same notebook; models already present for all three test sets in `results_all.csv` are skipped.

### Local smoke (optional, no downloads of big models unless you ask)

```bash
export KAGGLE_RUNS_LOCAL_REPO=/path/to/ai-swipe-keyboard-study
export KAGGLE_RUNS_WORK=/tmp/kaggle_runs_work
export KAGGLE_RUNS_SMOKE=1   # GPU notebooks only: tiny subsets + 10 steps
```

## Outputs (shared CSV schema)

All notebooks append to `results/results_all.csv` with the same columns (`shared_data.RESULT_COLUMNS`), so run0–run3 merge into one table. Per model/test also: `predictions_*.csv`, `per_length_*.csv`, `common_vs_rare_*.csv`, `result_*_*.csv`.

Metrics match step3: top-1 / top-3, ms/word greedy bs1, size MB, train time, per length 1–13 and ≥14, groups short/medium/long, common vs rare for 2–3 letter words (SCOWL-35).

## Classic baselines (`classic/`)

Committed from the reference bundle (adapted to repo `*_letters32` / raw-point files):

- `ngram.py` — final settings ins=1, del=2, β=3.0 / 3.5
- `shape_matching.py` — prox_r=0.9 (no prior), prox_r=1.2 λ=0.03 (prior)
- `decision_tree.py` — depth=None, min_samples_leaf=2

**Note:** HWS test ships letters32 only; shape/tree rebuild (x,y) from key centres for that set (flagged in `settings_note`). Fake + real-user use real paths.

## Layout

```
kaggle_runs/
  README.md
  run0_classic.ipynb
  run1.ipynb  run2.ipynb  run3.ipynb
  bootstrap.py  model_configs.py  shared_data.py  train_eval.py  run_classic.py
  classic/   # non-AI baselines
```
