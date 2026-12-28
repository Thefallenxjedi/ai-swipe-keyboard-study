"""Model configs: Hugging Face ids, fine-tune mode, learning rates, notebook split.

MobileLLM entries are kept but run=None (gated, no access). Eight models are scheduled.

Learning rates marked "old best" come from results_kaggle_v8_final.csv / the old
comparison notebook re-runs. Others are sensible defaults for full FT or LoRA.
Hour estimates assume FULL train (203,120) + eval on hws+real_user+fake (~38.4k)
on a free T4, fp32. Scaled from old 71,560-train / 3,000-test LoRA timings where
available; full-FT and larger eval add uncertainty (see README).
"""

# short_name -> config
MODELS = {
    "flan-t5-small": {
        "hf_id": "google/flan-t5-small",
        "arch": "encdec",
        "fine_tune": "full",
        "lr": 1e-3,
        "lr_note": "old best (FLAN-T5-small)",
        "gated": False,
        "trust_remote_code": False,
        "est_hours": 2.0,
        "run": 1,
    },
    "mobilellm-125m": {
        "hf_id": "facebook/MobileLLM-125M",
        "arch": "causal",
        "fine_tune": "full",
        "lr": 5e-4,
        "lr_note": "sensible full-FT for ~125M decoder",
        "gated": True,
        "trust_remote_code": True,
        "tokenizer_use_fast": False,
        "est_hours": 2.5,
        "run": None,  # not run: gated, no HF access on the study account
    },
    "smollm2-135m": {
        "hf_id": "HuggingFaceTB/SmolLM2-135M",
        "arch": "causal",
        "fine_tune": "full",
        "lr": 1e-3,
        "lr_note": "same family as SmolLM2-360M old best",
        "gated": False,
        "trust_remote_code": False,
        "est_hours": 2.5,
        "run": 1,
    },
    "byt5-small": {
        "hf_id": "google/byt5-small",
        "arch": "encdec",
        "fine_tune": "full",
        "lr": 1e-3,
        "lr_note": "sensible; same order as FLAN-T5-small",
        "gated": False,
        "trust_remote_code": False,
        "est_hours": 2.5,
        "run": 1,
    },
    "flan-t5-base": {
        "hf_id": "google/flan-t5-base",
        "arch": "encdec",
        "fine_tune": "full",
        "lr": 5e-4,
        "lr_note": "sensible full-FT for T5-base (~250M)",
        "gated": False,
        "trust_remote_code": False,
        "est_hours": 3.5,
        "run": 2,
    },
    "gemma-3-270m": {
        "hf_id": "google/gemma-3-270m",
        "arch": "causal",
        "fine_tune": "lora",
        "lr": 1e-3,
        "lr_note": "old best (Gemma-3-270m)",
        "gated": True,
        "trust_remote_code": False,
        "est_hours": 3.5,
        "run": 2,
    },
    "t5gemma-s": {
        "hf_id": "google/t5gemma-s-s-ul2",
        "arch": "encdec",
        "fine_tune": "lora",
        "lr": 2e-4,
        "lr_note": "old best (T5Gemma-S)",
        "gated": True,
        "trust_remote_code": False,
        "est_hours": 2.0,
        "run": 2,
    },
    "mobilellm-350m": {
        "hf_id": "facebook/MobileLLM-350M",
        "arch": "causal",
        "fine_tune": "lora",
        "lr": 5e-4,
        "lr_note": "sensible LoRA for ~350M decoder",
        "gated": True,
        "trust_remote_code": True,
        "tokenizer_use_fast": False,
        "est_hours": 4.5,
        "run": None,  # not run: gated, no HF access on the study account
    },
    "smollm2-360m": {
        "hf_id": "HuggingFaceTB/SmolLM2-360M",
        "arch": "causal",
        "fine_tune": "lora",
        "lr": 1e-3,
        "lr_note": "old best (SmolLM2-360M)",
        "gated": False,
        "trust_remote_code": False,
        "est_hours": 5.0,
        "run": 3,
    },
    "qwen3-0.6b": {
        "hf_id": "Qwen/Qwen3-0.6B",
        "arch": "causal",
        "fine_tune": "lora",
        "lr": 2e-4,
        "lr_note": "old best (Qwen3-0.6B)",
        "gated": False,
        "trust_remote_code": False,
        "est_hours": 6.5,
        "run": 3,
    },
}

# Shared training hyper-params (same for every model)
EPOCHS = 3
BATCH_SIZE = 32
SEED = 42
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
MAX_INPUT_LEN = 96
MAX_TARGET_LEN = 16
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
EVAL_BATCH_SIZE = 32
NUM_BEAMS = 5
TOP_K = 3
SPEED_N_WORDS = 300
SPEED_WARMUP = 10
TRAIN_PARTS = ["real", "augmented", "synthetic"]  # FULL data


def models_for_run(run_id: int):
    return {k: v for k, v in MODELS.items() if v["run"] == run_id}
