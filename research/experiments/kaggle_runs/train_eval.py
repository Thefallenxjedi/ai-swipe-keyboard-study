"""Train + evaluate one or more swipe models (Kaggle T4, fp32).

Designed to be imported from run1/run2/run3 notebooks after the repo is cloned.
Saves each model's results immediately; skips models already finished; frees GPU
memory between models; does not keep large checkpoints after evaluation.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from . import model_configs as cfg
from .shared_data import (
    RESULT_COLUMNS,
    analyse,
    append_result_row,
    load_scowl35,
    load_train_test,
    write_csv,
)

try:
    from peft import LoraConfig, get_peft_model
except ImportError:  # smoke / classic-only environments
    LoraConfig = get_peft_model = None


def get_hf_token():
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        token = os.environ.get("HF_TOKEN") or None
    return token  # never print


def is_access_error(exc: BaseException) -> bool:
    """True if the failure is missing HF access (gated / 401 / 403), not a code bug."""
    names, texts = [], []
    cur = exc
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        names.append(type(cur).__name__)
        texts.append(str(cur))
        cur = cur.__cause__ or cur.__context__
    blob = " ".join(names + texts).lower()
    needles = (
        "gatedrepoerror",
        "repositorynotfounderror",
        "gated repo",
        "gated repository",
        "not in the authorized list",
        "401",
        "403",
        "unauthorized",
        "access to model",
        "cannot access gated",
        "restricted",
        "please enable access",
        "agree to share your contact",
    )
    return any(n in blob for n in needles)


def append_skipped_model(results_dir, short_name, hf_id, reason):
    path = os.path.join(results_dir, "skipped_models.csv")
    rows = []
    if os.path.exists(path):
        import csv
        rows = list(csv.DictReader(open(path)))
    rows = [r for r in rows if r.get("model") != short_name]
    rows.append({"model": short_name, "hf_id": hf_id, "reason": reason})
    write_csv(path, rows, ["model", "hf_id", "reason"])


def free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def causal_prompt(keys: str) -> str:
    return f"swipe: {keys}\nword:"


def lora_targets_for(config):
    mt = getattr(config, "model_type", "") or ""
    if mt == "t5":
        return ["q", "k", "v", "o"]
    # default decoder / gemma / qwen / llama-like / mobilellm
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


def model_done(results_dir, short_name, test_names):
    path = os.path.join(results_dir, "results_all.csv")
    if not os.path.exists(path):
        return False
    import csv
    rows = list(csv.DictReader(open(path)))
    done = {r["test_set"] for r in rows if r.get("model") == short_name}
    return set(test_names) <= done


def build_collate(tokenizer, is_enc_dec, pad_id, eos_id):
    def collate_train(batch):
        keys = [b[0] for b in batch]
        words = [b[1] for b in batch]
        if is_enc_dec:
            enc = tokenizer(
                keys, padding=True, truncation=True,
                max_length=cfg.MAX_INPUT_LEN, return_tensors="pt",
            )
            lab = [
                tokenizer(w, add_special_tokens=False)["input_ids"][: cfg.MAX_TARGET_LEN - 1] + [eos_id]
                for w in words
            ]
            L = max(len(x) for x in lab)
            enc["labels"] = torch.tensor([x + [-100] * (L - len(x)) for x in lab])
            return enc
        seqs, labs = [], []
        for k, w in zip(keys, words):
            p_ids = tokenizer(causal_prompt(k), add_special_tokens=True)["input_ids"][: cfg.MAX_INPUT_LEN]
            t_ids = tokenizer(" " + w, add_special_tokens=False)["input_ids"][: cfg.MAX_TARGET_LEN] + [eos_id]
            seqs.append(p_ids + t_ids)
            labs.append([-100] * len(p_ids) + t_ids)
        L = max(len(s) for s in seqs)
        input_ids, attn, labels = [], [], []
        for s, l in zip(seqs, labs):
            pad = L - len(s)
            input_ids.append(s + [pad_id] * pad)
            attn.append([1] * len(s) + [0] * pad)
            labels.append(l + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attn),
            "labels": torch.tensor(labels),
        }
    return collate_train


def load_model_and_tokenizer(short_name, conf, token, device, log):
    hf_id = conf["hf_id"]
    trust = bool(conf.get("trust_remote_code"))
    use_fast = conf.get("tokenizer_use_fast", True)
    try:
        config = AutoConfig.from_pretrained(hf_id, token=token, trust_remote_code=trust)
    except Exception as e:
        if conf.get("gated"):
            raise RuntimeError(
                f"SMOKE/LOAD FAILED for gated model {hf_id}. "
                "Accept the license on Hugging Face and set Kaggle Secret HF_TOKEN."
            ) from e
        raise
    is_enc_dec = bool(getattr(config, "is_encoder_decoder", False)) or conf["arch"] == "encdec"
    tok_kwargs = dict(token=token, trust_remote_code=trust)
    if use_fast is False:
        tok_kwargs["use_fast"] = False
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if is_enc_dec:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            hf_id, token=token, trust_remote_code=trust, dtype=torch.float32,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, token=token, trust_remote_code=trust, dtype=torch.float32,
        )

    fine_tune = conf["fine_tune"]
    if fine_tune == "lora":
        if LoraConfig is None:
            raise RuntimeError("peft is required for LoRA models")
        targets = lora_targets_for(config)
        # MobileLLM / unusual modules: fall back to auto target discovery if needed
        try:
            lcfg = LoraConfig(
                r=cfg.LORA_R, lora_alpha=cfg.LORA_ALPHA, lora_dropout=cfg.LORA_DROPOUT,
                target_modules=targets, bias="none",
                task_type="SEQ_2_SEQ_LM" if is_enc_dec else "CAUSAL_LM",
            )
            model = get_peft_model(model, lcfg)
        except Exception as e:
            log(f"{short_name}: LoRA targets {targets} failed ({e}); trying all-linear")
            lcfg = LoraConfig(
                r=cfg.LORA_R, lora_alpha=cfg.LORA_ALPHA, lora_dropout=cfg.LORA_DROPOUT,
                target_modules="all-linear", bias="none",
                task_type="SEQ_2_SEQ_LM" if is_enc_dec else "CAUSAL_LM",
            )
            model = get_peft_model(model, lcfg)
    model.to(device)
    if not is_enc_dec:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer, is_enc_dec, config


@torch.no_grad()
def generate_topk(model, tokenizer, is_enc_dec, keys_list, device, num_beams, top_k, pad_id, eos_stop_ids):
    texts = keys_list if is_enc_dec else [causal_prompt(k) for k in keys_list]
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "right" if is_enc_dec else "left"
    enc = tokenizer(
        texts, padding=True, truncation=True,
        max_length=cfg.MAX_INPUT_LEN, return_tensors="pt",
    ).to(device)
    tokenizer.padding_side = old_side
    gen_kwargs = dict(
        num_beams=num_beams, num_return_sequences=top_k,
        max_new_tokens=cfg.MAX_TARGET_LEN, pad_token_id=pad_id, do_sample=False,
    )
    if not is_enc_dec and eos_stop_ids is not None:
        gen_kwargs["eos_token_id"] = eos_stop_ids
    if num_beams > 1:
        gen_kwargs["early_stopping"] = True
    out = model.generate(**enc, **gen_kwargs)
    if not is_enc_dec:
        out = out[:, enc["input_ids"].shape[1]:]
    decoded = [t.strip().lower() for t in tokenizer.batch_decode(out, skip_special_tokens=True)]
    res = []
    for i in range(len(keys_list)):
        cands = []
        for c in decoded[i * top_k:(i + 1) * top_k]:
            if c and c not in cands:
                cands.append(c)
        res.append(cands)
    return res


def measure_speed(model, tokenizer, is_enc_dec, pairs, device, pad_id, eos_stop_ids, n_words, warmup):
    model.eval()
    keys = [p[0] for p in pairs]
    for k in keys[:warmup]:
        generate_topk(model, tokenizer, is_enc_dec, [k], device, 1, 1, pad_id, eos_stop_ids)
    timed = keys[warmup: warmup + n_words]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for k in timed:
        generate_topk(model, tokenizer, is_enc_dec, [k], device, 1, 1, pad_id, eos_stop_ids)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000.0 * (time.time() - t0) / max(len(timed), 1)


def count_size_mb(model):
    """Approximate fp32 weight size from parameter count (no big checkpoint kept)."""
    n = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # fp32 bytes
    return n * 4 / (1024 ** 2), n / 1e6, trainable / 1e6


def smoke_one(short_name, conf, token, device, train_pairs, log):
    log(f"SMOKE: {short_name} ({conf['hf_id']})")
    model, tokenizer, is_enc_dec, _ = load_model_and_tokenizer(short_name, conf, token, device, log)
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    collate = build_collate(tokenizer, is_enc_dec, pad_id, eos_id)
    smoke_bs = min(8, cfg.BATCH_SIZE)
    # Need >= 10 batches: old slice of 32 with bs=8 only yielded 4 steps and failed the check.
    n_smoke = max(10 * smoke_bs, cfg.BATCH_SIZE)
    loader = DataLoader(PairDataset(train_pairs[:n_smoke]), batch_size=smoke_bs,
                        shuffle=True, collate_fn=collate)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=conf["lr"])
    steps = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"SMOKE FAILED {short_name}: non-finite loss")
        loss.backward()
        opt.step()
        opt.zero_grad()
        steps += 1
        if steps >= 10:
            break
    if steps < 10:
        raise RuntimeError(f"SMOKE FAILED {short_name}: only {steps} train steps")
    model.eval()
    eos_stop = None
    if not is_enc_dec:
        cfg_eos = model.generation_config.eos_token_id
        cfg_eos = [] if cfg_eos is None else ([cfg_eos] if isinstance(cfg_eos, int) else list(cfg_eos))
        eos_stop = sorted(set([tokenizer.eos_token_id] + cfg_eos))
    preds = generate_topk(
        model, tokenizer, is_enc_dec, [p[0] for p in train_pairs[:5]],
        device, 1, 1, pad_id, eos_stop,
    )
    if len(preds) != 5:
        raise RuntimeError(f"SMOKE FAILED {short_name}: expected 5 predictions, got {len(preds)}")
    log(f"SMOKE OK: {short_name} (10 train steps, 5 preds, sample={preds[0][:1]})")
    del model, tokenizer, opt
    free_cuda()


def train_full(model, tokenizer, is_enc_dec, pairs, lr, device, log, smoke=False):
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    collate = build_collate(tokenizer, is_enc_dec, pad_id, eos_id)
    epochs = 1 if smoke else cfg.EPOCHS
    batches_per_epoch = math.ceil(len(pairs) / cfg.BATCH_SIZE)
    total_steps = batches_per_epoch * epochs
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=cfg.WEIGHT_DECAY,
    )
    sched = get_linear_schedule_with_warmup(opt, int(cfg.WARMUP_RATIO * total_steps), total_steps)
    model.train()
    train_seconds = 0.0
    losses = []
    global_step = 0
    for epoch in range(epochs):
        g = torch.Generator()
        g.manual_seed(cfg.SEED + epoch)
        loader = DataLoader(
            PairDataset(pairs), batch_size=cfg.BATCH_SIZE, shuffle=True,
            collate_fn=collate, generator=g,
        )
        loss_sum, loss_n = 0.0, 0
        t_prev = time.time()
        for b_idx, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            global_step += 1
            loss_sum += float(loss.item())
            loss_n += 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            train_seconds += now - t_prev
            t_prev = now
            if (b_idx + 1) % 200 == 0 or smoke:
                rate = train_seconds / max(global_step, 1)
                left = rate * (total_steps - global_step) / 60
                log(f"  epoch {epoch+1}/{epochs} batch {b_idx+1}/{batches_per_epoch} "
                    f"loss {loss_sum/loss_n:.4f} | ~{left:.0f} min left")
            if smoke and global_step >= 10:
                break
        if loss_n:
            losses.append(round(loss_sum / loss_n, 4))
            log(f"  epoch {epoch+1} avg loss {losses[-1]}")
        if smoke:
            break
    info = {
        "train_seconds": round(train_seconds, 1),
        "epoch_losses": losses,
        "steps": global_step,
        "n_train": len(pairs),
        "epochs": epochs,
        "learning_rate": lr,
    }
    del opt, sched
    return info


def evaluate_model(model, tokenizer, is_enc_dec, short_name, conf, info, test, common_words,
                   results_dir, device, notebook_name, log, smoke=False):
    pad_id = tokenizer.pad_token_id
    eos_stop = None
    if not is_enc_dec:
        cfg_eos = model.generation_config.eos_token_id
        cfg_eos = [] if cfg_eos is None else ([cfg_eos] if isinstance(cfg_eos, int) else list(cfg_eos))
        eos_stop = sorted(set([tokenizer.eos_token_id] + cfg_eos))
    model.eval()
    size_mb, params_m, train_m = count_size_mb(model)
    model_type = (
        "reads first, then writes (encoder-decoder)" if is_enc_dec
        else "writes as it reads (decoder-only)"
    )
    all_len, all_cr = [], []
    speed_n = 5 if smoke else cfg.SPEED_N_WORDS
    speed_w = 2 if smoke else cfg.SPEED_WARMUP
    eval_bs = 8 if smoke else cfg.EVAL_BATCH_SIZE

    for test_name, pairs in test.items():
        part = os.path.join(results_dir, f"partial_{short_name}_{test_name}.json")
        preds = json.load(open(part)) if os.path.exists(part) else []
        if len(preds) > len(pairs):
            preds = []
        t0 = time.time()
        last = time.time()
        log(f"{short_name} / {test_name}: eval {len(pairs):,} (from {len(preds):,})")
        for i in range(len(preds), len(pairs), eval_bs):
            chunk = [p[0] for p in pairs[i:i + eval_bs]]
            preds.extend(generate_topk(
                model, tokenizer, is_enc_dec, chunk, device,
                cfg.NUM_BEAMS, cfg.TOP_K, pad_id, eos_stop,
            ))
            if time.time() - last > 60:
                json.dump(preds, open(part, "w"))
                log(f"  {len(preds):,}/{len(pairs):,}")
                last = time.time()
        json.dump(preds, open(part, "w"))
        eval_s = time.time() - t0
        rows, summary, per_len, cr = analyse(short_name, test_name, pairs, preds, common_words)
        ms = measure_speed(
            model, tokenizer, is_enc_dec, pairs, device, pad_id, eos_stop, speed_n, speed_w,
        )
        write_csv(os.path.join(results_dir, f"predictions_{short_name}_{test_name}.csv"), rows)
        write_csv(os.path.join(results_dir, f"per_length_{short_name}_{test_name}.csv"), per_len)
        row = {
            "model": short_name,
            "hf_id": conf["hf_id"],
            "model_type": model_type,
            "fine_tune": conf["fine_tune"],
            "learning_rate": conf["lr"],
            "precision": "fp32",
            "train_data": "+".join(cfg.TRAIN_PARTS),
            "train_swipes": info["n_train"],
            "epochs": info["epochs"],
            "batch_size": cfg.BATCH_SIZE,
            "seed": cfg.SEED,
            "test_set": test_name,
            **{k: summary[k] for k in [
                "n", "top1_pct", "top3_pct", "short_word_top1_pct",
                "short_1_3_top1_pct", "short_1_3_top3_pct",
                "medium_4_8_top1_pct", "medium_4_8_top3_pct",
                "long_9_plus_top1_pct", "long_9_plus_top3_pct",
                "len2_3_common_n", "len2_3_common_top1_pct", "len2_3_common_top3_pct",
                "len2_3_rare_n", "len2_3_rare_top1_pct", "len2_3_rare_top3_pct",
            ] if k in summary},
            "ms_per_word_greedy_bs1": round(ms, 1),
            "timing_device": "GPU" if device.type == "cuda" else "CPU",
            "size_mb": round(size_mb, 1),
            "params_millions": round(params_m, 1),
            "trainable_params_millions": round(train_m, 2),
            "training_minutes": round(info["train_seconds"] / 60, 2),
            "training_hours": round(info["train_seconds"] / 3600, 3),
            "eval_seconds": round(eval_s, 1),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "notebook": notebook_name,
            "saved_at": time.strftime("%Y-%m-%d %H:%M"),
            "settings_note": conf.get("lr_note", ""),
        }
        append_result_row(os.path.join(results_dir, "results_all.csv"), row)
        write_csv(os.path.join(results_dir, f"result_{short_name}_{test_name}.csv"), [row], RESULT_COLUMNS)
        all_len += per_len
        all_cr += cr
        if os.path.exists(part):
            os.remove(part)
        log(f"{short_name} / {test_name}: top1={summary['top1_pct']} top3={summary['top3_pct']} "
            f"ms/word={ms:.1f}")
    write_csv(os.path.join(results_dir, f"per_length_{short_name}.csv"), all_len)
    write_csv(os.path.join(results_dir, f"common_vs_rare_{short_name}.csv"), all_cr)
    json.dump(info, open(os.path.join(results_dir, f"train_info_{short_name}.json"), "w"), indent=2)


def run_models(model_names, repo_dir, work_dir, notebook_name, smoke=False, skip_smoke=False, log=print):
    """Entry point used by run1/run2/run3 notebooks."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    results_dir = os.path.join(work_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    token = get_hf_token()
    log("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "| HF token found:", bool(token), "(value not printed)")

    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    train, test = load_train_test(repo_dir, smoke=smoke, log=log)
    train_pairs = []
    for p in cfg.TRAIN_PARTS:
        train_pairs += train[p]
    log(f"FULL train swipes: {len(train_pairs):,}")

    common_words, common_rule = load_scowl35(work_dir, log=log)
    if common_words is None:
        log("Using fallback common/rare (google-10000 rank <= 3000)")
        g_path = os.path.join(work_dir, "google-10000-english.txt")
        try:
            if not os.path.exists(g_path):
                import urllib.request
                urllib.request.urlretrieve(
                    "https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english.txt",
                    g_path,
                )
            common_words = set(w.strip().lower() for w in open(g_path).read().split()[:3000])
            common_rule = "fallback: rank <= 3000 in google-10000-english"
        except Exception:
            common_rule = "unavailable"
    log("Common/rare rule:", common_rule)

    confs = []
    for name in model_names:
        if name not in cfg.MODELS:
            raise KeyError(f"Unknown model {name}")
        confs.append((name, cfg.MODELS[name]))

    # ---- smoke test every model in this notebook
    # Access failures (gated / 401 / 403): skip and continue. Any other failure: stop.
    runnable = list(confs)
    if not skip_smoke:
        log("=" * 70)
        log("SMOKE TEST (load + 10 train steps + 5 predictions) for every model in this notebook")
        runnable = []
        for short_name, conf in confs:
            try:
                smoke_one(short_name, conf, token, device, train_pairs, log)
                runnable.append((short_name, conf))
            except Exception as e:
                if is_access_error(e):
                    reason = f"no access: {type(e).__name__}: {e}"
                    log(f"SKIPPED {short_name}: no access ({conf['hf_id']})")
                    append_skipped_model(results_dir, short_name, conf["hf_id"], reason)
                    free_cuda()
                    continue
                raise RuntimeError(
                    f"SMOKE TEST FAILED for model '{short_name}' ({conf['hf_id']}): {e}"
                ) from e
        if not runnable:
            raise RuntimeError(
                "SMOKE TEST: every model in this notebook was SKIPPED (no HF access). "
                "Accept licenses / set HF_TOKEN, or change MODELS."
            )
        skipped = [n for n, _ in confs if n not in {x for x, _ in runnable}]
        if skipped:
            log(f"Smoke done. Skipped (no access): {skipped}. Continuing with: {[n for n, _ in runnable]}")
        else:
            log("All smoke tests passed.")

    # ---- train + eval each model that passed smoke (or all, if smoke skipped)
    for short_name, conf in runnable:
        if model_done(results_dir, short_name, list(test.keys())) and not smoke:
            log(f"{short_name}: all test sets already in results_all.csv — SKIPPING")
            continue
        log("=" * 70)
        log(f"START {short_name} | {conf['hf_id']} | {conf['fine_tune']} | lr={conf['lr']:g}")
        model, tokenizer, is_enc_dec, _ = load_model_and_tokenizer(short_name, conf, token, device, log)
        info = train_full(model, tokenizer, is_enc_dec, train_pairs, conf["lr"], device, log, smoke=smoke)
        evaluate_model(
            model, tokenizer, is_enc_dec, short_name, conf, info, test, common_words,
            results_dir, device, notebook_name, log, smoke=smoke,
        )
        # keep no big checkpoints
        del model, tokenizer
        free_cuda()
        # remove any accidental ckpt dirs
        ckpt = os.path.join(work_dir, "checkpoints", short_name)
        shutil.rmtree(ckpt, ignore_errors=True)
        log(f"DONE {short_name}")

    # combined CSV already maintained as results_all.csv
    combined = os.path.join(results_dir, "results_all.csv")
    log(f"Combined results: {combined}")
    if os.path.exists(combined):
        log(open(combined).read())
    return combined
