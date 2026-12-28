#!/usr/bin/env python
# Step 3: FLAN-T5-small data-mix test (Kaggle, free T4, fp32)
#
# Run A: FLAN-T5-small, FULL fine-tune (no LoRA), real How We Swipe train swipes only (71,560).
# Run B: same model and settings, real + augmented + synthetic train swipes (71,560 + 71,560 + 60,000 = 203,120).
# Settings: 3 epochs, batch 32, learning rate 1e-3, seed 42, fp32.
#
# Each trained model is tested on 3 test sets:
#   hws_test   : How We Swipe test swipes, phrase split, 17,954
#   real_user  : frozen real-user test set, 14 testers, 454 swipes
#   fake_test  : synthetic test set, 2 swipes per word of the 10,000-word list, 20,000
#
# Data comes from the public GitHub repo (git clone). No Kaggle dataset upload is needed.
# Results go to /kaggle/working/results/.
# If the session stops, run the notebook again: finished runs are reused and a half-done
# training continues from its last saved point.

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # use one T4
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys, io, csv, json, math, time, random, shutil, hashlib, subprocess, tarfile, urllib.request

# ------------------------------------------------------------------ settings
SMOKE = os.environ.get("STEP3_SMOKE", "0") == "1"      # tiny CPU test of the whole script

REPO_URL = "https://github.com/Thefallenxjedi/ai-swipe-keyboard-study.git"
REPO_BRANCH = "main"
LOCAL_REPO = os.environ.get("STEP3_LOCAL_REPO", "")    # optional: use a folder instead of cloning

MODEL_NAME = "google/flan-t5-small"
SEED = 42
EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
MAX_INPUT_LEN = 96
MAX_TARGET_LEN = 16
EVAL_BATCH_SIZE = 64
NUM_BEAMS = 5
TOP_K = 3
SPEED_N_WORDS = 300
SPEED_WARMUP = 10
SAVE_EVERY_MINUTES = 10
RUNS = [("A_real_only", ["real"]), ("B_real_aug_syn", ["real", "augmented", "synthetic"])]

if SMOKE:
    EPOCHS = 1
    BATCH_SIZE = 8
    EVAL_BATCH_SIZE = 8
    SPEED_N_WORDS = 5
    SPEED_WARMUP = 2

ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK = os.environ.get("STEP3_WORK") or ("/kaggle/working" if ON_KAGGLE else os.path.abspath("./step3_work"))
RESULTS = os.path.join(WORK, "results")
CKPT_ROOT = os.path.join(WORK, "step3_checkpoints")
REPO_DIR = os.path.join(WORK, "repo")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(CKPT_ROOT, exist_ok=True)

T_START = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} | {(time.time()-T_START)/60:6.1f} min]", *a, flush=True)


# ------------------------------------------------------------------ 1. get the data
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if LOCAL_REPO:
    REPO_DIR = LOCAL_REPO
    log("Using local repo folder:", REPO_DIR)
else:
    if os.path.isdir(os.path.join(REPO_DIR, ".git")):
        shutil.rmtree(REPO_DIR)
    log("Cloning", REPO_URL)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, REPO_DIR], check=True)
    commit = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log("Repo commit:", commit)

RESEARCH = os.path.join(REPO_DIR, "research")
TRAIN_DIR = os.path.join(RESEARCH, "training_data", "data")

FILES = {
    "real": os.path.join(TRAIN_DIR, "real_train_letters32.jsonl.gz"),
    "augmented": os.path.join(TRAIN_DIR, "augmented_letters32.jsonl.gz"),
    "synthetic": os.path.join(TRAIN_DIR, "synthetic_letters32.jsonl.gz"),
    "real_user": os.path.join(RESEARCH, "real_user_test", "real_user_test_v1.jsonl"),
    "hws_test": os.path.join(RESEARCH, "hws_test", "hws_test_letters32.jsonl.gz"),
    "fake_test": os.path.join(RESEARCH, "fake_test", "fake_test_letters32.jsonl.gz"),
}
missing = [k for k, p in FILES.items() if not os.path.exists(p)]
if missing:
    log("MISSING data files in the repo:", missing)
    for k in missing:
        log("   ", k, "->", os.path.relpath(FILES[k], REPO_DIR))
    raise SystemExit("Add the missing files to the GitHub repo (research/...), then run again.")

# checksums, to be sure the files are the ones we froze
for sums in [os.path.join(RESEARCH, "training_data", "SHA256SUMS.txt"),
             os.path.join(RESEARCH, "real_user_test", "SHA256SUMS.txt"),
             os.path.join(RESEARCH, "hws_test", "SHA256SUMS.txt"),
             os.path.join(RESEARCH, "fake_test", "SHA256SUMS.txt")]:
    if not os.path.exists(sums):
        continue
    base = os.path.dirname(sums)
    bad = 0
    for line in open(sums):
        parts = line.split()
        if len(parts) != 2:
            continue
        p = os.path.join(base, parts[1].lstrip("./"))
        if os.path.exists(p) and sha256_of(p) != parts[0]:
            bad += 1
            log("CHECKSUM MISMATCH:", p)
    log("Checksums OK:" if bad == 0 else f"Checksums: {bad} bad:", os.path.relpath(sums, REPO_DIR))

import gzip
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def read_jsonl(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pairs_of(rows):
    return [(r["letters32"], r["word"].strip().lower(), r.get("id", "")) for r in rows]


TRAIN = {k: pairs_of(read_jsonl(FILES[k])) for k in ["real", "augmented", "synthetic"]}
TEST = {
    "hws_test": pairs_of(read_jsonl(FILES["hws_test"])),
    "real_user": pairs_of(read_jsonl(FILES["real_user"])),
    "fake_test": pairs_of(read_jsonl(FILES["fake_test"])),
}
for name, pairs in list(TRAIN.items()) + list(TEST.items()):
    bad = sum(1 for k, _, _ in pairs if len(k) != 32)
    log(f"{name:10s}: {len(pairs):7,d} swipes" + (f"   WARNING {bad} inputs not 32 letters" if bad else ""))

if not SMOKE:
    assert len(TRAIN["real"]) == 71560, len(TRAIN["real"])
    assert len(TEST["hws_test"]) == 17954, len(TEST["hws_test"])
    assert len(TEST["real_user"]) == 454, len(TEST["real_user"])
    assert len(TEST["fake_test"]) == 20000, len(TEST["fake_test"])
else:
    rs = random.Random(0)
    for k in TRAIN:
        TRAIN[k] = rs.sample(TRAIN[k], 48)
    for k in TEST:
        TEST[k] = rs.sample(TEST[k], 12)
    log("SMOKE mode: tiny subsets.")

# ------------------------------------------------------------------ 2. common vs rare words (SCOWL size 35)
# Common = the word is in the SCOWL spell-check list of size 35 or smaller (sizes 10, 20, 35 together;
# SCOWL calls 35 "small"). Rare = not in that list. Only used for 2- and 3-letter words.
SCOWL_URL = "https://downloads.sourceforge.net/wordlist/scowl-2020.12.07.tar.gz"
SCOWL_SHA256 = "5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc"


def load_scowl35():
    local = os.environ.get("STEP3_SCOWL_LIST", "")
    if local and os.path.exists(local):
        return set(open(local).read().split()), "local list " + local
    tar_path = os.path.join(WORK, "scowl-2020.12.07.tar.gz")
    if not os.path.exists(tar_path):
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(SCOWL_URL, tar_path)
                break
            except Exception as e:
                log("SCOWL download failed:", type(e).__name__)
                time.sleep(5)
    if not os.path.exists(tar_path):
        return None, "SCOWL download failed"
    if sha256_of(tar_path) != SCOWL_SHA256:
        log("WARNING: SCOWL tarball checksum differs from the one checked on Dec 28.")
    words = set()
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            b = os.path.basename(m.name)
            if "/final/" not in m.name or "." not in b:
                continue
            stem, size = b.rsplit(".", 1)
            if size in ("10", "20", "35") and ("words" in stem or "contractions" in stem):
                for line in tf.extractfile(m).read().decode("latin-1").splitlines():
                    w = line.strip().lower()
                    if w.isascii() and w.isalpha():
                        words.add(w)
    return words, "SCOWL 2020.12.07 sizes 10+20+35 (words and contractions, all spellings)"


COMMON_WORDS, COMMON_RULE = load_scowl35()
if COMMON_WORDS is None:
    # simple fallback rule: common = among the 3,000 most common words of the google-10000 list
    log("Using fallback common/rare rule (google-10000 rank <= 3000).")
    COMMON_RULE = "fallback: rank <= 3000 in google-10000-english"
    g_path = os.path.join(WORK, "google-10000-english.txt")
    try:
        if not os.path.exists(g_path):
            urllib.request.urlretrieve("https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english.txt", g_path)
        COMMON_WORDS = set(w.strip().lower() for w in open(g_path).read().split()[:3000])
    except Exception as e:
        log("Fallback word list failed too:", type(e).__name__)
log("Common/rare rule:", COMMON_RULE, "| common words in list:", None if COMMON_WORDS is None else len(COMMON_WORDS))

# ------------------------------------------------------------------ 3. model helpers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = False   # plain fp32
torch.backends.cudnn.allow_tf32 = False

HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN") or None
log("Device:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
    "| HF token found:" , bool(HF_TOKEN), "(not printed)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
EOS_ID = tokenizer.eos_token_id
PAD_ID = tokenizer.pad_token_id


def load_fresh_model():
    torch.manual_seed(SEED)
    m = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, token=HF_TOKEN, dtype=torch.float32)
    return m.to(DEVICE)


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


def collate_train(batch):
    keys = [b[0] for b in batch]
    words = [b[1] for b in batch]
    enc = tokenizer(keys, padding=True, truncation=True, max_length=MAX_INPUT_LEN, return_tensors="pt")
    # target = word tokens + EOS (same as the earlier notebooks)
    lab = [tokenizer(w, add_special_tokens=False)["input_ids"][:MAX_TARGET_LEN - 1] + [EOS_ID] for w in words]
    L = max(len(x) for x in lab)
    enc["labels"] = torch.tensor([x + [-100] * (L - len(x)) for x in lab])
    return enc


def make_epoch_loader(pairs, epoch):
    g = torch.Generator()
    g.manual_seed(SEED + epoch)
    return DataLoader(PairDataset(pairs), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_train, generator=g)


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ------------------------------------------------------------------ 4. training (resumable)
def save_resume(folder, model, optimizer, scheduler, st):
    tmp = folder + "_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    model.save_pretrained(tmp, safe_serialization=True)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
               os.path.join(tmp, "training_state.pt"))
    with open(os.path.join(tmp, "trainer_state.json"), "w") as f:
        json.dump(st, f, indent=2)
    old = folder + "_old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(folder):
        os.rename(folder, old)
    os.rename(tmp, folder)
    shutil.rmtree(old, ignore_errors=True)


def train_run(run_name, parts):
    pairs = []
    for p in parts:
        pairs += TRAIN[p]
    final_dir = os.path.join(CKPT_ROOT, run_name, "final_model")
    resume_dir = os.path.join(CKPT_ROOT, run_name, "resume")
    info_path = os.path.join(CKPT_ROOT, run_name, "train_info.json")
    if os.path.exists(os.path.join(final_dir, "config.json")) and os.path.exists(info_path):
        info = json.load(open(info_path))
        log(f"{run_name}: training already finished ({info['train_seconds']/60:.1f} min). Reusing final model.")
        return final_dir, info

    batches_per_epoch = math.ceil(len(pairs) / BATCH_SIZE)
    total_steps = batches_per_epoch * EPOCHS
    log(f"{run_name}: {len(pairs):,} training swipes ({' + '.join(parts)}), {batches_per_epoch:,} batches per epoch, "
        f"{total_steps:,} steps for {EPOCHS} epochs")

    st = {"epoch": 0, "batch_in_epoch": 0, "global_step": 0, "train_seconds": 0.0, "losses": [], "n_train": len(pairs)}
    if os.path.exists(os.path.join(resume_dir, "trainer_state.json")):
        st = json.load(open(os.path.join(resume_dir, "trainer_state.json")))
        model = AutoModelForSeq2SeqLM.from_pretrained(resume_dir, dtype=torch.float32).to(DEVICE)
        log(f"{run_name}: continuing from saved point: epoch {st['epoch']+1}, batch {st['batch_in_epoch']}")
        resumed = True
    else:
        model = load_fresh_model()
        resumed = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_steps), total_steps)
    if resumed:
        saved = torch.load(os.path.join(resume_dir, "training_state.pt"), map_location=DEVICE, weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])

    max_steps_smoke = 6
    last_save = time.time()
    model.train()
    stop = False
    for epoch in range(st["epoch"], EPOCHS):
        loader = make_epoch_loader(pairs, epoch)
        skip = st["batch_in_epoch"] if epoch == st["epoch"] else 0
        loss_sum, loss_n = 0.0, 0
        t_prev = time.time()
        for b_idx, batch in enumerate(loader):
            if b_idx < skip:
                continue
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = model(**batch).loss          # fp32
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            st["global_step"] += 1
            loss_sum += loss.item(); loss_n += 1
            sync()
            now = time.time()
            st["train_seconds"] += now - t_prev
            t_prev = now
            st["epoch"], st["batch_in_epoch"] = epoch, b_idx + 1
            if (b_idx + 1) % 200 == 0 or SMOKE:
                done = epoch * batches_per_epoch + b_idx + 1
                rate = st["train_seconds"] / max(st["global_step"], 1)
                left = rate * (total_steps - done) / 60
                log(f"{run_name}: epoch {epoch+1}/{EPOCHS} batch {b_idx+1}/{batches_per_epoch} "
                    f"loss {loss_sum/loss_n:.4f} | {rate:.3f} s/batch | about {left:.0f} min left")
            if now - last_save >= SAVE_EVERY_MINUTES * 60:
                save_resume(resume_dir, model, optimizer, scheduler, st)
                last_save = time.time()
            if SMOKE and st["global_step"] >= max_steps_smoke:
                stop = True
                break
        if loss_n:
            st["losses"].append(round(loss_sum / loss_n, 4))
            log(f"{run_name}: epoch {epoch+1} average loss {loss_sum/loss_n:.4f}")
        if stop:
            break
        st["epoch"], st["batch_in_epoch"] = epoch + 1, 0
        save_resume(resume_dir, model, optimizer, scheduler, st)
        last_save = time.time()

    tmp = final_dir + "_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    tokenizer.save_pretrained(tmp)
    shutil.rmtree(final_dir, ignore_errors=True)
    os.rename(tmp, final_dir)
    info = {"run": run_name, "train_parts": parts, "n_train": len(pairs), "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED, "precision": "fp32",
            "fine_tune": "full (no LoRA)", "train_seconds": round(st["train_seconds"], 1),
            "epoch_losses": st["losses"], "steps": st["global_step"], "smoke": SMOKE}
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    shutil.rmtree(resume_dir, ignore_errors=True)   # keep disk small: final model only
    log(f"{run_name}: training finished in {st['train_seconds']/60:.1f} min. Final model saved.")
    del model, optimizer, scheduler
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return final_dir, info


# ------------------------------------------------------------------ 5. evaluation
@torch.no_grad()
def generate_topk(model, keys_list, num_beams, top_k):
    enc = tokenizer(keys_list, padding=True, truncation=True, max_length=MAX_INPUT_LEN, return_tensors="pt").to(DEVICE)
    kw = dict(num_beams=num_beams, num_return_sequences=top_k, max_new_tokens=MAX_TARGET_LEN,
              pad_token_id=PAD_ID, do_sample=False)
    if num_beams > 1:
        kw["early_stopping"] = True
    out = model.generate(**enc, **kw)
    decoded = [t.strip().lower() for t in tokenizer.batch_decode(out, skip_special_tokens=True)]
    res = []
    for i in range(len(keys_list)):
        cands = []
        for c in decoded[i * top_k:(i + 1) * top_k]:
            if c and c not in cands:
                cands.append(c)
        res.append(cands)
    return res


def predict_testset(model, run_name, test_name, pairs):
    """Beam-search top-3 for every swipe. Saves partial predictions so a stopped run can continue."""
    part = os.path.join(RESULTS, f"partial_{run_name}_{test_name}.json")
    preds = json.load(open(part)) if os.path.exists(part) else []
    if len(preds) > len(pairs):
        preds = []
    if len(preds) < len(pairs):
        log(f"{run_name} / {test_name}: testing {len(pairs):,} swipes (beam {NUM_BEAMS}, top {TOP_K}), "
            f"starting at {len(preds):,}")
    t0 = time.time()
    last = time.time()
    for i in range(len(preds), len(pairs), EVAL_BATCH_SIZE):
        preds.extend(generate_topk(model, [p[0] for p in pairs[i:i + EVAL_BATCH_SIZE]], NUM_BEAMS, TOP_K))
        if time.time() - last > 60:
            json.dump(preds, open(part, "w"))
            log(f"{run_name} / {test_name}: {len(preds):,}/{len(pairs):,}")
            last = time.time()
    json.dump(preds, open(part, "w"))
    return preds, time.time() - t0


def measure_speed(model, pairs):
    model.eval()
    keys = [p[0] for p in pairs]
    for k in keys[:SPEED_WARMUP]:
        generate_topk(model, [k], 1, 1)
    timed = keys[SPEED_WARMUP:SPEED_WARMUP + SPEED_N_WORDS]
    sync()
    t0 = time.time()
    for k in timed:
        generate_topk(model, [k], 1, 1)
    sync()
    return 1000 * (time.time() - t0) / max(len(timed), 1)


def model_size_mb(folder):
    files = [f for f in os.listdir(folder) if f.endswith(".safetensors") or f.endswith(".bin")]
    return sum(os.path.getsize(os.path.join(folder, f)) for f in files) / 1024 ** 2


def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def len_label(w):
    return ">=14" if len(w) >= 14 else str(len(w))


def group_of(w):
    n = len(w)
    return "short_1_3" if n <= 3 else ("medium_4_8" if n <= 8 else "long_9_plus")


def analyse(run_name, test_name, pairs, preds):
    rows = []
    for (k, w, sid), c in zip(pairs, preds):
        g = [c[j] if j < len(c) else "" for j in range(3)]
        rows.append({"id": sid, "word": w, "letters32": k, "word_len": len(w),
                     "guess_1": g[0], "guess_2": g[1], "guess_3": g[2],
                     "top1_ok": int(g[0] == w), "top3_ok": int(w in [x for x in g if x])})
    n = len(rows)
    summary = {"n": n, "top1_pct": pct(sum(r["top1_ok"] for r in rows), n),
               "top3_pct": pct(sum(r["top3_ok"] for r in rows), n)}
    short = [r for r in rows if r["word_len"] <= 3]
    summary["short_word_top1_pct"] = pct(sum(r["top1_ok"] for r in short), len(short))

    # per length
    per_len = []
    for lab in [str(i) for i in range(1, 14)] + [">=14"]:
        sub = [r for r in rows if len_label(r["word"]) == lab]
        per_len.append({"run": run_name, "test_set": test_name, "word_length": lab, "count": len(sub),
                        "top1_pct": pct(sum(r["top1_ok"] for r in sub), len(sub)),
                        "top3_pct": pct(sum(r["top3_ok"] for r in sub), len(sub))})
    for grp in ["short_1_3", "medium_4_8", "long_9_plus"]:
        sub = [r for r in rows if group_of(r["word"]) == grp]
        per_len.append({"run": run_name, "test_set": test_name, "word_length": grp, "count": len(sub),
                        "top1_pct": pct(sum(r["top1_ok"] for r in sub), len(sub)),
                        "top3_pct": pct(sum(r["top3_ok"] for r in sub), len(sub))})
        summary[f"{grp}_n"] = len(sub)
        summary[f"{grp}_top1_pct"] = pct(sum(r["top1_ok"] for r in sub), len(sub))
        summary[f"{grp}_top3_pct"] = pct(sum(r["top3_ok"] for r in sub), len(sub))

    # common vs rare, 2-3 letter words
    cr = []
    s23 = [r for r in rows if r["word_len"] in (2, 3)]
    for kind in ["common", "rare"]:
        if COMMON_WORDS is None:
            sub = []
        else:
            sub = [r for r in s23 if (r["word"] in COMMON_WORDS) == (kind == "common")]
        cr.append({"run": run_name, "test_set": test_name, "group": f"len2_3_{kind}", "count": len(sub),
                   "top1_pct": pct(sum(r["top1_ok"] for r in sub), len(sub)),
                   "top3_pct": pct(sum(r["top3_ok"] for r in sub), len(sub))})
        summary[f"len2_3_{kind}_n"] = len(sub)
        summary[f"len2_3_{kind}_top1_pct"] = pct(sum(r["top1_ok"] for r in sub), len(sub))
        summary[f"len2_3_{kind}_top3_pct"] = pct(sum(r["top3_ok"] for r in sub), len(sub))
    return rows, summary, per_len, cr


def write_csv(path, rows, cols=None):
    if not rows:
        open(path, "w").close()
        return
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ------------------------------------------------------------------ 6. run everything
ALL_RESULTS, ALL_LEN, ALL_CR = [], [], []
state_path = os.path.join(RESULTS, "step3_results_state.json")
if os.path.exists(state_path):
    saved = json.load(open(state_path))
    ALL_RESULTS, ALL_LEN, ALL_CR = saved["results"], saved["per_length"], saved["common_rare"]
    log("Found earlier results for:", sorted(set(r["run"] + "/" + r["test_set"] for r in ALL_RESULTS)))


def save_state():
    json.dump({"results": ALL_RESULTS, "per_length": ALL_LEN, "common_rare": ALL_CR,
               "common_rare_rule": COMMON_RULE}, open(state_path, "w"), indent=2)
    write_csv(os.path.join(RESULTS, "results.csv"), ALL_RESULTS)
    json.dump({"settings": {"model": MODEL_NAME, "fine_tune": "full (no LoRA)", "epochs": EPOCHS,
                            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED,
                            "precision": "fp32", "beams": NUM_BEAMS, "top_k": TOP_K,
                            "common_rare_rule": COMMON_RULE, "smoke": SMOKE},
               "results": ALL_RESULTS}, open(os.path.join(RESULTS, "results.json"), "w"), indent=2)
    write_csv(os.path.join(RESULTS, "per_length_all.csv"), ALL_LEN)
    write_csv(os.path.join(RESULTS, "common_vs_rare_len2_3.csv"), ALL_CR)


for run_name, parts in RUNS:
    done_tests = set(r["test_set"] for r in ALL_RESULTS if r["run"] == run_name)
    if done_tests >= set(TEST):
        log(f"{run_name}: all test sets already done. Skipping.")
        continue
    log("=" * 70)
    log(f"START {run_name}")
    final_dir, info = train_run(run_name, parts)
    model = AutoModelForSeq2SeqLM.from_pretrained(final_dir, dtype=torch.float32).to(DEVICE)
    model.eval()
    size_mb = model_size_mb(final_dir)
    n_params = sum(p.numel() for p in model.parameters())
    for test_name, pairs in TEST.items():
        if test_name in done_tests:
            continue
        preds, eval_s = predict_testset(model, run_name, test_name, pairs)
        rows, summary, per_len, cr = analyse(run_name, test_name, pairs, preds)
        ms = measure_speed(model, pairs)
        write_csv(os.path.join(RESULTS, f"predictions_{run_name}_{test_name}.csv"), rows)
        write_csv(os.path.join(RESULTS, f"per_length_{run_name}_{test_name}.csv"), per_len)
        row = {"model": "flan-t5-small", "run": run_name, "train_data": "+".join(parts),
               "train_swipes": info["n_train"], "test_set": test_name, **summary,
               "ms_per_word_greedy_bs1": round(ms, 1), "size_mb": round(size_mb, 1),
               "params_millions": round(n_params / 1e6, 1),
               "training_minutes": round(info["train_seconds"] / 60, 2),
               "training_hours": round(info["train_seconds"] / 3600, 3),
               "epoch_losses": " / ".join(str(x) for x in info["epoch_losses"]),
               "eval_seconds": round(eval_s, 1),
               "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
               "saved_at": time.strftime("%Y-%m-%d %H:%M")}
        ALL_RESULTS.append(row)
        ALL_LEN += per_len
        ALL_CR += cr
        save_state()
        os.remove(os.path.join(RESULTS, f"partial_{run_name}_{test_name}.json"))
        log(f"{run_name} / {test_name}: top-1 {summary['top1_pct']}%  top-3 {summary['top3_pct']}%  "
            f"short top-1 {summary['short_word_top1_pct']}%  | {ms:.1f} ms/word")
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

save_state()

# ------------------------------------------------------------------ 7. compact summary
lines = []
lines.append(f"STEP 3 SUMMARY: FLAN-T5-small, full fine-tune, {EPOCHS} epochs, batch {BATCH_SIZE}, lr {LEARNING_RATE:g}, seed {SEED}, fp32"
             + ("  [SMOKE TEST]" if SMOKE else ""))
lines.append(f"Common/rare rule: {COMMON_RULE}")
lines.append("")
hdr = f"{'run':16s} {'test set':10s} {'n':>6s} {'top1':>6s} {'top3':>6s} {'short1':>6s} {'med1':>6s} {'long1':>6s} {'ms/word':>8s} {'MB':>6s} {'train min':>9s}"
lines.append(hdr)
for r in ALL_RESULTS:
    f = lambda v: "-" if v is None else f"{v:.1f}"
    lines.append(f"{r['run']:16s} {r['test_set']:10s} {r['n']:6d} {f(r['top1_pct']):>6s} {f(r['top3_pct']):>6s} "
                 f"{f(r['short_1_3_top1_pct']):>6s} {f(r['medium_4_8_top1_pct']):>6s} {f(r['long_9_plus_top1_pct']):>6s} "
                 f"{r['ms_per_word_greedy_bs1']:8.1f} {r['size_mb']:6.1f} {r['training_minutes']:9.1f}")
lines.append("")
lines.append("Top-1 by word length (count / top-1 %):")
labels = [str(i) for i in range(1, 14)] + [">=14"]
for test_name in TEST:
    lines.append(f"  [{test_name}]")
    lines.append("    " + f"{'run':16s} " + " ".join(f"{l:>9s}" for l in labels))
    for run_name, _ in RUNS:
        cells = []
        for l in labels:
            m = [x for x in ALL_LEN if x["run"] == run_name and x["test_set"] == test_name and x["word_length"] == l]
            if m and m[0]["count"]:
                cells.append(f"{m[0]['count']}/{m[0]['top1_pct']:.0f}".rjust(9))
            else:
                cells.append(f"{'-':>9s}")
        lines.append("    " + f"{run_name:16s} " + " ".join(cells))
lines.append("")
lines.append("2-3 letter words, common vs rare (count, top-1 %, top-3 %):")
for r in ALL_CR:
    lines.append(f"  {r['run']:16s} {r['test_set']:10s} {r['group']:14s} n={r['count']:5d}  "
                 f"top1={'-' if r['top1_pct'] is None else r['top1_pct']}  top3={'-' if r['top3_pct'] is None else r['top3_pct']}")
lines.append("")
lines.append(f"Total wall time: {(time.time()-T_START)/60:.1f} min. Files in {RESULTS}:")
for fn in sorted(set(os.listdir(RESULTS)) | {"summary.txt"}):
    lines.append("  " + fn)
txt = "\n".join(lines)
open(os.path.join(RESULTS, "summary.txt"), "w").write(txt + "\n")
print("\n" + txt, flush=True)
