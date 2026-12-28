"""Shared helpers for the swipe training data (real, augmented, synthetic).

The loading, the train/test split and the 32-letter conversion are copied from our
training notebook (slm_swipe_comparison_kaggle.ipynb, Steps 5 and 6), so the data here
matches what the models were trained on. The only change: we also keep the raw touch
points and their times, and give every swipe a fixed id.
"""
import os, io, json, gzip, random, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42            # split seed, same as the training notebook
GEN_SEED = 20261228  # seed for making augmented and synthetic swipes

# Default places to look for the input files (can be changed with --zip and --wordlist).
DEFAULT_ZIPS = [
    "/workspace/flexible-typing-replication/data/swipelogs.zip",
    os.path.join(HERE, "swipelogs.zip"),
]
DEFAULT_WORDLISTS = [
    "/workspace/flexible-typing-replication/data/google-10000-english.txt",
    os.path.join(HERE, "google-10000-english.txt"),
]


def find_file(given, defaults, name):
    if given:
        return given
    for p in defaults:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find {name}. Pass it with a command line option.")


# ---------------------------------------------------------------- same as the notebook
def resample_equidistant(points_xy: np.ndarray, n_points: int = 32) -> np.ndarray:
    """Resample a 2D finger trajectory to n_points evenly spaced points along its path."""
    if len(points_xy) == 1:
        return np.repeat(points_xy, n_points, axis=0)
    diffs = np.diff(points_xy, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_len[-1]
    if total_len < 1e-6:
        return np.repeat(points_xy[:1], n_points, axis=0)
    target_dists = np.linspace(0.0, total_len, n_points)
    x_new = np.interp(target_dists, cum_len, points_xy[:, 0])
    y_new = np.interp(target_dists, cum_len, points_xy[:, 1])
    return np.stack([x_new, y_new], axis=1)


QWERTY_ROWS = [
    ("qwertyuiop", 0.0, 0),
    ("asdfghjkl",  0.5, 1),
    ("zxcvbnm",    1.5, 2),
]
KEY_CHARS = []
KEY_CENTERS = []
for row_str, x_offset, row_idx in QWERTY_ROWS:
    for col_idx, ch in enumerate(row_str):
        KEY_CHARS.append(ch)
        KEY_CENTERS.append(((col_idx + x_offset + 0.5) / 10.0, (row_idx + 0.5) / 4.0))
KEY_CENTERS_NP = np.array(KEY_CENTERS, dtype=np.float32)  # shape (26, 2)
CHAR_TO_CENTER = {ch: center for ch, center in zip(KEY_CHARS, KEY_CENTERS)}
KEY_W, KEY_H = 0.1, 0.25   # one key is 0.1 wide and 0.25 tall in these coordinates


def points_to_key_sequence(norm_points: np.ndarray) -> str:
    """Map each of the 32 (x, y) points to the closest QWERTY key center by Euclidean distance."""
    dists = np.linalg.norm(norm_points[:, None, :] - KEY_CENTERS_NP[None, :, :], axis=2)
    nearest_idx = np.argmin(dists, axis=1)
    return "".join(KEY_CHARS[i] for i in nearest_idx)


def load_wordlist(path):
    words = [w.strip().lower() for w in open(path, encoding="utf-8") if w.strip()]
    return words


def parse_swipelogs_with_raw(zip_path, allowed_words):
    """Same gesture reading as the notebook's parse_swipelogs, but each kept swipe also
    carries its raw points (x, y, t_ms) in keyboard coordinates and a running id."""
    all_gestures = []   # dicts
    phrase_ids = set()
    total_valid = 0
    counter = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        log_names = [n for n in zf.namelist() if n.endswith(".log")]
        for fname in log_names:
            uid = os.path.splitext(os.path.basename(fname))[0]
            text = zf.read(fname).decode("utf-8", errors="ignore")

            cur_pts = []
            cur_t = []
            cur_word = None
            cur_sent = None
            cur_w = 1.0
            cur_h = 1.0

            def flush():
                nonlocal total_valid, counter
                if not cur_pts or not cur_word:
                    return
                total_valid += 1
                pid = f"{uid}::{cur_sent}"
                phrase_ids.add(pid)
                w_clean = cur_word.lower()
                if w_clean in allowed_words:
                    pts = np.array(cur_pts, dtype=np.float32)
                    pts[:, 0] /= cur_w
                    pts[:, 1] /= cur_h
                    t = np.array(cur_t, dtype=np.float64)
                    all_gestures.append({
                        "idx": counter, "pid": pid, "uid": uid, "word": w_clean,
                        "raw": pts.astype(np.float64), "t": t - t[0],
                        "pts32": resample_equidistant(pts, 32),
                    })
                    counter += 1

            for line in text.splitlines():
                parts = line.split(" ")
                if len(parts) < 12 or parts[11] not in ("0", "1"):
                    continue
                if parts[11] == "1":  # invalid / failed gesture
                    if cur_pts:
                        flush()
                        cur_pts = []
                        cur_t = []
                        cur_word = None
                    continue
                sent = parts[0]
                try:
                    kw, kh = float(parts[2]), float(parts[3])
                    x, y = float(parts[5]), float(parts[6])
                    ts = float(parts[1])
                except ValueError:
                    continue
                if kw <= 0 or kh <= 0:
                    continue
                ev = parts[4]
                word = parts[10]

                if cur_word is not None and (word != cur_word or sent != cur_sent or ev == "touchstart"):
                    flush()
                    cur_pts = []
                    cur_t = []

                cur_word, cur_sent, cur_w, cur_h = word, sent, kw, kh
                cur_pts.append((x, y))
                cur_t.append(ts)

                if ev == "touchend":
                    flush()
                    cur_pts = []
                    cur_t = []
                    cur_word = None

            if cur_pts:
                flush()

    return all_gestures, phrase_ids, total_valid


def split_train_test(all_gestures, phrase_ids, seed=SEED):
    """80/20 split by phrase, same as the notebook."""
    phrase_list = sorted(phrase_ids)
    rng_py = random.Random(seed)
    rng_py.shuffle(phrase_list)
    split_idx = int(0.8 * len(phrase_list))
    train_phrases = set(phrase_list[:split_idx])
    test_phrases = set(phrase_list[split_idx:])
    train = [g for g in all_gestures if g["pid"] in train_phrases]
    test = [g for g in all_gestures if g["pid"] in test_phrases]
    return train, test


def load_hws(zip_path, wordlist_path):
    words = load_wordlist(wordlist_path)
    allowed = set(words)
    gestures, phrase_ids, total_valid = parse_swipelogs_with_raw(zip_path, allowed)
    train, test = split_train_test(gestures, phrase_ids)
    assert len(train) == 71560 and len(test) == 17954, (len(train), len(test))
    return train, test, words


def letters32_of(raw_xy):
    return points_to_key_sequence(resample_equidistant(np.asarray(raw_xy, dtype=np.float32), 32))


def real_id(g):
    return f"real_{g['idx']:06d}"


# ---------------------------------------------------------------- checks on letters32
def squeeze(s):
    out = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def is_subsequence(short, long):
    it = iter(long)
    return all(ch in it for ch in short)


def letters_checks(letters32, word):
    """Returns (first letter matches, last letter matches, all word letters appear in order)."""
    w = squeeze(word)
    first = letters32[0] == word[0]
    last = letters32[-1] == word[-1]
    in_order = is_subsequence(w, squeeze(letters32))
    return first, last, in_order


def path_length_kw(xy):
    """Path length in key widths (x scaled by 1/0.1, y scaled by 1/0.25)."""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return 0.0
    d = np.diff(xy, axis=0) / [KEY_W, KEY_H]
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


# ---------------------------------------------------------------- writing
def write_jsonl_gz(path, rows):
    """Write rows as gzipped JSON lines. mtime=0 so the same data gives the same file bytes."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
    return os.path.getsize(path)


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def round_pts(raw, t, nd=4):
    return [[round(float(x), nd), round(float(y), nd), int(round(float(tt)))] for (x, y), tt in zip(raw, t)]
