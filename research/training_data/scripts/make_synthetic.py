"""Make synthetic (made-up) swipe training data with a simple rule. No GAN, no GPU.

How one synthetic swipe is made:
1. Take the word's letters. A letter that repeats right away (like "ll") is one key visit.
2. Put a point near the centre of each letter's key on the How We Swipe keyboard.
   The point is moved a little by a random offset, like a real finger.
3. Sometimes add a small hook before the first key or after the last key, like real swipes
   that start a bit early or slide past the last letter. Sometimes the finger comes back
   to the last key after sliding past it.
4. Draw a smooth curve through these points (a centripetal Catmull-Rom spline) and add a
   small smooth bend.
5. For a double letter, add a tiny loop on that key.
6. Move along the curve with a changing speed: slow at the start, faster in the middle,
   slow at the end. Record a point every 17 ms, like a phone does (17 ms is the median gap
   in real How We Swipe swipes).
7. Add a tiny shake.
8. Turn the swipe into the 32-letter string exactly like the training notebook does.

The settings were tuned on the real How We Swipe TRAIN swipes only, so that a simple
shape matcher finds the right word about as often for synthetic swipes as for real ones.
Fixed seed, so running it again gives the same files.
"""
import os, sys, argparse
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swipe_helpers import *  # noqa

N_SYNTHETIC = 60000
SAMPLE_MS = 17.0
KW = np.array([KEY_W, KEY_H])

CFG = dict(
    sig_end=0.30,        # random offset at first/last key, key widths
    sig_mid=0.12,        # random offset at middle keys, key widths
    hook_ps=0.20,        # chance of a hook before the first key
    hook_pe=0.50,        # chance of sliding past the last key
    hook_len=1.0,        # longest start hook, key widths
    hook_len_e=1.3,      # longest end slide, key widths
    return_p=0.30,       # chance the finger comes back to the last key after sliding past
    bend=0.02,           # smooth bend of the whole path, key widths
    cut=0.0,             # corner cutting at middle keys (0 = off), kept for the tuned setting
    hook_p=0.0,          # old single hook setting (not used; hook_ps and hook_pe are used)
    bend_corr=3.0,
    loop_r=0.22,         # tiny loop for a double letter, key widths
    tremor=0.01,         # tiny shake, key widths
    dur_base=60.0,       # duration ms = dur_base + dur_per_kw * path length (key widths)
    dur_per_kw=80.0,
    dur_spread=(0.75, 1.3),
)


def to_kw(p):
    return np.asarray(p, dtype=np.float64) / KW


def from_kw(p):
    return np.asarray(p, dtype=np.float64) * KW


def catmull_rom(points, n_per_seg=16, alpha=0.5):
    """Centripetal Catmull-Rom spline through the given points. Returns a dense polyline."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 1:
        return pts.copy()
    if len(pts) == 2:
        u = np.linspace(0, 1, n_per_seg + 1)[:, None]
        return pts[0] + u * (pts[1] - pts[0])
    ext = np.vstack([pts[0] + (pts[0] - pts[1]), pts, pts[-1] + (pts[-1] - pts[-2])])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]

        def tj(ti, a, b):
            return ti + max(float(np.hypot(*(b - a))), 1e-6) ** alpha

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        ts = np.linspace(t1, t2, n_per_seg, endpoint=False)[:, None]
        a1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
        a2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
        a3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3
        b1 = (t2 - ts) / (t2 - t0) * a1 + (ts - t0) / (t2 - t0) * a2
        b2 = (t3 - ts) / (t3 - t1) * a2 + (ts - t1) / (t3 - t1) * a3
        out.append((t2 - ts) / (t2 - t1) * b1 + (ts - t1) / (t2 - t1) * b2)
    out.append(pts[-1][None, :])
    return np.vstack(out)


def smooth_noise(n, rng, corr):
    """Smooth random curve with mean 0 and std about 1."""
    x = rng.normal(size=n)
    out = np.zeros(n)
    a = np.exp(-1.0 / max(corr, 1e-3))
    acc = 0.0
    for i in range(n):
        acc = a * acc + x[i]
        out[i] = acc
    out -= out.mean()
    s = out.std()
    return out / s if s > 1e-9 else out


def letter_groups(word):
    groups = []
    for ch in word:
        if groups and groups[-1][0] == ch:
            groups[-1][1] += 1
        else:
            groups.append([ch, 1])
    return groups


def make_one(word, rng, cfg=CFG):
    """Return raw points (N, 2) in keyboard coordinates and times in ms."""
    groups = letter_groups(word)
    n = len(groups)
    keys = [to_kw(CHAR_TO_CENTER[ch]) for ch, _ in groups]

    if n == 1:
        # one-letter word: a tap, a few points close to the key
        c = keys[0] + rng.normal(0, cfg["sig_end"], 2)
        dur = rng.uniform(50, 140)
        k = max(3, int(dur / SAMPLE_MS) + 1)
        pts = c + np.cumsum(rng.normal(0, 0.02, (k, 2)), axis=0)
        return from_kw(pts), np.arange(k) * SAMPLE_MS

    via = []
    for i in range(n):
        s = cfg["sig_end"] if i in (0, n - 1) else cfg["sig_mid"]
        via.append(keys[i] + rng.normal(0, s, 2))
        ch, cnt = groups[i]
        if cnt >= 2:
            r = cfg["loop_r"] * rng.uniform(0.6, 1.4)
            a0 = rng.uniform(0, 2 * np.pi)
            q = via[-1]
            for a in (a0, a0 + 2.2, a0 + 4.4):
                via.append(q + r * np.array([np.cos(a), np.sin(a)]))

    if rng.random() < cfg["hook_ps"]:
        d = via[1] - via[0]
        back = -d / (np.hypot(*d) + 1e-6) * rng.uniform(0.2, cfg["hook_len"])
        side = np.array([-back[1], back[0]]) * rng.normal(0, 0.5)
        via.insert(0, via[0] + back + side)
    if rng.random() < cfg["hook_pe"]:
        d = via[-1] - via[-2]
        fwd = d / (np.hypot(*d) + 1e-6) * rng.uniform(0.3, cfg["hook_len_e"])
        side = np.array([-fwd[1], fwd[0]]) * rng.normal(0, 0.6)
        last = via[-1]
        via.append(last + fwd + side)
        if rng.random() < cfg["return_p"]:
            via.append(last + rng.normal(0, 0.08, 2))

    dense = catmull_rom(via, n_per_seg=16, alpha=0.5)
    m = len(dense)
    if cfg["bend"] > 0 and m > 4:
        tt = np.linspace(0, 1, m)
        env = np.sin(np.pi * tt) ** 0.5
        bx = smooth_noise(m, rng, cfg["bend_corr"] * m / 16)
        by = smooth_noise(m, rng, cfg["bend_corr"] * m / 16)
        dense = dense + cfg["bend"] * np.stack([bx * env, by * env], 1)

    seg = np.hypot(*np.diff(dense, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = max(cum[-1], 1e-6)
    dur = (cfg["dur_base"] + cfg["dur_per_kw"] * total) * rng.uniform(*cfg["dur_spread"])
    k = max(3, int(round(dur / SAMPLE_MS)) + 1)
    t = np.arange(k) * SAMPLE_MS
    u = np.linspace(0, 1, k)
    asym = rng.uniform(0.7, 1.3)
    v = 0.25 + np.sin(np.pi * np.clip(u ** asym, 0, 1)) ** 0.7
    dist_t = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2)])
    dist_t = dist_t / dist_t[-1] * total
    pts = np.stack([np.interp(dist_t, cum, dense[:, 0]), np.interp(dist_t, cum, dense[:, 1])], 1)
    if cfg["tremor"] > 0:
        pts = pts + rng.normal(0, cfg["tremor"], pts.shape)
    return from_kw(pts), t


def choose_words(vocab, study_words, n_total, rng):
    """Every vocab word once, every study word two more times, the rest by frequency
    (weight = 1 / sqrt(rank in the 10k list)), so common words get more swipes."""
    chosen = list(vocab)
    for w in study_words:
        chosen += [w, w]
    ranks = np.arange(1, len(vocab) + 1)
    wts = 1.0 / np.sqrt(ranks)
    wts /= wts.sum()
    left = n_total - len(chosen)
    if left < 0:
        raise ValueError("n_total is too small to cover every word")
    extra = rng.choice(len(vocab), size=left, p=wts)
    chosen += [vocab[i] for i in extra]
    order = rng.permutation(len(chosen))
    return [chosen[i] for i in order]


def main():
    ap = argparse.ArgumentParser(description="Make synthetic swipe training data.")
    ap.add_argument("--wordlist", help="google-10000-english.txt")
    ap.add_argument("--study-wordlist", default=os.path.join(os.path.dirname(HERE), "study_wordlist.txt"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--n", type=int, default=N_SYNTHETIC)
    ap.add_argument("--seed", type=int, default=GEN_SEED)
    a = ap.parse_args()

    vocab = load_wordlist(find_file(a.wordlist, DEFAULT_WORDLISTS, "google-10000-english.txt"))
    study = [w.strip() for w in open(a.study_wordlist) if w.strip()]
    missing = [w for w in study if w not in set(vocab)]
    if missing:
        print("WARNING: study words not in the 10k list:", missing)
    rng = np.random.default_rng(a.seed + 1)
    words = choose_words(vocab, study, a.n, rng)

    rows, raw_rows = [], []
    for i, w in enumerate(words):
        pts, t = make_one(w, rng)
        sid = f"syn_{i:06d}"
        rows.append({"id": sid, "source": "synthetic", "word": w, "letters32": letters32_of(pts),
                     "n_points": int(len(pts))})
        raw_rows.append({"id": sid, "source": "synthetic", "word": w, "points": round_pts(pts, t)})
    s1 = write_jsonl_gz(os.path.join(a.out, "synthetic_letters32.jsonl.gz"), rows)
    s2 = write_jsonl_gz(os.path.join(a.out, "synthetic_raw_points.jsonl.gz"), raw_rows)
    c = Counter(words)
    print(f"Synthetic swipes: {len(rows):,}")
    print(f"Vocab words covered: {len(set(words) & set(vocab)):,} / {len(vocab):,}")
    print(f"Study words covered: {len(set(study) & set(words))} / {len(study)} "
          f"(fewest swipes for a study word: {min(c[w] for w in study)})")
    print(f"Wrote synthetic_letters32.jsonl.gz ({s1/1e6:.2f} MB), synthetic_raw_points.jsonl.gz ({s2/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
