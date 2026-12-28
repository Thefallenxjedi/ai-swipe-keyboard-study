"""Export the real How We Swipe TRAIN swipes and make 1 augmented (changed) copy of each.

Augmented = a real training swipe with small changes, keeping the same word:
- small shift of the whole swipe
- small scale (bigger or smaller)
- slight rotation
- small smooth shake of the points
- small speed change (times stretched or squeezed, sometimes unevenly)
- sometimes a small trim at the start or end
Only TRAIN swipes are used. Test swipes are never touched.

Also writes the list of train and test swipe ids, so anyone can check the split.
Fixed seed, so running it again gives the same files.
"""
import os, sys, argparse, pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swipe_helpers import *  # noqa

KW = np.array([KEY_W, KEY_H])

AUG = dict(
    shift_kw=0.06,        # std of the shift, key widths
    scale=0.05,           # scale between 1-0.05 and 1+0.05
    rot_deg=4.0,          # rotation between -4 and +4 degrees
    jitter_kw=0.025,      # smooth shake, key widths
    jitter_corr=4.0,      # how many points the shake stays similar
    speed=0.12,           # time stretch between 1-0.12 and 1+0.12
    uneven_speed=0.08,    # uneven speed change along the swipe
    trim_prob=0.5,        # chance of trimming
    trim_max_frac=0.04,   # trim at most 4% of the points at each end
)


def smooth_noise(n, rng, corr):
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


def augment(raw, t, rng, p=AUG):
    P = np.asarray(raw, dtype=np.float64) / KW
    t = np.asarray(t, dtype=np.float64).copy()
    n = len(P)

    # trim a few points at the start or end (only if enough points stay)
    if n >= 8 and rng.random() < p["trim_prob"]:
        a = int(rng.integers(0, int(np.floor(p["trim_max_frac"] * n)) + 1))
        b = int(rng.integers(0, int(np.floor(p["trim_max_frac"] * n)) + 1))
        if n - a - b >= 4:
            P = P[a:n - b]
            t = t[a:n - b]
    n = len(P)

    # scale and rotation around the swipe centre, in key-width units
    if n >= 2:
        c = P.mean(0)
        s = 1.0 + rng.uniform(-p["scale"], p["scale"])
        ang = np.deg2rad(rng.uniform(-p["rot_deg"], p["rot_deg"]))
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        P = ((P - c) * s) @ R.T + c
    else:
        rng.uniform(); rng.uniform()

    # shift
    P = P + rng.normal(0, p["shift_kw"], 2)

    # smooth shake
    if n >= 3:
        P = P + p["jitter_kw"] * np.stack([smooth_noise(n, rng, p["jitter_corr"]),
                                           smooth_noise(n, rng, p["jitter_corr"])], 1)

    # speed change: stretch time, sometimes unevenly along the swipe
    t = t - t[0]
    if n >= 2 and t[-1] > 0:
        f = 1.0 + rng.uniform(-p["speed"], p["speed"])
        u = t / t[-1]
        wob = rng.uniform(-p["uneven_speed"], p["uneven_speed"])
        u2 = u + wob * np.sin(np.pi * u) * u * (1 - u) * 4
        u2 = np.maximum.accumulate(u2)
        t = u2 * t[-1] * f
    else:
        rng.uniform(); rng.uniform()
    return P * KW, t


def main():
    ap = argparse.ArgumentParser(description="Export real train swipes and make augmented copies.")
    ap.add_argument("--zip", help="swipelogs.zip from How We Swipe")
    ap.add_argument("--wordlist", help="google-10000-english.txt")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--check-pkl", default=None, help="optional raw_splits.pkl to compare the split with")
    ap.add_argument("--seed", type=int, default=GEN_SEED)
    a = ap.parse_args()

    zip_path = find_file(a.zip, DEFAULT_ZIPS, "swipelogs.zip")
    wl_path = find_file(a.wordlist, DEFAULT_WORDLISTS, "google-10000-english.txt")
    train, test, words = load_hws(zip_path, wl_path)
    print(f"Train swipes: {len(train):,}  Test swipes: {len(test):,}")

    if a.check_pkl:
        ptr, pte = pickle.load(open(a.check_pkl, "rb"))
        ok = (len(ptr) == len(train) and len(pte) == len(test)
              and all(g["pid"] == q[0] and g["word"] == q[1] and np.array_equal(g["pts32"].astype(np.float64), np.asarray(q[2]))
                      for g, q in zip(train, ptr))
              and all(g["pid"] == q[0] and g["word"] == q[1] and np.array_equal(g["pts32"].astype(np.float64), np.asarray(q[2]))
                      for g, q in zip(test, pte)))
        print("Split and 32 points match raw_splits.pkl exactly:" , ok)
        if not ok:
            raise SystemExit("Split does not match raw_splits.pkl")

    os.makedirs(a.out, exist_ok=True)
    # split id lists
    with open(os.path.join(a.out, "split_train_ids.txt"), "w") as f:
        f.write("\n".join(real_id(g) for g in train) + "\n")
    with open(os.path.join(a.out, "split_test_ids.txt"), "w") as f:
        f.write("\n".join(real_id(g) for g in test) + "\n")

    real_rows, real_raw = [], []
    for g in train:
        rid = real_id(g)
        real_rows.append({"id": rid, "source": "real", "word": g["word"],
                          "letters32": points_to_key_sequence(g["pts32"]), "n_points": int(len(g["raw"]))})
        real_raw.append({"id": rid, "source": "real", "word": g["word"], "points": round_pts(g["raw"], g["t"])})

    rng = np.random.default_rng(a.seed)
    aug_rows, aug_raw = [], []
    for g in train:
        pts, t = augment(g["raw"], g["t"], rng)
        aid = "aug_" + real_id(g)[5:]
        aug_rows.append({"id": aid, "source": "augmented", "word": g["word"], "source_id": real_id(g),
                         "letters32": letters32_of(pts), "n_points": int(len(pts))})
        aug_raw.append({"id": aid, "source": "augmented", "word": g["word"], "source_id": real_id(g),
                        "points": round_pts(pts, t)})

    sizes = {}
    for name, rows in [("real_train_letters32.jsonl.gz", real_rows), ("real_train_raw_points.jsonl.gz", real_raw),
                       ("augmented_letters32.jsonl.gz", aug_rows), ("augmented_raw_points.jsonl.gz", aug_raw)]:
        sizes[name] = write_jsonl_gz(os.path.join(a.out, name), rows)
    print(f"Real train swipes written: {len(real_rows):,}; augmented swipes written: {len(aug_rows):,}")
    for k, v in sizes.items():
        print(f"  {k}: {v/1e6:.2f} MB")

    same = sum(r["letters32"] == q["letters32"] for r, q in zip(real_rows, aug_rows))
    print(f"Augmented swipes whose 32 letters are exactly the same as the real one: {same:,} ({100*same/len(aug_rows):.1f}%)")


if __name__ == "__main__":
    main()
