"""Draw a few example swipes of each kind (real train, synthetic, augmented) on the keyboard.

For each chosen word, the first real train swipe of that word, its augmented copy, and the
first synthetic swipe of that word are drawn. Fixed choices, so the picture is the same every time.
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swipe_helpers import read_jsonl_gz, KEY_CHARS, KEY_CENTERS, KEY_W, KEY_H  # noqa

WORDS = ["hello", "people", "world", "keyboard"]


def draw_keyboard(ax):
    for ch, (cx, cy) in zip(KEY_CHARS, KEY_CENTERS):
        ax.add_patch(Rectangle((cx - KEY_W / 2, cy - KEY_H / 2), KEY_W, KEY_H,
                               facecolor="#f2f2f2", edgecolor="#bbbbbb", lw=0.6))
        ax.text(cx, cy, ch, ha="center", va="center", fontsize=7, color="#888888")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.78, -0.02)   # y grows downward, like on a phone screen
    ax.set_aspect(1.6)
    ax.set_xticks([]); ax.set_yticks([])


def first_by_word(path, words, key="word"):
    found = {}
    for r in read_jsonl_gz(path):
        if r[key] in words and r[key] not in found:
            found[r[key]] = r
            if len(found) == len(words):
                break
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--aug-data", default=None)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "examples_real_synthetic_augmented.png"))
    a = ap.parse_args()
    aug_dir = a.aug_data or a.data
    real = first_by_word(os.path.join(a.data, "real_train_raw_points.jsonl.gz"), WORDS)
    syn = first_by_word(os.path.join(a.data, "synthetic_raw_points.jsonl.gz"), WORDS)
    aug = first_by_word(os.path.join(aug_dir, "augmented_raw_points.jsonl.gz"), WORDS)
    rows = [("Real train", real, "#1f77b4"), ("Synthetic", syn, "#d62728"), ("Augmented", aug, "#2ca02c")]
    fig, axes = plt.subplots(3, len(WORDS), figsize=(3.2 * len(WORDS), 5.0))
    for i, (label, data, color) in enumerate(rows):
        for j, w in enumerate(WORDS):
            ax = axes[i, j]
            draw_keyboard(ax)
            r = data.get(w)
            if r is None:
                ax.set_title(f"{label}: {w} (not found)", fontsize=9)
                continue
            P = np.array([[p[0], p[1]] for p in r["points"]])
            ax.plot(P[:, 0], P[:, 1], "-", color=color, lw=1.8)
            ax.plot(P[0, 0], P[0, 1], "o", color="black", ms=4)
            ax.plot(P[-1, 0], P[-1, 1], "s", color=color, ms=4)
            ax.set_title(f"{label}: {w}", fontsize=9)
    fig.suptitle("Example swipes (dot = start, square = end)", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
