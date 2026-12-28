"""QWERTY geometry and path helpers (same as the training notebook / swipe_helpers)."""
import numpy as np

QWERTY_ROWS = [
    ("qwertyuiop", 0.0, 0),
    ("asdfghjkl", 0.5, 1),
    ("zxcvbnm", 1.5, 2),
]
KEY_CHARS = []
KEY_CENTERS = []
for row_str, x_offset, row_idx in QWERTY_ROWS:
    for col_idx, ch in enumerate(row_str):
        KEY_CHARS.append(ch)
        KEY_CENTERS.append(((col_idx + x_offset + 0.5) / 10.0, (row_idx + 0.5) / 4.0))
KEY_CENTERS_NP = np.array(KEY_CENTERS, dtype=np.float64)
CHAR_IDX = {c: i for i, c in enumerate(KEY_CHARS)}
KEY_W, KEY_H = 0.1, 0.25
N = 32


def resample_equidistant(points_xy: np.ndarray, n_points: int = N) -> np.ndarray:
    if len(points_xy) == 1:
        return np.repeat(points_xy, n_points, axis=0)
    diffs = np.diff(points_xy, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len < 1e-6:
        return np.repeat(points_xy[:1], n_points, axis=0)
    target = np.linspace(0.0, total_len, n_points)
    x_new = np.interp(target, cum_len, points_xy[:, 0])
    y_new = np.interp(target, cum_len, points_xy[:, 1])
    return np.stack([x_new, y_new], axis=1)


def points_to_key_sequence(norm_points: np.ndarray) -> str:
    dists = np.linalg.norm(norm_points[:, None, :] - KEY_CENTERS_NP[None, :, :], axis=2)
    nearest_idx = np.argmin(dists, axis=1)
    return "".join(KEY_CHARS[i] for i in nearest_idx)


def letters32_to_points(letters32: str) -> np.ndarray:
    """Rebuild 32 (x, y) points from a letters32 string using key centres.

    Used when a test set ships letters32 only (How We Swipe test). Shape / tree
    baselines prefer real raw points when those files exist.
    """
    pts = []
    for ch in letters32.lower():
        if ch in CHAR_IDX:
            pts.append(KEY_CENTERS_NP[CHAR_IDX[ch]])
        else:
            pts.append(KEY_CENTERS_NP[CHAR_IDX["a"]])
    if len(pts) != N:
        pts = list(resample_equidistant(np.array(pts, dtype=np.float64), N))
    return np.asarray(pts, dtype=np.float64)


def ideal_path(word: str, n: int = N) -> np.ndarray:
    letters = []
    for ch in word.lower():
        if ch not in CHAR_IDX:
            continue
        if not letters or letters[-1] != ch:
            letters.append(ch)
    if not letters:
        return np.zeros((n, 2), dtype=np.float64)
    pts = np.array([KEY_CENTERS_NP[CHAR_IDX[c]] for c in letters], dtype=np.float64)
    return resample_equidistant(pts, n)


def shape_normalize(P: np.ndarray) -> np.ndarray:
    P = P.copy()
    mn = P.min(axis=-2, keepdims=True)
    mx = P.max(axis=-2, keepdims=True)
    size = (mx - mn).max(axis=-1, keepdims=True)
    c = (mn + mx) / 2
    size = np.where(size < 1e-6, 1.0, size)
    return (P - c) / size


def collapse_runs(seq: str) -> str:
    out = []
    for ch in seq:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)
