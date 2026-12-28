"""Decision-tree baseline: 32 resampled (x,y) + path length + start/end.

Final settings from decision_tree_final.py: max_depth=None, min_samples_leaf=2.
"""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .common import SEED


def feats(pts: np.ndarray) -> np.ndarray:
    g = pts.astype(np.float64)
    length = float(np.hypot(*np.diff(g, axis=0).T).sum()) if len(g) > 1 else 0.0
    return np.concatenate([g.ravel(), [length], g[0], g[-1]])


class TreeDecoder:
    def __init__(self, train_rows):
        X = np.stack([feats(r["pts32"]) for r in train_rows])
        y = np.array([r["word"] for r in train_rows])
        self.clf = DecisionTreeClassifier(
            max_depth=None, min_samples_leaf=2, random_state=SEED
        )
        self.clf.fit(X, y)

    def predict(self, pts, k: int = 3):
        P = self.clf.predict_proba(feats(pts)[None, :])[0]
        top = np.argsort(-P, kind="stable")[:k]
        return [self.clf.classes_[j] for j in top]

    @property
    def n_leaves(self):
        return int(self.clf.get_n_leaves())

    @property
    def depth(self):
        return int(self.clf.get_depth())

    @property
    def n_classes(self):
        return int(len(self.clf.classes_))
