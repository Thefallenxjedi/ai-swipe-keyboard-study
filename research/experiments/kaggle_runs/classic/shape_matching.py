"""SHARK2-style shape matching (with and without train word-frequency prior).

Final prox_r / lambda from classic_results.csv (tuned on held-out train):
  no prior: prox_r=0.9, lambda=0.0
  + prior:  prox_r=1.2, lambda=0.03
"""
from __future__ import annotations

import math

import numpy as np

from .common import CHAR_IDX, KEY_CENTERS_NP, KEY_H, KEY_W, ideal_path, shape_normalize

# Locked final settings (classic_results.csv)
PROX_R_NOPRIOR = 0.9
PROX_R_PRIOR = 1.2
LAMBDA_PRIOR = 0.03
W_SHAPE = 1.0


class ShapeMatcher:
    def __init__(self, vocab, counts):
        self.vocab = list(vocab)
        self.T = np.stack([ideal_path(w) for w in self.vocab])
        self.Ts = shape_normalize(self.T)
        self.first = np.array([CHAR_IDX[w[0]] for w in self.vocab])
        self.last = np.array([CHAR_IDX[w[-1]] for w in self.vocab])
        tot = sum(counts.get(w, 0) for w in self.vocab)
        V = len(self.vocab)
        self.logprior = np.array([
            math.log((counts.get(w, 0) + 0.5) / (tot + 0.5 * V)) for w in self.vocab
        ])

    def distances(self, pts, prox_r: float):
        g = pts.astype(np.float64)
        gs = shape_normalize(g)
        d_loc = np.sqrt(((self.T - g) ** 2).sum(-1)).mean(-1)
        d_shp = np.sqrt(((self.Ts - gs) ** 2).sum(-1)).mean(-1)
        s, e = g[0], g[-1]
        ds = np.sqrt((((KEY_CENTERS_NP[self.first] - s) / [KEY_W, KEY_H]) ** 2).sum(1))
        de = np.sqrt((((KEY_CENTERS_NP[self.last] - e) / [KEY_W, KEY_H]) ** 2).sum(1))
        ok = (ds <= prox_r) & (de <= prox_r)
        if ok.sum() < 3:
            ok = (ds <= 2 * prox_r) & (de <= 2 * prox_r)
        if ok.sum() < 3:
            ok = np.ones(len(self.vocab), bool)
        d = d_loc + W_SHAPE * d_shp
        return np.where(ok, d, np.inf)

    def predict(self, pts, lam: float = 0.0, prox_r: float = PROX_R_NOPRIOR, k: int = 3):
        d = self.distances(pts, prox_r)
        score = d - lam * self.logprior
        order = np.argsort(score, kind="stable")[:k]
        return [self.vocab[i] for i in order]
