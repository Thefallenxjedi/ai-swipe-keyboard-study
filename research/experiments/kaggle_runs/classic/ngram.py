"""N-gram baseline: word-unigram / char-6gram LM + keyboard-distance key-sequence alignment.

Final settings from classic_baselines/ngram_final.py (tuned on held-out train):
  ins=1, del=2, unnormalized cost; beta=3.0 (unigram / char6), beta=3.5 (combo).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .common import CHAR_IDX, KEY_CENTERS_NP, KEY_H, KEY_W, collapse_runs

START, END = "^", "$"


def key_dist_matrix():
    P = KEY_CENTERS_NP / np.array([KEY_W, KEY_H])
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


class CharNgram:
    def __init__(self, counts, n=6):
        self.n = n
        self.ctx = [defaultdict(Counter) for _ in range(n)]
        self.total = [Counter() for _ in range(n)]
        vocab_chars = set(CHAR_IDX) | {END}
        self.V = len(vocab_chars)
        for w, c in counts.items():
            s = START * (n - 1) + w + END
            for i in range(n - 1, len(s)):
                for k in range(n):
                    context = s[i - k:i]
                    self.ctx[k][context][s[i]] += c
                    self.total[k][context] += c

    def logp_next(self, context_full, ch, lam=0.6):
        p = 1.0 / self.V
        for k in range(self.n):
            context = context_full[len(context_full) - k:] if k > 0 else ""
            tot = self.total[k].get(context, 0)
            ml = self.ctx[k][context].get(ch, 0) / tot if tot > 0 else 0.0
            p = lam * ml + (1 - lam) * p
        return math.log(p)

    def logp_word(self, w):
        s = START * (self.n - 1) + w + END
        return sum(self.logp_next(s[:i], s[i]) for i in range(self.n - 1, len(s)))


class WordUnigram:
    def __init__(self, counts, vocab):
        tot = sum(counts.get(w, 0) for w in vocab)
        self.lp = {
            w: math.log((counts.get(w, 0) + 0.5) / (tot + 0.5 * len(vocab)))
            for w in vocab
        }

    def logp_word(self, w):
        return self.lp[w]


def align_cost_batch(obs_ids, cand_ids, cand_len, D, ins_cost, del_cost):
    V, M = cand_ids.shape
    L = len(obs_ids)
    prev = np.zeros((V, M + 1))
    prev[:, 1:] = np.cumsum(
        np.where(np.arange(M)[None, :] < cand_len[:, None], del_cost, 0.0), axis=1
    )
    for i in range(1, L + 1):
        cur = np.empty((V, M + 1))
        cur[:, 0] = i * ins_cost
        sub = D[obs_ids[i - 1]][cand_ids]
        diag_prev = prev[:, :-1]
        up_prev = prev[:, 1:]
        left = cur[:, 0]
        for j in range(1, M + 1):
            valid = j <= cand_len
            v = np.minimum(
                diag_prev[:, j - 1] + sub[:, j - 1],
                np.minimum(up_prev[:, j - 1] + ins_cost, left + del_cost),
            )
            v = np.where(valid, v, left)
            cur[:, j] = v
            left = v
        prev = cur
    return prev[np.arange(V), cand_len]


class NgramDecoder:
    """Primary row: word unigram + alignment (beta=3). Also char6 and combo variants."""

    INS = 1.0
    DEL = 2.0

    def __init__(self, vocab, counts):
        self.vocab = list(vocab)
        self.uni = WordUnigram(counts, self.vocab)
        self.ch6 = CharNgram(counts, 6)
        cand = [collapse_runs(w) for w in self.vocab]
        M = max(map(len, cand))
        self.cand_ids = np.zeros((len(self.vocab), M), dtype=np.int64)
        for i, c in enumerate(cand):
            self.cand_ids[i, : len(c)] = [CHAR_IDX[ch] for ch in c]
        self.cand_len = np.array([len(c) for c in cand])
        self.D = key_dist_matrix()
        self.lpu = np.array([self.uni.logp_word(w) for w in self.vocab])
        self.lpc = np.array([self.ch6.logp_word(w) for w in self.vocab])

    def _obs_ids(self, letters32: str):
        seq = collapse_runs(letters32.lower())
        return np.array([CHAR_IDX[c] for c in seq if c in CHAR_IDX], dtype=np.int64)

    def costs(self, letters32: str):
        o = self._obs_ids(letters32)
        if len(o) == 0:
            return np.zeros(len(self.vocab))
        return align_cost_batch(o, self.cand_ids, self.cand_len, self.D, self.INS, self.DEL)

    def predict(self, letters32: str, variant: str = "unigram", k: int = 3):
        c = self.costs(letters32)
        if variant == "unigram":
            lp, beta = self.lpu, 3.0
        elif variant == "char6":
            lp, beta = self.lpc, 3.0
        else:  # combo
            lp, beta = self.lpu + 0.25 * self.lpc, 3.5
        s = beta * c - lp
        return [self.vocab[i] for i in np.argsort(s, kind="stable")[:k]]
