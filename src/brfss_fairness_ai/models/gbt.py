"""Fast 24-bin histogram Gradient Boosted Classifier (pure NumPy, tuned for 150k+ rows)."""

from __future__ import annotations

from typing import Any

import numpy as np

from brfss_fairness_ai.models.logistic import sigmoid


def _build_bins(X: np.ndarray, n_bins: int = 24) -> tuple[list[np.ndarray], np.ndarray]:
    edges: list[np.ndarray] = []
    B = np.zeros(X.shape, dtype=np.uint8)
    qs = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
    for j in range(X.shape[1]):
        e = np.unique(np.percentile(X[:, j], qs))
        edges.append(e)
        B[:, j] = np.searchsorted(e, X[:, j]).astype(np.uint8)
    return edges, B


def _apply_bins(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    B = np.zeros(X.shape, dtype=np.uint8)
    for j, e in enumerate(edges):
        B[:, j] = np.searchsorted(e, X[:, j]).astype(np.uint8)
    return B


class HistGBTClassifier:
    def __init__(
        self,
        n_trees: int = 80,
        lr: float = 0.10,
        max_depth: int = 3,
        min_leaf: int = 100,
        lam: float = 10.0,
        n_bins: int = 24,
    ) -> None:
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.lam = lam
        self.n_bins = n_bins
        self.edges_: list[np.ndarray] = []
        self.init_: float = 0.0
        self.trees_: list[tuple[Any, ...]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGBTClassifier":
        edges, B = _build_bins(X, self.n_bins)
        self.edges_ = edges
        yf = np.asarray(y, dtype=np.float64)
        p0 = float(np.clip(yf.mean(), 1e-5, 1.0 - 1e-5))
        self.init_ = float(np.log(p0 / (1.0 - p0)))
        f = np.full(len(yf), self.init_, dtype=np.float64)
        self.trees_ = []
        n_feat = X.shape[1]
        max_bins = [len(e) + 1 for e in edges]

        def build_node(idx: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int) -> tuple[Any, ...]:
            val = float(-g[idx].sum() / (h[idx].sum() + self.lam))
            if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
                return ("leaf", val)
            G_tot = float(g[idx].sum())
            H_tot = float(h[idx].sum())
            parent = (G_tot * G_tot) / (H_tot + self.lam)
            best_gain = 1e-6
            best_split: tuple[int, int] | None = None
            for j in range(n_feat):
                nb = max_bins[j]
                if nb <= 1:
                    continue
                bj = B[idx, j]
                cnt = np.bincount(bj, minlength=nb)
                gs = np.bincount(bj, weights=g[idx], minlength=nb)
                hs = np.bincount(bj, weights=h[idx], minlength=nb)
                c_l = np.cumsum(cnt)[:-1]
                c_r = len(idx) - c_l
                valid = (c_l >= self.min_leaf) & (c_r >= self.min_leaf)
                if not np.any(valid):
                    continue
                g_l = np.cumsum(gs)[:-1]
                h_l = np.cumsum(hs)[:-1]
                g_r = G_tot - g_l
                h_r = H_tot - h_l
                gains = (g_l * g_l) / (h_l + self.lam) + (g_r * g_r) / (h_r + self.lam) - parent
                gains = np.where(valid, gains, -1.0)
                k = int(np.argmax(gains))
                if gains[k] > best_gain:
                    best_gain = float(gains[k])
                    best_split = (j, k)
            if best_split is None:
                return ("leaf", val)
            j, thr = best_split
            mask = B[idx, j] <= thr
            return (
                "node",
                j,
                thr,
                build_node(idx[mask], g, h, depth + 1),
                build_node(idx[~mask], g, h, depth + 1),
            )

        def eval_tree(node: tuple[Any, ...], idx: np.ndarray, out: np.ndarray) -> None:
            if node[0] == "leaf":
                out[idx] = node[1]
                return
            _, j, thr, left, right = node
            mask = B[idx, j] <= thr
            eval_tree(left, idx[mask], out)
            eval_tree(right, idx[~mask], out)

        all_idx = np.arange(len(yf))
        buf = np.zeros(len(yf), dtype=np.float64)
        for _ in range(self.n_trees):
            p = sigmoid(f)
            g = p - yf
            h = np.clip(p * (1.0 - p), 1e-6, None)
            tree = build_node(all_idx, g, h, 0)
            eval_tree(tree, all_idx, buf)
            f += self.lr * buf
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        B = _apply_bins(X, self.edges_)
        f = np.full(len(X), self.init_, dtype=np.float64)
        all_idx = np.arange(len(X))
        buf = np.zeros(len(X), dtype=np.float64)

        def eval_tree(node: tuple[Any, ...], idx: np.ndarray) -> None:
            if node[0] == "leaf":
                buf[idx] = node[1]
                return
            _, j, thr, left, right = node
            mask = B[idx, j] <= thr
            eval_tree(left, idx[mask])
            eval_tree(right, idx[~mask])

        for tree in self.trees_:
            eval_tree(tree, all_idx)
            f += self.lr * buf
        return sigmoid(f)
