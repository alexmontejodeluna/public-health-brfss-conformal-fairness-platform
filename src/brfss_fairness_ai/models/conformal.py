"""Binary conformal screener (Marginal vs Mondrian) with empty-set nurse escalation."""

from __future__ import annotations

from typing import Any

import numpy as np


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(scores)
    n = len(s)
    k = max(0, min(n - 1, int(np.ceil((1.0 - alpha) * (n + 1))) - 1))
    return float(s[k])


class BinaryConformalScreener:
    def __init__(self, alpha: float = 0.05, mondrian: bool = True) -> None:
        self.alpha = alpha
        self.mondrian = mondrian
        self.q0_: float = 0.5
        self.q1_: float = 0.5

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "BinaryConformalScreener":
        scores = np.where(y_cal == 1, 1.0 - probs_cal, probs_cal)
        if self.mondrian:
            self.q0_ = finite_sample_quantile(scores[y_cal == 0], self.alpha)
            self.q1_ = finite_sample_quantile(scores[y_cal == 1], self.alpha)
        else:
            q = finite_sample_quantile(scores, self.alpha)
            self.q0_ = q
            self.q1_ = q
        return self

    def predict_sets(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (probs <= self.q0_), ((1.0 - probs) <= self.q1_)

    def evaluate(self, probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
        in0, in1 = self.predict_sets(probs)
        return {
            "alpha": self.alpha,
            "target_coverage_pct": round((1.0 - self.alpha) * 100.0, 1),
            "mondrian": self.mondrian,
            "empty_set_policy": "ESCALATE_TO_NURSE_PRESCREEN",
            "q0": round(self.q0_, 4),
            "q1": round(self.q1_, 4),
            "overall_coverage_pct": round(float(np.mean(np.where(y_true == 1, in1, in0))) * 100.0, 2),
            "coverage_y0_pct": round(float(np.mean(in0[y_true == 0])) * 100.0, 2),
            "coverage_y1_pct": round(float(np.mean(in1[y_true == 1])) * 100.0, 2),
            "hitl_nurse_pct": round(float(np.mean(in0 & in1)) * 100.0, 2),
            "empty_set_pct": round(float(np.mean((~in0) & (~in1))) * 100.0, 2),
        }
