"""Small models that do not fit the generic sklearn classifier interface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class ConditionalLogit:
    """Listwise softmax / conditional-logit reranker over candidate moves.

    A standard binary logistic model treats candidate rows as independent.
    Here each position is a choice group: the probability of a candidate is

        softmax(x_i . w)

    over the K candidates in that position, and training minimises the
    negative log-likelihood of the actual move plus L2 regularisation.
    """

    l2: float = 0.01
    max_iter: int = 500

    def __post_init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.optimization_: dict[str, object] | None = None

    def _standardise_fit(self, x: np.ndarray) -> np.ndarray:
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
        self.scale_ = scale
        return (x - self.mean_) / self.scale_

    def _standardise(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (x - self.mean_) / self.scale_

    @staticmethod
    def _groups_from_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return sorted order, group start indices (in sorted order), and inverse order."""
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        return order, starts, inverse

    @staticmethod
    def _group_ids(starts: np.ndarray, n_rows: int) -> np.ndarray:
        counts = np.diff(np.r_[starts, n_rows])
        return np.repeat(np.arange(len(starts)), counts)

    @staticmethod
    def _group_softmax(logits: np.ndarray, starts: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
        max_logits = np.maximum.reduceat(logits, starts)
        exp_logits = np.exp(logits - max_logits[group_ids])
        sums = np.add.reduceat(exp_logits, starts)
        return exp_logits / sums[group_ids]

    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "ConditionalLogit":
        x = self._standardise_fit(np.asarray(x, dtype=float))
        y = np.asarray(y, dtype=float)
        order, starts, _inverse = self._groups_from_keys(np.asarray(groups))
        x_sorted = x[order]
        y_sorted = y[order]
        group_ids = self._group_ids(starts, len(x_sorted))
        n_groups = len(starts)
        positives_per_group = np.add.reduceat(y_sorted, starts)
        if not np.allclose(positives_per_group, 1.0):
            raise ValueError(
                f"ConditionalLogit needs exactly one positive candidate per group; "
                f"got counts in {sorted(set(positives_per_group.tolist()))}"
            )

        def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = x_sorted @ w
            max_logits = np.maximum.reduceat(logits, starts)
            exp_logits = np.exp(logits - max_logits[group_ids])
            sums = np.add.reduceat(exp_logits, starts)
            probs = exp_logits / sums[group_ids]
            logsumexp = np.log(sums) + max_logits
            positive_logits = logits[y_sorted == 1.0]
            nll = np.mean(logsumexp - positive_logits) + 0.5 * self.l2 * float(w @ w)
            grad = (x_sorted.T @ (probs - y_sorted)) / n_groups + self.l2 * w
            return float(nll), grad

        result = minimize(
            objective,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.coef_ = result.x
        self.optimization_ = {
            "success": bool(result.success),
            "message": str(result.message),
            "nit": int(getattr(result, "nit", -1)),
            "fun": float(result.fun),
        }
        return self

    def predict_proba(self, x: np.ndarray, groups: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        x = self._standardise(np.asarray(x, dtype=float))
        order, starts, inverse = self._groups_from_keys(np.asarray(groups))
        logits = x[order] @ self.coef_
        group_ids = self._group_ids(starts, len(logits))
        probs_sorted = self._group_softmax(logits, starts, group_ids)
        return probs_sorted[inverse]
