"""Temperature scaling (Guo et al., 2017) as a drop-in scikit-learn classifier wrapper.

A linear classifier trained with strong L2 regularisation and class weighting produces small logits, so its
softmax probabilities can be *under*-confident (the first selected model said "51 % sure" on average while
it was right 64 % of the time; see results/calibration.json for the deployed one). Temperature scaling
divides all logits by one scalar T fitted on held-out predictions:

    p(y = k | x) = softmax(z(x) / T)_k

Because every logit is divided by the same T, the arg-max - and therefore every prediction, the accuracy and
the Macro-F1 - is unchanged; only the confidence shown to the seller becomes meaningful. T is fitted on
out-of-fold scores of the training data (internal stratified K-fold), never on the test set.

The wrapper exposes ``coef_`` / ``intercept_`` already divided by T, so the deployed model is still an
exactly-explainable linear softmax model: predict_proba(X) = softmax(X @ coef_.T + intercept_).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """The T > 0 that minimises the negative log-likelihood of softmax(logits / T) (1-D search on log T)."""
    rows = np.arange(len(y_idx))

    def nll(log_t: float) -> float:
        return float(-log_softmax(logits / np.exp(log_t), axis=1)[rows, y_idx].mean())

    res = minimize_scalar(nll, bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(res.x))


class TemperatureScaledClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a classifier with ``decision_function``; probabilities = softmax(scores / T)."""

    def __init__(self, estimator=None, cv: int = 5, random_state: int = 42):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)
        oof = np.zeros((X.shape[0], len(self.classes_)))
        folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        for tr, va in folds.split(np.zeros(len(y)), y):
            est = clone(self.estimator).fit(X[tr], y[tr])
            oof[va] = est.decision_function(X[va])
        self.temperature_ = fit_temperature(oof, y_idx)
        self.oof_nll_before_ = float(-log_softmax(oof, axis=1)[np.arange(len(y)), y_idx].mean())
        self.oof_nll_after_ = float(-log_softmax(oof / self.temperature_, axis=1)[np.arange(len(y)), y_idx].mean())
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    # the scaled linear model --------------------------------------------------------------
    @property
    def coef_(self) -> np.ndarray:
        return self.estimator_.coef_ / self.temperature_

    @property
    def intercept_(self) -> np.ndarray:
        return self.estimator_.intercept_ / self.temperature_

    def decision_function(self, X) -> np.ndarray:
        return self.estimator_.decision_function(X) / self.temperature_

    def predict_proba(self, X) -> np.ndarray:
        return softmax(self.decision_function(X), axis=1)

    def predict_proba_uncalibrated(self, X) -> np.ndarray:
        """Probabilities of the wrapped model before temperature scaling (for the calibration report)."""
        return softmax(self.estimator_.decision_function(X), axis=1)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.decision_function(X).argmax(axis=1)]
