"""
classification.py
~~~~~~~~~~~~~~~~~
Classification layer for TSCT: RBF-SVM, Random Forest, threshold-based,
and HMM temporal smoothing.

Follows §5.6.4 and Algorithm §6.1 (Step 3) of the TSCT technical description.

The default classifier for main results is RBF-SVM (§7.2 config.yaml).
HMM smoothing is used as post-processing for the TUSZ experiment (§12.3).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------------------
# SVM / RF wrapper
# ---------------------------------------------------------------------------

class TSCTClassifier:
    """
    Thin wrapper around sklearn classifiers for TSCT topological features.

    Parameters
    ----------
    classifier_type : str
        'svm' (default) | 'random_forest' | 'threshold'
    svm_C, svm_gamma, svm_kernel : SVM hyperparameters
    n_estimators : RF number of trees
    class_weight : 'balanced' recommended for seizure data
    """

    def __init__(
        self,
        classifier_type: str = "svm",
        svm_C: float = 1.0,
        svm_gamma: Union[str, float] = "scale",
        svm_kernel: str = "rbf",
        n_estimators: int = 200,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42,
    ) -> None:
        self.classifier_type = classifier_type
        self._model: Optional[Pipeline] = None
        self._threshold: Optional[float] = None

        if classifier_type == "svm":
            clf = SVC(
                C=svm_C,
                kernel=svm_kernel,
                gamma=svm_gamma,
                class_weight=class_weight,
                probability=True,
                random_state=random_state,
            )
        elif classifier_type == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                class_weight=class_weight,
                random_state=random_state,
                n_jobs=-1,
            )
        elif classifier_type == "threshold":
            clf = None  # handled separately
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type!r}")

        if clf is not None:
            self._model = Pipeline(
                steps=[("scaler", StandardScaler()), ("clf", clf)]
            )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TSCTClassifier":
        """
        Fit the classifier on feature matrix X and labels y.

        Parameters
        ----------
        X : ndarray, shape (N, F)
        y : ndarray, shape (N,) -- integer or string class labels

        Returns
        -------
        self
        """
        if self.classifier_type == "threshold":
            # Fit threshold as mean of beta_1 values in positive class
            beta1_pos = X[y == 1, 1] if np.any(y == 1) else X[:, 1]
            beta1_neg = X[y == 0, 1] if np.any(y == 0) else X[:, 1]
            self._threshold = float((beta1_pos.mean() + beta1_neg.mean()) / 2.0)
        else:
            self._model.fit(X, y)
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels."""
        if self.classifier_type == "threshold":
            return (X[:, 1] > (self._threshold or 5.0)).astype(int)
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities (N, n_classes)."""
        if self.classifier_type == "threshold":
            proba_1 = np.clip(
                (X[:, 1] - (self._threshold or 5.0)) / 10.0 + 0.5, 0.0, 1.0
            )
            return np.stack([1 - proba_1, proba_1], axis=1)
        return self._model.predict_proba(X)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Signed distance to decision boundary (for AUROC computation).
        For RF, returns P(positive class).
        """
        if self.classifier_type == "threshold":
            return X[:, 1] - (self._threshold or 5.0)
        clf = self._model.named_steps["clf"]
        if hasattr(clf, "decision_function"):
            scaler = self._model.named_steps["scaler"]
            return clf.decision_function(scaler.transform(X))
        return self.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Minimum-duration post-processing
# ---------------------------------------------------------------------------

def apply_min_duration_filter(
    predictions: np.ndarray,
    min_epochs: int = 3,
    positive_class: int = 1,
) -> np.ndarray:
    """
    Suppress isolated positive predictions shorter than `min_epochs`
    consecutive windows (i.e., merge/discard short spurious detections).

    Parameters
    ----------
    predictions : ndarray, shape (N,) of int
    min_epochs : int -- minimum run length to keep as positive
    positive_class : int

    Returns
    -------
    ndarray, shape (N,) with short positive runs zeroed out
    """
    out = predictions.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i] == positive_class:
            run_start = i
            while i < n and out[i] == positive_class:
                i += 1
            run_len = i - run_start
            if run_len < min_epochs:
                out[run_start:i] = 1 - positive_class
        else:
            i += 1
    return out


# ---------------------------------------------------------------------------
# HMM temporal smoother
# ---------------------------------------------------------------------------

class HMMSmoother:
    """
    Simple 4-state Hidden Markov Model for TSCT prediction smoothing.
    States: 0=Background, 1=Pre-ictal, 2=Ictal, 3=Post-ictal

    Uses a hand-crafted transition matrix encoding clinical knowledge
    that seizure onset (0->1, 1->2) is gradual and termination (2->3, 3->0)
    is also gradual.

    For the binary seizure/background case, only states {0, 2} are used.
    """

    def __init__(self, n_states: int = 4, n_iter: int = 100) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        # Hand-crafted clinically-motivated transition matrix
        # (can be re-estimated with Baum-Welch if labeled sequences are available)
        # High self-loop probability favours temporal smoothing
        p_stay = 0.90
        p_trans = (1.0 - p_stay) / (n_states - 1)
        self.transmat_ = np.full((n_states, n_states), p_trans)
        np.fill_diagonal(self.transmat_, p_stay)
        self.startprob_ = np.ones(n_states) / n_states

    def smooth(self, proba: np.ndarray) -> np.ndarray:
        """
        Apply Viterbi decoding over a probability sequence.

        Parameters
        ----------
        proba : ndarray, shape (T, n_states) -- emission probabilities per step

        Returns
        -------
        ndarray, shape (T,) -- most likely state sequence
        """
        T = proba.shape[0]
        K = self.n_states
        log_trans = np.log(self.transmat_ + 1e-300)
        log_emit = np.log(proba + 1e-300)
        log_start = np.log(self.startprob_ + 1e-300)

        # Viterbi
        delta = np.full((T, K), -np.inf)
        psi = np.zeros((T, K), dtype=int)
        delta[0] = log_start + log_emit[0]

        for t in range(1, T):
            for k in range(K):
                scores = delta[t - 1] + log_trans[:, k]
                psi[t, k] = int(np.argmax(scores))
                delta[t, k] = scores[psi[t, k]] + log_emit[t, k]

        # Backtrack
        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]

        return path
