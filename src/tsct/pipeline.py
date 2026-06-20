"""
pipeline.py
~~~~~~~~~~~
Top-level TSCTPipeline class: end-to-end TSCT inference from raw EEG to
predictions + topological signatures.

Provides a sklearn-compatible interface: fit() and predict().
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from tsct.preprocessing import preprocess, segment_epochs, is_clean_epoch
from tsct.simplicial_complex import build_simplicial_complex, SimplicialComplex
from tsct.temporal_tracking import compute_betti_trajectory, build_feature_matrix
from tsct.classification import TSCTClassifier, apply_min_duration_filter
from tsct.utils import CHB_MIT_POSITIONS, load_config


class TSCTPipeline:
    """
    End-to-end TSCT pipeline.

    Usage
    -----
    pipeline = TSCTPipeline.from_config("config.yaml")
    betti, predictions, features = pipeline.run(eeg_data_C_T)
    """

    def __init__(
        self,
        positions: Dict[str, np.ndarray],
        fs: float = 256.0,
        window_sec: float = 4.0,
        step_sec: float = 1.0,
        notch_freq: float = 50.0,
        bp_low: float = 0.5,
        bp_high: float = 70.0,
        epsilon_scale: float = 1.0,
        coherence_method: str = "msc",
        classifier_type: str = "svm",
        svd_tol: float = 1e-10,
        min_duration_epochs: int = 3,
        delta_lag: int = 1,
        variance_window: int = 10,
        trend_window: int = 10,
    ) -> None:
        self.positions = positions
        self.fs = fs
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.notch_freq = notch_freq
        self.bp_low = bp_low
        self.bp_high = bp_high
        self.epsilon_scale = epsilon_scale
        self.coherence_method = coherence_method
        self.svd_tol = svd_tol
        self.min_duration_epochs = min_duration_epochs
        self.delta_lag = delta_lag
        self.variance_window = variance_window
        self.trend_window = trend_window

        # Build fixed simplicial complex from electrode geometry
        self.complex: SimplicialComplex = build_simplicial_complex(
            positions, epsilon_scale=epsilon_scale
        )

        # Classifier (fitted via .fit())
        self.classifier = TSCTClassifier(classifier_type=classifier_type)
        self._fitted = False

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_path: str,
        positions: Optional[Dict[str, np.ndarray]] = None,
    ) -> "TSCTPipeline":
        """
        Instantiate a pipeline from a YAML config file.

        Parameters
        ----------
        config_path : str — path to config.yaml
        positions   : electrode position dict; defaults to CHB_MIT_POSITIONS
        """
        cfg = load_config(config_path)
        if positions is None:
            positions = CHB_MIT_POSITIONS

        return cls(
            positions=positions,
            fs=cfg["segmentation"]["sampling_rate"],
            window_sec=cfg["segmentation"]["window_length_sec"],
            step_sec=cfg["segmentation"]["step_size_sec"],
            notch_freq=cfg["preprocessing"]["notch_frequency"],
            bp_low=cfg["preprocessing"]["bandpass_low"],
            bp_high=cfg["preprocessing"]["bandpass_high"],
            epsilon_scale=cfg["complex"]["epsilon_scale"],
            coherence_method=cfg["sheaf"]["coherence_method"],
            classifier_type=cfg["classifier"]["type"],
            svd_tol=cfg["cohomology"]["svd_tolerance"],
            min_duration_epochs=cfg["threshold"]["min_duration_epochs"],
            delta_lag=cfg["temporal"]["delta_lag_epochs"],
            variance_window=cfg["temporal"]["variance_window_epochs"],
            trend_window=cfg["temporal"]["trend_window_epochs"],
        )

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def _preprocess_and_epoch(
        self, data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess raw EEG and segment into epochs."""
        cleaned = preprocess(
            data,
            fs=self.fs,
            notch_freq=self.notch_freq,
            bp_low=self.bp_low,
            bp_high=self.bp_high,
        )
        epochs, timestamps = segment_epochs(
            cleaned, self.fs, self.window_sec, self.step_sec
        )
        return epochs, timestamps

    def extract_features(
        self,
        data: np.ndarray,
        labels: Optional[List[str]] = None,
        verbose: bool = False,
    ) -> Tuple[List, np.ndarray, np.ndarray]:
        """
        Preprocess, epoch, compute Betti trajectory, and build feature matrix.

        Parameters
        ----------
        data : ndarray, shape (C, T)
        labels : list of epoch labels or None
        verbose : bool

        Returns
        -------
        betti_trajectory : list of (β₀, β₁, β₂)
        feature_matrix   : ndarray, shape (N, 7)
        timestamps       : ndarray, shape (N,)
        """
        epochs, timestamps = self._preprocess_and_epoch(data)
        betti = compute_betti_trajectory(
            epochs=epochs,
            fs=self.fs,
            complex=self.complex,
            coherence_method=self.coherence_method,
            svd_tol=self.svd_tol,
            timestamps=timestamps,
            labels=labels,
            verbose=verbose,
        )
        X = build_feature_matrix(
            betti,
            delta_lag=self.delta_lag,
            variance_window=self.variance_window,
            trend_window=self.trend_window,
        )
        return betti, X, timestamps

    def fit(
        self,
        data: np.ndarray,
        y: np.ndarray,
        verbose: bool = False,
    ) -> "TSCTPipeline":
        """
        Fit the classifier on labelled EEG data.

        Parameters
        ----------
        data : ndarray, shape (C, T)
        y    : ndarray of epoch-level binary labels, shape (N,)
        verbose : bool

        Returns
        -------
        self
        """
        _, X, _ = self.extract_features(data, verbose=verbose)
        self.classifier.fit(X, y)
        self._fitted = True
        return self

    def predict(
        self,
        data: np.ndarray,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run inference on EEG data.

        Returns
        -------
        predictions : ndarray, shape (N,) — binary labels (0/1)
        scores      : ndarray, shape (N,) — decision scores
        timestamps  : ndarray, shape (N,)
        """
        betti, X, ts = self.extract_features(data, verbose=verbose)
        if self._fitted:
            scores = self.classifier.decision_function(X)
            preds  = self.classifier.predict(X)
        else:
            # Threshold fallback (no calibration)
            preds  = (X[:, 1] > 5.0).astype(int)
            scores = X[:, 1]

        preds = apply_min_duration_filter(preds, self.min_duration_epochs)
        return preds, scores, ts

    def run(
        self,
        data: np.ndarray,
        verbose: bool = False,
    ) -> Tuple[List, np.ndarray, np.ndarray]:
        """
        Full pipeline: return (betti_trajectory, predictions, feature_matrix).
        """
        betti, X, ts = self.extract_features(data, verbose=verbose)
        if self._fitted:
            preds = self.classifier.predict(X)
            preds = apply_min_duration_filter(preds, self.min_duration_epochs)
        else:
            preds = (X[:, 1] > 5.0).astype(int)
        return betti, preds, X
