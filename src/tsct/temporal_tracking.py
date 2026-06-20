"""
temporal_tracking.py
~~~~~~~~~~~~~~~~~~~~
Betti number trajectory computation and dynamic feature extraction.

Follows §5.6.2, §5.6.3, and Algorithm §6.1 (Steps 2.4–2.5).

The key output is a feature vector per epoch:
  [β₀, β₁, β₂, χ]  — static topological features
  [Δβ₁, Var(β₁), trend(β₁)]  — dynamic trajectory features
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import linregress

from tsct.simplicial_complex import SimplicialComplex
from tsct.sheaf import (
    EEGRiemannSheaf,
    assemble_sheaf,
    compute_coherence_matrix,
)
from tsct.cohomology import compute_cohomology, compute_euler_characteristic
from tsct.features import extract_feature_matrix, normalize_feature_matrix


# Type alias
BettiTuple = Tuple[int, int, int]


# ─────────────────────────────────────────────────────────────────────────────
# Per-epoch processing
# ─────────────────────────────────────────────────────────────────────────────

def process_epoch(
    epoch: np.ndarray,
    fs: float,
    complex: SimplicialComplex,
    coherence_method: str = "msc",
    svd_tol: float = 1e-10,
    epoch_index: int = 0,
    timestamp: float = 0.0,
    label: Optional[str] = None,
    norm_stats: Optional[Tuple] = None,
) -> Tuple[BettiTuple, EEGRiemannSheaf]:
    """
    Run the full per-epoch TSCT pipeline and return (β₀, β₁, β₂) and the sheaf.

    Parameters
    ----------
    epoch : ndarray, shape (C, T)
    fs : float
    complex : SimplicialComplex
    coherence_method : str
    svd_tol : float
    epoch_index, timestamp, label : metadata
    norm_stats : (mu, sigma) for feature normalisation; recomputed if None

    Returns
    -------
    betti : (β₀, β₁, β₂)
    sheaf : assembled EEGRiemannSheaf
    """
    # Feature extraction
    F_raw = extract_feature_matrix(epoch, fs)           # (C, 5)
    F_norm = normalize_feature_matrix(F_raw)             # (C, 5)

    # Coherence matrix
    coh_matrix = compute_coherence_matrix(epoch, fs, method=coherence_method)

    # Sheaf assembly
    sheaf = assemble_sheaf(
        complex=complex,
        feature_matrix=F_norm,
        coherence_matrix=coh_matrix,
        epoch_index=epoch_index,
        timestamp=timestamp,
        label=label,
    )

    # Cohomology
    betti = compute_cohomology(sheaf, tol=svd_tol)
    return betti, sheaf


# ─────────────────────────────────────────────────────────────────────────────
# Betti trajectory computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_betti_trajectory(
    epochs: np.ndarray,
    fs: float,
    complex: SimplicialComplex,
    coherence_method: str = "msc",
    svd_tol: float = 1e-10,
    timestamps: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
    verbose: bool = False,
) -> List[BettiTuple]:
    """
    Compute the Betti number trajectory β(t) = [β₀(t), β₁(t), β₂(t)] for
    a sequence of epochs.

    Parameters
    ----------
    epochs : ndarray, shape (N, C, T)
    fs : float
    complex : SimplicialComplex
    coherence_method : str
    svd_tol : float
    timestamps : ndarray, shape (N,) or None
    labels : list of str or None
    verbose : bool — print progress

    Returns
    -------
    List of (β₀, β₁, β₂) tuples, length N
    """
    N = epochs.shape[0]
    trajectory: List[BettiTuple] = []

    for i in range(N):
        if verbose and i % 100 == 0:
            print(f"  Epoch {i}/{N}", flush=True)

        ts = float(timestamps[i]) if timestamps is not None else float(i)
        lbl = labels[i] if labels is not None else None

        try:
            betti, _ = process_epoch(
                epoch=epochs[i],
                fs=fs,
                complex=complex,
                coherence_method=coherence_method,
                svd_tol=svd_tol,
                epoch_index=i,
                timestamp=ts,
                label=lbl,
            )
        except Exception:
            betti = (0, 0, 0)  # Gracefully handle degenerate epochs

        trajectory.append(betti)

    return trajectory


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction from Betti trajectory
# ─────────────────────────────────────────────────────────────────────────────

def extract_static_features(betti: BettiTuple) -> np.ndarray:
    """
    Extract static topological features from a single Betti tuple.

    Returns [β₀, β₁, β₂, χ] — shape (4,)
    """
    b0, b1, b2 = betti
    chi = compute_euler_characteristic(b0, b1, b2)
    return np.array([b0, b1, b2, chi], dtype=float)


def extract_dynamic_features(
    trajectory: List[BettiTuple],
    idx: int,
    delta_lag: int = 1,
    variance_window: int = 10,
    trend_window: int = 10,
) -> np.ndarray:
    """
    Extract dynamic trajectory features around epoch `idx`.

    Features:
      Δβ₁  = β₁[idx] − β₁[idx − delta_lag]   (rate of change)
      Var   = variance of β₁ over last `variance_window` epochs
      trend = slope of linear regression of β₁ over last `trend_window` epochs

    Returns ndarray, shape (3,)
    """
    b1_current = float(trajectory[idx][1])

    # Δβ₁
    if idx >= delta_lag:
        delta_b1 = b1_current - float(trajectory[idx - delta_lag][1])
    else:
        delta_b1 = 0.0

    # Rolling variance
    start_v = max(0, idx - variance_window + 1)
    window_b1 = [float(trajectory[k][1]) for k in range(start_v, idx + 1)]
    var_b1 = float(np.var(window_b1)) if len(window_b1) > 1 else 0.0

    # Linear trend
    start_t = max(0, idx - trend_window + 1)
    window_trend = [float(trajectory[k][1]) for k in range(start_t, idx + 1)]
    if len(window_trend) >= 2:
        slope, *_ = linregress(range(len(window_trend)), window_trend)
        trend = float(slope)
    else:
        trend = 0.0

    return np.array([delta_b1, var_b1, trend], dtype=float)


def build_feature_matrix(
    trajectory: List[BettiTuple],
    delta_lag: int = 1,
    variance_window: int = 10,
    trend_window: int = 10,
) -> np.ndarray:
    """
    Construct the full feature matrix (N, 7) from a Betti trajectory.

    Columns: [β₀, β₁, β₂, χ, Δβ₁, Var(β₁), trend(β₁)]

    Parameters
    ----------
    trajectory : list of (β₀, β₁, β₂), length N
    delta_lag, variance_window, trend_window : dynamic feature parameters

    Returns
    -------
    ndarray, shape (N, 7)
    """
    N = len(trajectory)
    X = np.zeros((N, 7), dtype=float)

    for i in range(N):
        static = extract_static_features(trajectory[i])        # (4,)
        dynamic = extract_dynamic_features(
            trajectory, i, delta_lag, variance_window, trend_window
        )                                                       # (3,)
        X[i] = np.concatenate([static, dynamic])

    return X
