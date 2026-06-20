"""
features.py
~~~~~~~~~~~
Per-channel spectral feature extraction for TSCT.

Follows §5.4 of the technical description:
  - Welch PSD estimation
  - Band-power integration over δ / θ / α / β / γ
  - Log-transform + z-score normalisation

Output shape: (C, 5) feature matrix — one 5-D band-power vector per channel.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as spsig
from typing import Dict, List, Optional, Tuple

# Standard EEG frequency bands
DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 70.0),
}


def compute_psd_welch(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
    window: str = "hamming",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate power spectral density using Welch's method.

    Parameters
    ----------
    signal : ndarray, shape (T,) — single channel
    fs : float
    nperseg : int — FFT segment length
    noverlap : int or None — if None, defaults to nperseg // 2 (50% overlap)
    window : str — scipy window name

    Returns
    -------
    freqs : ndarray, shape (F,)
    psd   : ndarray, shape (F,)  [V² / Hz]
    """
    if noverlap is None:
        noverlap = nperseg // 2
    nperseg = min(nperseg, len(signal))
    freqs, psd = spsig.welch(
        signal, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap
    )
    return freqs, psd


def integrate_band_power(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_low: float,
    f_high: float,
) -> float:
    """
    Integrate PSD over [f_low, f_high] using the trapezoidal rule.

    Returns
    -------
    float — band power in the same units as psd integrated over Hz
    """
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def extract_band_powers(
    signal: np.ndarray,
    fs: float,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    nperseg: int = 256,
) -> np.ndarray:
    """
    Compute per-band power for a single-channel signal.

    Parameters
    ----------
    signal : ndarray, shape (T,)
    fs : float
    bands : dict mapping band name to (f_low, f_high). Defaults to standard 5 EEG bands.
    nperseg : int

    Returns
    -------
    ndarray, shape (B,) — raw band powers [B = number of bands]
    """
    if bands is None:
        bands = DEFAULT_BANDS
    freqs, psd = compute_psd_welch(signal, fs, nperseg=nperseg)
    return np.array(
        [integrate_band_power(freqs, psd, f_low, f_high)
         for f_low, f_high in bands.values()],
        dtype=float,
    )


def extract_feature_matrix(
    epoch: np.ndarray,
    fs: float,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    nperseg: int = 256,
) -> np.ndarray:
    """
    Extract a (C, B) feature matrix from a multi-channel epoch.

    Parameters
    ----------
    epoch : ndarray, shape (C, T)
    fs : float
    bands : band dict (default: 5 EEG bands)
    nperseg : int

    Returns
    -------
    ndarray, shape (C, B)  — raw band powers per channel
    """
    if bands is None:
        bands = DEFAULT_BANDS
    C = epoch.shape[0]
    B = len(bands)
    F = np.zeros((C, B), dtype=float)
    for c in range(C):
        F[c] = extract_band_powers(epoch[c], fs, bands=bands, nperseg=nperseg)
    return F


def log_normalize(
    features: np.ndarray,
    eps: float = 1e-10,
    stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Apply log-transform followed by z-score normalisation.

    Parameters
    ----------
    features : ndarray, shape (C, B) or (N, C, B)
    eps : float — added before log to prevent log(0)
    stats : (mu, sigma) pre-computed from baseline data. If None, computed from `features`.

    Returns
    -------
    normed  : ndarray, same shape as features
    (mu, sigma) : normalisation statistics (reusable for test-time)
    """
    log_f = np.log(features + eps)
    if stats is None:
        mu = log_f.mean(axis=0, keepdims=True) if log_f.ndim == 3 else log_f.mean()
        sigma = log_f.std(axis=0, keepdims=True) + eps if log_f.ndim == 3 else log_f.std() + eps
        if log_f.ndim == 2:
            mu = log_f.mean()
            sigma = log_f.std() + eps
    else:
        mu, sigma = stats
    normed = (log_f - mu) / sigma
    return normed, (mu, sigma)


def normalize_feature_matrix(
    F: np.ndarray,
    eps: float = 1e-10,
    mu: Optional[np.ndarray] = None,
    sigma: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Log + z-score normalize a (C, B) feature matrix per-element.
    Convenience wrapper around log_normalize for single-epoch use.
    """
    F_log = np.log(np.clip(F, eps, None))
    if mu is None:
        mu = F_log.mean()
    if sigma is None:
        sigma = F_log.std() + eps
    return (F_log - mu) / sigma
