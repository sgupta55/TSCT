"""
preprocessing.py
~~~~~~~~~~~~~~~~
EEG preprocessing: notch filtering, bandpass filtering, artifact rejection,
and epoch segmentation.

All functions operate on NumPy arrays with shape (C, T) — channels × time-samples.
Design follows §5.3 and §6.1 (Step 1) of the TSCT technical description.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as spsig
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Filtering
# ─────────────────────────────────────────────────────────────────────────────

def notch_filter(
    data: np.ndarray,
    fs: float,
    f0: float = 50.0,
    Q: float = 30.0,
) -> np.ndarray:
    """
    Apply an IIR notch filter to remove power-line interference.

    Parameters
    ----------
    data : ndarray, shape (C, T)
        Multi-channel EEG in microvolts.
    fs : float
        Sampling frequency in Hz.
    f0 : float
        Notch frequency in Hz (50 Hz for EU/Asia, 60 Hz for North America).
    Q : float
        Quality factor controlling notch bandwidth.

    Returns
    -------
    ndarray, shape (C, T)
        Notch-filtered signal.
    """
    b, a = spsig.iirnotch(f0, Q, fs=fs)
    return spsig.filtfilt(b, a, data, axis=-1)


def bandpass_filter(
    data: np.ndarray,
    fs: float,
    low: float = 0.5,
    high: float = 70.0,
    order: int = 4,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth bandpass filter.

    Parameters
    ----------
    data : ndarray, shape (C, T)
    fs : float
        Sampling frequency in Hz.
    low : float
        Low cutoff frequency in Hz.
    high : float
        High cutoff frequency in Hz.
    order : int
        Filter order (4th order recommended for EEG).

    Returns
    -------
    ndarray, shape (C, T)
    """
    nyq = fs / 2.0
    b, a = spsig.butter(order, [low / nyq, high / nyq], btype="band")
    return spsig.filtfilt(b, a, data, axis=-1)


def bandpass_filter_single(
    x: np.ndarray,
    fs: float,
    low: float,
    high: float,
    order: int = 4,
) -> np.ndarray:
    """
    Bandpass filter a single 1-D signal (used for Bonn virtual-channel creation).
    """
    nyq = fs / 2.0
    # Clamp high to just below Nyquist
    high = min(high, nyq * 0.99)
    b, a = spsig.butter(order, [low / nyq, high / nyq], btype="band")
    return spsig.filtfilt(b, a, x)


# ─────────────────────────────────────────────────────────────────────────────
# Artifact rejection
# ─────────────────────────────────────────────────────────────────────────────

def reject_amplitude_artifacts(
    data: np.ndarray,
    threshold_uv: float = 500.0,
) -> np.ndarray:
    """
    Zero-out (NaN-mask) samples exceeding the amplitude threshold.

    Segments with any channel amplitude > threshold_uv are flagged.
    Downstream code should handle NaN windows by skipping them.

    Parameters
    ----------
    data : ndarray, shape (C, T)
    threshold_uv : float
        Peak amplitude threshold in µV.

    Returns
    -------
    ndarray, shape (C, T)
        Data with artefactual samples replaced by NaN.
    """
    cleaned = data.astype(float).copy()
    bad_mask = np.any(np.abs(data) > threshold_uv, axis=0)  # (T,)
    cleaned[:, bad_mask] = np.nan
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Epoch segmentation
# ─────────────────────────────────────────────────────────────────────────────

def segment_epochs(
    data: np.ndarray,
    fs: float,
    window_sec: float = 4.0,
    step_sec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment continuous EEG into overlapping fixed-length epochs.

    Parameters
    ----------
    data : ndarray, shape (C, T)
    fs : float
        Sampling frequency in Hz.
    window_sec : float
        Epoch length in seconds.
    step_sec : float
        Hop size between epochs in seconds.

    Returns
    -------
    epochs : ndarray, shape (N, C, L)
        N epochs of length L = window_sec * fs samples.
    timestamps : ndarray, shape (N,)
        Start time (in seconds) of each epoch relative to recording start.
    """
    L = int(round(window_sec * fs))
    step = int(round(step_sec * fs))
    n_ch, T = data.shape

    starts = list(range(0, T - L + 1, step))
    epochs = np.stack([data[:, s : s + L] for s in starts], axis=0)  # (N, C, L)
    timestamps = np.array([s / fs for s in starts])
    return epochs, timestamps


def is_clean_epoch(epoch: np.ndarray, threshold_uv: float = 500.0) -> bool:
    """
    Return True if the epoch contains no NaN values and no amplitude artefacts.
    """
    if np.any(np.isnan(epoch)):
        return False
    if np.any(np.abs(epoch) > threshold_uv):
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Full preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(
    data: np.ndarray,
    fs: float,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
    bp_low: float = 0.5,
    bp_high: float = 70.0,
    bp_order: int = 4,
    artifact_threshold: float = 500.0,
) -> np.ndarray:
    """
    Full preprocessing: notch → bandpass → artifact rejection.

    Parameters
    ----------
    data : ndarray, shape (C, T)
    fs : float

    Returns
    -------
    ndarray, shape (C, T) — cleaned signal (artefact samples set to NaN)
    """
    x = notch_filter(data, fs, f0=notch_freq, Q=notch_q)
    x = bandpass_filter(x, fs, low=bp_low, high=bp_high, order=bp_order)
    x = reject_amplitude_artifacts(x, threshold_uv=artifact_threshold)
    return x
