"""
utils.py
~~~~~~~~
Utility functions: electrode positions, file I/O, visualisation helpers,
and the top-level TSCTPipeline convenience class.

Electrode position data follows §8.1 of the technical description
(MNI-space approximation for CHB-MIT 23-channel bipolar montage).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standard electrode position dictionaries
# ---------------------------------------------------------------------------

#: CHB-MIT 23-channel bipolar montage positions (unit sphere, MNI approximation)
#: Coordinates represent the centroid of each bipolar pair on the scalp.
CHB_MIT_POSITIONS: Dict[str, np.ndarray] = {
    "Fp1-F7": np.array([-0.57,  0.67,  0.47]),
    "Fp1-F3": np.array([-0.43,  0.70,  0.56]),
    "F3-C3":  np.array([-0.33,  0.48,  0.81]),
    "C3-P3":  np.array([-0.33,  0.00,  0.94]),
    "P3-O1":  np.array([-0.33, -0.57,  0.75]),
    "Fp2-F4": np.array([ 0.43,  0.70,  0.56]),
    "F4-C4":  np.array([ 0.33,  0.48,  0.81]),
    "C4-P4":  np.array([ 0.33,  0.00,  0.94]),
    "P4-O2":  np.array([ 0.33, -0.57,  0.75]),
    "Fp2-F8": np.array([ 0.57,  0.67,  0.47]),
    "F8-T8":  np.array([ 0.72,  0.41,  0.56]),
    "T8-P8":  np.array([ 0.72, -0.41,  0.56]),
    "P8-O2":  np.array([ 0.57, -0.67,  0.47]),
    "F7-T7":  np.array([-0.72,  0.41,  0.56]),
    "T7-P7":  np.array([-0.72, -0.41,  0.56]),
    "P7-O1":  np.array([-0.57, -0.67,  0.47]),
    "Fz-Cz":  np.array([ 0.00,  0.33,  0.94]),
    "Cz-Pz":  np.array([ 0.00, -0.00,  1.00]),
    "Pz-O2":  np.array([ 0.17, -0.67,  0.72]),
    "T7-T5":  np.array([-0.72, -0.20,  0.66]),
    "T5-O1":  np.array([-0.57, -0.62,  0.54]),
    "P3-P4":  np.array([ 0.00,  0.00,  0.94]),  # backup channel
    "C3-C4":  np.array([ 0.00,  0.48,  0.88]),  # backup channel
}

#: Sleep-EDF 2-channel positions
SLEEP_EDF_POSITIONS: Dict[str, np.ndarray] = {
    "Fpz-Cz": np.array([ 0.00,  0.60,  0.80]),
    "Pz-Oz":  np.array([ 0.00, -0.60,  0.80]),
}

#: Bonn virtual channel pseudo-positions (equally spaced on a circle)
BONN_VIRTUAL_POSITIONS: Dict[str, np.ndarray] = {
    f"band_{i}": np.array([np.cos(2 * np.pi * i / 5), np.sin(2 * np.pi * i / 5), 0.0])
    for i in range(5)
}


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_results(results: Dict[str, Any], output_path: str) -> None:
    """Save results dict to a YAML file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(results, f, default_flow_style=False, allow_unicode=True)
    logger.info("Results saved to %s", path)


def load_bonn_txt(filepath: str) -> np.ndarray:
    """
    Load a Bonn EEG .txt segment file.

    Returns ndarray, shape (4097,) in raw amplitude units.
    """
    return np.loadtxt(filepath, dtype=float)


# ---------------------------------------------------------------------------
# Synthetic EEG generator (for testing / CI without real data)
# ---------------------------------------------------------------------------

def make_synthetic_eeg(
    n_channels: int = 23,
    duration_sec: float = 120.0,
    fs: float = 256.0,
    seizure_start: float = 40.0,
    seizure_end: float = 70.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Generate synthetic multi-channel EEG with a simulated seizure.

    The ictal period is modelled as broadband desynchronisation (coherence drop)
    followed by a synchronised burst, mimicking the beta_1 rise that TSCT detects.

    Parameters
    ----------
    n_channels : int
    duration_sec : float
    fs : float
    seizure_start, seizure_end : float — seizure onset/offset in seconds
    seed : int

    Returns
    -------
    data : ndarray, shape (C, T) in microvolts
    labels : ndarray, shape (T,) — 1 during seizure, 0 otherwise
    fs : float
    """
    rng = np.random.default_rng(seed)
    T = int(duration_sec * fs)
    t = np.arange(T) / fs

    # Background: band-limited noise
    data = rng.standard_normal((n_channels, T)) * 20.0
    # Add alpha oscillation (8-12 Hz)
    alpha = 10.0 * np.sin(2 * np.pi * 10.0 * t)
    for c in range(n_channels):
        phase_shift = rng.uniform(0, 2 * np.pi)
        data[c] += alpha * np.cos(phase_shift)

    # Seizure: broadband increase + reduce inter-channel phase locking
    iz = (t >= seizure_start) & (t <= seizure_end)
    data[:, iz] += rng.standard_normal((n_channels, iz.sum())) * 40.0
    # Add theta burst across all channels during seizure
    theta_burst = 30.0 * np.sin(2 * np.pi * 6.0 * t[iz])
    for c in range(n_channels):
        phase = rng.uniform(0.0, np.pi)  # random phases → desynchrony
        data[c, iz] += theta_burst * np.cos(phase)

    labels = (iz).astype(int)
    return data, labels, fs


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

def plot_betti_trajectory(
    betti_trajectory: List[Tuple[int, int, int]],
    timestamps: Optional[np.ndarray] = None,
    seizure_times: Optional[List[Tuple[float, float]]] = None,
    title: str = "TSCT Betti Number Trajectory",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot β₀(t), β₁(t), β₂(t) over time with optional seizure shading.

    Parameters
    ----------
    betti_trajectory : list of (β₀, β₁, β₂)
    timestamps : ndarray in seconds or None (uses epoch indices)
    seizure_times : list of (onset_sec, offset_sec) for shading
    title : str
    save_path : str or None — if given, saves figure to disk
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    arr = np.array(betti_trajectory)  # (N, 3)
    t = np.arange(len(arr)) if timestamps is None else np.asarray(timestamps)

    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    labels_betti = ["β₀ (components)", "β₁ (obstructions)", "β₂ (higher-order)"]

    for k, (ax, color, label) in enumerate(zip(axes, colors, labels_betti)):
        ax.plot(t, arr[:, k], color=color, lw=1.2)
        ax.set_ylabel(label, fontsize=10)
        ax.grid(True, alpha=0.3)
        if seizure_times:
            for onset, offset in seizure_times:
                ax.axvspan(onset, offset, alpha=0.2, color="red", label="Seizure")

    axes[-1].set_xlabel("Time (s)" if timestamps is not None else "Epoch index")
    axes[0].set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
