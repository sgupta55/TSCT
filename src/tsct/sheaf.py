"""
sheaf.py
~~~~~~~~
Cellular sheaf construction for TSCT.

Implements:
  - EEGRiemannSheaf dataclass (§5.5.4)
  - Inter-channel coherence computation: MSC / PLV / Pearson (§7.1, Function 2)
  - Sheaf assembly from feature matrix + coherence matrix (§7.1, Function 3)
  - Bonn virtual-channel creation via frequency-band decomposition (§8.4)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as spsig

from tsct.simplicial_complex import SimplicialComplex
from tsct.preprocessing import bandpass_filter_single


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EEGRiemannSheaf:
    """
    Cellular sheaf 𝒮 = (𝒳, {F_v}, {G_e}, {ρ_{v→e}}) on a simplicial complex.

    Attributes
    ----------
    complex : SimplicialComplex
    vertex_stalks : dict {vertex_id: feature_vector (R^d)}
    edge_stalks   : dict {edge_id: scalar_or_vector}
    restriction_maps : dict {(vertex_id, edge_id): linear_map ndarray}
    coherence_matrix : ndarray (C, C) — underlying coherence values
    epoch_index : int — index in the epoch sequence
    timestamp   : float — recording time of this epoch (seconds)
    label       : optional ground-truth label for evaluation
    """
    complex: SimplicialComplex
    vertex_stalks: Dict[int, np.ndarray]
    edge_stalks: Dict[int, np.ndarray]
    restriction_maps: Dict[Tuple[int, int], np.ndarray]
    coherence_matrix: Optional[np.ndarray] = None
    epoch_index: int = 0
    timestamp: float = 0.0
    label: Optional[str] = None

    @property
    def stalk_dim(self) -> int:
        """Dimension of vertex stalks (number of features per electrode)."""
        if not self.vertex_stalks:
            return 0
        return int(next(iter(self.vertex_stalks.values())).shape[0])

    @property
    def edge_stalk_dim(self) -> int:
        if not self.edge_stalks:
            return 1
        return int(next(iter(self.edge_stalks.values())).shape[0])


# ---------------------------------------------------------------------------
# Coherence computation
# ---------------------------------------------------------------------------

def compute_coherence(
    signal_u: np.ndarray,
    signal_v: np.ndarray,
    fs: float,
    method: str = "msc",
    freq_band: Tuple[float, float] = (0.5, 70.0),
    nperseg: Optional[int] = None,
) -> float:
    """
    Compute a scalar inter-channel coherence measure in [0, 1].

    Methods
    -------
    msc  : Magnitude-Squared Coherence (Welch, frequency-averaged) [default]
    plv  : Phase-Locking Value (Hilbert transform)
    corr : Pearson correlation coefficient (absolute value)

    Parameters
    ----------
    signal_u, signal_v : ndarray, shape (T,)
    fs : float
    method : str
    freq_band : (f_low, f_high) used for frequency-domain averaging (msc only)
    nperseg : Welch segment length; if None uses min(256, T//4)

    Returns
    -------
    float in [0, 1]
    """
    T = len(signal_u)
    if T < 4:
        return 0.0

    if method == "msc":
        _nperseg = nperseg if nperseg is not None else min(256, T // 4)
        _nperseg = max(_nperseg, 4)
        freqs, coh = spsig.coherence(
            signal_u, signal_v,
            fs=fs,
            window="hamming",
            nperseg=_nperseg,
            noverlap=_nperseg // 2,
        )
        mask = (freqs >= freq_band[0]) & (freqs <= freq_band[1])
        return float(np.mean(coh[mask])) if np.any(mask) else 0.0

    elif method == "plv":
        analytic_u = spsig.hilbert(signal_u)
        analytic_v = spsig.hilbert(signal_v)
        phase_diff = np.angle(analytic_u) - np.angle(analytic_v)
        return float(np.abs(np.mean(np.exp(1j * phase_diff))))

    elif method == "corr":
        if signal_u.std() < 1e-12 or signal_v.std() < 1e-12:
            return 0.0
        return float(abs(np.corrcoef(signal_u, signal_v)[0, 1]))

    else:
        raise ValueError(f"Unknown coherence method: {method!r}. Choose msc | plv | corr.")


def compute_coherence_matrix(
    epoch: np.ndarray,
    fs: float,
    method: str = "msc",
    freq_band: Tuple[float, float] = (0.5, 70.0),
) -> np.ndarray:
    """
    Compute the full (C, C) symmetric coherence matrix for one epoch.

    Parameters
    ----------
    epoch : ndarray, shape (C, T)
    fs : float
    method : str
    freq_band : (f_low, f_high)

    Returns
    -------
    ndarray, shape (C, C), values in [0, 1]
    """
    C = epoch.shape[0]
    coh = np.eye(C, dtype=float)
    for i in range(C):
        for j in range(i + 1, C):
            c = compute_coherence(epoch[i], epoch[j], fs, method=method, freq_band=freq_band)
            coh[i, j] = c
            coh[j, i] = c
    return coh


# ---------------------------------------------------------------------------
# Sheaf assembly
# ---------------------------------------------------------------------------

def assemble_sheaf(
    complex: SimplicialComplex,
    feature_matrix: np.ndarray,
    coherence_matrix: np.ndarray,
    epoch_index: int = 0,
    timestamp: float = 0.0,
    label: Optional[str] = None,
) -> EEGRiemannSheaf:
    """
    Assemble a cellular sheaf from the simplicial complex, feature matrix,
    and coherence matrix.

    Restriction maps (§5.5.3, Option 1):
        ρ_{v→e}(x) = Coh(u, v) · x  [as a (1 × d) linear map]
    Edge stalks are 1-dimensional (scalar): G_e = ℝ.

    Parameters
    ----------
    complex : SimplicialComplex
    feature_matrix : ndarray, shape (C, d) — normalised band-power features
    coherence_matrix : ndarray, shape (C, C)
    epoch_index : int
    timestamp : float
    label : str or None

    Returns
    -------
    EEGRiemannSheaf
    """
    d = feature_matrix.shape[1]  # stalk dimension (5 for band powers)

    # Vertex stalks
    vertex_stalks: Dict[int, np.ndarray] = {
        v: feature_matrix[v].astype(float)
        for v in complex.vertices
    }

    # Edge stalks + restriction maps
    edge_stalks: Dict[int, np.ndarray] = {}
    restriction_maps: Dict[Tuple[int, int], np.ndarray] = {}

    for e_idx, (u, v) in enumerate(complex.edges):
        coh_uv = float(coherence_matrix[u, v])
        edge_stalks[e_idx] = np.array([coh_uv])

        # ρ_{u→e}: F_u → G_e via coherence-scaled L1 projection
        # Shape: (edge_dim=1, stalk_dim=d)
        rho_u = coh_uv * np.ones((1, d), dtype=float)
        rho_v = coh_uv * np.ones((1, d), dtype=float)
        restriction_maps[(u, e_idx)] = rho_u
        restriction_maps[(v, e_idx)] = rho_v

    return EEGRiemannSheaf(
        complex=complex,
        vertex_stalks=vertex_stalks,
        edge_stalks=edge_stalks,
        restriction_maps=restriction_maps,
        coherence_matrix=coherence_matrix,
        epoch_index=epoch_index,
        timestamp=timestamp,
        label=label,
    )


# ---------------------------------------------------------------------------
# Bonn / single-channel: frequency-band virtual channeling (§8.4)
# ---------------------------------------------------------------------------

DEFAULT_BONN_BANDS = [
    ("delta", 0.5,  4.0),
    ("theta", 4.0,  8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),  # Bonn Nyquist is 86.8 Hz; cap at 45 to be safe
]


def create_virtual_channels_bonn(
    signal: np.ndarray,
    fs: float,
    bands: Optional[List[Tuple[str, float, float]]] = None,
) -> np.ndarray:
    """
    Create virtual multi-channel data from a single EEG signal by
    frequency-band decomposition (§8.4, Strategy 2).

    Parameters
    ----------
    signal : ndarray, shape (T,) — single channel
    fs : float
    bands : list of (name, f_low, f_high)

    Returns
    -------
    ndarray, shape (n_bands, T) — one virtual channel per band
    """
    if bands is None:
        bands = DEFAULT_BONN_BANDS
    virtual = np.stack(
        [bandpass_filter_single(signal, fs, f_low, f_high)
         for (_, f_low, f_high) in bands],
        axis=0,
    )
    return virtual
