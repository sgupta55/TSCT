"""
cohomology.py
~~~~~~~~~~~~~
Sheaf cohomology computation: coboundary matrices δ¹, δ², SVD-based rank
calculation, and Betti number extraction.

Follows §5.6.1 and §7.1 (Function 4) of the TSCT technical description.

    β₀ = dim H⁰(𝒮)  — global consistent sections
    β₁ = dim H¹(𝒮)  — obstructions to patching (key seizure indicator)
    β₂ = dim H²(𝒮)  — higher-order inconsistencies

All computations use SVD over ℝ (not Smith Normal Form over ℤ) for speed;
the real-valued stalks justify this choice (§5.6.1).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from tsct.sheaf import EEGRiemannSheaf


# ─────────────────────────────────────────────────────────────────────────────
# Matrix builders
# ─────────────────────────────────────────────────────────────────────────────

def build_delta1(sheaf: EEGRiemannSheaf) -> np.ndarray:
    """
    Construct the coboundary matrix δ¹: C⁰(𝒳, 𝒮) → C¹(𝒳, 𝒮).

    Shape: (n_edges × edge_dim, n_vertices × stalk_dim)

    Entry rule for edge e = (u, v):
        row block for e, col block for u : +ρ_{u→e}
        row block for e, col block for v : −ρ_{v→e}
        elsewhere                         :  0

    Parameters
    ----------
    sheaf : EEGRiemannSheaf

    Returns
    -------
    ndarray, shape (n_edges * edge_dim, n_vertices * stalk_dim)
    """
    d = sheaf.stalk_dim       # vertex stalk dimension (e.g. 5)
    e_dim = sheaf.edge_stalk_dim  # edge stalk dimension (e.g. 1)
    n_V = sheaf.complex.n_vertices
    n_E = sheaf.complex.n_edges

    delta1 = np.zeros((n_E * e_dim, n_V * d), dtype=float)

    for e_idx, (u, v) in enumerate(sheaf.complex.edges):
        rho_u = sheaf.restriction_maps.get((u, e_idx), np.zeros((e_dim, d)))
        rho_v = sheaf.restriction_maps.get((v, e_idx), np.zeros((e_dim, d)))

        row_start = e_idx * e_dim
        row_end   = row_start + e_dim

        delta1[row_start:row_end, u * d:(u + 1) * d] = rho_u
        delta1[row_start:row_end, v * d:(v + 1) * d] = -rho_v

    return delta1


def build_delta2(sheaf: EEGRiemannSheaf) -> np.ndarray:
    """
    Construct the coboundary matrix δ²: C¹(𝒳, 𝒮) → C²(𝒳, 𝒮).

    Shape: (n_triangles, n_edges × edge_dim)

    For triangle t = (u, v, w), orientation convention:
        +e_{uv}  −e_{vw}  +e_{uw}

    Parameters
    ----------
    sheaf : EEGRiemannSheaf

    Returns
    -------
    ndarray, shape (n_triangles, n_edges * edge_dim)
    """
    e_dim = sheaf.edge_stalk_dim if sheaf.edge_stalks else 1
    n_E = sheaf.complex.n_edges
    n_T = sheaf.complex.n_triangles

    delta2 = np.zeros((n_T, n_E * e_dim), dtype=float)

    for t_idx, (u, v, w) in enumerate(sheaf.complex.triangles):
        e_uv = sheaf.complex.find_edge_index(u, v)
        e_vw = sheaf.complex.find_edge_index(v, w)
        e_uw = sheaf.complex.find_edge_index(u, w)

        if None in (e_uv, e_vw, e_uw):
            continue  # degenerate triangle — skip

        # e_dim == 1, so each edge occupies one column
        delta2[t_idx, e_uv] = +1.0
        delta2[t_idx, e_vw] = -1.0
        delta2[t_idx, e_uw] = +1.0

    return delta2


# ─────────────────────────────────────────────────────────────────────────────
# Rank computation
# ─────────────────────────────────────────────────────────────────────────────

def safe_svd(
    matrix: np.ndarray,
    tol: float = 1e-10,
    reg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    SVD with optional diagonal regularisation for numerical stability.

    Parameters
    ----------
    matrix : ndarray
    tol : float — singular value threshold below which values are treated as zero
    reg : float — regularisation added to diagonal (0 disables)

    Returns
    -------
    U, s, Vt
    """
    if reg > 0 and matrix.shape[0] == matrix.shape[1]:
        matrix = matrix + reg * np.eye(matrix.shape[0])
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    s[s < tol] = 0.0
    return U, s, Vt


def matrix_rank_svd(matrix: np.ndarray, tol: float = 1e-10) -> int:
    """
    Compute the numerical rank of a matrix via SVD.

    Returns
    -------
    int — number of singular values exceeding `tol`
    """
    if matrix.size == 0:
        return 0
    _, s, _ = np.linalg.svd(matrix, full_matrices=False)
    return int(np.sum(s > tol))


# ─────────────────────────────────────────────────────────────────────────────
# Betti number computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_cohomology(
    sheaf: EEGRiemannSheaf,
    tol: float = 1e-10,
) -> Tuple[int, int, int]:
    """
    Compute sheaf cohomology dimensions (β₀, β₁, β₂) via SVD rank calculation.

    Betti number formulas:
        β₀ = n_V·d_v − rank(δ¹)
        β₁ = n_E·d_e − rank(δ¹) − rank(δ²)
        β₂ = n_T      − rank(δ²)          [assuming triangle stalks are ℝ¹]

    All values are clamped to [0, ∞) and rounded to nearest integer.

    Parameters
    ----------
    sheaf : EEGRiemannSheaf
    tol : float — SVD rank threshold

    Returns
    -------
    (beta_0, beta_1, beta_2) : tuple of int
    """
    d   = sheaf.stalk_dim
    e_d = max(sheaf.edge_stalk_dim, 1)
    n_V = sheaf.complex.n_vertices
    n_E = sheaf.complex.n_edges
    n_T = sheaf.complex.n_triangles

    # Build and decompose coboundary matrices
    delta1 = build_delta1(sheaf)
    delta2 = build_delta2(sheaf)

    rank_d1 = matrix_rank_svd(delta1, tol=tol)
    rank_d2 = matrix_rank_svd(delta2, tol=tol)

    beta_0 = max(0, int(round(n_V * d   - rank_d1)))
    beta_1 = max(0, int(round(n_E * e_d - rank_d1 - rank_d2)))
    beta_2 = max(0, int(round(n_T       - rank_d2)))

    return beta_0, beta_1, beta_2


def compute_euler_characteristic(beta_0: int, beta_1: int, beta_2: int) -> int:
    """Topological Euler characteristic: χ = β₀ − β₁ + β₂."""
    return beta_0 - beta_1 + beta_2
