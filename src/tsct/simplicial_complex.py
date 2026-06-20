"""
simplicial_complex.py
~~~~~~~~~~~~~~~~~~~~~
Construction of the Vietoris-Rips simplicial complex from electrode positions.

Follows §5.5.1 and Algorithm §7.1 (Function 1) of the TSCT technical description.
The complex serves as the topological skeleton over which the EEG sheaf is defined.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import pdist, squareform


@dataclass
class SimplicialComplex:
    """
    A finite simplicial complex up to dimension 2 (triangles).

    Attributes
    ----------
    vertices : list of int — vertex indices 0..C-1
    edges : list of (i, j) tuples with i < j
    triangles : list of (i, j, k) tuples with i < j < k
    epsilon : float — scale parameter used during construction
    distance_matrix : ndarray, shape (C, C)
    channel_names : list of str, optional
    """
    vertices: List[int]
    edges: List[Tuple[int, int]]
    triangles: List[Tuple[int, int, int]]
    epsilon: float
    distance_matrix: np.ndarray
    channel_names: Optional[List[str]] = None

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    @property
    def n_simplices(self) -> int:
        return self.n_vertices + self.n_edges + self.n_triangles

    def euler_characteristic(self) -> int:
        """χ = V - E + T (topological invariant)."""
        return self.n_vertices - self.n_edges + self.n_triangles

    def find_edge_index(self, u: int, v: int) -> Optional[int]:
        """Return the index of edge (u, v) or (v, u) in self.edges, or None."""
        target = (min(u, v), max(u, v))
        for idx, (a, b) in enumerate(self.edges):
            if (a, b) == target:
                return idx
        return None

    def adjacent_channels(self, v: int) -> List[int]:
        """Return vertex indices that share an edge with vertex v."""
        nbrs = []
        for (a, b) in self.edges:
            if a == v:
                nbrs.append(b)
            elif b == v:
                nbrs.append(a)
        return nbrs

    def __repr__(self) -> str:
        return (
            f"SimplicialComplex(V={self.n_vertices}, E={self.n_edges}, "
            f"T={self.n_triangles}, ε={self.epsilon:.4f})"
        )


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_simplicial_complex(
    positions: Dict[str, np.ndarray],
    epsilon_scale: float = 1.0,
    max_dimension: int = 2,
    max_simplices: int = 500,
) -> SimplicialComplex:
    """
    Construct a Vietoris-Rips complex from electrode 3-D positions.

    The scale parameter ε is set to `epsilon_scale × median(pairwise distances)`.
    Simplices (edges/triangles) are included when ALL pairwise distances ≤ ε.

    Parameters
    ----------
    positions : dict mapping channel name → (x, y, z) ndarray
    epsilon_scale : float — multiplier for adaptive threshold
    max_dimension : int — maximum simplex dimension (1 = edges only, 2 = triangles)
    max_simplices : int — warn if total count exceeds this

    Returns
    -------
    SimplicialComplex
    """
    channel_names = sorted(positions.keys())
    coords = np.array([positions[ch] for ch in channel_names])  # (C, 3)
    n_ch = len(coords)

    # Pairwise Euclidean distance matrix
    dist_matrix = squareform(pdist(coords, metric="euclidean"))  # (C, C)

    # Adaptive epsilon
    triu_vals = dist_matrix[np.triu_indices(n_ch, k=1)]
    median_dist = float(np.median(triu_vals)) if len(triu_vals) > 0 else 1.0
    epsilon = epsilon_scale * median_dist

    vertices = list(range(n_ch))

    # 1-Simplices (edges)
    edge_set: set = set()
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            if dist_matrix[i, j] <= epsilon:
                edge_set.add((i, j))
    edges = sorted(edge_set)

    # 2-Simplices (triangles)
    triangles: List[Tuple[int, int, int]] = []
    if max_dimension >= 2:
        for (i, j) in edges:
            for k in range(j + 1, n_ch):
                if (i, k) in edge_set and (j, k) in edge_set:
                    if dist_matrix[i, k] <= epsilon and dist_matrix[j, k] <= epsilon:
                        triangles.append((i, j, k))

    # Sparsification guard
    total = len(vertices) + len(edges) + len(triangles)
    if total > max_simplices and max_simplices > 0:
        import warnings
        warnings.warn(
            f"Complex has {total} simplices (>{max_simplices}). "
            "Consider increasing epsilon_scale or max_simplices.",
            stacklevel=2,
        )

    return SimplicialComplex(
        vertices=vertices,
        edges=edges,
        triangles=triangles,
        epsilon=epsilon,
        distance_matrix=dist_matrix,
        channel_names=channel_names,
    )


def build_temporal_complex(n_epochs: int, window: int = 3) -> SimplicialComplex:
    """
    Build a temporal simplicial complex where consecutive epochs are vertices.

    Used for the Sleep-EDF 2-channel case (§8.3): lack of spatial information
    is handled by treating time windows as the vertex set.

    Parameters
    ----------
    n_epochs : int — number of consecutive epochs
    window   : int — connect epochs within this many steps

    Returns
    -------
    SimplicialComplex
    """
    vertices = list(range(n_epochs))
    edges: List[Tuple[int, int]] = []
    for i in range(n_epochs):
        for j in range(i + 1, min(i + window + 1, n_epochs)):
            edges.append((i, j))

    triangles: List[Tuple[int, int, int]] = []
    edge_set = set(edges)
    for (i, j) in edges:
        for k in range(j + 1, n_epochs):
            if (i, k) in edge_set and (j, k) in edge_set:
                triangles.append((i, j, k))

    dist_matrix = np.abs(
        np.arange(n_epochs)[:, None] - np.arange(n_epochs)[None, :]
    ).astype(float)

    return SimplicialComplex(
        vertices=vertices,
        edges=edges,
        triangles=triangles,
        epsilon=float(window),
        distance_matrix=dist_matrix,
    )
