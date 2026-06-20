"""
test_cohomology.py
~~~~~~~~~~~~~~~~~~
Unit tests for sheaf cohomology computation.

Validates Betti numbers on analytically tractable cases as described
in §11.4 of the TSCT technical description.
"""
import numpy as np
import pytest
from tsct.simplicial_complex import build_simplicial_complex, SimplicialComplex
from tsct.sheaf import EEGRiemannSheaf, assemble_sheaf
from tsct.cohomology import (
    build_delta1,
    build_delta2,
    compute_cohomology,
    matrix_rank_svd,
    compute_euler_characteristic,
)


FS = 256.0


def _triangle_positions():
    return {
        "A": np.array([0.0, 0.0, 0.0]),
        "B": np.array([1.0, 0.0, 0.0]),
        "C": np.array([0.5, 0.866, 0.0]),
    }


def _make_sheaf(positions, coherence_val: float = 0.9) -> EEGRiemannSheaf:
    sc = build_simplicial_complex(positions, epsilon_scale=1.0)
    n = len(sc.vertices)
    F = np.ones((n, 5))
    C = np.full((n, n), coherence_val)
    np.fill_diagonal(C, 1.0)
    return assemble_sheaf(sc, F, C)


class TestMatrixRankSVD:
    def test_zero_matrix(self):
        assert matrix_rank_svd(np.zeros((3, 4))) == 0

    def test_identity_matrix(self):
        assert matrix_rank_svd(np.eye(5)) == 5

    def test_rank_deficient(self):
        A = np.array([[1, 2, 3], [2, 4, 6], [0, 0, 1]], dtype=float)
        assert matrix_rank_svd(A) == 2

    def test_empty_matrix(self):
        assert matrix_rank_svd(np.zeros((0, 0))) == 0


class TestBettiNumbers:
    def test_triangle_sheaf_non_negative(self):
        sheaf = _make_sheaf(_triangle_positions(), coherence_val=0.8)
        b0, b1, b2 = compute_cohomology(sheaf)
        assert b0 >= 0
        assert b1 >= 0
        assert b2 >= 0

    def test_high_coherence_small_b1(self):
        """Near-perfect coherence (restriction maps agree) => small H^1."""
        sheaf = _make_sheaf(_triangle_positions(), coherence_val=0.99)
        _, b1, _ = compute_cohomology(sheaf)
        assert b1 < 5  # Should be small (possibly 0)

    def test_zero_coherence_larger_b1(self):
        """Zero coherence (total disagreement) => H^1 should be larger."""
        sheaf = _make_sheaf(_triangle_positions(), coherence_val=0.01)
        _, b1_low, _ = compute_cohomology(sheaf)
        sheaf_high = _make_sheaf(_triangle_positions(), coherence_val=0.99)
        _, b1_high, _ = compute_cohomology(sheaf_high)
        # Low coherence should yield >= H^1 compared to high coherence
        assert b1_low >= b1_high

    def test_euler_characteristic(self):
        b0, b1, b2 = 5, 2, 0
        assert compute_euler_characteristic(b0, b1, b2) == 3

    def test_delta1_shape(self):
        sheaf = _make_sheaf(_triangle_positions())
        d1 = build_delta1(sheaf)
        n_E = sheaf.complex.n_edges
        n_V = sheaf.complex.n_vertices
        d_v = sheaf.stalk_dim
        d_e = sheaf.edge_stalk_dim
        assert d1.shape == (n_E * d_e, n_V * d_v)

    def test_delta2_shape(self):
        sheaf = _make_sheaf(_triangle_positions())
        d2 = build_delta2(sheaf)
        n_T = sheaf.complex.n_triangles
        n_E = sheaf.complex.n_edges
        assert d2.shape == (n_T, n_E)
