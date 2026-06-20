"""
test_sheaf.py
~~~~~~~~~~~~~
Unit tests for sheaf assembly and coherence computation.
"""
import numpy as np
import pytest
from tsct.simplicial_complex import build_simplicial_complex
from tsct.sheaf import (
    EEGRiemannSheaf,
    compute_coherence,
    compute_coherence_matrix,
    assemble_sheaf,
)


FS = 256.0


def _triangle_positions():
    return {
        "A": np.array([0.0, 0.0, 0.0]),
        "B": np.array([1.0, 0.0, 0.0]),
        "C": np.array([0.5, 0.866, 0.0]),
    }


class TestCoherence:
    def _make_signals(self, T: int = 1024) -> tuple:
        """Correlated and uncorrelated signal pairs."""
        t = np.arange(T) / FS
        base = np.sin(2 * np.pi * 10.0 * t)
        correlated = base + 0.05 * np.random.default_rng(0).standard_normal(T)
        uncorrelated = np.random.default_rng(1).standard_normal(T)
        return base, correlated, uncorrelated

    def test_msc_range(self):
        base, corr, _ = self._make_signals()
        c = compute_coherence(base, corr, fs=FS, method="msc")
        assert 0.0 <= c <= 1.0

    def test_msc_high_for_correlated(self):
        base, corr, _ = self._make_signals()
        c = compute_coherence(base, corr, fs=FS, method="msc", freq_band=(9.0, 11.0))
        assert c > 0.8

    def test_msc_low_for_uncorrelated(self):
        base, _, uncorr = self._make_signals()
        c = compute_coherence(base, uncorr, fs=FS, method="msc")
        assert c < 0.5

    def test_plv_range(self):
        base, corr, _ = self._make_signals()
        c = compute_coherence(base, corr, fs=FS, method="plv")
        assert 0.0 <= c <= 1.0

    def test_corr_range(self):
        base, corr, _ = self._make_signals()
        c = compute_coherence(base, corr, fs=FS, method="corr")
        assert 0.0 <= c <= 1.0

    def test_unknown_method_raises(self):
        base, corr, _ = self._make_signals()
        with pytest.raises(ValueError):
            compute_coherence(base, corr, fs=FS, method="foobar")

    def test_coherence_matrix_shape(self):
        epoch = np.random.randn(5, 1024)
        coh = compute_coherence_matrix(epoch, fs=FS)
        assert coh.shape == (5, 5)
        assert np.allclose(np.diag(coh), 1.0)

    def test_coherence_matrix_symmetric(self):
        epoch = np.random.randn(4, 1024)
        coh = compute_coherence_matrix(epoch, fs=FS)
        assert np.allclose(coh, coh.T, atol=1e-10)


class TestSheafAssembly:
    def test_assembles_correctly(self):
        positions = _triangle_positions()
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        F = np.random.randn(3, 5)
        C = np.eye(3) * 0.5 + 0.5
        np.fill_diagonal(C, 1.0)
        sheaf = assemble_sheaf(sc, F, C)
        assert isinstance(sheaf, EEGRiemannSheaf)
        assert len(sheaf.vertex_stalks) == 3
        assert len(sheaf.edge_stalks) == sc.n_edges

    def test_stalk_dim(self):
        positions = _triangle_positions()
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        F = np.random.randn(3, 5)
        C = np.ones((3, 3))
        sheaf = assemble_sheaf(sc, F, C)
        assert sheaf.stalk_dim == 5

    def test_restriction_maps_present(self):
        positions = _triangle_positions()
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        F = np.random.randn(3, 5)
        C = np.ones((3, 3))
        sheaf = assemble_sheaf(sc, F, C)
        assert len(sheaf.restriction_maps) == 2 * sc.n_edges
