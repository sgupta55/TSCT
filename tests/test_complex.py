"""
test_complex.py
~~~~~~~~~~~~~~~
Unit tests for simplicial complex construction.
"""
import numpy as np
import pytest
from tsct.simplicial_complex import build_simplicial_complex, SimplicialComplex


class TestVietorisRipsComplex:
    def _positions_equilateral(self, side: float = 1.0):
        """Three equidistant points forming an equilateral triangle."""
        return {
            "A": np.array([0.0, 0.0, 0.0]),
            "B": np.array([side, 0.0, 0.0]),
            "C": np.array([side / 2, side * np.sqrt(3) / 2, 0.0]),
        }

    def test_three_equidistant_vertices_form_triangle(self):
        positions = self._positions_equilateral(1.0)
        sc = build_simplicial_complex(positions, epsilon_scale=1.1)
        assert sc.n_vertices == 3
        assert sc.n_edges == 3
        assert sc.n_triangles == 1

    def test_disconnected_points_no_edges(self):
        positions = {
            "A": np.array([0.0, 0.0, 0.0]),
            "B": np.array([100.0, 0.0, 0.0]),  # very far away
        }
        sc = build_simplicial_complex(positions, epsilon_scale=0.01)
        assert sc.n_edges == 0
        assert sc.n_triangles == 0

    def test_single_vertex(self):
        positions = {"A": np.array([0.0, 0.0, 0.0])}
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        assert sc.n_vertices == 1
        assert sc.n_edges == 0

    def test_euler_characteristic(self):
        positions = self._positions_equilateral(1.0)
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        # Filled triangle: chi = 3 - 3 + 1 = 1
        assert sc.euler_characteristic() == 1

    def test_find_edge_index(self):
        positions = self._positions_equilateral(1.0)
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        # All edges should be findable
        for (u, v) in sc.edges:
            idx = sc.find_edge_index(u, v)
            assert idx is not None
        assert sc.find_edge_index(0, 99) is None

    def test_channel_names_stored(self):
        positions = self._positions_equilateral(1.0)
        sc = build_simplicial_complex(positions, epsilon_scale=1.0)
        assert sc.channel_names is not None
        assert len(sc.channel_names) == 3
