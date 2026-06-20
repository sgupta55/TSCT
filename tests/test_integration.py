"""
test_integration.py
~~~~~~~~~~~~~~~~~~~
End-to-end integration tests using synthetic EEG data.
These tests exercise the full pipeline from raw signal to predictions.
"""
import numpy as np
import pytest
from tsct.utils import make_synthetic_eeg, CHB_MIT_POSITIONS
from tsct.pipeline import TSCTPipeline
from tsct.simplicial_complex import build_simplicial_complex
from tsct.temporal_tracking import compute_betti_trajectory, build_feature_matrix


class TestSyntheticEEG:
    """Test the synthetic data generator itself."""

    def test_shape(self):
        data, labels, fs = make_synthetic_eeg(n_channels=5, duration_sec=10.0, fs=256.0)
        assert data.shape == (5, 2560)
        assert labels.shape == (2560,)

    def test_seizure_labels(self):
        data, labels, fs = make_synthetic_eeg(
            n_channels=3, duration_sec=30.0, fs=256.0,
            seizure_start=10.0, seizure_end=20.0
        )
        assert labels[int(15 * 256)] == 1   # inside seizure
        assert labels[int(5 * 256)] == 0    # before seizure
        assert labels[int(25 * 256)] == 0   # after seizure


class TestBettiTrajectory:
    def test_trajectory_length(self):
        data, _, fs = make_synthetic_eeg(n_channels=5, duration_sec=10.0, fs=256.0)
        positions = {f"ch{i}": np.array([float(i), 0.0, 0.0]) for i in range(5)}
        sc = build_simplicial_complex(positions, epsilon_scale=1.5)
        # Manually epoch (4s window, 1s step -> 7 epochs)
        from tsct.preprocessing import preprocess, segment_epochs
        cleaned = preprocess(data, fs=fs)
        epochs, ts = segment_epochs(cleaned, fs, window_sec=4.0, step_sec=1.0)
        traj = compute_betti_trajectory(epochs, fs=fs, complex=sc)
        assert len(traj) == len(epochs)

    def test_betti_values_non_negative(self):
        data, _, fs = make_synthetic_eeg(n_channels=5, duration_sec=10.0, fs=256.0)
        positions = {f"ch{i}": np.array([float(i) * 0.5, 0.0, 0.0]) for i in range(5)}
        sc = build_simplicial_complex(positions, epsilon_scale=1.5)
        from tsct.preprocessing import preprocess, segment_epochs
        cleaned = preprocess(data, fs=fs)
        epochs, ts = segment_epochs(cleaned, fs, window_sec=4.0, step_sec=1.0)
        traj = compute_betti_trajectory(epochs, fs=fs, complex=sc)
        for b0, b1, b2 in traj:
            assert b0 >= 0 and b1 >= 0 and b2 >= 0


class TestFeatureMatrix:
    def test_feature_matrix_shape(self):
        from tsct.preprocessing import preprocess, segment_epochs
        data, _, fs = make_synthetic_eeg(n_channels=5, duration_sec=10.0, fs=256.0)
        positions = {f"ch{i}": np.array([float(i), 0.0, 0.0]) for i in range(5)}
        sc = build_simplicial_complex(positions, epsilon_scale=1.5)
        cleaned = preprocess(data, fs=fs)
        epochs, ts = segment_epochs(cleaned, fs, window_sec=4.0, step_sec=1.0)
        traj = compute_betti_trajectory(epochs, fs=fs, complex=sc)
        X = build_feature_matrix(traj)
        assert X.shape == (len(traj), 7)
        assert not np.any(np.isnan(X))
