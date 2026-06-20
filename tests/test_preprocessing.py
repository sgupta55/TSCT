"""
test_preprocessing.py
~~~~~~~~~~~~~~~~~~~~~
Unit tests for the preprocessing module.
"""
import numpy as np
import pytest
from tsct.preprocessing import (
    notch_filter,
    bandpass_filter,
    segment_epochs,
    reject_amplitude_artifacts,
    is_clean_epoch,
    preprocess,
)


FS = 256.0


def _sine(freq: float, duration: float = 4.0, fs: float = FS) -> np.ndarray:
    """Pure sine wave at given frequency."""
    t = np.arange(int(duration * fs)) / fs
    return np.sin(2 * np.pi * freq * t)


class TestNotchFilter:
    def test_attenuates_target_frequency(self):
        """Power at 50 Hz should be substantially reduced after notching."""
        fs = 256.0
        signal = _sine(50.0, duration=4.0, fs=fs)  # pure 50 Hz
        data = signal[np.newaxis, :]  # (1, T)
        filtered = notch_filter(data, fs=fs, f0=50.0)
        # Power ratio should drop by >90%
        ratio = np.var(filtered) / (np.var(data) + 1e-12)
        assert ratio < 0.1

    def test_preserves_other_frequencies(self):
        """Signal at 10 Hz should be largely preserved."""
        fs = 256.0
        signal = _sine(10.0, duration=4.0, fs=fs)
        data = signal[np.newaxis, :]
        filtered = notch_filter(data, fs=fs, f0=50.0)
        ratio = np.var(filtered) / (np.var(data) + 1e-12)
        assert ratio > 0.80


class TestBandpassFilter:
    def test_attenuates_out_of_band_low(self):
        """Very low-frequency drift (0.1 Hz) should be suppressed."""
        fs = 256.0
        T = int(fs * 10)
        t = np.arange(T) / fs
        signal = np.sin(2 * np.pi * 0.1 * t)
        data = signal[np.newaxis, :]
        filtered = bandpass_filter(data, fs=fs, low=0.5, high=70.0)
        assert np.var(filtered) < 0.1 * np.var(data) + 1e-6

    def test_passes_alpha_band(self):
        """10 Hz signal should pass through 0.5-70 Hz bandpass."""
        fs = 256.0
        signal = _sine(10.0, duration=8.0, fs=fs)
        data = signal[np.newaxis, :]
        filtered = bandpass_filter(data, fs=fs, low=0.5, high=70.0)
        ratio = np.var(filtered) / (np.var(data) + 1e-12)
        assert ratio > 0.80


class TestArtifactRejection:
    def test_flags_large_amplitude(self):
        """Samples exceeding threshold should become NaN."""
        data = np.ones((3, 100)) * 10.0
        data[1, 50] = 600.0  # artifact
        cleaned = reject_amplitude_artifacts(data, threshold_uv=500.0)
        assert np.isnan(cleaned[0, 50])  # All channels flagged at this time

    def test_normal_signal_unchanged(self):
        """Signal below threshold should not be modified."""
        data = np.random.randn(3, 100) * 50.0
        cleaned = reject_amplitude_artifacts(data, threshold_uv=500.0)
        assert not np.any(np.isnan(cleaned))


class TestSegmentation:
    def test_output_shape(self):
        data = np.random.randn(5, int(10 * FS))  # 10 s, 5 channels
        epochs, ts = segment_epochs(data, FS, window_sec=4.0, step_sec=1.0)
        expected_N = (10 - 4) + 1  # 7 epochs
        assert epochs.shape == (expected_N, 5, int(4 * FS))
        assert ts.shape == (expected_N,)

    def test_timestamps_correct(self):
        data = np.zeros((2, int(10 * FS)))
        _, ts = segment_epochs(data, FS, window_sec=4.0, step_sec=1.0)
        assert np.isclose(ts[0], 0.0)
        assert np.isclose(ts[1], 1.0)

    def test_clean_epoch_detection(self):
        epoch = np.random.randn(3, 1024) * 50.0
        assert is_clean_epoch(epoch, threshold_uv=500.0)

    def test_dirty_epoch_detection(self):
        epoch = np.ones((3, 1024)) * 600.0
        assert not is_clean_epoch(epoch, threshold_uv=500.0)
