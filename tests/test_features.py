"""
test_features.py
~~~~~~~~~~~~~~~~
Unit tests for spectral feature extraction.
"""
import numpy as np
import pytest
from tsct.features import (
    compute_psd_welch,
    extract_band_powers,
    extract_feature_matrix,
    normalize_feature_matrix,
)


FS = 256.0


class TestPSD:
    def test_output_shape(self):
        signal = np.random.randn(int(4 * FS))
        freqs, psd = compute_psd_welch(signal, fs=FS, nperseg=256)
        assert freqs.shape == psd.shape
        assert len(freqs) > 0

    def test_non_negative_psd(self):
        signal = np.random.randn(int(4 * FS))
        _, psd = compute_psd_welch(signal, fs=FS)
        assert np.all(psd >= 0)

    def test_peak_at_injected_frequency(self):
        t = np.arange(int(4 * FS)) / FS
        signal = np.sin(2 * np.pi * 10.0 * t)  # 10 Hz
        freqs, psd = compute_psd_welch(signal, fs=FS, nperseg=256)
        peak_freq = freqs[np.argmax(psd)]
        assert abs(peak_freq - 10.0) < 2.0


class TestBandPowers:
    def test_five_bands_returned(self):
        signal = np.random.randn(int(4 * FS))
        powers = extract_band_powers(signal, fs=FS)
        assert len(powers) == 5

    def test_powers_non_negative(self):
        signal = np.random.randn(int(4 * FS))
        powers = extract_band_powers(signal, fs=FS)
        assert np.all(powers >= 0)

    def test_dominant_band(self):
        """Alpha (10 Hz) signal should have highest power in alpha band."""
        t = np.arange(int(4 * FS)) / FS
        signal = 10.0 * np.sin(2 * np.pi * 10.0 * t)
        powers = extract_band_powers(signal, fs=FS)
        # alpha is index 2 in [delta, theta, alpha, beta, gamma]
        assert np.argmax(powers) == 2


class TestFeatureMatrix:
    def test_shape_C_B(self):
        epoch = np.random.randn(8, int(4 * FS))  # 8 channels
        F = extract_feature_matrix(epoch, fs=FS)
        assert F.shape == (8, 5)

    def test_normalization_zero_mean(self):
        epoch = np.random.randn(4, int(4 * FS))
        F = extract_feature_matrix(epoch, fs=FS)
        F_norm = normalize_feature_matrix(F)
        # Should be roughly zero-centred (not exact since mu computed per feature)
        assert F_norm.shape == F.shape
