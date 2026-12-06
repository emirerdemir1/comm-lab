"""Tests for :mod:`comm_lab.spectrum`."""

from __future__ import annotations

import math
import unittest

from comm_lab.spectrum import (
    dft,
    dominant_frequency,
    frequencies,
    hilbert,
    idft,
    magnitude_spectrum,
    power_spectrum,
    power_spectrum_db,
    spectral_centroid,
)


class TestDftBasics(unittest.TestCase):
    def test_impulse(self):
        spectrum = dft([1.0, 0.0, 0.0, 0.0])
        for value in spectrum:
            self.assertAlmostEqual(value.real, 1.0, places=9)
            self.assertAlmostEqual(value.imag, 0.0, places=9)

    def test_constant(self):
        spectrum = dft([1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(spectrum[0].real, 4.0, places=9)
        for value in spectrum[1:]:
            self.assertAlmostEqual(abs(value), 0.0, places=9)

    def test_cosine_peaks(self):
        n = 16
        k0 = 3
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        mags = magnitude_spectrum(x)
        self.assertAlmostEqual(mags[k0], n / 2.0, places=6)
        self.assertAlmostEqual(mags[n - k0], n / 2.0, places=6)
        for k in range(n):
            if k not in (k0, n - k0):
                self.assertAlmostEqual(mags[k], 0.0, places=6)

    def test_parseval(self):
        x = [math.sin(0.7 * i) + 0.3 * math.cos(1.1 * i) for i in range(12)]
        spectrum = dft(x)
        time_energy = sum(v * v for v in x)
        freq_energy = sum(abs(v) ** 2 for v in spectrum) / len(x)
        self.assertAlmostEqual(time_energy, freq_energy, places=8)

    def test_linearity(self):
        x = [1.0, 2.0, 3.0, 4.0]
        y = [4.0, 3.0, 2.0, 1.0]
        a, b = 0.7, -2.5
        combined = [a * x[i] + b * y[i] for i in range(4)]
        left = dft(combined)
        right = [a * u + b * v for u, v in zip(dft(x), dft(y))]
        for lv, rv in zip(left, right):
            self.assertAlmostEqual(lv.real, rv.real, places=8)
            self.assertAlmostEqual(lv.imag, rv.imag, places=8)

    def test_idft_roundtrip(self):
        x = [complex(i, -i) for i in range(5)]
        back = idft(dft(x))
        for original, recovered in zip(x, back):
            self.assertAlmostEqual(original.real, recovered.real, places=8)
            self.assertAlmostEqual(original.imag, recovered.imag, places=8)

    def test_empty(self):
        self.assertEqual(dft([]), [])
        self.assertEqual(magnitude_spectrum([]), [])


class TestSpectralHelpers(unittest.TestCase):
    def test_frequencies(self):
        self.assertEqual(frequencies(4, 8.0), [0.0, 2.0, 4.0, 6.0])

    def test_dominant_frequency(self):
        n = 16
        k0 = 3
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        self.assertAlmostEqual(dominant_frequency(x, 16.0), 3.0, places=6)

    def test_dominant_frequency_empty_raises(self):
        with self.assertRaises(ValueError):
            dominant_frequency([], 1.0)

    def test_power_spectrum_impulse(self):
        power = power_spectrum([1.0, 0.0, 0.0, 0.0])
        self.assertEqual(len(power), 4)
        for value in power:
            self.assertAlmostEqual(value, 1.0 / 4.0, places=9)

    def test_power_spectrum_equals_scaled_magnitude(self):
        x = [math.sin(0.4 * i) for i in range(9)]
        power = power_spectrum(x)
        mags = magnitude_spectrum(x)
        for p, m in zip(power, mags):
            self.assertAlmostEqual(p, m * m / len(x), places=9)

    def test_power_spectrum_db_floor(self):
        values = power_spectrum_db([0.0, 0.0, 0.0, 0.0])
        for value in values:
            self.assertEqual(value, -300.0)

    def test_spectral_centroid_single_tone(self):
        n = 32
        k0 = 5
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        self.assertAlmostEqual(spectral_centroid(x, 32.0), float(k0), places=4)

    def test_spectral_centroid_zero_signal(self):
        self.assertEqual(spectral_centroid([0.0, 0.0, 0.0, 0.0]), 0.0)


class TestHilbert(unittest.TestCase):
    def test_length(self):
        self.assertEqual(len(hilbert([1.0, 2.0, 3.0, 4.0])), 4)

    def test_analytic_magnitude_of_tone(self):
        n = 64
        k0 = 5
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        analytic = hilbert(x)
        for i in range(4, n - 4):
            self.assertAlmostEqual(abs(analytic[i]), 1.0, places=3)

    def test_analytic_real_part_matches_signal(self):
        n = 64
        k0 = 6
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        analytic = hilbert(x)
        for i in range(n):
            self.assertAlmostEqual(analytic[i].real, x[i], places=6)

    def test_empty(self):
        self.assertEqual(hilbert([]), [])


if __name__ == "__main__":
    unittest.main()
