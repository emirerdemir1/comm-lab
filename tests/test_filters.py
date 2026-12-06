"""Tests for :mod:`comm_lab.filters`."""

from __future__ import annotations

import unittest

from comm_lab.filters import convolve, moving_average


class TestMovingAverage(unittest.TestCase):
    def test_preserves_length(self):
        self.assertEqual(len(moving_average([1.0, 2.0, 3.0, 4.0, 5.0], 3)), 5)

    def test_window_one_is_identity(self):
        x = [1.0, -2.0, 3.5, 0.0]
        self.assertEqual(moving_average(x, 1), x)

    def test_constant_signal_is_constant(self):
        smoothed = moving_average([4.0] * 6, 3)
        for value in smoothed:
            self.assertAlmostEqual(value, 4.0, places=12)

    def test_impulse_spreads(self):
        # A unit impulse followed by zeros: the running mean of the first three
        # samples is 1, 1/2, 1/3, after which the impulse leaves the window.
        smoothed = moving_average([1.0, 0.0, 0.0, 0.0], 3)
        self.assertAlmostEqual(smoothed[0], 1.0, places=12)
        self.assertAlmostEqual(smoothed[1], 0.5, places=12)
        self.assertAlmostEqual(smoothed[2], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(smoothed[3], 0.0, places=12)

    def test_window_less_than_one_raises(self):
        with self.assertRaises(ValueError):
            moving_average([1.0, 2.0], 0)


class TestConvolve(unittest.TestCase):
    def test_identity_kernel(self):
        signal = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(convolve(signal, [1.0]), signal)

    def test_known_values(self):
        self.assertEqual(convolve([1.0, 1.0], [1.0, 1.0]), [1.0, 2.0, 1.0])

    def test_output_length(self):
        self.assertEqual(len(convolve([0.0] * 5, [0.0] * 3)), 7)

    def test_empty(self):
        self.assertEqual(convolve([], [1.0]), [])


if __name__ == "__main__":
    unittest.main()
