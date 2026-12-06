"""Tests for :mod:`comm_lab.channel`."""

from __future__ import annotations

import math
import random
import unittest

from comm_lab.channel import (
    add_awgn,
    add_awgn_snr,
    average_power,
    noise_variance,
    snr_db,
)


class TestNoiseVariance(unittest.TestCase):
    def test_zero_db(self):
        # Eb/N0 = 1, Eb = 1 -> N0 = 1, variance N0/2 = 0.5
        self.assertAlmostEqual(noise_variance(0.0, 1.0), 0.5, places=12)

    def test_ten_db(self):
        # 10 dB -> Eb/N0 = 10 -> N0 = 0.1 -> variance 0.05
        self.assertAlmostEqual(noise_variance(10.0, 1.0), 0.05, places=12)

    def test_scales_with_energy(self):
        self.assertAlmostEqual(noise_variance(3.0, 2.0), 2.0 / 10.0 ** 0.3 / 2.0, places=12)

    def test_negative_energy_raises(self):
        with self.assertRaises(ValueError):
            noise_variance(3.0, -1.0)


class TestAddAwgn(unittest.TestCase):
    def test_length_preserved(self):
        rng = random.Random(1)
        signal = [1.0, 0.5, -0.5, -1.0]
        self.assertEqual(len(add_awgn(signal, 5.0, 1.0, rng)), 4)

    def test_reproducible(self):
        signal = [math.sin(0.3 * i) for i in range(20)]
        first = add_awgn(signal, 4.0, 1.0, random.Random(7))
        second = add_awgn(signal, 4.0, 1.0, random.Random(7))
        self.assertEqual(first, second)

    def test_high_ebn0_is_almost_noiseless(self):
        rng = random.Random(3)
        signal = [1.0] * 100
        noisy = add_awgn(signal, 200.0, 1.0, rng)
        for original, value in zip(signal, noisy):
            self.assertAlmostEqual(original, value, places=6)

    def test_zero_energy_is_noiseless(self):
        rng = random.Random(3)
        signal = [1.0, 2.0, 3.0]
        self.assertEqual(add_awgn(signal, 0.0, 0.0, rng), signal)


class TestPowerHelpers(unittest.TestCase):
    def test_average_power_known(self):
        self.assertAlmostEqual(average_power([1.0, -1.0, 1.0, -1.0]), 1.0, places=12)

    def test_average_power_empty(self):
        self.assertEqual(average_power([]), 0.0)

    def test_snr_db_infinite_for_zero_noise(self):
        self.assertEqual(snr_db([1.0, 1.0], [0.0, 0.0]), float("inf"))

    def test_snr_db_known(self):
        # signal power 1, noise power 0.01 -> 20 dB
        value = snr_db([1.0, 1.0, 1.0, 1.0], [0.1, -0.1, 0.1, -0.1])
        self.assertAlmostEqual(value, 20.0, places=9)

    def test_add_awgn_snr_measured(self):
        rng = random.Random(11)
        signal = [1.0 if i % 2 == 0 else -1.0 for i in range(4000)]
        target = 10.0
        noisy = add_awgn_snr(signal, target, rng)
        noise = [noisy[i] - signal[i] for i in range(len(signal))]
        self.assertAlmostEqual(snr_db(signal, noise), target, delta=1.0)

    def test_add_awgn_snr_empty(self):
        self.assertEqual(add_awgn_snr([], 5.0, random.Random(0)), [])


if __name__ == "__main__":
    unittest.main()
