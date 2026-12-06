"""Tests for :mod:`comm_lab.modulation`."""

from __future__ import annotations

import math
import unittest

from comm_lab.modulation import (
    DIGITAL_SCHEMES,
    QPSK_MAP,
    am_demodulate,
    am_modulate,
    am_modulation_index,
    ask_demodulate,
    ask_modulate,
    bpsk_demodulate,
    bpsk_modulate,
    carson_bandwidth,
    fm_demodulate,
    fm_modulate,
    fm_modulation_index,
    fsk_demodulate,
    fsk_is_orthogonal,
    fsk_modulate,
    qpsk_demodulate,
    qpsk_modulate,
)
from comm_lab.spectrum import dominant_frequency


class TestAmHelpers(unittest.TestCase):
    def test_modulation_index_known(self):
        self.assertAlmostEqual(am_modulation_index(0.5, 1.0), 0.5, places=12)

    def test_modulation_index_full(self):
        self.assertAlmostEqual(am_modulation_index(2.0, 2.0), 1.0, places=12)

    def test_modulation_index_zero_carrier_raises(self):
        with self.assertRaises(ValueError):
            am_modulation_index(1.0, 0.0)


class TestAmModulate(unittest.TestCase):
    def test_length(self):
        wave = am_modulate([0.0] * 7, carrier_freq=1.0, sample_rate=8.0)
        self.assertEqual(len(wave), 7)

    def test_envelope_peak(self):
        # message all ones, mu = 0.5, Ac = 1 -> peak envelope 1.5
        wave = am_modulate([1.0] * 40, carrier_freq=1.0, sample_rate=8.0, modulation_index=0.5)
        self.assertAlmostEqual(max(abs(v) for v in wave), 1.5, places=6)

    def test_envelope_negative_peak(self):
        wave = am_modulate([-1.0] * 40, carrier_freq=1.0, sample_rate=8.0, modulation_index=0.5)
        self.assertAlmostEqual(max(abs(v) for v in wave), 0.5, places=6)

    def test_validation(self):
        with self.assertRaises(ValueError):
            am_modulate([0.0], carrier_freq=1.0, sample_rate=0.0)
        with self.assertRaises(ValueError):
            am_modulate([0.0], carrier_freq=1.0, sample_rate=8.0, modulation_index=-0.1)

    def test_demodulate_recovers_tone_frequency(self):
        sample_rate = 1000.0
        message_freq = 10.0
        samples = 1000
        message = [
            math.cos(2.0 * math.pi * message_freq * n / sample_rate)
            for n in range(samples)
        ]
        wave = am_modulate(message, carrier_freq=100.0, sample_rate=sample_rate, modulation_index=0.5)
        recovered = am_demodulate(wave, carrier_freq=100.0, sample_rate=sample_rate, modulation_index=0.5)
        tail = recovered[50:]
        self.assertAlmostEqual(
            dominant_frequency(tail, sample_rate), message_freq, delta=2.0
        )

    def test_demodulate_recovers_amplitude(self):
        sample_rate = 1000.0
        samples = 500
        message = [
            math.cos(2.0 * math.pi * 10.0 * n / sample_rate) for n in range(samples)
        ]
        wave = am_modulate(message, carrier_freq=100.0, sample_rate=sample_rate, modulation_index=0.5)
        recovered = am_demodulate(wave, carrier_freq=100.0, sample_rate=sample_rate, modulation_index=0.5)
        tail = recovered[50:]
        peak = max(abs(v) for v in tail)
        self.assertGreater(peak, 0.8)
        self.assertLess(peak, 1.2)


class TestFmHelpers(unittest.TestCase):
    def test_carson_bandwidth_known(self):
        self.assertEqual(carson_bandwidth(5000.0, 1000.0), 12000.0)

    def test_carson_bandwidth_second_value(self):
        self.assertEqual(carson_bandwidth(2000.0, 1000.0), 6000.0)

    def test_carson_bandwidth_validation(self):
        with self.assertRaises(ValueError):
            carson_bandwidth(1000.0, 0.0)

    def test_modulation_index_known(self):
        self.assertAlmostEqual(fm_modulation_index(6000.0, 3000.0), 2.0, places=12)

    def test_modulation_index_validation(self):
        with self.assertRaises(ValueError):
            fm_modulation_index(1000.0, 0.0)


class TestFmModulate(unittest.TestCase):
    def test_constant_message_shifts_tonal_frequency(self):
        sample_rate = 256.0
        wave = fm_modulate(
            [0.5] * 256, carrier_freq=32.0, sample_rate=sample_rate, freq_sensitivity=8.0
        )
        self.assertAlmostEqual(dominant_frequency(wave, sample_rate), 36.0, delta=1.0)

    def test_constant_message_demodulates(self):
        sample_rate = 256.0
        wave = fm_modulate(
            [0.5] * 256, carrier_freq=32.0, sample_rate=sample_rate, freq_sensitivity=8.0
        )
        recovered = fm_demodulate(wave, carrier_freq=32.0, sample_rate=sample_rate, freq_sensitivity=8.0)
        interior = recovered[32:-32]
        mean = sum(interior) / len(interior)
        self.assertAlmostEqual(mean, 0.5, delta=0.05)

    def test_tone_message_recovers_frequency(self):
        sample_rate = 256.0
        message_freq = 4.0
        message = [
            math.cos(2.0 * math.pi * message_freq * n / sample_rate) for n in range(256)
        ]
        wave = fm_modulate(message, carrier_freq=32.0, sample_rate=sample_rate, freq_sensitivity=8.0)
        recovered = fm_demodulate(wave, carrier_freq=32.0, sample_rate=sample_rate, freq_sensitivity=8.0)
        tail = recovered[32:]
        self.assertAlmostEqual(
            dominant_frequency(tail, sample_rate), message_freq, delta=1.5
        )

    def test_demodulate_zero_sensitivity_raises(self):
        with self.assertRaises(ValueError):
            fm_demodulate([1.0, 2.0], carrier_freq=1.0, sample_rate=8.0, freq_sensitivity=0.0)


class TestBpsk(unittest.TestCase):
    def test_modulate_length(self):
        self.assertEqual(len(bpsk_modulate([0, 1, 1, 0], sps=8)), 32)

    def test_noiseless_roundtrip(self):
        bits = [0, 1, 1, 0, 1, 0, 0, 1]
        wave = bpsk_modulate(bits, sps=8, carrier_cycles=2.0)
        self.assertEqual(bpsk_demodulate(wave, sps=8, carrier_cycles=2.0), bits)

    def test_known_sign_of_first_symbol(self):
        # bit 0 -> cosine with positive correlation
        wave = bpsk_modulate([0], sps=8, carrier_cycles=2.0)
        cos_t = [math.cos(2.0 * math.pi * 2.0 * n / 8) for n in range(8)]
        r = sum(wave[n] * cos_t[n] for n in range(8))
        self.assertGreater(r, 0.0)

    def test_alternating_bits(self):
        bits = [0, 1] * 10
        wave = bpsk_modulate(bits, sps=8, carrier_cycles=2.0)
        self.assertEqual(bpsk_demodulate(wave, sps=8, carrier_cycles=2.0), bits)


class TestAsk(unittest.TestCase):
    def test_modulate_length(self):
        self.assertEqual(len(ask_modulate([0, 1, 1], sps=8)), 24)

    def test_noiseless_roundtrip(self):
        bits = [1, 0, 1, 1, 0, 0, 1, 0]
        wave = ask_modulate(bits, sps=8, carrier_cycles=2.0)
        self.assertEqual(ask_demodulate(wave, sps=8, carrier_cycles=2.0), bits)

    def test_all_zeros(self):
        wave = ask_modulate([0] * 5, sps=8)
        self.assertEqual(ask_demodulate(wave, sps=8), [0] * 5)

    def test_all_ones(self):
        wave = ask_modulate([1] * 5, sps=8)
        self.assertEqual(ask_demodulate(wave, sps=8), [1] * 5)


class TestFsk(unittest.TestCase):
    def test_orthogonality_true(self):
        self.assertTrue(fsk_is_orthogonal(8, 1, 2))

    def test_orthogonality_false_when_sum_is_multiple(self):
        self.assertFalse(fsk_is_orthogonal(8, 2, 6))

    def test_orthogonality_false_equal_tones(self):
        self.assertFalse(fsk_is_orthogonal(8, 3, 3))

    def test_modulate_length(self):
        self.assertEqual(len(fsk_modulate([0, 1], sps=8)), 16)

    def test_noiseless_roundtrip(self):
        bits = [0, 1, 1, 0, 1, 0, 0, 1, 1]
        wave = fsk_modulate(bits, sps=8, cycles0=2.0, cycles1=4.0)
        self.assertEqual(fsk_demodulate(wave, sps=8, cycles0=2.0, cycles1=4.0), bits)


class TestQpsk(unittest.TestCase):
    def test_requires_even_bits(self):
        with self.assertRaises(ValueError):
            qpsk_modulate([0, 1, 1], sps=8)

    def test_modulate_length(self):
        self.assertEqual(len(qpsk_modulate([0, 0, 1, 1], sps=8)), 16)

    def test_noiseless_roundtrip(self):
        bits = [0, 0, 0, 1, 1, 1, 1, 0]
        wave = qpsk_modulate(bits, sps=8, carrier_cycles=2.0)
        self.assertEqual(qpsk_demodulate(wave, sps=8, carrier_cycles=2.0), bits)

    def test_long_noiseless_roundtrip(self):
        bits = [((i * 7 + 3) >> 1) % 2 for i in range(40)]
        wave = qpsk_modulate(bits, sps=8, carrier_cycles=2.0)
        self.assertEqual(qpsk_demodulate(wave, sps=8, carrier_cycles=2.0), bits)

    def test_gray_mapping_is_adjacent(self):
        points = list(QPSK_MAP.items())
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                (b_i, (i_i, q_i)) = points[i]
                (b_j, (i_j, q_j)) = points[j]
                distance = abs(i_i - i_j) + abs(q_i - q_j)
                if distance == 2:  # constellation neighbours share an edge
                    differences = sum(1 for a, b in zip(b_i, b_j) if a != b)
                    self.assertEqual(differences, 1)


class TestRegistry(unittest.TestCase):
    def test_has_expected_schemes(self):
        for name in ("bpsk", "qpsk", "ask", "fsk"):
            self.assertIn(name, DIGITAL_SCHEMES)

    def test_bits_per_symbol(self):
        self.assertEqual(DIGITAL_SCHEMES["bpsk"]["bits_per_symbol"], 1)
        self.assertEqual(DIGITAL_SCHEMES["qpsk"]["bits_per_symbol"], 2)


if __name__ == "__main__":
    unittest.main()
