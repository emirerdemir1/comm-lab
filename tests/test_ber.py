"""Tests for :mod:`comm_lab.ber`."""

from __future__ import annotations

import random
import unittest

from comm_lab.ber import (
    ber_vs_ebn0,
    bpsk_ber_theory,
    count_errors,
    format_ber_table,
    qpsk_ber_theory,
    random_bits,
    simulate_ber,
    theory_ber,
)


class TestBitHelpers(unittest.TestCase):
    def test_random_bits_length(self):
        self.assertEqual(len(random_bits(50, random.Random(0))), 50)

    def test_random_bits_values(self):
        bits = random_bits(100, random.Random(1))
        self.assertTrue(all(b in (0, 1) for b in bits))

    def test_random_bits_reproducible(self):
        self.assertEqual(random_bits(20, random.Random(5)), random_bits(20, random.Random(5)))

    def test_random_bits_negative_raises(self):
        with self.assertRaises(ValueError):
            random_bits(-1, random.Random(0))

    def test_count_errors_known(self):
        self.assertEqual(count_errors([0, 1, 1, 0], [0, 0, 1, 1]), 2)

    def test_count_errors_identical(self):
        self.assertEqual(count_errors([1, 0, 1], [1, 0, 1]), 0)


class TestTheory(unittest.TestCase):
    def test_bpsk_theory_at_zero_db(self):
        # Q(sqrt(2)) ~ 0.0786496
        self.assertAlmostEqual(bpsk_ber_theory(0.0), 0.0786496, places=6)

    def test_bpsk_theory_decreases(self):
        values = [bpsk_ber_theory(x) for x in (0.0, 2.0, 4.0, 6.0, 8.0)]
        for earlier, later in zip(values, values[1:]):
            self.assertGreater(earlier, later)

    def test_bpsk_theory_small_at_high_ebn0(self):
        self.assertLess(bpsk_ber_theory(10.0), 1e-4)

    def test_qpsk_equals_bpsk_gray(self):
        self.assertAlmostEqual(qpsk_ber_theory(6.0), bpsk_ber_theory(6.0), places=12)

    def test_theory_lookup(self):
        self.assertIsNotNone(theory_ber("bpsk", 4.0))
        self.assertIsNotNone(theory_ber("qpsk", 4.0))
        self.assertIsNone(theory_ber("ask", 4.0))


class TestSimulateBer(unittest.TestCase):
    def _bits(self, n, seed=123):
        return random_bits(n, random.Random(seed))

    def test_noiseless_channel_zero_errors(self):
        bits = self._bits(2000)
        result = simulate_ber("bpsk", bits, 60.0, seed=1, sps=8, carrier_cycles=2.0)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["ber"], 0.0)

    def test_qpsk_noiseless_zero_errors(self):
        bits = self._bits(2000)
        result = simulate_ber("qpsk", bits, 60.0, seed=2, sps=8, carrier_cycles=2.0)
        self.assertEqual(result["errors"], 0)

    def test_fsk_noiseless_zero_errors(self):
        bits = self._bits(1000)
        result = simulate_ber("fsk", bits, 60.0, seed=3, sps=8)
        self.assertEqual(result["errors"], 0)

    def test_bpsk_ber_reasonable_at_8db(self):
        bits = self._bits(30000)
        result = simulate_ber("bpsk", bits, 8.0, seed=4, sps=8, carrier_cycles=2.0)
        self.assertLess(result["ber"], 0.01)

    def test_bpsk_ber_decreases_with_ebn0(self):
        bits = self._bits(40000)
        low = simulate_ber("bpsk", bits, 2.0, seed=5, sps=8, carrier_cycles=2.0)["ber"]
        high = simulate_ber("bpsk", bits, 8.0, seed=6, sps=8, carrier_cycles=2.0)["ber"]
        self.assertGreater(low, high)

    def test_bpsk_matches_theory_order_of_magnitude(self):
        bits = self._bits(60000)
        result = simulate_ber("bpsk", bits, 6.0, seed=7, sps=8, carrier_cycles=2.0)
        theory = bpsk_ber_theory(6.0)
        self.assertGreater(result["ber"], theory / 5.0)
        self.assertLess(result["ber"], theory * 5.0)

    def test_reproducible(self):
        bits = self._bits(500)
        first = simulate_ber("bpsk", bits, 3.0, seed=9, sps=8, carrier_cycles=2.0)
        second = simulate_ber("bpsk", bits, 3.0, seed=9, sps=8, carrier_cycles=2.0)
        self.assertEqual(first["errors"], second["errors"])

    def test_unknown_scheme_raises(self):
        with self.assertRaises(ValueError):
            simulate_ber("nope", [0, 1], 5.0, seed=0)

    def test_result_keys(self):
        result = simulate_ber("bpsk", [0, 1, 0], 5.0, seed=0, sps=8, carrier_cycles=2.0)
        for key in ("scheme", "bits", "errors", "ber", "eb_n0_db", "seed", "energy_per_bit"):
            self.assertIn(key, result)

    def test_energy_per_bit_bpsk(self):
        # Eb = A^2 * sps / 2 for BPSK with full carrier cycles.
        result = simulate_ber("bpsk", [0] * 10, 5.0, seed=0, sps=8, carrier_cycles=2.0)
        self.assertAlmostEqual(result["energy_per_bit"], 8.0 / 2.0, places=9)


class TestBerSweep(unittest.TestCase):
    def test_sweep_length_and_order(self):
        bits = random_bits(4000, random.Random(21))
        rows = ber_vs_ebn0("bpsk", bits, [0.0, 2.0, 4.0, 6.0], seed=100, sps=8, carrier_cycles=2.0)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["eb_n0_db"] for r in rows], [0.0, 2.0, 4.0, 6.0])
        self.assertGreater(rows[0]["ber"], rows[-1]["ber"])

    def test_sweep_reproducible(self):
        bits = random_bits(1000, random.Random(22))
        first = ber_vs_ebn0("bpsk", bits, [4.0], seed=50, sps=8, carrier_cycles=2.0)
        second = ber_vs_ebn0("bpsk", bits, [4.0], seed=50, sps=8, carrier_cycles=2.0)
        self.assertEqual(first[0]["errors"], second[0]["errors"])


class TestFormatTable(unittest.TestCase):
    def test_header_present(self):
        rows = [{"eb_n0_db": 0.0, "bits": 10, "errors": 1, "ber": 0.1}]
        text = format_ber_table(rows)
        self.assertIn("Eb/N0 (dB)", text)
        self.assertIn("BER", text)

    def test_theory_column(self):
        rows = [{"eb_n0_db": 4.0, "bits": 10, "errors": 0, "ber": 0.0, "theory": 0.01}]
        text = format_ber_table(rows)
        self.assertIn("theory", text)
        self.assertIn("1.000e-02", text)


if __name__ == "__main__":
    unittest.main()
