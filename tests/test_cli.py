"""Tests for the :mod:`comm_lab.cli` command line interface."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from comm_lab.cli import main


class _TempOutMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestBerCommand(_TempOutMixin, unittest.TestCase):
    def test_creates_files(self):
        rc = main(
            ["ber", "--scheme", "bpsk", "--bits", "2000", "--ebn0", "0,4,8",
             "--seed", "42", "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out / "ber.csv").exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_csv_header_and_row_count(self):
        main(["ber", "--bits", "1000", "--ebn0", "0,2,4", "--out", str(self.out)])
        with (self.out / "ber.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["scheme", "eb_n0_db", "bits", "errors", "ber"])
        self.assertEqual(len(rows) - 1, 3)

    def test_theory_column(self):
        main(
            ["ber", "--scheme", "bpsk", "--bits", "1000", "--ebn0", "0,4",
             "--theory", "--out", str(self.out)]
        )
        with (self.out / "ber.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0][-1], "theory")

    def test_summary_parses(self):
        main(["ber", "--bits", "1000", "--ebn0", "0,8", "--seed", "7", "--out", str(self.out)])
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        for key in ("scheme", "bits_per_point", "seed", "sps", "points"):
            self.assertIn(key, summary)
        self.assertEqual(len(summary["points"]), 2)
        self.assertEqual(summary["scheme"], "bpsk")

    def test_ber_decreases_in_summary(self):
        main(["ber", "--bits", "20000", "--ebn0", "0,8", "--seed", "3", "--out", str(self.out)])
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertGreater(summary["points"][0]["ber"], summary["points"][1]["ber"])

    def test_fsk_scheme(self):
        rc = main(
            ["ber", "--scheme", "fsk", "--bits", "1000", "--ebn0", "8",
             "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)


class TestSpectrumCommand(_TempOutMixin, unittest.TestCase):
    def test_creates_files(self):
        rc = main(
            ["spectrum", "--scheme", "bpsk", "--bits", "16", "--sps", "8",
             "--seed", "1", "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out / "spectrum.csv").exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_csv_header_and_row_count(self):
        main(["spectrum", "--scheme", "bpsk", "--bits", "16", "--sps", "8", "--out", str(self.out)])
        with (self.out / "spectrum.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["frequency_hz", "magnitude_db"])
        # 16 bits * 8 samples per symbol
        self.assertEqual(len(rows) - 1, 128)

    def test_dominant_frequency_is_carrier(self):
        # carrier_cycles / sps = 2 / 8 = 0.25 cycles per sample
        main(["spectrum", "--scheme", "bpsk", "--bits", "64", "--sps", "8", "--out", str(self.out)])
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertAlmostEqual(summary["dominant_frequency"], 0.25, delta=0.06)

    def test_analog_am_spectrum(self):
        rc = main(
            ["spectrum", "--scheme", "am", "--samples", "256", "--sample-rate", "256",
             "--carrier-freq", "32", "--message-freq", "4", "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        with (self.out / "spectrum.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows) - 1, 256)


class TestModulateCommand(_TempOutMixin, unittest.TestCase):
    def test_digital_creates_files(self):
        rc = main(
            ["modulate", "--scheme", "qpsk", "--bits", "32", "--sps", "8",
             "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out / "waveform.csv").exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_waveform_row_count(self):
        main(["modulate", "--scheme", "bpsk", "--bits", "32", "--sps", "8", "--out", str(self.out)])
        with (self.out / "waveform.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["index", "value"])
        self.assertEqual(len(rows) - 1, 32 * 8)

    def test_am_summary(self):
        main(
            ["modulate", "--scheme", "am", "--samples", "200", "--sample-rate", "200",
             "--carrier-freq", "25", "--message-freq", "5", "--modulation-index", "0.5",
             "--out", str(self.out)]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertEqual(summary["scheme"], "am")
        self.assertEqual(summary["samples"], 200)
        self.assertAlmostEqual(summary["modulation_index"], 0.5, places=12)
        # peak envelope of AM with mu = 0.5 is 1.5
        self.assertAlmostEqual(summary["peak_amplitude"], 1.5, places=6)

    def test_fm_summary(self):
        rc = main(
            ["modulate", "--scheme", "fm", "--samples", "200", "--sample-rate", "200",
             "--carrier-freq", "25", "--message-freq", "5", "--freq-sensitivity", "10",
             "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertEqual(summary["scheme"], "fm")
        self.assertIn("freq_sensitivity", summary)


if __name__ == "__main__":
    unittest.main()
