"""Command line interface for comm-lab.

Three subcommands are provided:

``ber``
    Run a Monte-Carlo BER simulation for a digital scheme across an ``Eb/N0``
    grid and write ``ber.csv`` and ``summary.json``.

``spectrum``
    Modulate a random frame, take its DFT magnitude spectrum and write
    ``spectrum.csv`` and ``summary.json``.

``modulate``
    Generate a modulated waveform (analog or digital) and write ``waveform.csv``
    and ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

from .ber import format_ber_table, random_bits, simulate_ber, theory_ber
from .modulation import (
    DIGITAL_SCHEMES,
    am_modulate,
    fm_modulate,
)
from .spectrum import dft, dominant_frequency, frequencies

__all__ = ["build_parser", "main"]

_TWO_PI = 2.0 * math.pi
_DIGITAL = sorted(DIGITAL_SCHEMES)
_ANALOG = ["am", "fm"]


def _db(magnitude):
    if magnitude <= 0.0:
        return -300.0
    return max(20.0 * math.log10(magnitude), -300.0)


def _parse_float_list(text):
    values = []
    for chunk in text.replace(",", " ").split():
        try:
            values.append(float(chunk))
        except ValueError:
            raise SystemExit("could not parse number %r in %r" % (chunk, text))
    if not values:
        raise SystemExit("expected at least one number")
    return values


def _digital_params(args):
    if args.scheme == "fsk":
        return {"sps": args.sps}
    return {"sps": args.sps, "carrier_cycles": args.carrier_cycles}


def _run_ber(args):
    scheme = args.scheme
    values = _parse_float_list(args.ebn0)
    params = _digital_params(args)

    rows = []
    for i, value in enumerate(values):
        bit_source = random_bits(args.bits, random.Random(args.seed + i))
        point = simulate_ber(scheme, bit_source, value, seed=args.seed + 1000 + i, **params)
        if args.theory:
            point["theory"] = theory_ber(scheme, value)
        rows.append(point)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    show_theory = args.theory and scheme in ("bpsk", "qpsk")
    header = ["scheme", "eb_n0_db", "bits", "errors", "ber"]
    if show_theory:
        header.append("theory")
    with (out_dir / "ber.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            record = [scheme, row["eb_n0_db"], row["bits"], row["errors"], row["ber"]]
            if show_theory:
                record.append(row.get("theory"))
            writer.writerow(record)

    summary = {
        "scheme": scheme,
        "bits_per_point": args.bits,
        "seed": args.seed,
        "sps": args.sps,
        "carrier_cycles": args.carrier_cycles,
        "points": rows,
    }
    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("comm-lab ber")
    print("  scheme     : %s" % scheme)
    print("  bits/point : %d" % args.bits)
    print("  sps        : %d" % args.sps)
    print("  seed       : %d" % args.seed)
    print()
    print(format_ber_table(rows, include_theory=show_theory))
    print()
    print("  wrote      : %s" % (out_dir / "ber.csv"))
    print("  wrote      : %s" % (out_dir / "summary.json"))
    return 0


def _modulated_waveform(args):
    if args.scheme in _ANALOG:
        sample_rate = args.sample_rate
        samples = args.samples
        message = [
            math.cos(_TWO_PI * args.message_freq * n / sample_rate)
            for n in range(samples)
        ]
        if args.scheme == "am":
            return am_modulate(
                message,
                args.carrier_freq,
                sample_rate,
                modulation_index=args.modulation_index,
            )
        return fm_modulate(
            message,
            args.carrier_freq,
            sample_rate,
            args.freq_sensitivity,
        )
    bits = random_bits(args.bits, random.Random(args.seed))
    return DIGITAL_SCHEMES[args.scheme]["modulate"](
        bits, sps=args.sps, carrier_cycles=args.carrier_cycles
    )


def _run_spectrum(args):
    waveform = _modulated_waveform(args)
    n = len(waveform)
    if n == 0:
        raise SystemExit("the modulated waveform is empty")

    spectrum = dft(waveform)
    freqs = frequencies(n, args.sample_rate)
    mags = [abs(spectrum[k]) for k in range(n)]
    db_values = [_db(mags[k]) for k in range(n)]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "spectrum.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frequency_hz", "magnitude_db"])
        for k in range(n):
            writer.writerow([freqs[k], db_values[k]])

    half = n // 2
    maxima = []
    for k in range(half + 1):
        left = mags[k - 1] if k > 0 else -1.0
        right = mags[k + 1] if k < half else -1.0
        if mags[k] > left and mags[k] >= right:
            maxima.append(k)
    maxima.sort(key=lambda k: mags[k], reverse=True)
    peaks = [{"frequency_hz": freqs[k], "magnitude_db": db_values[k]} for k in maxima[:3]]
    dominant = dominant_frequency(waveform, args.sample_rate)

    summary = {
        "scheme": args.scheme,
        "samples": n,
        "sample_rate": args.sample_rate,
        "dominant_frequency": dominant,
        "peaks": peaks,
    }
    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("comm-lab spectrum")
    print("  scheme            : %s" % args.scheme)
    print("  samples           : %d" % n)
    print("  sample_rate       : %g" % args.sample_rate)
    print("  dominant_frequency: %g" % dominant)
    print("  strongest peaks   :")
    for peak in peaks:
        print("    %-12g Hz  %8.3f dB" % (peak["frequency_hz"], peak["magnitude_db"]))
    print("  wrote             : %s" % (out_dir / "spectrum.csv"))
    print("  wrote             : %s" % (out_dir / "summary.json"))
    return 0


def _run_modulate(args):
    waveform = _modulated_waveform(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "waveform.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "value"])
        for i, value in enumerate(waveform):
            writer.writerow([i, value])

    summary = {
        "scheme": args.scheme,
        "samples": len(waveform),
        "sample_rate": args.sample_rate,
        "peak_amplitude": max(abs(v) for v in waveform) if waveform else 0.0,
    }
    if args.scheme == "am":
        summary["modulation_index"] = args.modulation_index
        summary["carrier_freq"] = args.carrier_freq
        summary["message_freq"] = args.message_freq
    elif args.scheme == "fm":
        summary["freq_sensitivity"] = args.freq_sensitivity
        summary["carrier_freq"] = args.carrier_freq
        summary["message_freq"] = args.message_freq
    else:
        summary["sps"] = args.sps
        summary["carrier_cycles"] = args.carrier_cycles
    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("comm-lab modulate")
    print("  scheme        : %s" % args.scheme)
    print("  samples       : %d" % len(waveform))
    print("  sample_rate   : %g" % args.sample_rate)
    print("  peak_amplitude: %.4f" % summary["peak_amplitude"])
    if args.scheme in _ANALOG:
        print("  carrier_freq  : %g" % args.carrier_freq)
        print("  message_freq  : %g" % args.message_freq)
    else:
        print("  sps           : %d" % args.sps)
        print("  carrier_cycles: %g" % args.carrier_cycles)
    print("  wrote         : %s" % (out_dir / "waveform.csv"))
    print("  wrote         : %s" % (out_dir / "summary.json"))
    return 0


def build_parser():
    """Build and return the argument parser for the ``comm-lab`` CLI."""
    parser = argparse.ArgumentParser(
        prog="comm-lab",
        description="Dependency-free digital and analog communication simulation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bp = sub.add_parser("ber", help="Monte-Carlo BER vs Eb/N0")
    bp.add_argument("--scheme", choices=_DIGITAL, default="bpsk")
    bp.add_argument("--bits", type=int, default=20000, help="information bits per point")
    bp.add_argument(
        "--ebn0", default="0,2,4,6,8", help="comma/space separated Eb/N0 values in dB"
    )
    bp.add_argument("--sps", type=int, default=8, help="samples per symbol")
    bp.add_argument("--carrier-cycles", dest="carrier_cycles", type=float, default=2.0)
    bp.add_argument("--seed", type=int, default=42, help="master RNG seed")
    bp.add_argument("--theory", action="store_true", help="add a theoretical BER column")
    bp.add_argument("--out", default="out/ber", help="output directory")
    bp.set_defaults(func=_run_ber)

    sp = sub.add_parser("spectrum", help="DFT magnitude spectrum of a modulated frame")
    sp.add_argument("--scheme", choices=_ANALOG + _DIGITAL, default="bpsk")
    sp.add_argument("--bits", type=int, default=16, help="digital: number of bits")
    sp.add_argument("--sps", type=int, default=8, help="samples per symbol")
    sp.add_argument("--carrier-cycles", dest="carrier_cycles", type=float, default=2.0)
    sp.add_argument("--samples", type=int, default=256, help="analog: number of samples")
    sp.add_argument(
        "--sample-rate", dest="sample_rate", type=float, default=1.0,
        help="sample rate in Hz",
    )
    sp.add_argument(
        "--carrier-freq", dest="carrier_freq", type=float, default=0.1,
        help="analog carrier in Hz",
    )
    sp.add_argument(
        "--message-freq", dest="message_freq", type=float, default=0.01,
        help="analog message frequency in Hz",
    )
    sp.add_argument(
        "--modulation-index", dest="modulation_index", type=float, default=0.5,
    )
    sp.add_argument(
        "--freq-sensitivity", dest="freq_sensitivity", type=float, default=0.02,
    )
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--out", default="out/spectrum", help="output directory")
    sp.set_defaults(func=_run_spectrum)

    mp = sub.add_parser("modulate", help="generate a modulated waveform")
    mp.add_argument("--scheme", choices=_ANALOG + _DIGITAL, default="am")
    mp.add_argument("--bits", type=int, default=32, help="digital: number of bits")
    mp.add_argument("--sps", type=int, default=8, help="samples per symbol")
    mp.add_argument("--carrier-cycles", dest="carrier_cycles", type=float, default=2.0)
    mp.add_argument("--samples", type=int, default=400, help="analog: number of samples")
    mp.add_argument(
        "--sample-rate", dest="sample_rate", type=float, default=400.0,
        help="sample rate in Hz",
    )
    mp.add_argument(
        "--carrier-freq", dest="carrier_freq", type=float, default=50.0,
        help="analog carrier in Hz",
    )
    mp.add_argument(
        "--message-freq", dest="message_freq", type=float, default=5.0,
        help="analog message frequency in Hz",
    )
    mp.add_argument(
        "--modulation-index", dest="modulation_index", type=float, default=0.5,
    )
    mp.add_argument(
        "--freq-sensitivity", dest="freq_sensitivity", type=float, default=20.0,
    )
    mp.add_argument("--seed", type=int, default=1)
    mp.add_argument("--out", default="out/modulate", help="output directory")
    mp.set_defaults(func=_run_modulate)

    return parser


def main(argv=None):
    """Entry point.  ``argv`` defaults to ``sys.argv[1:]`` when ``None``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
