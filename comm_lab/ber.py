"""Monte-Carlo bit-error-rate simulation written from scratch.

The simulator builds random bits, modulates them, pushes the waveform through
an AWGN channel parameterised by :math:`E_b/N_0`, demodulates, and counts the
bit errors.  The energy per bit is measured directly from the noiseless
waveform, so the same code handles every scheme in
:data:`comm_lab.modulation.DIGITAL_SCHEMES`.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
import random

from .channel import add_awgn
from .modulation import DIGITAL_SCHEMES

__all__ = [
    "random_bits",
    "count_errors",
    "bpsk_ber_theory",
    "qpsk_ber_theory",
    "theory_ber",
    "simulate_ber",
    "ber_vs_ebn0",
    "format_ber_table",
]


def random_bits(count, rng):
    """Return ``count`` random bits (0 or 1) drawn from ``rng``."""
    if count < 0:
        raise ValueError("count must be >= 0, got %d" % count)
    return [rng.randint(0, 1) for _ in range(count)]


def count_errors(reference, received):
    """Return the number of positions where two bit sequences differ.

    Only the overlapping prefix is compared.
    """
    return sum(1 for a, b in zip(reference, received) if a != b)


def _gaussian_tail(x):
    """Return ``Q(x) = 0.5 * erfc(x / sqrt(2))``."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def bpsk_ber_theory(eb_n0_db):
    """Return the theoretical BPSK BER ``Q(sqrt(2*Eb/N0))``.

    ``eb_n0_db`` is :math:`E_b/N_0` in decibels.
    """
    eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
    return _gaussian_tail(math.sqrt(2.0 * eb_n0_linear))


def qpsk_ber_theory(eb_n0_db):
    """Return the theoretical Gray-coded QPSK BER.

    Gray coding makes the per-bit error probability identical to BPSK,
    ``Q(sqrt(2*Eb/N0))``.
    """
    return bpsk_ber_theory(eb_n0_db)


def theory_ber(scheme, eb_n0_db):
    """Return the theoretical BER for ``scheme`` or ``None`` if unknown.

    Only BPSK and Gray-coded QPSK have a closed form here.
    """
    if scheme == "bpsk":
        return bpsk_ber_theory(eb_n0_db)
    if scheme == "qpsk":
        return qpsk_ber_theory(eb_n0_db)
    return None


def simulate_ber(scheme, bits, eb_n0_db, seed=None, **params):
    """Run one Monte-Carlo BER point and return a result dictionary.

    ``bits`` is the information-bit sequence; ``params`` are forwarded to both
    the modulator and the demodulator (for example ``sps`` and
    ``carrier_cycles``).  The channel uses a :class:`random.Random` seeded with
    ``seed`` so runs are reproducible.

    Returns a dict with keys ``scheme``, ``bits``, ``errors``, ``ber``,
    ``eb_n0_db``, ``seed`` and ``energy_per_bit``.
    """
    if scheme not in DIGITAL_SCHEMES:
        raise ValueError(
            "unknown scheme %r (choose from: %s)"
            % (scheme, ", ".join(sorted(DIGITAL_SCHEMES)))
        )
    entry = DIGITAL_SCHEMES[scheme]
    info_bits = list(bits)
    if scheme == "qpsk" and len(info_bits) % 2 != 0:
        info_bits = info_bits[:-1]

    waveform = entry["modulate"](info_bits, **params)
    n_bits = len(info_bits)
    total_energy = sum(x * x for x in waveform)
    energy_per_bit = total_energy / n_bits if n_bits else 0.0

    rng = random.Random(seed)
    noisy = add_awgn(waveform, eb_n0_db, energy_per_bit, rng)
    recovered = entry["demodulate"](noisy, **params)

    errors = count_errors(info_bits, recovered)
    ber = errors / n_bits if n_bits else 0.0
    return {
        "scheme": scheme,
        "bits": n_bits,
        "errors": errors,
        "ber": ber,
        "eb_n0_db": eb_n0_db,
        "seed": seed,
        "energy_per_bit": energy_per_bit,
    }


def ber_vs_ebn0(scheme, bits, eb_n0_values, seed=None, **params):
    """Return a list of :func:`simulate_ber` results over ``eb_n0_values``.

    When ``seed`` is given, the noise seed for the ``i``-th point is
    ``seed + i`` so distinct points use distinct but reproducible noise.
    """
    rows = []
    for i, value in enumerate(eb_n0_values):
        point_seed = None if seed is None else seed + i
        rows.append(simulate_ber(scheme, bits, value, seed=point_seed, **params))
    return rows


def format_ber_table(rows, include_theory=False):
    """Return a fixed-width text table for ``rows`` from :func:`simulate_ber`.

    If ``include_theory`` is true (or any row carries a ``theory`` key) a final
    column with the theoretical BER is added.
    """
    show_theory = include_theory or any(r.get("theory") is not None for r in rows)
    lines = []
    if show_theory:
        lines.append(
            "%-11s %10s %8s %13s %13s"
            % ("Eb/N0 (dB)", "bits", "errors", "BER", "theory")
        )
    else:
        lines.append(
            "%-11s %10s %8s %13s" % ("Eb/N0 (dB)", "bits", "errors", "BER")
        )
    for row in rows:
        if show_theory:
            theory = row.get("theory")
            theory_text = "-" if theory is None else "%.3e" % theory
            lines.append(
                "%11.2f %10d %8d %13.3e %13s"
                % (row["eb_n0_db"], row["bits"], row["errors"], row["ber"], theory_text)
            )
        else:
            lines.append(
                "%11.2f %10d %8d %13.3e"
                % (row["eb_n0_db"], row["bits"], row["errors"], row["ber"])
            )
    return "\n".join(lines)
