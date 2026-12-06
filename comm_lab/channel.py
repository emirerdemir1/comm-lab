"""Additive white Gaussian noise (AWGN) channel written from scratch.

The channel is parameterised by :math:`E_b/N_0` (in decibels) and the energy
per bit of the modulated waveform.  For a real passband signal the two-sided
noise power spectral density is :math:`N_0/2`, so each sample gets independent
Gaussian noise of variance :math:`N_0/2`.

All randomness comes from a caller supplied :class:`random.Random` instance so
that simulations are completely reproducible.
"""

from __future__ import annotations

import math

__all__ = [
    "noise_variance",
    "add_awgn",
    "average_power",
    "snr_db",
    "add_awgn_snr",
]


def noise_variance(eb_n0_db, energy_per_bit):
    """Return the per-sample noise variance for a target ``Eb/N0``.

    ``Eb/N0`` is given in decibels.  The result is
    :math:`N_0/2 = E_b / (2 \\cdot 10^{E_b\\!\\!/\\!N_0/10})`.
    """
    if energy_per_bit < 0.0:
        raise ValueError("energy_per_bit must be >= 0, got %r" % energy_per_bit)
    eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
    n0 = energy_per_bit / eb_n0_linear
    return n0 / 2.0


def add_awgn(signal, eb_n0_db, energy_per_bit, rng):
    """Return ``signal`` with additive white Gaussian noise added.

    ``energy_per_bit`` is the average energy per information bit of the
    (noiseless) waveform.  ``rng`` must be a :class:`random.Random` instance.
    """
    variance = noise_variance(eb_n0_db, energy_per_bit)
    if variance <= 0.0:
        return list(signal)
    sigma = math.sqrt(variance)
    return [x + rng.gauss(0.0, sigma) for x in signal]


def average_power(signal):
    """Return the mean squared value of ``signal`` (0.0 when empty)."""
    if not signal:
        return 0.0
    return sum(x * x for x in signal) / len(signal)


def snr_db(signal, noise):
    """Return the signal-to-noise ratio in decibels of ``signal`` vs ``noise``.

    ``noise`` is the additive noise component (``noisy - signal``).  An infinite
    value is returned when the noise power is zero.
    """
    signal_power = average_power(signal)
    noise_power = average_power(noise)
    if noise_power <= 0.0:
        return float("inf")
    return 10.0 * math.log10(signal_power / noise_power)


def add_awgn_snr(signal, snr_db_value, rng):
    """Return ``signal`` with Gaussian noise added for a target SNR (dB).

    The noise power is set so that the measured SNR matches ``snr_db_value``.
    """
    if not signal:
        return []
    signal_power = average_power(signal)
    snr_linear = 10.0 ** (snr_db_value / 10.0)
    if snr_linear <= 0.0:
        raise ValueError("SNR must be finite and positive")
    sigma = math.sqrt(signal_power / snr_linear)
    if sigma == 0.0:
        return list(signal)
    return [x + rng.gauss(0.0, sigma) for x in signal]
