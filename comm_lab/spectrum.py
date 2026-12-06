"""Discrete Fourier transform and spectral helpers written from scratch.

This module implements:

* the naive O(N^2) discrete Fourier transform :func:`dft` and its inverse
  :func:`idft`, valid for any length;
* magnitude and power spectra, bin frequencies, dominant-frequency and
  spectral-centroid helpers;
* an analytic-signal (Hilbert transform) helper built on top of :func:`dft`,
  which is used by the FM demodulator.

Only the Python standard library (``math`` and ``cmath``) is used.
"""

from __future__ import annotations

import cmath
import math

__all__ = [
    "dft",
    "idft",
    "magnitude_spectrum",
    "power_spectrum",
    "power_spectrum_db",
    "frequencies",
    "dominant_frequency",
    "spectral_centroid",
    "hilbert",
]


def dft(samples):
    """Return the discrete Fourier transform of ``samples``.

    Naive O(N^2) implementation.  ``samples`` may be a sequence of real or
    complex numbers of any length.  Returns a list of ``N`` complex bins::

        X[k] = sum_{n=0}^{N-1} x[n] * exp(-2j*pi*k*n/N)
    """
    n = len(samples)
    out = []
    for k in range(n):
        acc = 0j
        for t in range(n):
            acc += samples[t] * cmath.exp(-2j * math.pi * k * t / n)
        out.append(acc)
    return out


def idft(spectrum):
    """Return the inverse discrete Fourier transform of ``spectrum``.

    Valid for any length ``N``::

        x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(2j*pi*k*n/N)
    """
    n = len(spectrum)
    out = []
    for t in range(n):
        acc = 0j
        for k in range(n):
            acc += spectrum[k] * cmath.exp(2j * math.pi * k * t / n)
        out.append(acc / n)
    return out


def magnitude_spectrum(samples):
    """Return the magnitude ``|X[k]|`` of the DFT of ``samples``."""
    return [abs(x) for x in dft(samples)]


def power_spectrum(samples):
    """Return the power spectrum ``|X[k]|^2 / N`` of ``samples``."""
    n = len(samples)
    if n == 0:
        return []
    return [abs(x) ** 2 / n for x in dft(samples)]


def power_spectrum_db(samples, floor=-300.0):
    """Return the power spectrum of ``samples`` in decibels.

    Each bin is ``10*log10(|X[k]|^2 / N)`` and is clamped to ``floor`` so that
    empty (zero-power) bins stay finite.
    """
    out = []
    for value in power_spectrum(samples):
        if value <= 0.0:
            out.append(floor)
        else:
            out.append(max(10.0 * math.log10(value), floor))
    return out


def frequencies(n, sample_rate=1.0):
    """Return the ``n`` bin frequencies: ``k * sample_rate / n``."""
    return [k * sample_rate / n for k in range(n)]


def dominant_frequency(samples, sample_rate=1.0):
    """Return the frequency (Hz) of the strongest bin in ``0 .. n//2``.

    Only the non-negative half of the spectrum is searched, which is where the
    energy of a real signal lives.
    """
    n = len(samples)
    if n == 0:
        raise ValueError("dominant_frequency requires at least one sample")
    mags = magnitude_spectrum(samples)
    limit = n // 2
    best = 0
    best_val = -1.0
    for k in range(limit + 1):
        if mags[k] > best_val:
            best_val = mags[k]
            best = k
    return best * sample_rate / n


def spectral_centroid(samples, sample_rate=1.0):
    """Return the power-weighted mean frequency of ``samples``.

    Only the non-negative half of the spectrum contributes.  Returns ``0.0``
    for a signal with no energy.
    """
    n = len(samples)
    if n == 0:
        raise ValueError("spectral_centroid requires at least one sample")
    power = [abs(x) ** 2 for x in dft(samples)]
    freqs = frequencies(n, sample_rate)
    total = 0.0
    weighted = 0.0
    for k in range(n // 2 + 1):
        total += power[k]
        weighted += freqs[k] * power[k]
    if total == 0.0:
        return 0.0
    return weighted / total


def hilbert(samples):
    """Return the analytic signal of ``samples`` (the Hilbert transform).

    The analytic signal has zero energy at negative frequencies and twice the
    energy at positive frequencies, so for a real tone ``cos`` it returns
    ``cos + 1j*sin`` (approximated on the discrete grid).
    """
    n = len(samples)
    if n == 0:
        return []
    spectrum = dft(samples)
    shaped = [0j] * n
    if n % 2 == 0:
        shaped[0] = spectrum[0]
        shaped[n // 2] = spectrum[n // 2]
        for k in range(1, n // 2):
            shaped[k] = 2.0 * spectrum[k]
    else:
        shaped[0] = spectrum[0]
        for k in range(1, (n + 1) // 2):
            shaped[k] = 2.0 * spectrum[k]
    return idft(shaped)
