"""Small time-domain signal utilities written from scratch.

Provides a causal moving-average smoother (used by the AM and FM
demodulators) and full linear convolution.  Only the Python standard library
is used.
"""

from __future__ import annotations

__all__ = ["moving_average", "convolve"]


def moving_average(samples, window):
    """Return the causal moving average of ``samples`` over ``window`` taps.

    The first ``window - 1`` output samples average only the samples seen so
    far, so the result always has the same length as the input.  ``window`` must
    be at least one.
    """
    if window < 1:
        raise ValueError("window must be >= 1, got %d" % window)
    out = []
    acc = 0.0
    for i, value in enumerate(samples):
        acc += value
        if i >= window:
            acc -= samples[i - window]
        count = window if i >= window - 1 else i + 1
        out.append(acc / count)
    return out


def convolve(a, b):
    """Return the full linear convolution of ``a`` and ``b``."""
    if not a or not b:
        return []
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out
