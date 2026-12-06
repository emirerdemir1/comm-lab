"""Analog and digital modulation and demodulation written from scratch.

Analog schemes:

* :func:`am_modulate` / :func:`am_demodulate` — AM DSB-LC (full carrier) with a
  configurable modulation index;
* :func:`fm_modulate` / :func:`fm_demodulate` — angle modulation with a
  frequency-sensitivity constant, plus Carson's-rule bandwidth helpers.

Digital schemes (all coherent or matched-filter receivers, parameterised in
samples per symbol ``sps`` and integer carrier ``cycles`` per symbol):

* :func:`ask_modulate` / :func:`ask_demodulate` — binary amplitude shift keying;
* :func:`fsk_modulate` / :func:`fsk_demodulate` — binary frequency shift keying;
* :func:`bpsk_modulate` / :func:`bpsk_demodulate` — binary phase shift keying;
* :func:`qpsk_modulate` / :func:`qpsk_demodulate` — Gray-coded quadrature PSK.

Only the Python standard library is used.
"""

from __future__ import annotations

import cmath
import math

from .filters import moving_average
from .spectrum import hilbert

__all__ = [
    "TWO_PI",
    "am_modulation_index",
    "am_modulate",
    "am_demodulate",
    "fm_modulation_index",
    "carson_bandwidth",
    "fm_modulate",
    "fm_demodulate",
    "ask_modulate",
    "ask_demodulate",
    "fsk_is_orthogonal",
    "fsk_modulate",
    "fsk_demodulate",
    "bpsk_modulate",
    "bpsk_demodulate",
    "qpsk_modulate",
    "qpsk_demodulate",
    "QPSK_MAP",
    "DIGITAL_SCHEMES",
]

TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Analog: AM DSB-LC
# ---------------------------------------------------------------------------


def am_modulation_index(peak_message_amplitude, carrier_amplitude):
    """Return the AM modulation index ``mu = A_m / A_c``.

    ``peak_message_amplitude`` is the peak of the message signal and
    ``carrier_amplitude`` the carrier amplitude ``A_c``.
    """
    if carrier_amplitude <= 0.0:
        raise ValueError("carrier_amplitude must be positive")
    return abs(peak_message_amplitude) / carrier_amplitude


def am_modulate(
    message,
    carrier_freq,
    sample_rate,
    modulation_index=0.5,
    carrier_amplitude=1.0,
):
    """Return an AM DSB-LC (full-carrier) waveform.

    ``s[n] = A_c * (1 + mu * m[n]) * cos(2*pi*f_c*n/fs)`` where ``message`` is
    assumed normalised so that ``|m| <= 1`` and ``mu`` is the modulation index.
    """
    if sample_rate <= 0.0:
        raise ValueError("sample_rate must be positive")
    if modulation_index < 0.0:
        raise ValueError("modulation_index must be >= 0")
    if carrier_amplitude <= 0.0:
        raise ValueError("carrier_amplitude must be positive")
    out = []
    for n, m in enumerate(message):
        envelope = carrier_amplitude * (1.0 + modulation_index * m)
        out.append(envelope * math.cos(TWO_PI * carrier_freq * n / sample_rate))
    return out


def am_demodulate(
    signal,
    carrier_freq,
    sample_rate,
    modulation_index=0.5,
    carrier_amplitude=1.0,
):
    """Coherently demodulate an AM DSB-LC signal and return the message.

    The signal is mixed down by the carrier and low-pass filtered with a
    moving average over one carrier period, then the DC term ``A_c`` is removed
    and the result scaled by ``A_c * mu``.
    """
    if sample_rate <= 0.0:
        raise ValueError("sample_rate must be positive")
    if modulation_index <= 0.0:
        raise ValueError("modulation_index must be positive")
    if carrier_amplitude <= 0.0:
        raise ValueError("carrier_amplitude must be positive")
    window = max(1, int(round(sample_rate / carrier_freq)))
    mixed = [
        2.0 * signal[n] * math.cos(TWO_PI * carrier_freq * n / sample_rate)
        for n in range(len(signal))
    ]
    smoothed = moving_average(mixed, window)
    scale = carrier_amplitude * modulation_index
    return [(v - carrier_amplitude) / scale for v in smoothed]


# ---------------------------------------------------------------------------
# Analog: FM
# ---------------------------------------------------------------------------


def fm_modulation_index(peak_deviation, message_frequency):
    """Return the FM modulation index ``beta = delta_f / f_m``."""
    if message_frequency <= 0.0:
        raise ValueError("message_frequency must be positive")
    return abs(peak_deviation) / message_frequency


def carson_bandwidth(peak_deviation, message_frequency):
    """Return Carson's-rule bandwidth ``2 * (delta_f + f_m)``.

    Frequencies are in the same unit (Hz by convention).  ``delta_f`` is the
    peak frequency deviation and ``f_m`` the highest message frequency.
    """
    if message_frequency <= 0.0:
        raise ValueError("message_frequency must be positive")
    return 2.0 * (abs(peak_deviation) + message_frequency)


def fm_modulate(
    message,
    carrier_freq,
    sample_rate,
    freq_sensitivity,
    carrier_amplitude=1.0,
):
    """Return an FM waveform.

    The instantaneous frequency is ``f_c + k_f * m[n]`` where ``k_f`` is
    ``freq_sensitivity``; the phase is accumulated sample by sample.
    """
    if sample_rate <= 0.0:
        raise ValueError("sample_rate must be positive")
    if carrier_amplitude <= 0.0:
        raise ValueError("carrier_amplitude must be positive")
    phase = 0.0
    out = []
    for m in message:
        phase += TWO_PI * (carrier_freq + freq_sensitivity * m) / sample_rate
        out.append(carrier_amplitude * math.cos(phase))
    return out


def fm_demodulate(signal, carrier_freq, sample_rate, freq_sensitivity):
    """Return the message recovered from an FM signal.

    The analytic signal (via :func:`comm_lab.spectrum.hilbert`) gives the
    instantaneous phase; the phase is unwrapped, differentiated and scaled back
    to the message by ``(f_inst - f_c) / k_f``.
    """
    if sample_rate <= 0.0:
        raise ValueError("sample_rate must be positive")
    if freq_sensitivity == 0.0:
        raise ValueError("freq_sensitivity must be non-zero")
    analytic = hilbert(signal)
    phase = _unwrap([cmath.phase(z) for z in analytic])
    n = len(phase)
    inst = [0.0] * n
    for i in range(1, n):
        inst[i] = (phase[i] - phase[i - 1]) * sample_rate / TWO_PI
    if n >= 2:
        inst[0] = inst[1]
    return [(f - carrier_freq) / freq_sensitivity for f in inst]


def _unwrap(phases):
    """Unwrap a phase sequence into a continuous branch (values in radians)."""
    if not phases:
        return []
    out = [phases[0]]
    for value in phases[1:]:
        delta = value - out[-1]
        delta = (delta + math.pi) % TWO_PI - math.pi
        out.append(out[-1] + delta)
    return out


# ---------------------------------------------------------------------------
# Digital helpers
# ---------------------------------------------------------------------------


def _cosine_table(cycles, sps):
    return [math.cos(TWO_PI * cycles * n / sps) for n in range(sps)]


def _sine_table(cycles, sps):
    return [math.sin(TWO_PI * cycles * n / sps) for n in range(sps)]


def _validate_sps(sps):
    if sps < 1:
        raise ValueError("sps must be >= 1, got %d" % sps)


# ---------------------------------------------------------------------------
# Digital: ASK
# ---------------------------------------------------------------------------


def ask_modulate(bits, sps=8, carrier_cycles=2.0, amplitude=1.0, off=0.0):
    """Binary amplitude-shift-keyed waveform.

    Bit ``1`` sends amplitude ``amplitude`` and bit ``0`` sends amplitude
    ``off`` (default ``0.0``, i.e. on-off keying) on a cosine carrier.
    """
    _validate_sps(sps)
    cos_t = _cosine_table(carrier_cycles, sps)
    out = []
    for bit in bits:
        level = amplitude if int(bit) == 1 else off
        out.extend(level * c for c in cos_t)
    return out


def ask_demodulate(signal, sps=8, carrier_cycles=2.0, amplitude=1.0, off=0.0):
    """Recover bits from an ASK waveform by coherent correlation.

    The decision threshold is the midpoint between the two correlation levels
    ``off*sps/2`` and ``amplitude*sps/2``.
    """
    _validate_sps(sps)
    cos_t = _cosine_table(carrier_cycles, sps)
    threshold = (amplitude + off) * sps / 4.0
    bits = []
    for k in range(len(signal) // sps):
        base = k * sps
        r = sum(signal[base + n] * cos_t[n] for n in range(sps))
        bits.append(1 if r > threshold else 0)
    return bits


# ---------------------------------------------------------------------------
# Digital: FSK
# ---------------------------------------------------------------------------


def fsk_is_orthogonal(sps, cycles0, cycles1):
    """Return whether two integer FSK tones are orthogonal over a symbol.

    With integer cycles per symbol the tones are orthogonal exactly when
    neither ``cycles0 - cycles1`` nor ``cycles0 + cycles1`` is a multiple of
    ``sps``.
    """
    _validate_sps(sps)
    for value in (cycles0 - cycles1, cycles0 + cycles1):
        if abs(value - round(value)) < 1e-9 and int(round(value)) % sps == 0:
            return False
    return True


def fsk_modulate(bits, sps=8, cycles0=2.0, cycles1=4.0, amplitude=1.0):
    """Binary frequency-shift-keyed waveform.

    Bit ``0`` uses ``cycles0`` carrier cycles per symbol and bit ``1`` uses
    ``cycles1``.  Choose integers and a compatible ``sps`` for orthogonality
    (see :func:`fsk_is_orthogonal`).
    """
    _validate_sps(sps)
    wave0 = [amplitude * math.cos(TWO_PI * cycles0 * n / sps) for n in range(sps)]
    wave1 = [amplitude * math.cos(TWO_PI * cycles1 * n / sps) for n in range(sps)]
    out = []
    for bit in bits:
        out.extend(wave0 if int(bit) == 0 else wave1)
    return out


def fsk_demodulate(signal, sps=8, cycles0=2.0, cycles1=4.0, amplitude=1.0):
    """Recover bits from an FSK waveform by comparing two matched filters."""
    _validate_sps(sps)
    wave0 = _cosine_table(cycles0, sps)
    wave1 = _cosine_table(cycles1, sps)
    bits = []
    for k in range(len(signal) // sps):
        base = k * sps
        r0 = sum(signal[base + n] * wave0[n] for n in range(sps))
        r1 = sum(signal[base + n] * wave1[n] for n in range(sps))
        bits.append(0 if r0 >= r1 else 1)
    return bits


# ---------------------------------------------------------------------------
# Digital: BPSK
# ---------------------------------------------------------------------------


def bpsk_modulate(bits, sps=8, carrier_cycles=2.0, amplitude=1.0):
    """Binary phase-shift-keyed waveform.

    Bit ``0`` maps to ``+1`` and bit ``1`` to ``-1``, used to scale a cosine
    carrier.
    """
    _validate_sps(sps)
    cos_t = _cosine_table(carrier_cycles, sps)
    out = []
    for bit in bits:
        sign = 1.0 if int(bit) == 0 else -1.0
        out.extend(amplitude * sign * c for c in cos_t)
    return out


def bpsk_demodulate(signal, sps=8, carrier_cycles=2.0, amplitude=1.0):
    """Recover bits from a BPSK waveform by coherent correlation.

    A non-negative correlator output is decoded as bit ``0`` and a negative one
    as bit ``1``.
    """
    _validate_sps(sps)
    cos_t = _cosine_table(carrier_cycles, sps)
    bits = []
    for k in range(len(signal) // sps):
        base = k * sps
        r = sum(signal[base + n] * cos_t[n] for n in range(sps))
        bits.append(0 if r >= 0.0 else 1)
    return bits


# ---------------------------------------------------------------------------
# Digital: QPSK
# ---------------------------------------------------------------------------

#: Gray-coded QPSK mapping from a bit pair ``(b0, b1)`` to ``(I, Q)``.
QPSK_MAP = {
    (0, 0): (1.0, 1.0),
    (0, 1): (-1.0, 1.0),
    (1, 1): (-1.0, -1.0),
    (1, 0): (1.0, -1.0),
}

_QPSK_INV = {v: k for k, v in QPSK_MAP.items()}


def qpsk_modulate(bits, sps=8, carrier_cycles=2.0, amplitude=1.0):
    """Gray-coded QPSK waveform.

    Consumes bits two at a time and transmits
    ``amplitude * (I*cos - Q*sin)`` over one symbol.
    """
    _validate_sps(sps)
    if len(bits) % 2 != 0:
        raise ValueError("qpsk requires an even number of bits")
    cos_t = _cosine_table(carrier_cycles, sps)
    sin_t = _sine_table(carrier_cycles, sps)
    out = []
    for i in range(0, len(bits), 2):
        pair = (int(bits[i]), int(bits[i + 1]))
        if pair not in QPSK_MAP:
            raise ValueError("invalid bit pair %r" % (pair,))
        i_val, q_val = QPSK_MAP[pair]
        for n in range(sps):
            out.append(amplitude * (i_val * cos_t[n] - q_val * sin_t[n]))
    return out


def qpsk_demodulate(signal, sps=8, carrier_cycles=2.0, amplitude=1.0):
    """Recover bits from a QPSK waveform by I/Q correlation.

    The sign of the in-phase correlator gives ``I`` and the sign of the
    quadrature correlator gives ``Q``; the pair is then Gray-decoded.
    """
    _validate_sps(sps)
    cos_t = _cosine_table(carrier_cycles, sps)
    sin_t = _sine_table(carrier_cycles, sps)
    bits = []
    for k in range(len(signal) // sps):
        base = k * sps
        in_phase = sum(signal[base + n] * cos_t[n] for n in range(sps))
        quadrature = sum(signal[base + n] * sin_t[n] for n in range(sps))
        i_val = 1.0 if in_phase >= 0.0 else -1.0
        q_val = 1.0 if quadrature < 0.0 else -1.0
        bits.extend(_QPSK_INV[(i_val, q_val)])
    return bits


# ---------------------------------------------------------------------------
# Registry used by the BER simulator
# ---------------------------------------------------------------------------

#: Digital schemes: modulation, demodulation, bits per symbol.
DIGITAL_SCHEMES = {
    "bpsk": {"modulate": bpsk_modulate, "demodulate": bpsk_demodulate, "bits_per_symbol": 1},
    "qpsk": {"modulate": qpsk_modulate, "demodulate": qpsk_demodulate, "bits_per_symbol": 2},
    "ask": {"modulate": ask_modulate, "demodulate": ask_demodulate, "bits_per_symbol": 1},
    "fsk": {"modulate": fsk_modulate, "demodulate": fsk_demodulate, "bits_per_symbol": 1},
}
