"""comm-lab: dependency-free digital and analog communication simulation.

A small, standard-library-only toolkit for modulation and demodulation, an
AWGN channel parameterised by :math:`E_b/N_0`, Monte-Carlo bit-error-rate
simulation, and a hand-written discrete Fourier transform for spectra.

Author: Emir Erdemir
"""

from __future__ import annotations

from . import ber, channel, filters, modulation, spectrum

__all__ = ["ber", "channel", "filters", "modulation", "spectrum"]
__version__ = "0.1.0"
