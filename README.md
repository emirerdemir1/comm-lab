# comm-lab

[![tests](https://github.com/emirerdemir1/comm-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/emirerdemir1/comm-lab/actions/workflows/tests.yml)

**Dependency-free digital and analog communication simulation, written from scratch.**

`comm-lab` is a small, pure-Python toolkit for modulation and demodulation, an
AWGN channel parameterised by `Eb/N0`, Monte-Carlo bit-error-rate simulation,
and a hand-written discrete Fourier transform for spectra. Everything is
implemented by hand using only the Python standard library — no NumPy, no SciPy,
no Matplotlib. It is useful as a reference implementation, a teaching aid, and a
lightweight command-line tool for quick link-budget experiments.

- Pure standard library: `math`, `cmath`, `random`, `csv`, `json`, `argparse`, `pathlib`.
- Python 3.9+ compatible.
- Analog: AM DSB-LC and FM, with modulation-index and Carson's-rule helpers.
- Digital: ASK, FSK, BPSK and Gray-coded QPSK modulators and demodulators.
- AWGN channel parameterised by `Eb/N0`, driven by a seeded RNG for reproducible runs.
- Monte-Carlo BER simulation and a BER-vs-`Eb/N0` table with an optional theory column.
- A naive O(N^2) DFT (no dependency on any other repository) used for spectra and
  for the Hilbert transform behind the FM demodulator.
- A CLI (`ber`, `spectrum`, `modulate`) that writes CSV and JSON.

## Modules

| Module | Contents |
| --- | --- |
| `comm_lab/spectrum.py` | `dft`, `idft`, `magnitude_spectrum`, `power_spectrum`, `power_spectrum_db`, `frequencies`, `dominant_frequency`, `spectral_centroid`, `hilbert` |
| `comm_lab/filters.py` | `moving_average`, `convolve` |
| `comm_lab/modulation.py` | `am_modulate`, `am_demodulate`, `am_modulation_index`, `fm_modulate`, `fm_demodulate`, `fm_modulation_index`, `carson_bandwidth`, `ask_modulate`, `ask_demodulate`, `fsk_modulate`, `fsk_demodulate`, `fsk_is_orthogonal`, `bpsk_modulate`, `bpsk_demodulate`, `qpsk_modulate`, `qpsk_demodulate`, `QPSK_MAP`, `DIGITAL_SCHEMES` |
| `comm_lab/channel.py` | `noise_variance`, `add_awgn`, `average_power`, `snr_db`, `add_awgn_snr` |
| `comm_lab/ber.py` | `random_bits`, `count_errors`, `bpsk_ber_theory`, `qpsk_ber_theory`, `theory_ber`, `simulate_ber`, `ber_vs_ebn0`, `format_ber_table` |
| `comm_lab/cli.py` | `build_parser`, `main` — the `ber`, `spectrum` and `modulate` subcommands |
| `comm_lab/__main__.py` | Enables `python -m comm_lab` |

## The DFT formula

```
        N-1
X[k] =  sum  x[n] * exp(-2j * pi * k * n / N)          forward DFT
        n=0

        1   N-1
x[n] = ---  sum  X[k] * exp(+2j * pi * k * n / N)      inverse DFT
        N   k=0
```

The same transform is used to build spectra and to compute the analytic signal
for FM demodulation: the spectrum is zeroed at negative frequencies and doubled
at positive frequencies before the inverse transform.

## Installation

```bash
pip install .
```

or, for development, simply run from the repository root without installing:

```bash
python -m comm_lab --help
```

## Command line usage

### `ber` — Monte-Carlo BER vs `Eb/N0`

Builds random bits, modulates them, pushes the waveform through an AWGN channel
for each `Eb/N0` point, demodulates, and counts the bit errors. Writes `ber.csv`
(`scheme,eb_n0_db,bits,errors,ber[,theory]`) and `summary.json`.

```bash
python -m comm_lab ber --scheme bpsk --bits 20000 --ebn0 0,2,4,6,8 --seed 42 --theory --out out/ber
```

Real output:

```text
comm-lab ber
  scheme     : bpsk
  bits/point : 20000
  sps        : 8
  seed       : 42

Eb/N0 (dB)        bits   errors           BER        theory
       0.00      20000     1575     7.875e-02     7.865e-02
       2.00      20000      763     3.815e-02     3.751e-02
       4.00      20000      274     1.370e-02     1.250e-02
       6.00      20000       48     2.400e-03     2.388e-03
       8.00      20000        3     1.500e-04     1.909e-04

  wrote      : out\ber\ber.csv
  wrote      : out\ber\summary.json
```

The generated `ber.csv`:

```text
scheme,eb_n0_db,bits,errors,ber,theory
bpsk,0.0,20000,1575,0.07875,0.07864960352514255
bpsk,2.0,20000,763,0.03815,0.03750612835892598
bpsk,4.0,20000,274,0.0137,0.012500818040737565
bpsk,6.0,20000,48,0.0024,0.0023882907809328075
bpsk,8.0,20000,3,0.00015,0.00019090777407599314
```

The measured BER tracks the `Q(sqrt(2*Eb/N0))` theory curve closely, and any
scheme in the registry can be selected with `--scheme`:

```bash
python -m comm_lab ber --scheme qpsk --bits 20000 --ebn0 0,4,8 --seed 7 --out out/ber_qpsk
python -m comm_lab ber --scheme fsk  --bits 20000 --ebn0 0,4,8 --seed 7 --out out/ber_fsk
python -m comm_lab ber --scheme ask  --bits 20000 --ebn0 0,4,8 --seed 7 --out out/ber_ask
```

### `spectrum` — DFT magnitude spectrum of a modulated frame

Modulates a random frame, takes its hand-written DFT, and writes `spectrum.csv`
(`frequency_hz,magnitude_db`) plus `summary.json`.

```bash
python -m comm_lab spectrum --scheme bpsk --bits 32 --sps 8 --seed 1 --out out/spectrum
```

Real output:

```text
comm-lab spectrum
  scheme            : bpsk
  samples           : 256
  sample_rate       : 1
  dominant_frequency: 0.277344
  strongest peaks   :
    0.277344     Hz    29.535 dB
    0.222656     Hz    29.535 dB
    0.261719     Hz    28.749 dB
  wrote             : out\spectrum\spectrum.csv
  wrote             : out\spectrum\summary.json
```

The BPSK carrier is two cycles per symbol over eight samples per symbol, so the
spectrum is concentrated around `2/8 = 0.25` cycles/sample, as the peaks show.

The first few lines of `spectrum.csv`:

```text
frequency_hz,magnitude_db
0.0,-300.0
0.00390625,-5.223191042708832
0.0078125,-11.145134338374813
```

The generated `summary.json`:

```json
{
  "scheme": "bpsk",
  "samples": 256,
  "sample_rate": 1.0,
  "dominant_frequency": 0.27734375,
  "peaks": [
    {
      "frequency_hz": 0.27734375,
      "magnitude_db": 29.53467507680282
    },
    {
      "frequency_hz": 0.22265625,
      "magnitude_db": 29.53467507680279
    },
    {
      "frequency_hz": 0.26171875,
      "magnitude_db": 28.749246930662977
    }
  ]
}
```

### `modulate` — generate a waveform

Writes `waveform.csv` (`index,value`) and `summary.json` for any analog or
digital scheme.

```bash
python -m comm_lab modulate --scheme am --samples 400 --sample-rate 400 --carrier-freq 50 --message-freq 5 --modulation-index 0.5 --out out/modulate
```

Real output:

```text
comm-lab modulate
  scheme        : am
  samples       : 400
  sample_rate   : 400
  peak_amplitude: 1.5000
  carrier_freq  : 50
  message_freq  : 5
  wrote         : out\modulate\waveform.csv
  wrote         : out\modulate\summary.json
```

With a modulation index of `0.5` and unit carrier, the peak envelope is
`1 + 0.5 = 1.5`, which is exactly what `peak_amplitude` reports.

The generated `summary.json`:

```json
{
  "scheme": "am",
  "samples": 400,
  "sample_rate": 400.0,
  "peak_amplitude": 1.5,
  "modulation_index": 0.5,
  "carrier_freq": 50.0,
  "message_freq": 5.0
}
```

The first few lines of `waveform.csv`:

```text
index,value
0,1.5
1,1.0595702846691013
2,9.147157407899256e-17
```

## Worked example

`Eb/N0 = 6 dB` for BPSK, compared against the closed form
`BER = Q(sqrt(2 * Eb/N0))`:

```text
Eb/N0            = 6 dB
Eb/N0 (linear)   = 10^(6/10)      = 3.981
argument         = sqrt(2 * 3.981) = 2.821
theoretical BER  = Q(2.821)        = 0.00239
20000-bit run    : 48 errors       = 0.00240
```

The simulation matches the theory to within statistical noise, which is exactly
what the `--theory` column of the `ber` command checks.

## Library usage

```python
import random

from comm_lab.modulation import bpsk_modulate, bpsk_demodulate, carson_bandwidth
from comm_lab.channel import add_awgn
from comm_lab.ber import simulate_ber, random_bits, bpsk_ber_theory

# A noiseless BPSK link recovers every bit.
bits = [0, 1, 1, 0, 1, 0, 0, 1]
wave = bpsk_modulate(bits, sps=8, carrier_cycles=2.0)
assert bpsk_demodulate(wave, sps=8, carrier_cycles=2.0) == bits

# Carson's-rule bandwidth: delta_f = 5000 Hz, f_m = 1000 Hz -> 12000 Hz.
print(carson_bandwidth(5000.0, 1000.0))      # -> 12000.0

# One BER point; the energy per bit is measured from the waveform.
payload = random_bits(4000, random.Random(1))
result = simulate_ber("bpsk", payload, 6.0, seed=99, sps=8, carrier_cycles=2.0)
print(result["ber"], bpsk_ber_theory(6.0))   # measured ~0.0024, theory ~0.00239
```

## Tests

The test suite covers the DFT/Parseval identities, the Hilbert transform, the
moving-average filter, hand-computed AM modulation index and Carson bandwidth
values, FM tone recovery, noiseless round-trips for ASK/FSK/BPSK/QPSK, the Gray
coding property of QPSK, the AWGN noise-variance and SNR helpers, that BPSK BER
falls as `Eb/N0` rises and matches theory, that a noiseless channel gives zero
bit errors, and the CLI. Run it with:

```bash
python -m unittest discover -s tests -t .
```

Expected result:

```text
Ran 119 tests in ...s

OK
```

On Windows PowerShell, `unittest` writes its progress to stderr, so the shell
may report a non-zero exit code even when the run ends with `OK`; trust the
`OK` line.

## License

MIT License. See [LICENSE](LICENSE).

Copyright (c) 2026 Emir Erdemir.

## Related repositories

- [signal-lab](https://github.com/emirerdemir1/signal-lab)
- [rlc-response](https://github.com/emirerdemir1/rlc-response)
- [filter-design](https://github.com/emirerdemir1/filter-design)
