# Oscillation Analysis Toolkit

Finds the dominant oscillations hidden in power-grid signals.

**[Try the live demo](https://danielavellaordonez.com/oscillation-demo/)**

![The viewer: one hour of signal coloured by dominant frequency band, and the power spectrum of one window](docs/viewer.png)

An oscillation on the grid is small next to the signal it rides on, so in a raw time series it looks
like noise. In the frequency domain it is a clear peak. This toolkit makes that peak easy to see.

I built the original during my 16-month co-op at Ontario's Independent Electricity System Operator
(IESO), working with telemetry from phasor measurement units (PMUs), to support alarm-threshold work.

> **About this repository.** This is a cleaned-up public version of the method. It contains no IESO
> data, station names or internal files. Everything here runs on synthetic signals.

## How it works

| Step | What happens | Why |
|---|---|---|
| 1. Load | Read one column per signal, 60 samples per second. Gaps are interpolated. | Filling gaps with zeros would add a step, which spreads power across every frequency. |
| 2. Window | Cut the hour into twelve five-minute windows. | A short oscillation shows up in its own window instead of being averaged away. |
| 3. Welch | Estimate each window's power spectrum from overlapping 1,024-sample segments. | Averaging segments gives a stable estimate, with points about 0.06 Hz apart. |
| 4. Peaks | Find the strongest peak in each of four bands and the band that dominates. | One number per band is something an engineer can act on. |

The four bands are 0.01-0.15 Hz, 0.15-1 Hz, 1-5 Hz and 5-15 Hz.

## Run it

```bash
pip install -r requirements.txt

python -m oscillation --synthetic          # made-up signals with known oscillations
python -m oscillation measurements.csv     # your own: a DateTime column, then one column per signal
```

Open `output/index.html` for a searchable list of signals with interactive charts. `output/summary.csv`
has every peak for every window.

For the web viewer in the screenshot:

```bash
python -m oscillation --synthetic --viewer viewer/data
python -m http.server --directory viewer       # then open http://localhost:8000
```

## Does it find the right answer?

The synthetic signals contain oscillations at known frequencies and times, so the tests can check:

```bash
python -m pytest
```

They confirm that each planted oscillation is found in the right band, in the right five-minute
windows, and within one frequency step (0.06 Hz) of its true value.

## Limits

- **Resolution:** 1,024-sample segments put frequency points 0.06 Hz apart, so the lowest band
  (0.01-0.15 Hz) is covered by only two of them. A longer segment (`SEGMENT` in `spectral.py`) would
  resolve slow oscillations better.
- **The dominant band is the one with the highest peak.** It says where the energy is, not whether the
  oscillation is dangerous. That is an engineer's call.
- **In a quiet window the dominant band means little.** Some band always has the highest peak, even when
  it is only noise, so check the peak power too.

## Layout

```
oscillation/spectral.py    windows, Welch's method, band peaks
oscillation/synthetic.py   test signals with known oscillations
oscillation/report.py      Plotly pages, searchable index, summary table, viewer JSON
viewer/                    the interactive web viewer
tests/                     checks against the known answers
```

Built by [Daniel Avella Ordonez](https://danielavellaordonez.com) with Python, NumPy, pandas, SciPy and Plotly.
