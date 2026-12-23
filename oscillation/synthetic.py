"""
Synthetic PMU-style signals, so the toolkit can be run without any real measurements.

Each signal is a constant level, a slow drift, measurement noise, and a few oscillations placed at
KNOWN frequencies and times. Because the right answer is known, the tests can check the toolkit
finds it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spectral import FS


@dataclass(frozen=True)
class Event:
    freq: float          # Hz
    amplitude: float
    start_min: float
    end_min: float


@dataclass(frozen=True)
class Spec:
    id: str
    unit: str
    channel: str
    kind: str
    level: float
    noise: float
    drift: float = 0.0
    events: tuple[Event, ...] = field(default_factory=tuple)


SPECS = (
    Spec("unit-a-voltage", "A", "Voltage, phase A", "voltage", 132.0, 0.010, 0.05,
         (Event(0.40, 0.09, 20, 35),)),
    Spec("unit-a-power", "A", "Active power", "power", 85.0, 0.030, 0.10,
         (Event(1.30, 0.20, 5, 25), Event(0.25, 0.25, 35, 50))),
    Spec("unit-b-current", "B", "Current, phase C", "current", 410.0, 0.040, 0.10,
         (Event(7.50, 0.18, 10, 30), Event(2.40, 0.22, 40, 55))),
    Spec("unit-b-quiet", "B", "Voltage, positive sequence", "voltage", 131.5, 0.010, 0.05),
)


def make_signal(spec: Spec, minutes: int = 60, fs: float = FS, seed: int = 7) -> np.ndarray:
    # crc32, not hash(): Python's hash of a string changes from run to run
    from zlib import crc32
    rng = np.random.default_rng([seed, crc32(spec.id.encode())])
    n = int(minutes * 60 * fs)
    t = np.arange(n) / fs
    x = spec.level + spec.drift * np.sin(2 * np.pi * t / 1800) + rng.normal(0, spec.noise, n)
    for e in spec.events:
        on = (t >= e.start_min * 60) & (t < e.end_min * 60)
        x[on] += e.amplitude * np.sin(2 * np.pi * e.freq * t[on])
    return x
