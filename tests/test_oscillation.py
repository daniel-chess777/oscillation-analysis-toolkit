import numpy as np
import pytest

from oscillation import analyse_signal, split_windows
from oscillation.__main__ import main
from oscillation.spectral import BANDS, FS, SEGMENT, clean
from oscillation.synthetic import SPECS, make_signal

RESOLUTION = FS / SEGMENT


@pytest.mark.parametrize("freq,band", [(0.4, 1), (1.3, 2), (7.5, 3)])
def test_finds_a_known_oscillation(freq, band):
    t = np.arange(int(300 * FS)) / FS
    x = 100 + 0.2 * np.sin(2 * np.pi * freq * t) + np.random.default_rng(1).normal(0, 0.02, t.size)
    full = analyse_signal(x)["full"]
    assert full["dominant"] == band
    assert abs(full["peaks"][band][0] - freq) <= RESOLUTION


@pytest.mark.parametrize("spec", [s for s in SPECS if s.events], ids=lambda s: s.id)
def test_each_event_shows_up_in_its_own_windows(spec):
    windows = analyse_signal(make_signal(spec))["windows"]
    assert len(windows) == 12
    for e in spec.events:
        band = next(i for i, b in enumerate(BANDS) if b.fmin <= e.freq < b.fmax)
        for i in range(int(e.start_min // 5), int(e.end_min // 5)):
            assert windows[i]["dominant"] == band
            assert abs(windows[i]["peaks"][band][0] - e.freq) <= RESOLUTION


def test_gaps_are_interpolated_not_zeroed():
    x = np.array([10.0, np.nan, 12.0])
    assert clean(x).tolist() == [10.0, 11.0, 12.0]
    with pytest.raises(ValueError):
        clean([np.nan, np.nan])


def test_only_whole_windows_are_used():
    assert len(split_windows(np.zeros(int(FS * 700)))) == 2


def test_csv_run(tmp_path):
    import pandas as pd
    n = int(FS * 600)
    t = np.arange(n) / FS
    pd.DataFrame({"DateTime": t, "signal one": 5 + np.sin(2 * np.pi * 2 * t)}).to_csv(tmp_path / "m.csv", index=False)
    assert main([str(tmp_path / "m.csv"), "--out", str(tmp_path / "o"), "--viewer", str(tmp_path / "v")]) == 0
    assert (tmp_path / "o" / "index.html").is_file() and (tmp_path / "o" / "signal-one.html").is_file()
    assert (tmp_path / "v" / "signal-one.json").is_file()
