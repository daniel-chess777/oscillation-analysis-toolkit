"""
    python -m oscillation --synthetic              made-up signals with known oscillations
    python -m oscillation measurements.csv         your own file: a time column, then one column per signal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import report, synthetic
from .spectral import BANDS, FS, analyse_signal


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="oscillation", description="Find the dominant oscillations in PMU signals.")
    ap.add_argument("csv", nargs="?", type=Path, help="CSV with a time column and one column per signal")
    ap.add_argument("--synthetic", action="store_true", help="analyse generated signals instead of a file")
    ap.add_argument("--time-column", default="DateTime")
    ap.add_argument("--fs", type=float, default=FS, help="samples per second (default 60)")
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--viewer", type=Path, help="also write JSON for viewer/index.html to this folder")
    a = ap.parse_args(argv)
    if bool(a.csv) == a.synthetic:
        ap.error("give a CSV file or --synthetic (one of the two)")

    if a.synthetic:
        signals = {s.id: (synthetic.make_signal(s, fs=a.fs),
                          {"id": s.id, "unit": s.unit, "channel": s.channel, "kind": s.kind})
                   for s in synthetic.SPECS}
    else:
        df = pd.read_csv(a.csv)
        cols = [c for c in df.columns if c != a.time_column and pd.api.types.is_numeric_dtype(df[c])
                and df[c].notna().sum() > 10]
        signals = {c: (df[c].to_numpy(), {"id": report.slug(c), "unit": "1", "channel": c, "kind": "signal"})
                   for c in cols}
    if not signals:
        ap.error("no usable numeric signals found")

    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (values, _) in signals.items():
        res = results[name] = analyse_signal(values, a.fs)
        report.signal_page(name, res, a.out)
        i = res["full"]["dominant"]
        peak = res["full"]["peaks"][i]
        print(f"{name:<28} dominant band {BANDS[i].label:<13} peak {peak[0]:.2f} Hz")
    report.index_page(list(results), a.out)
    report.summary(results).to_csv(a.out / "summary.csv", index=False)
    if a.viewer:
        report.write_viewer([report.viewer_json(signals[n][1], r) for n, r in results.items()], a.viewer)
    print(f"Open {a.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
