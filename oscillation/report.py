"""Outputs: a summary table, one Plotly page per signal, and JSON for the web viewer."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .spectral import BANDS, WINDOW_SECONDS

BUCKET = 30       # the viewer draws the min/max of every 30 samples (0.5 s), not 216,000 points


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "signal"


def summary(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        spans = [("full", res["full"])] + [(f"window {i + 1}", w) for i, w in enumerate(res["windows"])]
        for span, rec in spans:
            for i, (band, peak) in enumerate(zip(BANDS, rec["peaks"])):
                rows.append({"signal": name, "span": span, "band": band.label,
                             "peak_hz": peak[0] if peak else None, "peak_power": peak[1] if peak else None,
                             "dominant": i == rec["dominant"]})
    return pd.DataFrame(rows)


def signal_page(name: str, res: dict, out: Path) -> Path:
    """Time domain coloured by each window's dominant band, above the full-signal spectrum."""
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                        subplot_titles=("Time domain, coloured by dominant band", "Power spectrum (Welch)"))
    fs, x = res["fs"], res["values"]
    n = int(fs * WINDOW_SECONDS)
    step = max(1, x.size // 20000)
    for i, w in enumerate(res["windows"]):
        seg = x[i * n:(i + 1) * n:step]
        minutes = (np.arange(seg.size) * step + i * n) / fs / 60
        fig.add_scatter(x=minutes, y=seg, mode="lines", line=dict(width=1, color=BANDS[w["dominant"]].colour),
                        name=f"{i * 5}-{(i + 1) * 5} min: {BANDS[w['dominant']].label}", row=1, col=1)
    f, p = res["full"]["freqs"], res["full"]["psd"]
    keep = (f > 0) & (f <= BANDS[-1].fmax)
    fig.add_scatter(x=f[keep], y=p[keep], mode="lines", line=dict(color="#222"), name="PSD", row=2, col=1)
    for band, peak in zip(BANDS, res["full"]["peaks"]):
        fig.add_vrect(x0=band.fmin, x1=band.fmax, fillcolor=band.colour, opacity=0.12, line_width=0, row=2, col=1)
        if peak:
            fig.add_scatter(x=[peak[0]], y=[peak[1]], mode="markers", marker=dict(size=11, color=band.colour),
                            name=f"{band.label}: {peak[0]:.2f} Hz", row=2, col=1)
    fig.update_xaxes(title_text="Minutes", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", type="log", row=2, col=1)
    fig.update_yaxes(title_text="Magnitude", row=1, col=1)
    fig.update_yaxes(title_text="Power", type="log", row=2, col=1)
    fig.update_layout(title=html.escape(name), template="plotly_white", height=820)
    path = out / f"{slug(name)}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def index_page(names: list[str], out: Path) -> Path:
    """A searchable list of signals, so an engineer can jump straight to one of hundreds."""
    options = "\n".join(f'<option value="{slug(n)}.html">{html.escape(n)}</option>' for n in names)
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Oscillation analysis</title>
<style>body{{font:16px system-ui,sans-serif;margin:24px}}input,select{{width:100%;padding:8px;font-size:16px;box-sizing:border-box}}
input{{margin-bottom:8px}}iframe{{width:100%;height:860px;border:1px solid #ccc;margin-top:16px}}</style>
<h1>Oscillation analysis</h1><input id="q" placeholder="Search signals" aria-label="Search signals">
<select id="s" size="8" aria-label="Signals">{options}</select><iframe id="f" title="Signal charts"></iframe>
<script>
const q=document.getElementById("q"),s=document.getElementById("s"),f=document.getElementById("f"),all=[...s.options];
q.oninput=()=>s.replaceChildren(...all.filter(o=>o.text.toLowerCase().includes(q.value.toLowerCase())));
s.onchange=()=>f.src=s.value;if(all.length){{s.selectedIndex=0;s.onchange();}}
</script></html>"""
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def _viewer_spectrum(rec: dict, keep: np.ndarray) -> dict:
    return {"psd": [round(float(v), 3) for v in np.log10(np.maximum(rec["psd"][keep], 1e-30))],
            "peaks": [[round(p[0], 3), float(f"{p[1]:.4g}")] if p else [0, 0] for p in rec["peaks"]],
            "dom": rec["dominant"]}


def viewer_json(meta: dict, res: dict) -> dict:
    """One signal in the format viewer/index.html reads. meta: id, unit, channel, kind."""
    x = res["values"][: res["values"].size // BUCKET * BUCKET].reshape(-1, BUCKET)
    f = res["full"]["freqs"]
    keep = f <= BANDS[-1].fmax
    return {**meta, "fs": int(res["fs"]), "bucket": BUCKET, "n": int(res["values"].size),
            "lo": [round(float(v), 3) for v in x.min(axis=1)], "hi": [round(float(v), 3) for v in x.max(axis=1)],
            "freq": [round(float(v), 4) for v in f[keep]], "hour": _viewer_spectrum(res["full"], keep),
            "windows": [_viewer_spectrum(w, keep) for w in res["windows"]]}


def write_viewer(records: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    index = [{**{k: r[k] for k in ("id", "unit", "channel", "kind")}, "doms": [w["dom"] for w in r["windows"]]}
             for r in records]
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")
    for r in records:
        (out / f"{r['id']}.json").write_text(json.dumps(r, separators=(",", ":")), encoding="utf-8")
