#!/usr/bin/env python3
"""Overlay telemetry curves of several nninsight runs into one SVG.

Usage:
  python scripts/plot_thermal_telemetry.py --out results/v2/analysis/vgg16-vk-steady-telemetry.svg \
      --title "vgg16 Vulkan steady runs" --run 2026...steady-a --run 2026...steady-b ...
"""

import argparse
import csv
import html
from pathlib import Path


COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf"]
PANELS = [
    ("gpu_temp_c", "GPU temperature (°C)", 56.0),
    ("gpu_power_w", "GPU power (W)", 0.0),
    ("gpu_clock_graphics_mhz", "Graphics clock (MHz)", 0.0),
]


def load_run(run_dir):
    rows = []
    with (Path(run_dir) / "telemetry.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def numeric_pairs(rows, field):
    out = []
    for row in rows:
        try:
            out.append((float(row["t_s"]), float(row[field])))
        except (ValueError, KeyError):
            pass
    return out


def first_event(rows):
    for row in rows:
        raw = (row.get("clock_event_reasons_hex") or "").lower()
        if raw.endswith("20"):
            try:
                return float(row["t_s"])
            except ValueError:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="nninsight telemetry")
    ap.add_argument("--outdir", default="results/v2")
    ap.add_argument("--run", action="append", required=True)
    args = ap.parse_args()

    runs = [(rid, load_run(Path(args.outdir) / rid)) for rid in args.run]
    width = 980
    panel_height = 190
    left = 70
    right = 30
    top = 95
    gap = 35
    plot_w = width - left - right
    height = top + len(PANELS) * panel_height + (len(PANELS) - 1) * gap + 40

    all_points = {field: [p for _, rows in runs for p in numeric_pairs(rows, field)] for field, _, _ in PANELS}
    xmax = max((max(t for t, _ in pts) for pts in all_points.values() if pts), default=1.0)
    xmax = max(1.0, xmax)

    out = []
    out.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height))
    out.append('<rect width="100%%" height="100%%" fill="#ffffff"/>')
    out.append('<text x="%d" y="30" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold" fill="#222">%s</text>' % (left, html.escape(args.title)))

    # legend at top (two columns if many)
    for i, (rid, rows) in enumerate(runs):
        color = COLORS[i % len(COLORS)]
        col = i % 2
        line = i // 2
        lx = left + col * 470
        ly = 52 + line * 17
        event = first_event(rows)
        suffix = "" if event is None else "  [0x20 @ %.1fs]" % event
        out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2.5"/>' % (lx, ly, lx + 24, ly, color))
        out.append('<text x="%d" y="%d" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#333">%s%s</text>' % (lx + 30, ly + 4, html.escape(rid), html.escape(suffix)))

    for pi, (field, label, floor) in enumerate(PANELS):
        y0 = top + pi * (panel_height + gap)
        pts_all = all_points[field]
        vmin = floor
        vmax = max((v for _, v in pts_all), default=vmin + 1)
        vmax = max(vmin + 1, vmax * 1.05)
        # axes
        out.append('<rect x="%d" y="%d" width="%d" height="%d" fill="#fafafa" stroke="#999"/>' % (left, y0, plot_w, panel_height))
        out.append('<text x="14" y="%d" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#333">%s</text>' % (y0 - 8, html.escape(label)))
        for k in range(5):
            value = vmin + (vmax - vmin) * k / 4.0
            y = y0 + panel_height - plot_w * 0 - (value - vmin) / (vmax - vmin) * panel_height
            # y position must be inside panel; x axis spans plot_w
            out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e6e6e6"/>' % (left, y, left + plot_w, y))
            out.append('<text x="%d" y="%.1f" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#555">%.1f</text>' % (left - 6, y + 4, value))
        for k in range(0, 7):
            t = xmax * k / 6.0
            x = left + t / xmax * plot_w
            out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#e6e6e6"/>' % (x, y0, x, y0 + panel_height))
            out.append('<text x="%.1f" y="%d" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#555">%ds</text>' % (x, y0 + panel_height + 16, int(round(t))))
        for i, (rid, rows) in enumerate(runs):
            color = COLORS[i % len(COLORS)]
            pts = numeric_pairs(rows, field)
            if not pts:
                continue
            poly = " ".join("%.1f,%.1f" % (left + t / xmax * plot_w, y0 + panel_height - (v - vmin) / (vmax - vmin) * panel_height) for t, v in pts)
            out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"/>' % (poly, color))
            ev = first_event(rows)
            if ev is not None and pi == 0:
                ex = left + ev / xmax * plot_w
                out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-dasharray="4 4" stroke-width="1.2"/>' % (ex, y0, ex, y0 + panel_height, color))

    out.append('<text x="%d" y="%d" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#555">每条曲线为一个独立 run；采集间隔 1s。0x20 首次出现时间见顶部图例；水平轴为 run 内秒数（含预热）。</text>' % (left, height - 12))
    out.append("</svg>")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print("wrote " + str(out_path))


if __name__ == "__main__":
    main()
