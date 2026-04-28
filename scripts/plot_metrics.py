"""Рендерит PNG-график из существующего metrics.json (без повторной оценки).

Использование:
    python -m scripts.plot_metrics --in reports/metrics.json --out reports/metrics.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import evaluation


def main() -> int:
    p = argparse.ArgumentParser(description="Plot metrics from a previously generated metrics.json")
    p.add_argument("--in", dest="src", type=Path, default=Path("reports/metrics.json"))
    p.add_argument("--out", type=Path, default=None, help="Defaults to <src>.png")
    args = p.parse_args()

    if not args.src.exists():
        print(f"Not found: {args.src}")
        return 2

    payload = json.loads(args.src.read_text())
    out_path = args.out or args.src.with_suffix(".png")
    evaluation.render_metrics_plot(payload, out_path)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
