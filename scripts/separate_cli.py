"""CLI: разделение одного аудиофайла на 4 стема.

Использование:
    python -m scripts.separate_cli INPUT.mp3 -o out/
    python -m scripts.separate_cli INPUT.wav --model htdemucs_ft --no-spectrograms
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src import pipeline
from src.config import settings
from src.separator import STEM_NAMES


def main() -> int:
    p = argparse.ArgumentParser(description="Separate audio into 4 stems (vocals, drums, bass, other)")
    p.add_argument("input", type=Path, help="Path to input WAV/MP3")
    p.add_argument("-o", "--output", type=Path, default=Path("out"), help="Output directory")
    p.add_argument("--model", choices=settings.allowed_models, default=settings.model_name)
    p.add_argument("--zip", action="store_true", help="Also produce stems.zip in output dir")
    args = p.parse_args()

    if not args.input.exists():
        print(f"Input not found: {args.input}")
        return 2

    print(f"Separating {args.input} with {args.model}...")
    result = pipeline.run(args.input, model_name=args.model, make_zip=args.zip)

    args.output.mkdir(parents=True, exist_ok=True)
    for name in STEM_NAMES:
        dst = args.output / f"{name}.wav"
        shutil.copy2(result.stem_paths[name], dst)
        print(f"  → {dst}")
    spec_dst = args.output / "spectrograms"
    spec_dst.mkdir(exist_ok=True)
    for name, src in result.spectrogram_paths.items():
        if src.exists():
            shutil.copy2(src, spec_dst / src.name)
    if args.zip:
        shutil.copy2(result.zip_path, args.output / "stems.zip")
        print(f"  → {args.output / 'stems.zip'}")

    print(
        f"Done in {result.duration_s:.2f}s "
        f"(device={result.device}, model={result.model}, cache_hit={result.cache_hit}, sr={result.sample_rate})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
