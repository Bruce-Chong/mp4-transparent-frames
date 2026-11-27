"""
Remove green tint from transparent PNG frames (alpha is preserved).

Modes:
  - gentle : subtract only the green that sticks out above the red/blue average
  - strong : neutralize the whole character toward white/grey with a slight
             light-blue lean (gray-world white balance, computed over all frames
             so every frame gets the same correction)

Usage:
  python fix_green_tint.py "src_dir" "out_dir" -m gentle
  python fix_green_tint.py "src_dir" "out_dir" -m strong --frame frame_00001.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Light-blue lean for the strong mode: relative target for R, G, B.
LIGHT_BLUE_TARGET = np.array([0.97, 1.00, 1.05], dtype=np.float32)
GENTLE_STRENGTH = 0.6  # fraction of the green excess removed (gentle mode)
STRONG_GREEN_REMOVAL = 0.9  # fraction of remaining local green excess removed (strong mode)


def load_rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA")).astype(np.float32)


def opaque_mask(rgba: np.ndarray) -> np.ndarray:
    return rgba[..., 3] > 127


def compute_strong_gains(src_files: list[Path], sample_step: int = 5) -> np.ndarray:
    """Gray-world gains from the mean color of the character across the sequence."""
    sums = np.zeros(3, dtype=np.float64)
    count = 0
    for path in src_files[::sample_step]:
        rgba = load_rgba(path)
        mask = opaque_mask(rgba)
        if not mask.any():
            continue
        sums += rgba[..., :3][mask].mean(axis=0)
        count += 1
    if count == 0:
        raise SystemExit("No opaque pixels found in source frames.")
    mean_rgb = sums / count  # average color of the character
    lum = mean_rgb.mean()
    target = lum * LIGHT_BLUE_TARGET
    return (target / mean_rgb).astype(np.float32)


def apply_gentle(rgba: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    rgb = out[..., :3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    excess = np.maximum(0.0, g - (r + b) / 2.0)
    rgb[..., 1] = g - GENTLE_STRENGTH * excess
    out[..., :3] = np.clip(rgb, 0, 255)
    return out


def apply_strong(rgba: np.ndarray, gains: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    rgb = np.clip(out[..., :3] * gains, 0, 255)
    # Per-pixel pass: pull green down toward red/blue wherever it is still dominant.
    # Local green (e.g. glow on the lower body) is not fixed by the global gains.
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    excess = np.maximum(0.0, g - np.maximum(r, b))
    rgb[..., 1] = g - STRONG_GREEN_REMOVAL * excess
    out[..., :3] = np.clip(rgb, 0, 255)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path, help="Folder with source PNG frames")
    parser.add_argument("out", type=Path, help="Output folder for corrected PNGs")
    parser.add_argument("-m", "--mode", choices=("gentle", "strong"), default="gentle")
    parser.add_argument("--frame", default=None, help="Only process this one file name (test mode)")
    args = parser.parse_args()

    src_files = sorted(args.src.glob("*.png"))
    if not src_files:
        print(f"No PNGs in {args.src}", file=sys.stderr)
        return 1

    gains = None
    if args.mode == "strong":
        gains = compute_strong_gains(src_files)
        print("strong gains (R,G,B):", np.round(gains, 3))

    todo = [p for p in src_files if args.frame is None or p.name == args.frame]
    if not todo:
        print(f"Frame not found: {args.frame}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(todo, 1):
        rgba = load_rgba(path)
        fixed = apply_gentle(rgba) if args.mode == "gentle" else apply_strong(rgba, gains)
        Image.fromarray(fixed.astype(np.uint8), mode="RGBA").save(args.out / path.name, compress_level=3)
        if i % 10 == 0:
            print(f"Processed {i} frames...", flush=True)

    print(f"Done: {len(todo)} PNG(s) in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
