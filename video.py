"""Render two saved rollout traces as an uncut side-by-side MP4."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _trace(path: Path) -> tuple[np.ndarray, str, int | None, bool]:
    with np.load(path, allow_pickle=False) as data:
        frames = data["rgb"].copy()
        label = str(data["policy"].item())
        event = int(data["event_step"].item())
        success = bool(data["success"].item())
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not len(frames):
        raise ValueError(f"{path} has no valid RGB frames")
    return frames, label, None if event < 0 else event, success


def render_pair(left_path: Path, right_path: Path, out: Path, fps: int = 12, scale: int = 4) -> None:
    if fps < 1 or scale < 1:
        raise ValueError("fps and scale must be positive")
    left = _trace(left_path)
    right = _trace(right_path)
    if left[0].shape[1:] != right[0].shape[1:]:
        raise ValueError("traces have different frame sizes")
    h, w = left[0].shape[1:3]
    header = 38
    gap = 8
    font = ImageFont.load_default(size=15)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=8,
                            macro_block_size=2) as writer:
        for step in range(max(len(left[0]), len(right[0]))):
            canvas = Image.new("RGB", (2 * w * scale + gap, h * scale + header), "#15191c")
            draw = ImageDraw.Draw(canvas)
            for side, trace in enumerate((left, right)):
                frames, label, event, success = trace
                frame = Image.fromarray(frames[min(step, len(frames) - 1)])
                frame = frame.resize((w * scale, h * scale), Image.Resampling.NEAREST)
                x = side * (w * scale + gap)
                canvas.paste(frame, (x, header))
                state = "SUCCESS" if success and step >= len(frames) else "RUNNING"
                if not success and step >= len(frames):
                    state = "FAILED"
                if event is not None and step >= event:
                    state = "FAULT / " + state
                draw.text((x + 8, 11), f"{label}  t={step:03d}  {state}",
                          fill="#ffffff", font=font)
            writer.append_data(np.asarray(canvas))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--scale", type=int, default=4)
    args = parser.parse_args()
    render_pair(args.left, args.right, args.out, args.fps, args.scale)


if __name__ == "__main__":
    main()
