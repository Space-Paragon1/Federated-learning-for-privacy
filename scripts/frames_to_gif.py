"""Turn the frames from ``scripts/record_dashboard.mjs`` into a looping GIF.

    python scripts/frames_to_gif.py <frames-dir> <out.gif>

Draws a mouse pointer on each frame (headless Chrome renders none), maps every
frame onto one shared palette so flat UI colors don't flicker between frames,
and lets Pillow store only the region that changed from the previous frame.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

# Arrow pointer, tip at (0, 0), in pixels.
POINTER = [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)]


def draw_pointer(img: Image.Image, x: float, y: float) -> None:
    pts = [(x + dx, y + dy) for dx, dy in POINTER]
    ImageDraw.Draw(img).polygon(pts, fill=(255, 255, 255), outline=(0, 0, 0), width=1)


def build(frames_dir: Path, out: Path) -> None:
    meta = json.loads((frames_dir / "frames.json").read_text())
    images, durations = [], []
    for f in meta["frames"]:
        img = Image.open(frames_dir / f["file"]).convert("RGB")
        draw_pointer(img, f["x"], f["y"])
        images.append(img)
        durations.append(int(f["ms"]))

    # One palette for the whole animation, taken from a strip of sample frames.
    sample = images[:: max(1, len(images) // 12)]
    w, h = sample[0].size
    strip = Image.new("RGB", (w, h * len(sample)))
    for i, img in enumerate(sample):
        strip.paste(img, (0, i * h))
    palette = strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    frames = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img in images]

    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False, disposal=1)
    print(f"{out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, "
          f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(Path(sys.argv[1]), Path(sys.argv[2]))
