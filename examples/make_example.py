"""Draw the toy flat-colour image used by the demo (examples/toy_flower.png).

The image is a simple drawing made for this repository. It is not a work by Ku Shulan and not part of the dataset
of the paper; it only gives the scripts something to run on.
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
im = Image.new("RGB", (S, S), "white")
d = ImageDraw.Draw(im)
cx, cy = S // 2, 430
d.polygon([(cx - 26, cy + 120), (cx + 26, cy + 120), (cx + 18, 900), (cx - 18, 900)], fill=(20, 110, 60))           # stem
d.ellipse([cx - 250, 640, cx - 20, 780], fill=(30, 140, 70)); d.ellipse([cx + 20, 600, cx + 250, 740], fill=(30, 140, 70))  # leaves
for k in range(8):                                                                                                   # petals
    a = 2 * math.pi * k / 8
    px, py = cx + 190 * math.cos(a), cy + 190 * math.sin(a)
    d.ellipse([px - 105, py - 105, px + 105, py + 105], fill=(214, 40, 40) if k % 2 == 0 else (240, 120, 160))
d.ellipse([cx - 120, cy - 120, cx + 120, cy + 120], fill=(250, 205, 40))                                              # centre
for k in range(6):                                                                                                   # dots
    a = 2 * math.pi * k / 6
    px, py = cx + 62 * math.cos(a), cy + 62 * math.sin(a)
    d.ellipse([px - 20, py - 20, px + 20, py + 20], fill=(30, 40, 120))
out = Path(__file__).resolve().parent / "toy_flower.png"
im.save(out)
print(out)
