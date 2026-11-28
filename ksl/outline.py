"""Outline extraction and thickening.

A flat-colour (recoloured) image is turned into two outlines that share the same colour boundaries and differ only
in line width: thin (2 px) and thick (6 px), both 1024 x 1024, black lines on white.

Steps, all at 1024 px:
  1. flatten on white, pad to a white square, resize (Lanczos)
  2. 5 px median blur, convert to CIELAB
  3. Canny edges (40 / 100) on each of the three channels, combined by union
  4. dilate once with a 2 x 2 (thin) or 6 x 6 (thick) square
"""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

RES, THIN, THICK = 1024, 2, 6


def square_rgb(path, res=RES):
    """Flatten on white, pad to a white square, resize."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA"))
    im = im.convert("RGB")
    s = max(im.size)
    c = Image.new("RGB", (s, s), "white")
    c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return np.asarray(c.resize((res, res), Image.Resampling.LANCZOS))


def colour_boundaries(rgb):
    """Boundaries between colour regions: Canny on each CIELAB channel, OR-ed."""
    lab = cv2.cvtColor(cv2.medianBlur(rgb, 5), cv2.COLOR_RGB2LAB)
    e = np.zeros(rgb.shape[:2], bool)
    for ch in range(3):
        e |= cv2.Canny(lab[..., ch], 40, 100) > 0
    return e


def stroke(edges, k):
    return cv2.dilate(edges.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def closed_regions(ink, min_area=12):
    """Labels of the background regions enclosed by lines (not touching the border, at least min_area px)."""
    lab, n = ndi.label(~ink)
    if n == 0:
        return [], lab
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    area = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    return [i + 1 for i, a in enumerate(area) if a >= min_area and (i + 1) not in border], lab


def gap_ratio(thin, thick):
    """Share of the regions closed in the thin outline that are filled in by the thick outline (eligibility: <= 0.30)."""
    regions, lab = closed_regions(thin)
    if not regions:
        return float("nan")
    survive = sum(1 for i in regions if (~thick[lab == i]).sum() >= 12)
    return 1 - survive / len(regions)


def to_image(ink):
    return Image.fromarray(np.where(ink, 0, 255).astype(np.uint8))


def extract(path):
    """Return (thin, thick) boolean ink masks for one flat-colour image."""
    e = colour_boundaries(square_rgb(path))
    return stroke(e, THIN), stroke(e, THICK)
