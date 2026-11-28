"""Structural metrics of a generated image against its input outline. No model is needed.

  edge_precision, edge_recall, edge_f1   generated edges (Canny 60 / 160) vs the outline, 5 px tolerance
  region_closure                         closed regions in the generated edge map divided by the closed regions
                                         in the outline, capped at 1
All at 1024 px. The reference is the thin outline of the design.
"""
import cv2
import numpy as np
from PIL import Image

from .outline import RES, closed_regions, square_rgb

TOL = 5


def edges(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.0)
    return cv2.Canny(g, 60, 160) > 0


def near(a, b):
    """Share of the pixels of a that lie within TOL pixels of b."""
    k = np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)
    return float((a & (cv2.dilate(b.astype(np.uint8), k) > 0)).sum() / max(a.sum(), 1))


def load_outline(path):
    """Black lines on white -> boolean ink mask at 1024 px."""
    return np.asarray(Image.open(path).convert("L").resize((RES, RES))) < 128


def structure(image_path, outline_path):
    img, ref = square_rgb(image_path), load_outline(outline_path)
    e = edges(img)
    pr, rc = near(e, ref), near(ref, e)
    n_ref = len(closed_regions(ref)[0])
    n_gen = len(closed_regions(cv2.dilate(e.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0)[0])
    return dict(edge_precision=pr, edge_recall=rc, edge_f1=2 * pr * rc / max(pr + rc, 1e-9),
                region_closure=min(n_gen / n_ref, 1.0) if n_ref else float("nan"),
                regions_generated=n_gen, regions_outline=n_ref)
