"""Find the person and compute a clean portrait crop.

The crop drops scan borders, paper edges and date stamps: anything that is not
the person becomes background. Where the person is cut by the original photo
edge (shoulders, chest) the new crop is cut there too, so the clothing still
reaches the edge of the final picture.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import FRAMING_ASPECTS


@dataclass
class Crop:
    x0: int
    y0: int
    x1: int
    y1: int
    cut_left: bool = False
    cut_right: bool = False
    cut_bottom: bool = False

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def clean_person_mask(prob: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Binary mask of the main subject(s); drops specks, stamps and border bits."""
    m = (prob > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = areas.max()
    keep_ids = [i + 1 for i, a in enumerate(areas) if a >= 0.12 * largest]
    return np.isin(labels, keep_ids)


def compute_crop(mask: np.ndarray, framing: str, headroom: float, aspect: float | None = None) -> Crop:
    h, w = mask.shape
    if framing == "original" or mask.sum() < 0.01 * h * w:
        return Crop(0, 0, w, h)

    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    band = max(2, int(0.006 * max(h, w)))

    cut_l = mask[y0:y1, x0:x0 + band].any(axis=1).mean() > 0.12
    cut_r = mask[y0:y1, x1 - band:x1].any(axis=1).mean() > 0.12
    cut_b = mask[y1 - band:y1, x0:x1].any(axis=0).mean() > 0.12

    # Cut edges sit right next to the old photo border line: step inside it.
    inset_x = max(2, round(0.03 * bw))
    inset_y = max(2, round(0.025 * bh))
    L = x0 + inset_x if cut_l else x0 - 0.06 * bw
    R = x1 - inset_x if cut_r else x1 + 0.06 * bw
    B = y1 - inset_y if cut_b else y1 + 0.03 * bh
    T = y0 - headroom * bh

    target = aspect or FRAMING_ASPECTS.get(framing)
    if target:
        cw, ch = R - L, B - T
        if cw / ch > target:
            # too wide: add headroom first, then trim the sides
            need = cw / target - ch
            extra = min(need, 0.25 * ch)
            T -= extra
            ch += extra
            if cw / ch > target:
                shrink = cw - ch * target
                L += shrink / 2
                R -= shrink / 2
        else:
            need_w = ch * target - cw
            if not cut_l and not cut_r:
                L -= need_w / 2
                R += need_w / 2
            else:
                B = T + cw / target

    return Crop(int(round(L)), int(round(T)), int(round(R)), int(round(B)),
                bool(cut_l), bool(cut_r), bool(cut_b))


def fit_aspect(img: np.ndarray, aspect: float) -> np.ndarray:
    """Trim to width/height = aspect: sides equally, height from the bottom (keeps the head)."""
    h, w = img.shape[:2]
    if abs(w / h - aspect) < 0.005:
        return img
    if w / h > aspect:
        nw = max(1, round(h * aspect))
        x = (w - nw) // 2
        return img[:, x:x + nw]
    return img[:max(1, round(w / aspect))]


def crop_pad(img: np.ndarray, c: Crop, fill) -> np.ndarray:
    """Crop with padding where the box extends past the image."""
    h, w = img.shape[:2]
    shape = (c.height, c.width) + img.shape[2:]
    out = np.empty(shape, img.dtype)
    out[...] = fill
    sx0, sy0 = max(c.x0, 0), max(c.y0, 0)
    sx1, sy1 = min(c.x1, w), min(c.y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - c.y0:sy1 - c.y0, sx0 - c.x0:sx1 - c.x0] = img[sy0:sy1, sx0:sx1]
    return out


def extend_cut_edges(alpha: np.ndarray, c: Crop) -> np.ndarray:
    """Segmentation models fade out at the image border; where the person is
    cut by the frame, keep them solid right up to the edge."""
    h, w = alpha.shape
    a = alpha.copy()

    def solid(inner: np.ndarray, edge: np.ndarray) -> np.ndarray:
        # extend only where the person is solid inside AND still visible at the
        # very edge (so sloping shoulders don't pull background in)
        return np.where((inner > 0.6) & (edge > 0.25), inner, 0.0)

    if c.cut_bottom:
        k = max(2, int(0.025 * h))
        a[h - k:, :] = np.maximum(a[h - k:, :], solid(a[h - k - 1, :], a[h - 1, :])[None, :])
    if c.cut_left:
        k = max(2, int(0.025 * w))
        a[:, :k] = np.maximum(a[:, :k], solid(a[:, k], a[:, 0])[:, None])
    if c.cut_right:
        k = max(2, int(0.025 * w))
        a[:, w - k:] = np.maximum(a[:, w - k:], solid(a[:, w - k - 1], a[:, w - 1])[:, None])
    return a
