"""Unicode-safe image read/write (cv2.imread fails on non-ASCII Windows paths)."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as RGB uint8, honoring EXIF orientation."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return np.array(im.convert("RGB"))


def _encode(im: Image.Image, fmt: str, quality: int, dpi: int) -> bytes:
    buf = io.BytesIO()
    if fmt == "png":
        im.save(buf, "PNG", compress_level=3, dpi=(dpi, dpi))
    else:
        im.save(buf, "JPEG", quality=quality, optimize=True, dpi=(dpi, dpi))
    return buf.getvalue()


def write_rgb(path: str | Path, rgb: np.ndarray, fmt: str = "jpg", quality: int = 95,
              dpi: int = 300, max_kb: int = 0) -> str | None:
    """Save atomically with DPI metadata. For JPG with max_kb > 0 the quality is lowered
    (never the pixel size) until the file fits. Returns a warning if it cannot fit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgb)
    data = _encode(im, fmt, quality, dpi)
    warning = None
    if fmt != "png" and max_kb > 0 and len(data) > max_kb * 1024:
        lo, hi, best = 20, quality - 1, None          # binary search the highest quality that fits
        while lo <= hi:
            q = (lo + hi) // 2
            d = _encode(im, fmt, q, dpi)
            if len(d) <= max_kb * 1024:
                best, lo = d, q + 1
            else:
                hi = q - 1
        if best is None:
            data = _encode(im, fmt, 20, dpi)
            warning = f"could not reach {max_kb} KB (smallest is {len(data) // 1024} KB) - use a smaller size"
        else:
            data = best
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return warning


def thumbnail(path: str | Path, size: int = 400) -> tuple[bytes, str]:
    """Small preview: JPEG, or PNG when the image has transparency (signatures)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        im = im.convert("RGBA" if alpha else "RGB")
        im.thumbnail((size, size), Image.LANCZOS)
        if alpha:
            buf = io.BytesIO()
            im.save(buf, "PNG", compress_level=1)
            return buf.getvalue(), "image/png"
        rgb = np.array(im)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes(), "image/jpeg"
