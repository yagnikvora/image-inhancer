"""The full enhancement pipeline for one photo."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .color import auto_color, real_skin, remove_dust, studio_finish, unsharp
from .config import Settings, hex_to_rgb
from .face import restore_faces
from .framing import Crop, clean_person_mask, compute_crop, crop_pad, extend_cut_edges, fit_aspect
from .models import Models


WORK_LONG = 1500   # the pipeline is tuned at this size


@dataclass
class Result:
    image: np.ndarray
    faces: int = 0
    seconds: float = 0.0
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    shrinking = w < img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LANCZOS4)


def _composite(rgb: np.ndarray, alpha: np.ndarray, bg_rgb) -> np.ndarray:
    """Put the person on a new background, removing the old background color
    that bleeds into semi-transparent hair edges."""
    img = rgb.astype(np.float32)
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    old_bg_sel = alpha < 0.05
    if old_bg_sel.sum() > 500:
        old_bg = np.median(img[old_bg_sel], axis=0)
        fg = (img - (1.0 - a) * old_bg) / np.maximum(a, 0.3)
        edge = ((a > 0.02) & (a < 0.98)).astype(np.float32)
        img = img * (1 - edge) + np.clip(fg, 0, 255) * edge
    new_bg = np.array(bg_rgb, np.float32)[None, None, :]
    out = img * a + new_bg * (1.0 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def enhance(rgb: np.ndarray, s: Settings, models: Models) -> Result:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    warnings: list[str] = []

    def tick(name: str, start: float) -> float:
        now = time.perf_counter()
        timings[name] = round(now - start, 3)
        return now

    h, w = rgb.shape[:2]
    t = t0

    # 1) Find the person (used for color reference, cropping and background).
    mask = None
    if s.remove_background or s.framing != "original" or s.color_correction > 0:
        prob = models.segment_person(rgb)
        mask = clean_person_mask(prob)
        if mask.sum() < 0.02 * h * w:
            warnings.append("no person detected; kept original framing")
            mask = None
        t = tick("analyze", t)

    # 2) Fix colors / contrast on the original resolution.
    if s.color_correction > 0 or s.remove_dust:
        pmask = mask.astype(np.float32) if mask is not None else None
        landmarks = models.detect_faces(rgb)
        if s.remove_dust:
            rgb = remove_dust(rgb, pmask, landmarks)
        if s.color_correction > 0:
            rgb = auto_color(rgb, pmask, s.color_correction, landmarks)
        t = tick("color", t)

    # 3) Crop: remove scan borders, stamps, re-frame.
    aspect = s.target_aspect()
    crop = compute_crop(mask, s.framing, s.headroom, aspect) if mask is not None else Crop(0, 0, w, h)
    img = crop_pad(rgb, crop, 255)
    if aspect:
        img = fit_aspect(img, aspect)

    # 4) Upscale to the output size. Small outputs are processed at >= WORK_LONG px and
    #    shrunk at the very end, so face repair and grading look the same at every size.
    ch, cw = img.shape[:2]
    out_w, out_h = s.target_size(cw, ch)
    k = max(1.0, WORK_LONG / max(out_w, out_h))
    tw, th = round(out_w * k), round(out_h * k)
    scale = tw / cw
    if scale > 1.05:
        img = models.upscale4x(img)
    img = _resize(img, tw, th)
    t = tick("upscale", t)

    # 5) Restore faces.
    faces = 0
    landmarks = models.detect_faces(img)
    if not landmarks:
        warnings.append("no face detected")
    elif s.face_model != "none" and s.face_strength > 0:
        img, faces = restore_faces(
            img, landmarks,
            restore_fn=lambda f: models.restore_face(f, s.face_model, s.face_fidelity),
            upscale_fn=models.upscale4x,
            strength=s.face_strength,
            detail=0.8 * s.skin_texture,
        )
        t = tick("faces", t)

    # 6) Studio finish: final brightness / contrast / color grade.
    alpha = None
    if s.remove_background or s.studio_finish > 0:
        alpha = models.segment_person(img)
    if s.studio_finish > 0 or s.brightness or s.contrast:
        img = studio_finish(img, alpha, landmarks, s.studio_finish, s.brightness, s.contrast)
        t = tick("finish", t)

    img = unsharp(img, s.sharpen)
    if s.skin_texture > 0 and landmarks:
        img = real_skin(img, alpha, landmarks, s.skin_texture)
        t = tick("skin", t)

    # 7) Clean background.
    if s.remove_background:
        keep = clean_person_mask(alpha, 0.35).astype(np.uint8)
        k = max(3, int(0.02 * max(tw, th))) | 1
        keep = cv2.dilate(keep, np.ones((k, k), np.uint8))
        keep = cv2.GaussianBlur(keep.astype(np.float32), (k, k), 0)
        alpha = extend_cut_edges(alpha * keep, crop)
        img = _composite(img, alpha, hex_to_rgb(s.background_color))
        t = tick("background", t)

    if (img.shape[1], img.shape[0]) != (out_w, out_h):
        img = _resize(img, out_w, out_h)

    return Result(image=img, faces=faces, seconds=round(time.perf_counter() - t0, 2),
                  timings=timings, warnings=warnings)
