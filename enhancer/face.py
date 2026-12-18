"""Face detection (YuNet), alignment to the FFHQ template, restore and paste back."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

# 5-point FFHQ template for a 512x512 aligned face (same as facexlib / GFPGAN).
FFHQ_512 = np.array([
    [192.98138, 239.94708],   # eye (image-left)
    [318.90277, 240.19360],   # eye (image-right)
    [256.63416, 314.01935],   # nose tip
    [201.26117, 371.41043],   # mouth corner (image-left)
    [313.08905, 371.15118],   # mouth corner (image-right)
], np.float32)

FACE_SIZE = 512


class FaceDetector:
    def __init__(self, model_path: str, score_threshold: float = 0.6):
        self.det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, rgb: np.ndarray, max_side: int = 960) -> list[np.ndarray]:
        """Return a list of 5x2 landmark arrays (image coordinates), largest face first."""
        h, w = rgb.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) \
            if scale < 1 else rgb
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self.det.detect(bgr)
        if faces is None:
            return []
        out = []
        for f in sorted(faces, key=lambda f: -f[2] * f[3]):
            lm = f[4:14].reshape(5, 2) / scale
            eyes = lm[:2][np.argsort(lm[:2, 0])]
            mouth = lm[3:5][np.argsort(lm[3:5, 0])]
            out.append(np.array([eyes[0], eyes[1], lm[2], mouth[0], mouth[1]], np.float32))
        return out


def _soft_square_mask(size: int) -> np.ndarray:
    """Mask in aligned-face space: solid center, feathered border."""
    m = np.zeros((size, size), np.float32)
    pad = int(size * 0.06)
    m[pad:size - pad, pad:size - pad] = 1.0
    k = int(size * 0.09) | 1
    return cv2.GaussianBlur(m, (k, k), 0)


def _transfer_detail(src: np.ndarray, restored: np.ndarray, amount: float) -> np.ndarray:
    """Add the fine luminance detail of `src` (original face) onto `restored`."""
    s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    r = cv2.cvtColor(restored, cv2.COLOR_RGB2LAB).astype(np.float32)
    ls = s[..., 0]
    # band-pass: fine texture only, no big shapes (those come from the model)
    hf = cv2.GaussianBlur(ls, (0, 0), 0.8) - cv2.GaussianBlur(ls, (0, 0), 3.0)
    hf = np.clip(hf, -18, 18)  # never bring back scan scratches / hard edges
    # how much fine texture the model already has: add only what is missing
    lr = r[..., 0]
    have = np.abs(cv2.GaussianBlur(lr, (0, 0), 0.8) - cv2.GaussianBlur(lr, (0, 0), 3.0))
    have = cv2.GaussianBlur(have, (0, 0), 6)
    need = np.clip(1.0 - have / 6.0, 0.25, 1.0)
    r[..., 0] = np.clip(lr + hf * amount * need, 0, 255)
    return cv2.cvtColor(r.astype(np.uint8), cv2.COLOR_LAB2RGB)


def restore_faces(
    rgb: np.ndarray,
    landmarks: list[np.ndarray],
    restore_fn: Callable[[np.ndarray], np.ndarray],
    upscale_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    strength: float = 1.0,
    min_eye_dist: float = 12.0,
    detail: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Restore each face and blend it back. Returns (image, number of faces restored).

    detail: 0..1, how much of the original (un-restored) fine detail to mix back
    into the restored face. Face models smooth skin like a beauty filter; this
    brings back real texture (pores, stubble, fine lines).
    """
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32)
    count = 0
    for lm in landmarks:
        eye_dist = float(np.linalg.norm(lm[1] - lm[0]))
        if eye_dist < min_eye_dist:
            continue
        M, _ = cv2.estimateAffinePartial2D(lm, FFHQ_512, method=cv2.LMEDS)
        if M is None:
            continue
        aligned = cv2.warpAffine(rgb, M, (FACE_SIZE, FACE_SIZE),
                                 flags=cv2.INTER_CUBIC if eye_dist < 126 else cv2.INTER_AREA,
                                 borderMode=cv2.BORDER_REFLECT_101)
        restored = restore_fn(aligned)
        if detail > 0:
            restored = _transfer_detail(aligned, restored, detail)

        # How much bigger the face is in the image than in the 512 template.
        img_scale = eye_dist / float(FFHQ_512[1, 0] - FFHQ_512[0, 0])
        k = 1
        if upscale_fn is not None and img_scale > 1.25:
            restored = upscale_fn(restored)
            k = restored.shape[0] // FACE_SIZE

        Minv = cv2.invertAffineTransform(M)
        Minv[:, :2] /= k
        size = FACE_SIZE * k
        face_back = cv2.warpAffine(restored, Minv, (w, h), flags=cv2.INTER_LANCZOS4,
                                   borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpAffine(_soft_square_mask(size), Minv, (w, h), flags=cv2.INTER_LINEAR)
        mask = (mask * strength)[..., None]
        out = out * (1.0 - mask) + face_back.astype(np.float32) * mask
        count += 1
    return np.clip(out, 0, 255).astype(np.uint8), count
