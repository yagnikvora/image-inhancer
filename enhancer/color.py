"""Automatic, face-aware color and tone correction for scanned / faded photos.

All tone work happens on the lightness channel (Lab), so contrast fixes don't
blow up saturation. Color casts are judged from two references:
  * the darkest areas (hair, dark clothes) should be roughly neutral, and
  * skin on the cheeks / forehead should have a natural skin hue.
"""
from __future__ import annotations

import cv2
import numpy as np


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)  # L 0..100, a/b ~ -128..127


def _to_rgb(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def skin_mask(shape, landmarks: list[np.ndarray]) -> np.ndarray:
    """Cheek and forehead patches of each face (from 5-point landmarks)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for lm in landmarks:
        e1, e2, nose, m1, m2 = lm
        d = float(np.linalg.norm(e2 - e1))
        if d < 6:
            continue
        r = max(2, int(d * 0.16))
        eyes_mid = (e1 + e2) / 2
        up = eyes_mid - (m1 + m2) / 2
        up /= max(np.linalg.norm(up), 1e-3)
        side = (e2 - e1) / d
        cheek_l = (e1 + m1) / 2 - side * d * 0.12
        cheek_r = (e2 + m2) / 2 + side * d * 0.12
        forehead = eyes_mid + up * d * 0.45
        for p in (cheek_l, cheek_r, forehead):
            cv2.circle(m, (int(p[0]), int(p[1])), r, 1, -1)
    return m.astype(bool)


def auto_color(rgb: np.ndarray, person: np.ndarray | None, strength: float,
               landmarks: list[np.ndarray] | None = None) -> np.ndarray:
    if strength <= 0:
        return rgb
    h, w = rgb.shape[:2]
    lab = _to_lab(rgb)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]

    fg = person > 0.5 if person is not None else np.ones((h, w), bool)
    if fg.sum() < 0.02 * h * w:
        fg = np.ones((h, w), bool)
    skin = skin_mask(rgb.shape, landmarks or []) & fg
    skin &= (L > 15) & (L < 95)
    has_skin = skin.sum() > 30

    # Weight that keeps color shifts away from black hair and pure white.
    tone_w = np.clip((L - 12.0) / 35.0, 0, 1) * np.clip((100.0 - L) / 12.0, 0, 1)

    # 1) Neutralize the cast in the shadows (blue/green-tinted black hair & clothes).
    thr = np.percentile(L[fg], 6)
    dark = fg & (L <= thr)
    if dark.sum() > 50:
        da, db = float(np.median(A[dark])), float(np.median(B[dark]))
        if has_skin:
            # keep warm shadows if the skin is also warm (real brown hair, etc.)
            da, db = min(da, 4.0) if da > 0 else da, min(db, 4.0) if db > 0 else db
        shadow_w = np.clip(1.0 - (L - thr) / 45.0, 0, 1) * strength
        A -= da * shadow_w
        B -= db * shadow_w

    # Near-black (hair, dark clothes) should carry almost no color in a portrait.
    keep = 1.0 - (1.0 - (0.35 + 0.65 * np.clip((L - 8.0) / 22.0, 0, 1))) * strength
    A *= keep
    B *= keep

    # 2) Skin-tone correction: rotate the skin hue into the natural range and
    #    keep its colorfulness sensible. Applied to the whole image, gently.
    if has_skin:
        sa, sb = float(np.median(A[skin])), float(np.median(B[skin]))
        chroma = float(np.hypot(sa, sb))
        hue = float(np.degrees(np.arctan2(sb, sa))) if chroma > 6 else 48.0
        t_hue = float(np.clip(hue, 44.0, 58.0))
        t_chroma = float(np.clip(chroma, 21.0, 31.0))
        if chroma > t_chroma:  # over-saturated (orange) prints: tone the whole image down
            k = 1.0 + (t_chroma / chroma - 1.0) * strength
            A *= k
            B *= k
            sa, sb = sa * k, sb * k
            t_chroma = float(np.hypot(sa, sb))
        ta = t_chroma * np.cos(np.radians(t_hue))
        tb = t_chroma * np.sin(np.radians(t_hue))
        A += (ta - sa) * strength * tone_w
        B += (tb - sb) * strength * tone_w

    # 3) Tone curve through anchor points: deepen faded blacks, open up the
    #    highlights, and put the face (or the person's mid-tone) at a good
    #    exposure. A smoothed monotone curve, so no banding or clipping jumps.
    lo, hi = (float(v) for v in np.percentile(L[fg], [0.5, 99.5]))
    m0 = float(np.median(L[skin if has_skin else fg]))
    if has_skin:
        target = m0 + max(0.0, 72.0 - m0) * 0.75          # lift under-exposed faces
        target = target - max(0.0, target - 80.0) * 0.6   # tame washed-out faces
    else:
        target = m0 + max(0.0, 45.0 - m0) * 0.35
    xs, ys = [0.0], [0.0]
    for x, y in ((lo, min(lo, 2.5)), (m0, target), (hi, max(hi, min(97.0, hi + 8.0)))):
        if x > xs[-1] + 3 and y > ys[-1] + 3 and x < 97 and y < 97:
            xs.append(x)
            ys.append(y)
    xs.append(100.0)
    ys.append(100.0)
    grid = np.linspace(0, 100, 1001)
    curve = np.interp(grid, xs, ys)
    k = np.exp(-0.5 * (np.arange(-60, 61) / 25.0) ** 2)
    curve = np.convolve(np.pad(curve, 60, mode="edge"), k / k.sum(), mode="valid")
    Ls = np.interp(L, grid, curve)
    L[...] = L + (Ls - L) * strength

    out = _to_rgb(np.dstack([L, A, B]))

    # 4) Gentle local contrast.
    lab8 = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.0 + 0.5 * strength, tileGridSize=(8, 8))
    l_eq = clahe.apply(lab8[..., 0])
    a = 0.3 * strength
    lab8[..., 0] = np.clip(lab8[..., 0] * (1 - a) + l_eq * a, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_LAB2RGB)


def remove_dust(rgb: np.ndarray, person: np.ndarray | None,
                landmarks: list[np.ndarray] | None = None) -> np.ndarray:
    """Remove small scanner dust / scratches: light specks on dark areas and
    dark dots on light areas. Faces are protected (eyes, nostrils, moles)."""
    h, w = rgb.shape[:2]
    scale = max(h, w) / 320.0
    k = 7 if scale < 1.8 else 9 if scale < 3.5 else 13
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.int16)
    med = cv2.medianBlur(rgb, k)
    Lm = cv2.cvtColor(med, cv2.COLOR_RGB2LAB)[..., 0].astype(np.int16)
    diff = L - Lm
    cand = ((diff > 16) & (Lm < 110)) | ((diff < -22) & (Lm > 140))
    if person is not None:
        cand &= cv2.dilate((person > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    protect = np.zeros((h, w), np.uint8)
    for lm in landmarks or []:
        d = float(np.linalg.norm(lm[1] - lm[0]))
        cx, cy = lm[:, 0].mean(), lm[:, 1].mean()
        cv2.ellipse(protect, (int(cx), int(cy - 0.2 * d)), (int(1.5 * d), int(2.0 * d)), 0, 0, 360, 1, -1)
    cand &= protect == 0
    if not cand.any():
        return rgb

    # Keep only small, compact blobs: real details (collar lines, buttons,
    # stripes) are long or large and must not be touched.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    max_side = k - 2
    max_area = (k * k) // 2
    ok = np.zeros(n, bool)
    for i in range(1, n):
        bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        ok[i] = bw <= max_side and bh <= max_side and area <= max_area
    spots = ok[labels]
    if not spots.any():
        return rgb
    spots = cv2.dilate(spots.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out = rgb.copy()
    out[spots] = med[spots]
    return out


def unsharp(rgb: np.ndarray, amount: float, radius: float = 1.2) -> np.ndarray:
    if amount <= 0:
        return rgb
    blur = cv2.GaussianBlur(rgb, (0, 0), radius)
    return cv2.addWeighted(rgb, 1.0 + amount, blur, -amount, 0)
