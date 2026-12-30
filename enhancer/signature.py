"""Signature cleaner: rough photo / scan of a signature  ->  transparent PNG with pure black ink.

No AI models needed - classic image processing, well under a second per image on any CPU.

Steps
  1. flatten the paper   (divide out shadows, uneven light and paper colour)
  2. find the ink        (hysteresis threshold: keeps faint stroke ends that touch real strokes)
  3. clean up            (remove straight form lines, dust and specks)
  4. pick the signature  (blue pen over black print; the biggest stroke group, not far-away text)
  5. render              (re-cut from the original at the output resolution, soft anti-aliased alpha,
                          tight crop + transparent margin)
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np

ANALYSIS_LONG = 1600          # working resolution used to find the signature


@dataclass
class SigSettings:
    long_side: int = 1200        # output long side in px (margin included)
    margin: float = 0.05         # transparent border, fraction of the signature's long side
    sensitivity: float = 0.5     # 0 = only strong ink, 1 = keep very faint strokes
    clean: float = 0.5           # 0 = keep every dot, 1 = remove bigger specks too
    remove_lines: bool = True    # remove straight form / ruler lines
    pick: str = "auto"           # auto = the signature only | all = keep all ink
    straighten: bool = False     # rotate a slightly tilted photo level
    skip_existing: bool = True

    @classmethod
    def from_dict(cls, data: dict | None) -> "SigSettings":
        s = cls()
        for f in fields(cls):
            if data and data.get(f.name) is not None:
                default = getattr(s, f.name)
                try:
                    value = bool(data[f.name]) if isinstance(default, bool) else type(default)(data[f.name])
                except (TypeError, ValueError):
                    continue
                setattr(s, f.name, value)
        s.long_side = int(min(max(s.long_side, 100), 6000))
        s.margin = float(min(max(s.margin, 0.0), 0.5))
        s.sensitivity = float(min(max(s.sensitivity, 0.0), 1.0))
        s.clean = float(min(max(s.clean, 0.0), 1.0))
        if s.pick not in ("auto", "all"):
            s.pick = "auto"
        return s

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SigResult:
    image: np.ndarray                 # H x W x 4 RGBA, RGB = black
    box: tuple[int, int, int, int]    # area of the (straightened) original shown, margin included
    angle: float = 0.0
    seconds: float = 0.0
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- helpers
def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    up = w > img.shape[1] or h > img.shape[0]
    return cv2.resize(img, (max(1, w), max(1, h)), interpolation=cv2.INTER_CUBIC if up else cv2.INTER_AREA)


def _odd(v: float) -> int:
    v = int(round(v))
    return v + 1 if v % 2 == 0 else v


def _background(gray: np.ndarray) -> np.ndarray:
    """Paper brightness everywhere (ink removed) - a max filter wider than any pen stroke, then smoothed."""
    h, w = gray.shape
    k = _odd(max(15, max(h, w) / 45))
    small = cv2.resize(gray, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k // 2 | 1, k // 2 | 1)))
    bg = cv2.medianBlur(bg, _odd(min(k, 255)) if k <= 255 else 255)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def _darkness(gray: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """0 = clean paper ... 255 = black ink, independent of shadows and paper colour."""
    norm = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    return np.clip((1.0 - norm) * 255.0, 0, 255)


def _levels(dark: np.ndarray) -> tuple[float, float]:
    """(paper noise level, typical ink darkness)."""
    flat = dark.ravel()
    if flat.size > 400_000:
        flat = flat[:: flat.size // 400_000]
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med))) + 0.5
    noise = med + 6.0 * mad + 8.0
    ink_px = flat[flat > noise]
    if ink_px.size < 50:
        return noise, noise
    ink = float(np.percentile(ink_px, 80))
    return noise, ink


def _hysteresis(dark: np.ndarray, lo: float, hi: float) -> np.ndarray:
    weak = (dark > lo).astype(np.uint8)
    strong = dark > hi
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab]


def _stroke_width(mask: np.ndarray) -> float:
    if not mask.any():
        return 3.0
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return float(max(2.0, 4.0 * dist[mask].mean()))


def _line_fit(mask: np.ndarray, dark: np.ndarray, x1, y1, x2, y2, sw: float) -> tuple[float, float]:
    """(thickness, darkness) of a real printed / ruled line along this segment, or (0, 0) if it is not one.
    A printed line is ink along almost its whole length, dead straight, with a steady thickness -
    a hand-drawn underline wobbles and changes thickness."""
    h, w = mask.shape
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 1:
        return 0.0, 0.0
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    px, py = -uy, ux
    n = int(min(400, max(30, length / 3)))
    ts = np.linspace(0.02, 0.98, n)
    cx, cy = x1 + ts * (x2 - x1), y1 + ts * (y2 - y1)
    T = int(3 * sw) + 3
    offs = np.arange(-T, T + 1)
    X = np.clip(np.rint(cx[:, None] + offs[None, :] * px), 0, w - 1).astype(int)
    Y = np.clip(np.rint(cy[:, None] + offs[None, :] * py), 0, h - 1).astype(int)
    prof = mask[Y, X]
    if prof[:, T - 1:T + 2].any(1).mean() < 0.9:
        return 0.0, 0.0
    c = prof[:, T]
    left = np.cumprod(prof[:, T::-1], axis=1).sum(1)
    right = np.cumprod(prof[:, T:], axis=1).sum(1)
    run = left + right - 1
    thick = float(np.median(run[c])) if c.sum() >= 10 else 0.0
    if not thick or thick > 2.5 * sw + 2:
        return 0.0, 0.0
    plain = c & (np.abs(run - thick) <= max(1.5, 0.35 * thick))      # samples without a crossing stroke
    if plain.mean() < 0.6:
        return 0.0, 0.0
    centre = (right - left)[plain] / 2.0                               # line centre offset along the length
    tt = ts[plain]
    fit = np.polyval(np.polyfit(tt, centre, 1), tt)
    if np.std(centre - fit) > 0.9:                                      # wobbles -> drawn by hand
        return 0.0, 0.0
    level = float(np.median(dark[Y[plain, T], X[plain, T]]))
    return thick, level


def _form_lines(mask: np.ndarray, dark: np.ndarray, tint: np.ndarray, sw: float):
    """Long straight horizontal / vertical lines (form fields, boxes, ruled paper, folds).
    Returns (h_lines, v_lines, line darkness map).
    A straight line in the same ink as the signature is only taken when it is long (a form field);
    a shorter one may be the signer's own underline."""
    ink_dark = float(np.median(dark[mask])) if mask.any() else 0.0
    ink_tint = float(np.median(tint[mask])) if mask.any() else 0.0
    h, w = mask.shape
    m8 = mask.astype(np.uint8) * 255
    hl, vl = np.zeros_like(m8), np.zeros_like(m8)
    level = np.zeros(mask.shape, np.float32)
    min_len = int(0.22 * max(h, w))
    segs = cv2.HoughLinesP(m8, 1, np.pi / 360, threshold=max(60, min_len // 2),
                           minLineLength=min_len, maxLineGap=max(3, int(sw * 0.5)))
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4)[:300]:
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
            horiz, vert = min(ang, 180 - ang) <= 6, abs(ang - 90) <= 6
            if not (horiz or vert):
                continue
            thick, lv = _line_fit(mask, dark, x1, y1, x2, y2, sw)
            if thick:
                length = np.hypot(x2 - x1, y2 - y1)
                span = length / (w if horiz else h)
                lt = float(np.median(tint[np.linspace(y1, y2, 20).astype(int), np.linspace(x1, x2, 20).astype(int)]))
                other_ink = lv < 0.55 * ink_dark or abs(lt - ink_tint) > 18
                if not other_ink and span < 0.4:
                    continue
                th = int(round(thick + 2))
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.line(hl if horiz else vl, p1, p2, 255, th)
                tmp = np.zeros_like(level)
                cv2.line(tmp, p1, p2, float(lv), th)
                np.maximum(level, tmp, out=level)
    return (hl > 0) & mask, (vl > 0) & mask, level


def _remove_lines(mask: np.ndarray, dark: np.ndarray, rgb: np.ndarray,
                  sw: float) -> tuple[np.ndarray, np.ndarray]:
    tint = cv2.GaussianBlur(_blue_excess(rgb), (5, 5), 0)
    hl, vl, level = _form_lines(mask, dark, tint, sw)
    if not (hl.any() or vl.any()):
        return mask, np.zeros_like(mask)
    # pen on top of a line: clearly darker than the line (ruled paper, folds, faint print)
    # or a different colour (blue pen over a black printed line)
    darkb = cv2.GaussianBlur(dark, (5, 5), 0)
    on_line = hl | vl
    line_tint = float(np.median(tint[on_line])) if on_line.any() else 0.0
    pen = (darkb > level * 1.3 + 12) | (tint > line_tint + 18)
    hl, vl = hl & ~pen, vl & ~pen
    rest = (mask & ~(hl | vl)).astype(np.uint8)
    # put back the bits where a pen stroke crosses a line of the same darkness: ink on both sides
    k = max(5, int(sw * 2.5)) | 1
    across_h = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8)) > 0   # for horizontal lines
    across_v = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)) > 0   # for vertical lines
    repaired = rest.astype(bool) | (hl & across_h) | (vl & across_v)
    return repaired, mask & ~repaired


def _text_rows(chosen: np.ndarray, boxes: np.ndarray, widths: np.ndarray, seed: int,
               main_h: float) -> np.ndarray:
    """Printed text near the signature: a row of 4+ small parts of similar height, side by side,
    usually written with a thinner stroke than the pen. Returns their indexes."""
    hts = boxes[:, 3] - boxes[:, 1]
    cand = np.where(chosen & (hts < 0.5 * main_h))[0]
    cand = cand[cand != seed]
    if cand.size < 4:
        return np.array([], int)
    parent = {int(i): int(i) for i in cand}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ii, i in enumerate(cand):
        for j in cand[ii + 1:]:
            mh = min(hts[i], hts[j])
            overlap = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            gap = max(boxes[j, 0] - boxes[i, 2], boxes[i, 0] - boxes[j, 2])
            if overlap >= 0.4 * mh and gap <= 1.6 * max(hts[i], hts[j]):
                parent[root(int(i))] = root(int(j))
    groups: dict[int, list[int]] = {}
    for i in cand:
        groups.setdefault(root(int(i)), []).append(int(i))
    drop = []
    seed_w = widths[seed]
    for g in groups.values():
        if len(g) < 4:
            continue
        g = np.array(g)
        hs = hts[g]
        uniform = hs.std() / max(np.median(hs), 1) < 0.5
        thinner = np.median(widths[g]) < 0.8 * seed_w
        if uniform and (thinner or len(g) >= 8):
            drop.extend(g.tolist())
    return np.array(drop, int)


def _blue_excess(rgb: np.ndarray) -> np.ndarray:
    """How much bluer than grey a pixel is (blue / violet ballpoint vs black print)."""
    f = rgb.astype(np.float32)
    return f[..., 2] - (f[..., 0] + f[..., 1]) / 2


def _components(mask: np.ndarray):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return n, lab, stats


def _box_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between box a (x0,y0,x1,y1) and every box in b (N x 4)."""
    dx = np.maximum(0, np.maximum(b[:, 0] - a[2], a[0] - b[:, 2]))
    dy = np.maximum(0, np.maximum(b[:, 1] - a[3], a[1] - b[:, 3]))
    return np.hypot(dx, dy)


def _pick_signature(mask: np.ndarray, rgb: np.ndarray, sw: float, s: SigSettings,
                    warnings: list) -> np.ndarray:
    n, lab, st = _components(mask)
    if n <= 1:
        return mask
    ids = np.arange(1, n)
    area = st[1:, cv2.CC_STAT_AREA].astype(np.float64)

    # dust / specks
    min_area = max(3.0, s.clean * 1.6 * sw * sw)
    ok = area >= min_area
    if s.pick == "all":
        keep = np.zeros(n, bool)
        keep[ids[ok]] = True
        return keep[lab]

    # pen colour: a blue / violet pen signature on black printed text -> keep the pen ink only
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    flat_lab = lab.ravel()
    cnt = np.bincount(flat_lab, minlength=n).astype(np.float64) + 1e-6
    sat = np.bincount(flat_lab, hsv[..., 1].ravel().astype(np.float64), n) / cnt
    hx = np.bincount(flat_lab, np.cos(hsv[..., 0].ravel() * np.pi / 90.0), n) / cnt
    hy = np.bincount(flat_lab, np.sin(hsv[..., 0].ravel() * np.pi / 90.0), n) / cnt
    hue = (np.degrees(np.arctan2(hy, hx)) % 360) / 2.0          # OpenCV hue 0..180
    blue = ((hue >= 95) & (hue <= 150) & (sat >= 55))[1:]
    blue_area, total = area[ok & blue].sum(), area[ok].sum()
    blue_pen = total > 0 and blue_area >= 0.12 * total and (total - blue_area) >= 0.10 * total
    if blue_pen:
        ok &= blue

    if not ok.any():
        return np.zeros_like(mask)

    boxes = np.stack([st[1:, 0], st[1:, 1], st[1:, 0] + st[1:, 2], st[1:, 1] + st[1:, 3]], 1).astype(np.float64)
    # seed = the biggest connected stroke (by size of its box, weighted by ink)
    diag = np.hypot(st[1:, 2], st[1:, 3])
    score = np.where(ok, diag * np.sqrt(area), -1)
    seed = int(np.argmax(score))
    main_h = max(st[1 + seed, 3], st[1 + seed, 2] * 0.25)
    gap = max(4 * sw, 0.45 * main_h)

    chosen = np.zeros(len(ids), bool)
    chosen[seed] = True
    frontier = [seed]
    band = [boxes[seed, 1], boxes[seed, 3]]
    while frontier:
        nxt = []
        for c in frontier:
            near = (_box_gap(boxes[c], boxes) <= gap) & ok & ~chosen
            if not near.any():
                continue
            cy = (boxes[:, 1] + boxes[:, 3]) / 2
            in_band = (cy >= band[0] - 0.35 * main_h) & (cy <= band[1] + 0.35 * main_h)
            dot = area <= 3.0 * sw * sw
            add = np.where(near & (in_band | dot))[0]
            chosen[add] = True
            nxt.extend(add.tolist())
            if len(add):
                band = [min(band[0], boxes[add, 1].min()), max(band[1], boxes[add, 3].max())]
        frontier = nxt
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    widths = 4.0 * np.bincount(lab.ravel(), dist.ravel(), n)[1:] / np.maximum(area, 1)
    chosen[_text_rows(chosen, boxes, widths, seed, main_h)] = False

    dropped = area[ok & ~chosen].sum()
    if dropped > 0.35 * area[chosen].sum():
        warnings.append("other writing found and ignored - check the result")
    keep = np.zeros(n, bool)
    keep[ids[chosen]] = True
    keep = keep[lab]
    if blue_pen:                      # black print touching the pen strokes
        bluish = cv2.dilate((_blue_excess(rgb) > 15).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        keep &= bluish
    return keep


def _tilt(mask: np.ndarray) -> float:
    """Angle (deg) of the signature's main direction, limited to small tilts."""
    ys, xs = np.nonzero(mask)
    if xs.size < 50:
        return 0.0
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= pts.mean(0)
    cov = pts.T @ pts / len(pts)
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = vecs[:, 1]
    ang = float(np.degrees(np.arctan2(vy, vx)))
    ang = (ang + 90) % 180 - 90
    return ang if 1.0 <= abs(ang) <= 15.0 else 0.0


def crop_original(rgb: np.ndarray, r: "SigResult") -> np.ndarray:
    """The part of the original photo that the result shows, at the result's size (for before / after)."""
    if r.angle:
        rgb = _rotate(rgb, r.angle, (255, 255, 255))
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = r.box
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    crop = rgb[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    h, w = r.image.shape[:2]
    return _resize(crop, w, h)


def _rotate(img: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border)


# ------------------------------------------------------------------- main
def extract_signature(rgb: np.ndarray, s: SigSettings | None = None) -> SigResult:
    s = s or SigSettings()
    t0 = time.perf_counter()
    warnings: list[str] = []

    if s.straighten:                                  # measure the tilt on a quick first pass
        first = _analyse(rgb, s, [])
        if first is not None:
            angle = _tilt(first[0])
            if angle:
                rgb = _rotate(rgb, angle, (255, 255, 255))
        else:
            angle = 0.0
    else:
        angle = 0.0

    found = _analyse(rgb, s, warnings)
    if found is None:
        raise ValueError("no signature found - the photo looks empty or too faint")
    keep, removed, a, levels = found

    H, W = rgb.shape[:2]
    ys, xs = np.nonzero(keep)
    x0, x1 = xs.min() / a, (xs.max() + 1) / a
    y0, y1 = ys.min() / a, (ys.max() + 1) / a
    pad = 0.02 * max(x1 - x0, y1 - y0) + 2 / a       # a little room for soft stroke edges
    cx0, cy0 = int(max(0, np.floor(x0 - pad))), int(max(0, np.floor(y0 - pad)))
    cx1, cy1 = int(min(W, np.ceil(x1 + pad))), int(min(H, np.ceil(y1 + pad)))

    # output resolution: signature long side = long_side minus the margins
    inner = s.long_side / (1 + 2 * s.margin)
    f = inner / max(cx1 - cx0, cy1 - cy0)
    ow, oh = max(1, round((cx1 - cx0) * f)), max(1, round((cy1 - cy0) * f))

    gray = cv2.cvtColor(rgb[cy0:cy1, cx0:cx1], cv2.COLOR_RGB2GRAY)
    gray = _resize(gray, ow, oh)
    bg = _map(levels["bg"], a, (cx0, cy0, cx1, cy1), f, ow, oh)
    dark = _darkness(gray, bg)
    if f > 1.5:                                       # upscaled: smooth the stair-steps of a low-res photo
        dark = cv2.GaussianBlur(dark, (0, 0), min(f, 4) * 0.25)

    noise, ink = levels["noise"], levels["ink"]
    lo = noise + (0.32 - 0.2 * s.sensitivity) * (ink - noise)
    hi = noise + 0.68 * (ink - noise)
    sw_out = max(1.0, levels["sw"] / a * f)
    kk = _odd(max(3, 2.5 * sw_out))
    peak = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    top = np.clip(0.8 * peak, lo + 0.35 * (hi - lo), hi)        # faint stroke: its own peak = full black
    alpha = np.clip((dark - lo) / np.maximum(top - lo, 1.0), 0, 1)

    # only the chosen strokes (keep mask from the analysis pass, grown a bit for the soft edges)
    sel = _map_mask(keep, a, (cx0, cy0, cx1, cy1), f, ow, oh).astype(np.uint8)
    grow = max(2, int(round(f / a * 1.5)) + 1)
    sel = cv2.dilate(sel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    sel = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), grow / 2)
    alpha *= np.clip(sel * 1.5, 0, 1)
    if removed.any():                                 # form lines stay removed, even next to strokes
        rem = _map_mask(removed, a, (cx0, cy0, cx1, cy1), f, ow, oh)
        alpha *= 1.0 - np.clip(cv2.GaussianBlur(rem.astype(np.float32), (0, 0), 1.0) * 1.5, 0, 1)

    alpha = np.clip(alpha, 0, 1) ** 0.85              # solid black core, soft edges
    a8 = (alpha * 255 + 0.5).astype(np.uint8)

    m = round(s.margin * max(ow, oh))
    a8 = cv2.copyMakeBorder(a8, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    out_h, out_w = a8.shape
    if max(out_w, out_h) != s.long_side:              # exact requested size
        k = s.long_side / max(out_w, out_h)
        a8 = _resize(a8, round(out_w * k), round(out_h * k))
    rgba = np.zeros((*a8.shape, 4), np.uint8)
    rgba[..., 3] = a8

    if ink - noise < 45:
        warnings.append("very faint ink - check the result")
    mb = m / f
    box = (round(cx0 - mb), round(cy0 - mb), round(cx1 + mb), round(cy1 + mb))   # may reach past the edges
    return SigResult(rgba, box, angle, round(time.perf_counter() - t0, 2), warnings)


def _analyse(rgb: np.ndarray, s: SigSettings, warnings: list):
    H, W = rgb.shape[:2]
    a = ANALYSIS_LONG / max(H, W)
    small = _resize(rgb, round(W * a), round(H * a))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    bg = _background(gray)
    dark = _darkness(gray, bg)
    noise, ink = _levels(dark)
    if ink - noise < 12:
        return None
    # sensitivity moves the "faint stroke" threshold; strong strokes always need real ink
    lo = noise + (0.38 - 0.30 * s.sensitivity) * (ink - noise)
    hi = noise + 0.55 * (ink - noise)
    mask = _hysteresis(cv2.GaussianBlur(dark, (3, 3), 0), lo, hi)
    sw = _stroke_width(mask)
    removed = np.zeros_like(mask)
    if s.remove_lines:
        mask, removed = _remove_lines(mask, dark, small, sw)
    keep = _pick_signature(mask, small, sw, s, warnings)
    if not keep.any():
        return None
    return keep, removed, a, {"bg": bg, "noise": noise, "ink": ink, "sw": sw}


def _map(img: np.ndarray, a: float, box, f: float, ow: int, oh: int, interp=cv2.INTER_LINEAR) -> np.ndarray:
    """Sample an analysis-resolution image on the output grid of crop `box` (original px) at scale f."""
    x0, y0 = box[0], box[1]
    k = a / f
    m = np.float32([[k, 0, (x0 + 0.5 / f) * a - 0.5], [0, k, (y0 + 0.5 / f) * a - 0.5]])
    return cv2.warpAffine(img, m, (ow, oh), flags=interp | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _map_mask(mask: np.ndarray, a: float, box, f: float, ow: int, oh: int) -> np.ndarray:
    return _map(mask.astype(np.float32), a, box, f, ow, oh) > 0.5
