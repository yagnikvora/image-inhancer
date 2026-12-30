from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Output aspect ratios (width / height) for the framing options.
FRAMING_ASPECTS = {
    "auto": None,          # smart crop around the person, natural aspect
    "passport": 35 / 45,   # 35 x 45 mm
    "4x5": 4 / 5,
    "3x4": 3 / 4,
    "1x1": 1.0,
    "original": None,      # keep the whole original frame (no re-cropping)
}


SIZE_MODES = ("long", "custom", "percent")
SIZE_UNITS = {"px": None, "mm": 25.4, "cm": 2.54, "in": 1.0}   # units per inch
MIN_PX, MAX_PX = 64, 8000


@dataclass
class Settings:
    # --- output size
    size_mode: str = "long"           # long = long side in px | custom = width x height | percent
    output_long_side: int = 1500      # "long" mode
    size_w: float = 0.0               # "custom" mode; 0 = automatic from the other side
    size_h: float = 0.0
    size_unit: str = "px"             # px | mm | cm | in
    dpi: int = 300                    # for mm / cm / in, also written into the file
    size_percent: float = 100.0       # "percent" mode: % of the cropped photo
    max_file_kb: int = 0              # JPG only; 0 = no limit
    framing: str = "auto"
    headroom: float = 0.08            # space above the head, fraction of person height
    face_model: str = "codeformer"    # codeformer | gfpgan | none
    face_fidelity: float = 0.7        # CodeFormer only: 0 = max quality, 1 = max likeness
    face_strength: float = 1.0        # blend of restored face over the upscaled face
    remove_background: bool = True
    background_color: str = "#ffffff"
    color_correction: float = 0.7     # 0 = off, 1 = full auto color/contrast
    remove_dust: bool = True          # scanner dust / specks
    studio_finish: float = 0.85       # final grade toward bright, clean studio look
    skin_texture: float = 0.7        # real skin: texture, matte, even tone (0 = smooth/airbrushed)
    brightness: float = 0.0           # -0.5 .. 0.5 manual
    contrast: float = 0.0             # -0.5 .. 0.5 manual
    sharpen: float = 0.3
    output_format: str = "jpg"        # jpg | png
    jpeg_quality: int = 95
    skip_existing: bool = True

    @classmethod
    def from_dict(cls, data: dict | None) -> "Settings":
        s = cls()
        if not data:
            return s
        for f in fields(cls):
            if f.name in data and data[f.name] is not None:
                default = getattr(s, f.name)
                try:
                    value = type(default)(data[f.name]) if not isinstance(default, bool) else bool(data[f.name])
                except (TypeError, ValueError):
                    continue
                setattr(s, f.name, value)
        s.output_long_side = int(min(max(s.output_long_side, 256), MAX_PX))
        if s.size_mode not in SIZE_MODES:
            s.size_mode = "long"
        if s.size_unit not in SIZE_UNITS:
            s.size_unit = "px"
        s.size_w = min(max(s.size_w, 0.0), 100000.0)
        s.size_h = min(max(s.size_h, 0.0), 100000.0)
        s.dpi = int(min(max(s.dpi, 50), 1200))
        s.size_percent = min(max(s.size_percent, 5.0), 1000.0)
        s.max_file_kb = int(min(max(s.max_file_kb, 0), 50000))
        if s.size_mode == "custom" and not (s.size_w or s.size_h):
            s.size_mode = "long"
        s.face_fidelity = min(max(s.face_fidelity, 0.0), 1.0)
        s.face_strength = min(max(s.face_strength, 0.0), 1.0)
        s.color_correction = min(max(s.color_correction, 0.0), 1.0)
        s.sharpen = min(max(s.sharpen, 0.0), 1.5)
        s.studio_finish = min(max(s.studio_finish, 0.0), 1.0)
        s.skin_texture = min(max(s.skin_texture, 0.0), 1.0)
        s.brightness = min(max(s.brightness, -0.5), 0.5)
        s.contrast = min(max(s.contrast, -0.5), 0.5)
        s.headroom = min(max(s.headroom, 0.0), 0.5)
        s.jpeg_quality = int(min(max(s.jpeg_quality, 60), 100))
        if s.framing not in FRAMING_ASPECTS:
            s.framing = "auto"
        if s.face_model not in ("codeformer", "gfpgan", "none"):
            s.face_model = "codeformer"
        if s.output_format not in ("jpg", "png"):
            s.output_format = "jpg"
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    # ------------------------------------------------------------ output size
    def custom_px(self) -> tuple[int, int]:
        """Custom width / height converted to pixels (0 = automatic)."""
        per_inch = SIZE_UNITS[self.size_unit]
        conv = (lambda v: v) if per_inch is None else (lambda v: v / per_inch * self.dpi)
        return tuple(int(round(conv(v))) if v > 0 else 0 for v in (self.size_w, self.size_h))

    def target_aspect(self) -> float | None:
        """Width / height forced by an exact custom size, else None."""
        if self.size_mode == "custom":
            w, h = self.custom_px()
            if w and h:
                return w / h
        return None

    def target_size(self, crop_w: int, crop_h: int) -> tuple[int, int]:
        """Final output size in pixels for a cropped photo of crop_w x crop_h."""
        if self.size_mode == "custom":
            w, h = self.custom_px()
            if w and h:
                tw, th = w, h
            elif w:
                tw, th = w, w * crop_h / crop_w
            else:
                tw, th = h * crop_w / crop_h, h
        elif self.size_mode == "percent":
            tw, th = crop_w * self.size_percent / 100, crop_h * self.size_percent / 100
        else:
            k = self.output_long_side / max(crop_w, crop_h)
            tw, th = crop_w * k, crop_h * k
        big = max(tw, th)
        if big > MAX_PX:                       # keep the shape, cap the size
            tw, th = tw * MAX_PX / big, th * MAX_PX / big
        return max(MIN_PX, int(round(tw))), max(MIN_PX, int(round(th)))


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    v = value.strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    try:
        return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
    except (ValueError, IndexError):
        return 255, 255, 255
