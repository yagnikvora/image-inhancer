"""Loads the AI models once and exposes simple numpy-in / numpy-out functions."""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np
import torch

from .config import MODELS_DIR

os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if (MODELS_DIR / "hf" / "hub" / "models--ZhengPeng7--BiRefNet").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # already downloaded: never touch the network

BIREFNET_REPO = "ZhengPeng7/BiRefNet"


def _to_tensor(rgb: np.ndarray, device, dtype) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0)
    return t.unsqueeze(0).to(device=device, dtype=dtype)


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    t = t.squeeze(0).float().clamp_(0, 1).permute(1, 2, 0)
    return (t.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


class Models:
    """Lazy loader for all models. Thread-safe; GPU work is serialized by `lock`."""

    def __init__(self):
        want = os.environ.get("ENHANCER_DEVICE", "").strip().lower()  # "cpu" forces CPU mode
        use_cuda = want != "cpu" and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.half = self.device.type == "cuda"
        self.lock = threading.RLock()
        self._esrgan = None
        self._faces: dict[str, torch.nn.Module] = {}
        self._birefnet = None
        self._detector = None

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            return torch.cuda.get_device_name(0)
        return "CPU (no CUDA GPU found — will be slow)"

    # ---------------------------------------------------------------- loaders
    def _load_spandrel(self, filename: str):
        from spandrel import ModelLoader
        import spandrel_extra_arches
        try:
            spandrel_extra_arches.install()
        except Exception:
            pass  # already installed
        path = MODELS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}. Run setup.bat again.")
        return ModelLoader().load_from_file(str(path))

    def esrgan(self):
        if self._esrgan is None:
            desc = self._load_spandrel("RealESRGAN_x4plus.pth")
            m = desc.model.eval().to(self.device)
            if self.half and desc.supports_half:
                m = m.half()
            self._esrgan = (m, desc.scale, next(m.parameters()).dtype)
        return self._esrgan

    def face_model(self, name: str):
        if name not in self._faces:
            fname = {"codeformer": "codeformer.pth", "gfpgan": "GFPGANv1.4.pth"}[name]
            desc = self._load_spandrel(fname)
            self._faces[name] = desc.model.eval().to(self.device)
        return self._faces[name]

    def birefnet(self):
        if self._birefnet is None:
            from transformers import AutoModelForImageSegmentation
            # Newer transformers load this checkpoint in float16 by default.
            # Half precision is only safe (and fast) on a GPU; on CPU it crashes.
            m = AutoModelForImageSegmentation.from_pretrained(
                BIREFNET_REPO, trust_remote_code=True, dtype=torch.float32)
            m = m.float().eval().to(self.device)
            if self.half:
                m = m.half()
            self._birefnet = m
        return self._birefnet

    def detector(self):
        if self._detector is None:
            from .face import FaceDetector
            self._detector = FaceDetector(str(MODELS_DIR / "face_detection_yunet_2023mar.onnx"))
        return self._detector

    def warmup(self, face_model: str = "codeformer") -> None:
        with self.lock:
            self.esrgan()
            self.detector()
            self.birefnet()
            if face_model != "none":
                self.face_model(face_model)

    # -------------------------------------------------------------- inference
    @torch.inference_mode()
    def upscale4x(self, rgb: np.ndarray, tile: int = 512, pad: int = 16) -> np.ndarray:
        """Real-ESRGAN x4 with overlapping tiles (keeps VRAM use low)."""
        with self.lock:
            m, scale, dtype = self.esrgan()
            h, w = rgb.shape[:2]
            x = _to_tensor(rgb, self.device, dtype)
            if h <= tile and w <= tile:
                return _to_numpy(m(x))
            out = torch.empty((1, 3, h * scale, w * scale), dtype=dtype, device=self.device)
            for y0 in range(0, h, tile):
                for x0 in range(0, w, tile):
                    y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                    py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
                    py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                    o = m(x[:, :, py0:py1, px0:px1])
                    oy, ox = (y0 - py0) * scale, (x0 - px0) * scale
                    out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                        o[:, :, oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
            return _to_numpy(out)

    @torch.inference_mode()
    def restore_face(self, face512: np.ndarray, model_name: str, fidelity: float) -> np.ndarray:
        with self.lock:
            m = self.face_model(model_name)
            x = _to_tensor(face512, self.device, torch.float32) * 2.0 - 1.0
            if model_name == "codeformer":
                y = m(x, weight=float(fidelity))[0]
            else:
                y = m(x, return_rgb=False)[0]
            return _to_numpy((y + 1.0) / 2.0)

    @torch.inference_mode()
    def segment_person(self, rgb: np.ndarray, size: int = 1024) -> np.ndarray:
        """Foreground probability map (HxW float32 0..1) from BiRefNet."""
        with self.lock:
            m = self.birefnet()
            h, w = rgb.shape[:2]
            small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA if max(h, w) > size
                               else cv2.INTER_CUBIC)
            x = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            x = ((x - mean) / std).unsqueeze(0).to(self.device, dtype=next(m.parameters()).dtype)
            pred = m(x)[-1].sigmoid().float()[0, 0].cpu().numpy()
            return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

    def detect_faces(self, rgb: np.ndarray):
        return self.detector().detect(rgb)
