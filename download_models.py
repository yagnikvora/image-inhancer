"""Download all model weights into ./models (safe to run again; skips finished files)."""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))

FILES = {
    "RealESRGAN_x4plus.pth": ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", 60_000_000),
    "GFPGANv1.4.pth": ("https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth", 340_000_000),
    "codeformer.pth": ("https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth", 370_000_000),
    "face_detection_yunet_2023mar.onnx": ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", 200_000),
}


def fetch(name: str, url: str, min_size: int) -> None:
    dst = MODELS / name
    if dst.exists() and dst.stat().st_size >= min_size:
        print(f"  ok   {name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 9):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "ab" if have and r.status == 206 else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size >= min_size:
                tmp.replace(dst)
                print(f"  done {name}")
                return
        except Exception as e:
            print(f"  retry {attempt} for {name}: {e}")
            time.sleep(3)
    sys.exit(f"Could not download {name}. Check your internet connection and run again.")


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    print("Downloading model weights…")
    for name, (url, size) in FILES.items():
        fetch(name, url, size)
    print("Downloading background-removal model (BiRefNet)…")
    from huggingface_hub import snapshot_download
    for attempt in range(1, 6):
        try:
            snapshot_download("ZhengPeng7/BiRefNet")
            break
        except Exception as e:
            print(f"  retry {attempt}: {e}")
            time.sleep(3)
    print("All models ready.")


if __name__ == "__main__":
    main()
