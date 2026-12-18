"""Check that the install works: GPU, model files, every model loads, one test image runs.

    .venv\\Scripts\\python selftest.py

Prints PASS at the end, or FAIL with the reason. Uses a generated test image, no real photos.
"""
from __future__ import annotations

import sys
import time


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    import numpy as np
    import torch

    print(f"python      {sys.version.split()[0]}")
    print(f"torch       {torch.__version__}")
    cuda = torch.cuda.is_available()
    print(f"cuda        {cuda} (torch built for CUDA {torch.version.cuda})")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"gpu         {p.name}, {p.total_memory / 2**30:.1f} GB VRAM")
    elif torch.version.cuda is None:
        print("WARNING     torch is the CPU-only build - reinstall torch==2.14.1+cu126 (see docs/CLAUDE-SETUP.md)")

    from enhancer.config import MODELS_DIR, Settings
    need = ["RealESRGAN_x4plus.pth", "GFPGANv1.4.pth", "codeformer.pth", "face_detection_yunet_2023mar.onnx"]
    missing = [n for n in need if not (MODELS_DIR / n).exists()]
    if not (MODELS_DIR / "hf").exists():
        missing.append("hf (BiRefNet)")
    if missing:
        print(f"FAIL        missing model files: {', '.join(missing)} - run download_models.py")
        return 1
    print("models      all files present")

    from enhancer.models import Models
    from enhancer.pipeline import enhance

    m = Models()
    print(f"device      {m.device_name}")
    t = time.time()
    m.warmup("codeformer")
    m.face_model("gfpgan")
    print(f"load        all models loaded in {time.time() - t:.1f} s")

    # synthetic "portrait": grey backdrop, skin-coloured head, dark body
    h, w = 900, 700
    img = np.full((h, w, 3), 205, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    img[((xx - 350) / 150) ** 2 + ((yy - 330) / 190) ** 2 < 1] = (196, 150, 125)
    img[(yy > 520) & (np.abs(xx - 350) < 260 - (yy - 520) * -0.3)] = (40, 45, 60)

    t = time.time()
    r = enhance(img, Settings(), m)
    print(f"enhance     test image -> {r.image.shape[1]}x{r.image.shape[0]} in {time.time() - t:.1f} s")
    if r.image.ndim != 3 or max(r.image.shape[:2]) < 1000:
        print("FAIL        unexpected output size")
        return 1
    if cuda:
        print(f"vram peak   {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("PASS" if cuda else "PASS (CPU mode - works, but about 1.5-3 min per photo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
