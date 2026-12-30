"""Command-line batch mode (no UI).

    .venv\\Scripts\\python cli.py input output
    .venv\\Scripts\\python cli.py input output --framing passport --face gfpgan --size 2000
    .venv\\Scripts\\python cli.py input output --width 35 --height 45 --unit mm --dpi 300 --max-kb 200
    .venv\\Scripts\\python cli.py input output --percent 200
    .venv\\Scripts\\python cli.py signatures\\input signatures\\output --signature --size 1200
"""
from __future__ import annotations

import argparse
import sys
import time

from enhancer.batch import BatchRunner
from enhancer.config import FRAMING_ASPECTS, Settings
from enhancer.models import Models
from enhancer.signature import SigSettings


def main() -> int:
    # Windows consoles / pipes may not be UTF-8; never crash on ✓ or … in the log
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Batch photo enhancer")
    ap.add_argument("input", nargs="?", default="input")
    ap.add_argument("output", nargs="?", default="output")
    ap.add_argument("--size", type=int, default=0, help="output long side in px (photos 1500, signatures 1200)")
    ap.add_argument("--framing", choices=list(FRAMING_ASPECTS), default="auto")
    ap.add_argument("--face", choices=["codeformer", "gfpgan", "none"], default="codeformer")
    ap.add_argument("--fidelity", type=float, default=0.7)
    ap.add_argument("--color", type=float, default=0.7)
    ap.add_argument("--studio", type=float, default=0.85, help="studio finish 0..1")
    ap.add_argument("--skin", type=float, default=0.7, help="real skin texture 0..1 (0 = smooth)")
    ap.add_argument("--brightness", type=float, default=0.0, help="-0.5 .. 0.5")
    ap.add_argument("--contrast", type=float, default=0.0, help="-0.5 .. 0.5")
    ap.add_argument("--bg", default="#ffffff", help="background color, e.g. #ffffff")
    ap.add_argument("--keep-bg", action="store_true", help="do not replace the background")
    ap.add_argument("--no-dust", action="store_true", help="skip dust / speck removal")
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--redo", action="store_true", help="re-process photos already in output")
    ap.add_argument("--width", type=float, default=0, help="custom width (in --unit); 0 = auto")
    ap.add_argument("--height", type=float, default=0, help="custom height (in --unit); 0 = auto")
    ap.add_argument("--unit", choices=["px", "mm", "cm", "in"], default="px")
    ap.add_argument("--dpi", type=int, default=300, help="for mm/cm/in, also saved in the file")
    ap.add_argument("--percent", type=float, default=0, help="output = this %% of the cropped photo")
    ap.add_argument("--max-kb", type=int, default=0, help="max JPG file size in KB (0 = no limit)")
    ap.add_argument("--signature", action="store_true", help="signature mode: transparent PNG, pure black ink")
    ap.add_argument("--keep-all", action="store_true", help="signature mode: keep all ink, not only the signature")
    ap.add_argument("--straighten", action="store_true", help="signature mode: level a tilted photo")
    ap.add_argument("--margin", type=float, default=0.05, help="signature mode: transparent margin (0.05 = 5%%)")
    a = ap.parse_args()

    if a.signature:
        sig = SigSettings.from_dict(dict(long_side=a.size or 1200, margin=a.margin, straighten=a.straighten,
                                         pick="all" if a.keep_all else "auto", skip_existing=not a.redo))
        return _run(BatchRunner(Models()), a.input, a.output, sig, "signature")

    settings = Settings.from_dict(dict(
        output_long_side=a.size or 1500, framing=a.framing, face_model=a.face, face_fidelity=a.fidelity,
        color_correction=a.color, studio_finish=a.studio, skin_texture=a.skin, brightness=a.brightness, contrast=a.contrast,
        background_color=a.bg, remove_background=not a.keep_bg, remove_dust=not a.no_dust,
        output_format="png" if a.png else "jpg", skip_existing=not a.redo,
        size_mode="custom" if (a.width or a.height) else "percent" if a.percent else "long",
        size_w=a.width, size_h=a.height, size_unit=a.unit, dpi=a.dpi,
        size_percent=a.percent or 100, max_file_kb=a.max_kb))

    return _run(BatchRunner(Models()), a.input, a.output, settings, "photo")


def _run(runner: BatchRunner, inp: str, out: str, settings, kind: str) -> int:
    runner.start(inp, out, settings, kind)
    seen_log = 0
    try:
        while runner.busy:
            snap = runner.snapshot(10**9, seen_log)
            for line in snap["log"]:
                print(line, flush=True)
            seen_log = snap["log_count"]
            time.sleep(0.3)
    except KeyboardInterrupt:
        runner.stop()
        while runner.busy:
            time.sleep(0.2)
    for line in runner.snapshot(10**9, seen_log)["log"]:
        print(line)
    return 0 if runner.state.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
