"""Command-line batch mode (no UI).

    .venv\\Scripts\\python cli.py input output
    .venv\\Scripts\\python cli.py input output --framing passport --face gfpgan --size 2000
"""
from __future__ import annotations

import argparse
import sys
import time

from enhancer.batch import BatchRunner
from enhancer.config import FRAMING_ASPECTS, Settings
from enhancer.models import Models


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
    ap.add_argument("--size", type=int, default=1500, help="output long side in px")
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
    a = ap.parse_args()

    settings = Settings.from_dict(dict(
        output_long_side=a.size, framing=a.framing, face_model=a.face, face_fidelity=a.fidelity,
        color_correction=a.color, studio_finish=a.studio, skin_texture=a.skin, brightness=a.brightness, contrast=a.contrast,
        background_color=a.bg, remove_background=not a.keep_bg, remove_dust=not a.no_dust,
        output_format="png" if a.png else "jpg", skip_existing=not a.redo))

    runner = BatchRunner(Models())
    runner.start(a.input, a.output, settings)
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
