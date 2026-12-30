"""Background batch processing with live progress for the UI."""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .config import IMAGE_EXTS, Settings
from .imageio import read_rgb, write_rgb
from .models import Models
from .pipeline import enhance
from .signature import SigSettings, extract_signature

KINDS = ("photo", "signature")


def list_images(folder: Path) -> list[Path]:
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: str(p).lower())


def output_path_for(src: Path, input_dir: Path, output_dir: Path, fmt: str) -> Path:
    rel = src.relative_to(input_dir)
    return (output_dir / rel).with_suffix(".png" if fmt == "png" else ".jpg")


@dataclass
class Item:
    index: int
    name: str
    src: str
    dst: str
    status: str            # done | failed | skipped
    seconds: float = 0.0
    faces: int = 0
    message: str = ""
    finished_at: float = 0.0


@dataclass
class BatchState:
    state: str = "idle"    # idle | loading | running | stopping | finished | stopped | error
    kind: str = "photo"    # photo | signature
    input_dir: str = ""
    output_dir: str = ""
    total: int = 0
    processed: int = 0     # done + failed + skipped
    done: int = 0
    failed: int = 0
    skipped: int = 0
    no_face: int = 0
    current: str = ""
    current_src: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    work_seconds: float = 0.0   # time spent on actually processed (not skipped) images
    items: list = field(default_factory=list)
    log: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)


class BatchRunner:
    def __init__(self, models: Models):
        self.models = models
        self.state = BatchState()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ api
    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, input_dir: str, output_dir: str, settings: Settings | SigSettings,
              kind: str = "photo") -> None:
        if kind not in KINDS:
            raise ValueError(f"Unknown mode: {kind}")
        if self.busy:
            raise RuntimeError("A batch is already running.")
        inp, out = Path(input_dir).expanduser().resolve(), Path(output_dir).expanduser().resolve()
        if not inp.is_dir():
            raise ValueError(f"Input folder not found: {inp}")
        if out == inp or inp in out.parents:
            raise ValueError("Output folder must be outside the input folder.")
        out.mkdir(parents=True, exist_ok=True)
        files = list_images(inp)
        if not files:
            raise ValueError(f"No images (.jpg .png .webp .bmp .tif) found in {inp}")
        self._stop.clear()
        with self._lock:
            self.state = BatchState(state="loading", kind=kind, input_dir=str(inp), output_dir=str(out),
                                    total=len(files), started_at=time.time(),
                                    settings=settings.to_dict())
        self._log(f"Found {len(files)} images in {inp}")
        self._thread = threading.Thread(target=self._run, args=(files, inp, out, settings, kind),
                                        daemon=True, name="batch")
        self._thread.start()

    def stop(self) -> None:
        if self.busy:
            self._stop.set()
            with self._lock:
                self.state.state = "stopping"
            self._log("Stopping after the current photo…")

    def snapshot(self, since_item: int = 0, since_log: int = 0) -> dict:
        with self._lock:
            s = self.state
            active = s.work_seconds / max(1, s.done + s.failed)
            remaining = s.total - s.processed
            eta = remaining * active if (s.done + s.failed) and s.state in ("running", "loading") else None
            end = s.finished_at or time.time()
            return {
                "state": s.state, "kind": s.kind, "input_dir": s.input_dir, "output_dir": s.output_dir,
                "total": s.total, "processed": s.processed, "done": s.done,
                "failed": s.failed, "skipped": s.skipped, "no_face": s.no_face,
                "current": s.current, "current_src": s.current_src,
                "elapsed": round(end - s.started_at, 1) if s.started_at else 0,
                "avg_seconds": round(active, 2) if (s.done + s.failed) else None,
                "eta_seconds": round(eta) if eta is not None else None,
                "items": [vars(i) for i in s.items[since_item:]],
                "item_count": len(s.items),
                "log": s.log[since_log:],
                "log_count": len(s.log),
            }

    # ------------------------------------------------------------- internals
    def _log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        with self._lock:
            self.state.log.append(line)
            if len(self.state.log) > 5000:
                del self.state.log[:1000]

    def _add(self, item: Item) -> None:
        with self._lock:
            s = self.state
            item.finished_at = time.time()
            s.items.append(item)
            s.processed += 1
            if item.status == "done":
                s.done += 1
                s.work_seconds += item.seconds
                if s.kind == "photo" and item.faces == 0 and s.settings.get("face_model") != "none":
                    s.no_face += 1
            elif item.status == "failed":
                s.failed += 1
                s.work_seconds += item.seconds
            else:
                s.skipped += 1

    def _run(self, files: list[Path], inp: Path, out: Path, settings, kind: str) -> None:
        sig = kind == "signature"
        try:
            if sig:
                self._log("Signature mode: cleaning to transparent PNG (no AI models needed).")
            else:
                self._log(f"Loading AI models on {self.models.device_name}…")
                self.models.warmup(settings.face_model)
            with self._lock:
                self.state.state = "running"
            self._log("Processing started." if sig else "Models ready. Processing started.")

            for idx, src in enumerate(files):
                if self._stop.is_set():
                    break
                rel = str(src.relative_to(inp))
                dst = output_path_for(src, inp, out, "png" if sig else settings.output_format)
                with self._lock:
                    self.state.current, self.state.current_src = rel, str(src)

                if settings.skip_existing and dst.exists():
                    self._add(Item(idx, rel, str(src), str(dst), "skipped", message="already done"))
                    continue

                t0 = time.perf_counter()
                try:
                    rgb = read_rgb(src)
                    if sig:
                        res = extract_signature(rgb, settings)
                        write_rgb(dst, res.image, "png")
                        faces, what = 0, f"{res.image.shape[1]}×{res.image.shape[0]} px"
                    else:
                        res = enhance(rgb, settings, self.models)
                        w = write_rgb(dst, res.image, settings.output_format, settings.jpeg_quality,
                                      settings.dpi, settings.max_file_kb)
                        if w:
                            res.warnings.append(w)
                        faces, what = res.faces, f"{res.faces} face{'s' if res.faces != 1 else ''}"
                    secs = round(time.perf_counter() - t0, 2)
                    msg = "; ".join(res.warnings)
                    self._add(Item(idx, rel, str(src), str(dst), "done", secs, faces, msg))
                    self._log(f"✓ {rel}  ({secs}s, {what})" + (f"  ⚠ {msg}" if msg else ""))
                except Exception as e:  # keep going on bad files
                    secs = round(time.perf_counter() - t0, 2)
                    self._add(Item(idx, rel, str(src), str(dst), "failed", secs, 0, str(e)))
                    self._log(f"✗ {rel}  FAILED: {e}")
                    traceback.print_exc()
                    if "out of memory" in str(e).lower():
                        import torch
                        torch.cuda.empty_cache()

            stopped = self._stop.is_set()
            with self._lock:
                s = self.state
                s.state = "stopped" if stopped else "finished"
                s.current = s.current_src = ""
                s.finished_at = time.time()
            self._log(("Stopped. " if stopped else "All done! ")
                      + f"{self.state.done} {'cleaned' if sig else 'enhanced'}, {self.state.skipped} skipped, "
                        f"{self.state.failed} failed.")
        except Exception as e:
            traceback.print_exc()
            with self._lock:
                self.state.state = "error"
                self.state.finished_at = time.time()
            self._log(f"ERROR: {e}")
