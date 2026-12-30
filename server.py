"""Local web dashboard for the photo enhancer.  Run:  .venv\\Scripts\\python server.py"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from functools import lru_cache
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from enhancer.batch import BatchRunner
from enhancer.config import CACHE_DIR, FRAMING_ASPECTS, IMAGE_EXTS, ROOT, Settings
from enhancer.imageio import read_rgb, thumbnail, write_rgb
from enhancer.models import Models
from enhancer.pipeline import enhance
from enhancer.signature import SigSettings, crop_original, extract_signature

HOST, PORT = "127.0.0.1", int(os.environ.get("ENHANCER_PORT", "7860"))
PREVIEW_DIR = CACHE_DIR / "preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
SIG_IN, SIG_OUT = ROOT / "signatures" / "input", ROOT / "signatures" / "output"
for _d in (SIG_IN, SIG_OUT):
    _d.mkdir(parents=True, exist_ok=True)

models = Models()
runner = BatchRunner(models)
engine = {"ready": False, "error": None, "loading": True}


def _warmup():
    try:
        models.warmup("codeformer")
        engine.update(ready=True, loading=False)
    except Exception as e:
        traceback.print_exc()
        engine.update(error=str(e), loading=False)


app = FastAPI(title="Photo Enhancer", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.middleware("http")
async def _no_stale_ui(request, call_next):
    """Always re-check the dashboard's CSS/JS so an update never shows a half-old page."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.on_event("startup")
def _startup():
    threading.Thread(target=_warmup, daemon=True).start()


@app.get("/")
def index():
    # Stamp the CSS/JS links with their file time so the browser fetches a new copy after an update.
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    for name in ("app.css", "app.js"):
        v = int((ROOT / "web" / name).stat().st_mtime)
        html = html.replace(f"/static/{name}\"", f"/static/{name}?v={v}\"")
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/api/info")
def info():
    return {
        "device": models.device_name,
        "gpu": models.device.type == "cuda",
        "ready": engine["ready"], "loading": engine["loading"], "error": engine["error"],
        "defaults": Settings().to_dict(),
        "framings": list(FRAMING_ASPECTS),
        "default_input": str(ROOT / "input"),
        "default_output": str(ROOT / "output"),
        "sig_defaults": SigSettings().to_dict(),
        "default_sig_input": str(SIG_IN),
        "default_sig_output": str(SIG_OUT),
        "busy": runner.busy,
    }


# ------------------------------------------------------------------ batch
@app.post("/api/batch/start")
def batch_start(payload: dict = Body(...)):
    kind = payload.get("kind", "photo")
    settings = (SigSettings if kind == "signature" else Settings).from_dict(payload.get("settings"))
    try:
        runner.start(payload.get("input_dir", ""), payload.get("output_dir", ""), settings, kind)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/batch/stop")
def batch_stop():
    runner.stop()
    return {"ok": True}


@app.get("/api/batch/status")
def batch_status(since_item: int = 0, since_log: int = 0):
    snap = runner.snapshot(since_item, since_log)
    snap["engine_ready"] = engine["ready"]
    return snap


# ------------------------------------------------------------------ files
def _allowed(path: Path) -> bool:
    roots = [ROOT]
    for d in (runner.state.input_dir, runner.state.output_dir):
        if d:
            roots.append(Path(d))
    try:
        rp = path.resolve()
    except OSError:
        return False
    return rp.suffix.lower() in IMAGE_EXTS and any(r == rp or r in rp.parents for r in roots)


def _checked(path: str) -> Path:
    p = Path(path)
    if not p.is_file() or not _allowed(p):
        raise HTTPException(404, "Not found")
    return p


@lru_cache(maxsize=3000)
def _thumb(path: str, mtime: float, size: int) -> tuple[bytes, str]:
    return thumbnail(path, size)


@app.get("/api/thumb")
def thumb(path: str = Query(...), size: int = 360):
    p = _checked(path)
    size = max(64, min(size, 1600))
    data, mime = _thumb(str(p), p.stat().st_mtime, size)
    return Response(data, media_type=mime, headers={"Cache-Control": "max-age=3600"})


@app.get("/api/file")
def file(path: str = Query(...)):
    return FileResponse(_checked(path), headers={"Cache-Control": "no-cache"})


@app.post("/api/browse")
def browse(payload: dict = Body(default={})):
    """Open a native folder picker on this PC and return the chosen path."""
    initial = payload.get("initial") or str(ROOT)
    code = (
        "import sys, tkinter as tk\nfrom tkinter import filedialog\n"
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)\n"
        "p = filedialog.askdirectory(initialdir=sys.argv[1], title='Choose a folder')\n"
        "sys.stdout.write(p or '')\n"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code, initial], capture_output=True,
                             text=True, timeout=600)
        path = out.stdout.strip()
    except subprocess.TimeoutExpired:
        path = ""
    return {"path": str(Path(path)) if path else ""}


@app.post("/api/open")
def open_path(payload: dict = Body(...)):
    p = Path(payload.get("path", ""))
    if not p.exists():
        raise HTTPException(404, "Path does not exist")
    if p.is_file():
        subprocess.Popen(["explorer", "/select,", str(p)])
    else:
        os.startfile(str(p))  # type: ignore[attr-defined]
    return {"ok": True}


# ------------------------------------------------------------- quick test
def _save_upload(image: UploadFile) -> tuple[str, Path]:
    ext = Path(image.filename or "x.jpg").suffix.lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(400, "Unsupported file type")
    for old in sorted(PREVIEW_DIR.glob("*"), key=lambda p: p.stat().st_mtime)[:-40]:
        old.unlink(missing_ok=True)
    pid = uuid.uuid4().hex[:10]
    before = PREVIEW_DIR / f"{pid}_before{ext}"
    before.write_bytes(image.file.read())
    return pid, before


@app.post("/api/preview")
def preview(image: UploadFile = File(...), settings: str = Form("{}")):
    if not engine["ready"]:
        raise HTTPException(503, "AI models are still loading — try again in a moment.")
    pid, before = _save_upload(image)
    s = Settings.from_dict(json.loads(settings or "{}"))
    try:
        res = enhance(read_rgb(before), s, models)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Processing failed: {e}")
    after = PREVIEW_DIR / f"{pid}_after.{s.output_format}"
    warn = write_rgb(after, res.image, s.output_format, s.jpeg_quality, s.dpi, s.max_file_kb)
    if warn:
        res.warnings.append(warn)
    h, w = res.image.shape[:2]
    return {"before": str(before), "after": str(after), "seconds": res.seconds,
            "kb": round(after.stat().st_size / 1024), "dpi": s.dpi,
            "faces": res.faces, "warnings": res.warnings, "timings": res.timings,
            "size": [w, h]}


@app.post("/api/sig-preview")
def sig_preview(image: UploadFile = File(...), settings: str = Form("{}")):
    """Signature quick test - no AI models needed, so it works while they are still loading."""
    pid, before = _save_upload(image)
    s = SigSettings.from_dict(json.loads(settings or "{}"))
    try:
        rgb = read_rgb(before)
        res = extract_signature(rgb, s)
    except ValueError as e:
        raise HTTPException(422, str(e).capitalize())
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Processing failed: {e}")
    after = PREVIEW_DIR / f"{pid}_after.png"
    write_rgb(after, res.image, "png")
    h, w = res.image.shape[:2]
    crop = crop_original(rgb, res)          # same area and size, so the slider lines up
    before_crop = PREVIEW_DIR / f"{pid}_before_crop.jpg"
    write_rgb(before_crop, crop, "jpg", 92)
    return {"before": str(before_crop), "after": str(after), "seconds": res.seconds,
            "kb": round(after.stat().st_size / 1024), "warnings": res.warnings,
            "size": [w, h], "angle": round(res.angle, 1)}


if __name__ == "__main__":
    import uvicorn

    url = f"http://{HOST}:{PORT}"
    if "--no-browser" not in sys.argv:
        threading.Thread(target=lambda: (time.sleep(1.5), webbrowser.open(url)), daemon=True).start()
    print(f"\n  Photo Enhancer running at {url}\n  (close this window to stop)\n")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
