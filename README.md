# Photo Enhancer

Batch-enhance hundreds of scanned / low-quality portrait photos on your own PC (NVIDIA GPU), with a live dashboard.

For every photo it:

1. **Finds the person** (BiRefNet) and drops scan borders, paper edges and date stamps
2. **Removes dust & specks** from the scan (faces are protected)
3. **Fixes color & contrast**: removes blue/green scanner casts, lifts faded prints, corrects skin tone and face exposure
4. **Re-frames** the portrait (auto, passport 35×45, 4:5, 3:4, square or original)
5. **Upscales 4×** (Real-ESRGAN)
6. **Restores the face** (CodeFormer or GFPGAN) and blends it back seamlessly
7. **Studio finish**: bright, evenly lit face, true blacks, vivid clothes
8. **Real skin**: natural pore texture, matte skin, even tone (no airbrushed look)
9. **Puts a clean background** behind the person (white or any color)

Everything runs offline. Photos never leave your computer.

## Start

Double-click **`run.bat`**. The dashboard opens in your browser at http://127.0.0.1:7860.

1. Set **Input photos** (folder with your 1000 photos, subfolders are included) and **Save enhanced photos to**.
2. Pick a preset, or use **Quick test** to try settings on one photo.
3. Press **Start batch**. Watch progress, ETA, the latest before/after, and every finished photo.
4. Click any photo for a full-size before/after slider (← → to browse, Esc to close).

**Stop** finishes the current photo and stops. Press **Start** again to continue: photos already in the output folder are skipped ("Skip already done").

> Plug in the laptop charger for big batches. On battery Windows slows the GPU down 2–4×.
> Expect about 3–5 seconds per photo on an RTX 4060, so roughly 1 hour for 1000 photos.

## Settings

| Setting | What it does |
|---|---|
| Output size | **Long side** (px), **Custom size** (width × height in px, mm, cm or inch, with print DPI; leave one side empty to keep the shape) or **Percent** of the cropped photo. An exact width × height also sets the crop shape. DPI is saved in the file so it prints at the right size |
| Max file size | JPG only: lowers JPG quality (never the pixel size) until the file is under this many KB, for upload portals |
| Framing | Auto crop around the person, fixed aspect, or keep original frame |
| Face restoration | CodeFormer (best for old/blurry scans), GFPGAN, or off |
| Likeness | CodeFormer only. Higher = closer to the real face, lower = more detail |
| Face strength | How much of the restored face is used (lower = more natural) |
| Color & contrast fix | 0 = off, 100% = strongest auto correction of the scan (casts, fading) |
| Studio finish | Final grade toward a bright studio look: well-lit warm skin, true blacks, vivid clothes, even face lighting |
| Real skin texture | Brings back real skin: pores and fine detail, matte (no plastic shine), even warm tone, natural rose lips. 0 = smooth/airbrushed |
| Brightness / Contrast | Manual fine-tuning on top (−50% … +50%) |
| Remove dust & specks | Cleans small scanner dust on clothes/background |
| Replace background | Swap background for white / grey / blue / any color |
| Skip already done | Resume safely; turn off to redo everything |

The **Needs check** filter in the gallery shows photos where no face or person was detected. Review those by hand.

## Command line (no UI)

```
.venv\Scripts\python cli.py "D:\Photos\in" "D:\Photos\out"
.venv\Scripts\python cli.py in out --framing passport --face gfpgan --size 2000 --png
.venv\Scripts\python cli.py in out --width 35 --height 45 --unit mm --dpi 300 --max-kb 200
.venv\Scripts\python cli.py in out --percent 200
.venv\Scripts\python cli.py --help
```

## Setup on another PC

Needs Windows, Python 3.10+ and an NVIDIA GPU (CPU works but is very slow). Run **`setup.bat`** once. It installs PyTorch (CUDA 12.6), the libraries, and downloads the models (~1.7 GB) into `models/`.

A simple 2-page guide with system requirements and batch time estimates for different GPUs is in [docs/Photo-Enhancer-Setup-Guide.pdf](docs/Photo-Enhancer-Setup-Guide.pdf).

Or let Claude Code do it: give it [docs/CLAUDE-SETUP.md](docs/CLAUDE-SETUP.md) ("Read CLAUDE-SETUP.md and set up the Photo Enhancer"). Check an install any time with `.venv\Scripts\python selftest.py`.

To force CPU mode (e.g. for testing), set `ENHANCER_DEVICE=cpu` before `run.bat`.

## Files

```
run.bat / setup.bat     start / install
server.py               dashboard backend (FastAPI)
web/                    dashboard UI
cli.py                  command-line batch mode
enhancer/
  pipeline.py           the full per-photo pipeline
  models.py             model loading + GPU inference
  color.py              color, tone, skin and dust correction
  face.py               face detection, alignment, paste-back
  framing.py            person crop / border removal
  batch.py              background batch runner
models/                 AI model weights
```

Model licenses: Real-ESRGAN and GFPGAN (BSD/Apache), BiRefNet (MIT). CodeFormer is under the S-Lab license (non-commercial). Fine for personal use. Switch to GFPGAN if you ever use this commercially.
