# Photo Enhancer: setup instructions for Claude Code

> **For the person:** put this file in any folder (e.g. `D:\`), open Claude Code in that folder and say:
> *"Read CLAUDE-SETUP.md and set up the Photo Enhancer on this PC by following it."*
> Claude will check your PC, install everything, test it, and tell you when it's ready.
> Setup takes about 20-40 minutes, mostly downloading (about 6 GB).

---

## Your task (Claude)

Set up the **Photo Enhancer** project on this Windows PC so the person can double-click `run.bat` and batch-enhance photos.

It is a local Python app: FastAPI server plus a browser dashboard. It uses PyTorch with these models: Real-ESRGAN, CodeFormer/GFPGAN, BiRefNet and YuNet.

You are done when **`selftest.py` prints `PASS`** and you have told the person how to start it.

### Rules
- **Photos are private.** Don't open, upload or copy any of the person's photos. You don't need them; `selftest.py` uses a generated image.
- **Don't commit, push or change the code.** If something in the code seems broken, explain it to the person instead.
- **Ask before installing system software** (Python, NVIDIA driver, Git). Driver updates need a restart, so the person must do them.
- `setup.bat` and `run.bat` end with `pause` and will hang a non-interactive shell. Run the equivalent commands below yourself.
- The exact versions below are tested. **Don't upgrade torch or change the CUDA build.**

### Shell commands
The commands work in both PowerShell and Git Bash. Run them from the project folder: the one that contains `server.py`.

---

## Step 1: Get the project folder

Check if the project is already here: look for `server.py`, `enhancer/` and `setup.bat` in the current folder or wherever the person says they put it.

If it is missing, the repo is **private**: https://github.com/yagnikvora/image-inhancer
- If `gh auth status` shows a logged-in account with access, run `gh repo clone yagnikvora/image-inhancer`. Choose a short path without spaces, e.g. `D:\image-inhancer`.
- Otherwise ask the person for one of these:
  - Get added as a collaborator, then sign in with `gh auth login`.
  - Download the ZIP from GitHub and extract it.
  - Copy the folder from the owner's PC.

If the folder was **copied from another PC** and contains a `.venv` folder, delete `.venv`: a venv cannot be moved between PCs. A copied `models` folder is good to keep, because it skips the download.

## Step 2: Check the PC

Run these checks and report the results to the person in plain words.

| Check | Command | Need |
|---|---|---|
| Windows 64-bit | `systeminfo` (or `$env:PROCESSOR_ARCHITECTURE`) | Windows 10/11 x64 |
| NVIDIA GPU + driver | `nvidia-smi` | Driver **560+**, header shows **CUDA Version 12.6 or higher**, 4 GB+ VRAM (6 GB+ is better) |
| Python 3.11 | `py -0p` (list installed Pythons) | A 3.11 64-bit entry |
| Disk | free space on the project drive | 10 GB+ free, plus room for output photos |
| RAM | `systeminfo` | 8 GB minimum, 16 GB recommended |

If a check fails:
- **`nvidia-smi` is not found / there is no NVIDIA GPU:** the app still works in **CPU mode**, but takes about 1.5-3 min per photo instead of 3-10 s. Tell the person this and ask whether to continue.
- **Driver is older than 560 / CUDA below 12.6:** ask the person to update from nvidia.com/drivers (or the NVIDIA app) and restart, then continue. Without the update, torch will not see the GPU.
- **No Python 3.11:** ask the person, then install it with `winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements`. If winget isn't available, have them use the python.org installer and tick "Add python.exe to PATH". Then open a new shell so `py` sees it.
  - Use **3.11** even if another Python is installed; that is the tested version.

## Step 3: Create the virtual environment

```
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
```

## Step 4: Install PyTorch (GPU build), then the rest

```
.venv/Scripts/python.exe -m pip install --retries 10 --timeout 120 "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
.venv/Scripts/python.exe -m pip install --retries 10 --timeout 120 -r requirements.txt
```

The torch download is about 2.5 GB, so give the command a long timeout or run it in the background.

The `--extra-index-url` is required. Without it, the build dependency `flit_core` is not found on the PyTorch index.

**Verify the build:**
```
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```
Expected: `2.14.1+cu126 12.6 True` (`False` is acceptable only on a PC without an NVIDIA GPU).

If the version has **no `+cu126`**, pip pulled the CPU-only build from PyPI. Fix it with:
```
.venv/Scripts/python.exe -m pip install --no-deps --force-reinstall "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" --index-url https://download.pytorch.org/whl/cu126
```

## Step 5: Download the models (about 1.7 GB)

```
.venv/Scripts/python.exe download_models.py
```
This writes into `models/` (BiRefNet goes into `models/hf`). It resumes partial downloads and skips finished files, so if the connection drops, just run it again. Ignore Hugging Face "symlink" warnings on Windows; they are harmless.

## Step 6: Self-test

```
.venv/Scripts/python.exe selftest.py
```
It prints the Python/torch/GPU info, checks the model files, loads every model, enhances a generated test image, and ends with **`PASS`**.

On an RTX 4060 it takes about 15 s, and the test image takes about 4 s. In CPU mode, allow 3-5 minutes.

These warnings are normal and can be ignored:
- `torch.jit.script is deprecated`
- OpenCV `setPreferableTarget ... not supported`
- the `Loading weights` progress bar

## Step 7: Optional check that the server starts

Start the server **in the background**:
```
.venv/Scripts/python.exe server.py --no-browser
```
Then open `http://127.0.0.1:7860/api/info`; it should return JSON with `"gpu": true`. Stop the server afterwards.

If port 7860 is busy, set the environment variable `ENHANCER_PORT` (e.g. 7861) before starting.

## Step 8: Hand over to the person

Tell them, in simple words:
1. Double-click **`run.bat`** in the project folder. The dashboard opens in the browser at http://127.0.0.1:7860. Keep the black window open while working.
2. Wait for the green "ready" status. Choose the **input folder** (scanned photos) and an **empty output folder** that is not inside the input folder.
3. Keep the preset **"ID photo · white bg"**. Use **Quick test (1 photo)** to check the look first.
4. Click **Start batch**. Stop/Start resumes where it left off. Use the **Needs check** filter to review photos where no face was found.
5. Keep the laptop plugged in and set Windows power mode to Best performance; on battery it is 2-3x slower.

Also tell them the expected speed for their GPU (table below), and point them to `docs/Photo-Enhancer-Setup-Guide.pdf` for the printable guide.

---

## Reference

**Speed at the default 1500 px output, laptop plugged in.** Add about 20 s at the start for model loading.

| GPU class | Per photo | 1,000 photos |
|---|---|---|
| GTX 1650 / 1060 / RTX 3050 4 GB | ~10 s | ~2 h 50 min |
| RTX 2060 / 3050 6 GB / 3060 / 4050 | ~6 s | ~1 h 40 min |
| RTX 4060 / 3060 Ti / 4060 Ti (measured) | ~4.3 s | ~1 h 12 min |
| RTX 4070 / 3080 / 4080 | ~2.8 s | ~47 min |
| RTX 4090 / 5090 | ~2 s | ~33 min |
| CPU only, fast Core i7 (measured) | ~95 s | ~26 h |

**Memory:** about 3.3 GB VRAM peak at 1500 px, and more at 3000 px output. 4 GB VRAM is the minimum.

**Disk:** `.venv` is about 4.5 GB and `models/` about 1.7 GB.

### Known problems and fixes

| Symptom | Cause / fix |
|---|---|
| `torch.cuda.is_available()` is False on a PC with an NVIDIA GPU | Driver too old (needs 560+ / CUDA 12.6), or the CPU torch build got installed. Check `torch.__version__` for `+cu126`; see Step 4. |
| Dashboard says "CPU (no CUDA GPU found)" | Same as above. |
| Crash or access violation when testing CPU mode | Don't simulate "no GPU" with `CUDA_VISIBLE_DEVICES=-1`. Set `ENHANCER_DEVICE=cpu` instead, which is the supported switch. |
| `pip` can't find `flit_core` | The `--extra-index-url https://pypi.org/simple` was missing from the torch install. |
| Download errors / connection reset | Re-run the same command; `download_models.py` resumes. |
| `UnicodeEncodeError` in output | Old console encoding. The app reconfigures stdout already; if it persists, set `PYTHONIOENCODING=utf-8`. |
| `python` is not recognized | Python is not on PATH. Use `py -3.11`, or reinstall with "Add python.exe to PATH". |
| Out of GPU memory | Close other GPU apps (games, video editors) and keep the output size at 1500 px. |
| Port 7860 in use | Another `run.bat` is open. Close it, or set `ENHANCER_PORT`. |
