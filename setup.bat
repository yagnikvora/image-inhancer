@echo off
setlocal
cd /d "%~dp0"
echo.
echo  === Photo Enhancer setup (one time) ===
echo.
if not exist .venv (
  python -m venv .venv || (echo Python 3.10+ is required. & pause & exit /b 1)
)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install --retries 10 --timeout 120 "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple || goto :fail
.venv\Scripts\python -m pip install --retries 10 --timeout 120 -r requirements.txt || goto :fail
.venv\Scripts\python download_models.py || goto :fail
echo.
echo  Setup complete. Double-click run.bat to start.
pause
exit /b 0
:fail
echo.
echo  Setup failed - see the messages above. You can run setup.bat again; it resumes.
pause
exit /b 1
