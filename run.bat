@echo off
cd /d "%~dp0"
title Photo Enhancer
if not exist .venv\Scripts\python.exe (
  echo First run: installing... & call setup.bat
)
.venv\Scripts\python server.py
pause
