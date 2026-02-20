@echo off
REM MediaPipe 0.10.x shares the venv with optional ML packages. TensorFlow + protobuf 6+
REM breaks mediapipe's bundled protobuf expectations. DeepFace pulls TF — use optional extras only if needed.
REM This script removes TF-based packages and restores a MediaPipe-friendly protobuf.

set "PY=%~dp0..\.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo No .venv311 or .venv found. Activate your venv and run:
  echo   pip uninstall -y tensorflow tensorflow-intel tf-keras keras tensorboard deepface retina-face
  echo   pip install "protobuf^>=4.25.3,^<5" "mediapipe^>=0.10.9,^<=0.10.21"
  exit /b 1
)

echo Using: %PY%
"%PY%" -m pip uninstall -y tensorflow tensorflow-intel tf-keras keras tensorboard deepface retina-face 2>nul
"%PY%" -m pip install "protobuf>=4.25.3,<5" "mediapipe>=0.10.9,<=0.10.21"
echo Done. Try: python web_server.py
