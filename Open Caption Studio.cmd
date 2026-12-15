@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
for %%F in ("demo\assets\clip\model.safetensors" "demo\assets\embeddings.npy" "demo\assets\joint.pt" "demo\assets\visual_only.pt") do (
  if not exist "%%~F" goto missing_assets
  if %%~zF LSS 1000000 goto missing_assets
)
if exist ".venv-win\Scripts\python.exe" goto check_python
where py >nul 2>nul
if errorlevel 1 goto use_python
py -3.12 -m venv .venv-win
if not errorlevel 1 goto install
:use_python
python -m venv .venv-win
if errorlevel 1 (
  echo Install Python 3.12 for Windows and run this launcher again.
  goto failed
)
goto install
:check_python
".venv-win\Scripts\python.exe" -B -c "import importlib.util as u,sys;sys.exit(any(u.find_spec(n) is None for n in ('torch','numpy','PIL','transformers','tokenizers','safetensors')))"
if not errorlevel 1 goto run
:install
echo Installing the demo dependencies in .venv-win ...
".venv-win\Scripts\python.exe" -m pip install -r demo\requirements.txt
if errorlevel 1 goto failed
:run
".venv-win\Scripts\python.exe" -B demo\server.py --open %*
if errorlevel 1 goto failed
exit /b 0
:missing_assets
echo The model files are missing. Clone with Git LFS and run git lfs pull.
:failed
pause
exit /b 1
