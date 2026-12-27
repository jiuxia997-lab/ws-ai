@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=trainer\sim;tools"
set "WS_GAME_ROOT=D:\CyberWS CH-0.7"
set "WS_A2_CHECKPOINT=D:\temp\ws-d11-native-9bfda18\r113\guarded.pt"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "PYTHONDONTWRITEBYTECODE=1"
echo R174 LiveSearch v4 - Human P1 / CPU P2
python -B -X utf8 tools\r174_native_v4.py %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Game or verification failed. See the printed log directory.
if "%~1"=="" pause
exit /b %rc%
