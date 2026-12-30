@echo off
cd /d "%~dp0"
if not exist requirements.txt (
  echo Please right-click the ZIP, choose "Extract All", then run this file from the extracted folder.
  pause
  exit /b 1
)
python --version >nul 2>&1 || (
  echo Python was not found. Install it from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist .venv python -m venv .venv
.venv\Scripts\python -m pip install -q -r requirements.txt || (
  echo Could not install the requirements. Check your internet connection.
  pause
  exit /b 1
)
set /p "GEMINI_API_KEY=Paste your Gemini API key and press Enter (or just press Enter to skip): "
echo Starting AskMyDocs. Keep this window open. Press Ctrl+C to stop.
start "" /b cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
.venv\Scripts\python -m uvicorn app.main:app
pause
