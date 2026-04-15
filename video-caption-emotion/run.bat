@echo off
TITLE AI Video Captioning System Launcher
echo ====================================================
echo    AI VIDEO CAPTIONING & EMOTION RECOGNITION
echo ====================================================
echo.

:: Check if uvicorn is installed
where uvicorn >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] uvicorn not found. Please run: pip install -r requirements.txt
    pause
    exit /b
)

echo [1/2] 📡 Starting Backend API in a separate window...
:: We use /B to start in same window for logs, or separate window for cleaner UI.
:: Separate window is better to see if it crashes.
start "BACKEND_API_LOGS" cmd /k "uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload"

echo [2/2] ⏳ Waiting for API to warm up (8 seconds)...
timeout /t 8 /nobreak > nul

echo [3/2] 🖥️ Launching Streamlit Dashboard...
echo.
streamlit run frontend/streamlit_app.py

pause
