@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer and add it to PATH.
    pause
    exit /b 1
)

python -c "import streamlit, pandas, numpy, mlxtend, plotly" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies...
    python -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

python -m streamlit run app.py
if errorlevel 1 goto :error
exit /b 0

:error
echo The app could not start. Check the message above.
pause
exit /b 1
