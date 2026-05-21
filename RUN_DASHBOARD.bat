@echo off
title Thales Predictive Maintenance Dashboard
color 0B

echo.
echo  ============================================
echo   THALES GROUP - PREDICTIVE MAINTENANCE
echo   6G Smart Manufacturing Dashboard
echo  ============================================
echo.
echo  [1/3] Checking Python...
python --version
if errorlevel 1 (
    echo  ERROR: Python not found!
    echo  Please install Python from python.org
    pause
    exit
)

echo.
echo  [2/3] Installing required libraries...
pip install streamlit scikit-learn plotly pandas numpy --quiet
echo  Libraries ready!

echo.
echo  [3/3] Launching Dashboard...
echo.
echo  ============================================
echo   Dashboard will open in your browser at:
echo   http://localhost:8501
echo.
echo   FIRST LOAD: Wait 30-60 seconds
echo   (AI model training on 100,000 records)
echo  ============================================
echo.

cd /d "%~dp0"
streamlit run app.py

pause
