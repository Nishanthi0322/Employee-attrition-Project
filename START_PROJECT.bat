@echo off
cd /d C:\Users\riddh\Downloads\attrition_project_FINAL\attrition_new
call C:\Users\riddh\Downloads\attrition_project\venv\Scripts\activate.bat
echo.
echo ========================================
echo   AttritionAI - Starting...
echo   Dataset: Employee_Attrition_Filled_AllColumns.csv
echo   Records: 20,000
echo   Open: http://127.0.0.1:5000
echo ========================================
echo.
python app.py
pause