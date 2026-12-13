@echo off
REM Rebuild the whole project from scratch on Windows:
REM notebook 01 downloads the Kaggle data, then 01 to 04 run in order and
REM recreate data\, models\ and reports\ (figures and result tables).
cd /d "%~dp0"
for %%N in (01_eda 02_cleaning 03_model1_error_detection 04_model2_fuel_poverty) do (
  echo Running notebooks\%%N.ipynb ...
  .venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 notebooks\%%N.ipynb
  if errorlevel 1 exit /b 1
)
echo Done. Start the app with: .venv\Scripts\python -m streamlit run app\app.py
