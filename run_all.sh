#!/usr/bin/env bash
# Rebuild the whole project from scratch:
# notebook 01 downloads the Kaggle data, then 01 -> 04 run in order and
# recreate data/, models/ and reports/ (figures and result tables).
set -euo pipefail
cd "$(dirname "$0")"
for nb in notebooks/01_eda.ipynb notebooks/02_cleaning.ipynb \
          notebooks/03_model1_error_detection.ipynb notebooks/04_model2_fuel_poverty.ipynb; do
  echo "Running $nb ..."
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$nb"
done
echo "Done. Start the app with: .venv/bin/streamlit run app/app.py"
