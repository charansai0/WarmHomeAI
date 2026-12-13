# WarmHome AI

Detecting errors in home Energy Performance Certificates (EPCs) and predicting fuel poverty by neighbourhood, with machine learning and a Streamlit web app.

MSc Artificial Intelligence, Advanced Practice project, Teesside University.

**Author:** Charan Sai (S3558152)  |  **Supervisor:** Shatha Ghareeb

**GitHub repository:** https://github.com/charansai0/WarmHomeAI

## Data

Public Kaggle dataset: **EPCs & England Fuel Poverty Dataset**
https://www.kaggle.com/datasets/mahmadmaqbool/epcs-and-england-fuel-poverty-dataset

| File | Rows | Contents |
|---|---|---|
| `epc_homes_synthetic.csv` | 100,000 | Synthetic homes in Middlesbrough and Redcar & Cleveland with their certificate details; 15% contain one labelled error |
| `lsoa_england.csv` | 33,755 | Fuel poverty, deprivation and Census 2021 figures for every neighbourhood (LSOA) in England |
| `lsoa21_boundaries_england.geojson` | 33,755 | Neighbourhood boundaries for maps |
| `data_dictionary.csv` | 84 | Description of every column |

The data is **not included** in this folder. Notebook 01 downloads version 2 of the dataset into `data/raw/` the first time it runs (about 140 MB, no Kaggle account needed). Notebooks 02-04 then build everything else in `data/`.

## Project structure

```
WarmHomeAI/
├── notebooks/
│   ├── 01_eda.ipynb                        download + exploratory data analysis
│   ├── 02_cleaning.ipynb                   cleaning, new features, train/test split
│   ├── 03_model1_error_detection.ipynb     Model 1: rule checks vs LightGBM, SHAP
│   └── 04_model2_fuel_poverty.ipynb        Model 2: fuel poverty, leave-one-region-out CV, SHAP
├── app/
│   ├── app.py                              Streamlit web app (entry point)
│   ├── common.py                           shared data loading and colours
│   └── views/                              overview, homes map, error detection, fuel poverty
├── models/                                 trained LightGBM models and Model 1 thresholds
├── reports/
│   ├── figures/                            all charts (01-37), numbered in notebook order
│   └── *.csv                               result tables
├── data/                                   created when the notebooks run (not included)
│   ├── raw/                                Kaggle files (downloaded by notebook 01)
│   ├── clean/                              output of notebook 02
│   └── predictions/                        output of notebooks 03 and 04, used by the app
├── run_all.bat                             runs notebooks 01 -> 04 in order (Windows)
├── run_all.sh                              runs notebooks 01 -> 04 in order (macOS/Linux)
├── requirements.txt                        exact package versions
└── README.md
```

## Method

| Step | Notebook | What it does |
|---|---|---|
| 1 | 01 | Explore ratings, scores, house features, labelled errors and fuel poverty |
| 2 | 02 | Check types, missing values and duplicates; keep impossible values (they are the errors to find); create 8 features; separate labels from features; stratified 80/20 split |
| 3 | 03 | **Model 1**: (A) 5 rule checks, (B) LightGBM SAP-score model that flags large residuals, (C) LightGBM error classifier; thresholds chosen on training data only; precision, recall and F1 on the test set; SHAP explanations |
| 4 | 04 | **Model 2**: LightGBM on 42 features vs average and deprivation-only baselines; leave-one-region-out cross-validation; SHAP; Teesside maps |
| 5 | app | Map of the homes coloured by EPC rating (click for details and reasons), model results, fuel poverty map for any region |

## Results

**Model 1** (20,000 test certificates)

| Approach | Precision | Recall | F1 |
|---|---|---|---|
| A. Rule checks | 0.78 | 0.22 | 0.35 |
| B. SAP score model (residual) | 0.58 | 0.31 | 0.41 |
| C. Error classifier (LightGBM) | **0.85** | **0.76** | **0.80** |

**Model 2** (each region predicted by a model trained on the other eight)

| Model | MAE (percentage points) | R² |
|---|---|---|
| Average baseline | 3.07 | -0.03 |
| Deprivation only | 2.20 | 0.46 |
| LightGBM, all features | **1.34** | **0.80** |

With ordinary random 5-fold cross-validation the same LightGBM model scores an MAE of 1.07, which is too optimistic for a region the model has never seen (`reports/model2_cv_comparison.csv`).

## How to run

Requires Python 3.10 and an internet connection (for the Kaggle download). Run every command from the `WarmHomeAI` folder.

**0. Get the code**

```bash
git clone https://github.com/charansai0/WarmHomeAI.git
cd WarmHomeAI
```

**1. Set up the environment**

Windows (Command Prompt or the VS Code terminal):

```bat
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Rebuild everything** (download the data, clean it, train both models, save every figure and table; about 10 minutes). Skip this step if the `data/` folder is already there.

| Windows | macOS / Linux |
|---|---|
| `run_all.bat` | `./run_all.sh` |

Or open the notebooks in VS Code (or Jupyter) and run 01 → 04 in order with *Run All*.

**3. Start the web app** (after step 2)

| Windows | macOS / Linux |
|---|---|
| `.venv\Scripts\python -m streamlit run app\app.py` | `.venv/bin/python -m streamlit run app/app.py` |

The app opens at http://localhost:8501.

## How to check the work

1. **Everything is rebuilt from the Kaggle data.** `./run_all.sh` runs the four notebooks top to bottom with no error, starting from an empty `data/` folder.
2. **The results can be reproduced.** All models use `random_state=42`, so re-running gives the numbers above (`reports/model1_comparison.csv`, `reports/model2_results.csv`).
3. **No answer leaks into the features.** Notebooks 02 and 03 contain `assert` checks that stop the run if a label column is used as a feature.
4. **The test set is used only once.** Rule selection and thresholds are chosen on training data.
5. **The app works.** On *Homes map*, click a dot or type `S000038` to see the certificate, the prediction, the SHAP reasons and the label. On *Fuel poverty*, change the region and *Colour by*.

## Notes

- The homes are synthetic, so no real person or property can be identified.
- Neighbourhood fuel-poverty figures are official modelled estimates.
- No language model is used inside WarmHome AI. Explanations come from SHAP values computed from the models.

## Use of AI tools

Antigravity, an AI coding assistant, was used to help with the code (suggesting code, explaining error messages and fixing bugs). No AI tool or language model is part of the WarmHome AI notebooks or app; every result comes from running the notebooks.
