# ASEAN CO2 Driver Dashboard and Scenario Analyzer

Research question: what drives CO2 emissions per capita in ASEAN, and is the Environmental Kuznets Curve robust?
Model: country fixed-effects panel regression, estimated in R (`01_panel_analysis.R`), Driscoll-Kraay standard errors.

## Folder layout
```
app.py                       the Streamlit app (single file)
requirements.txt
01_panel_analysis.R          R script that estimates the model and exports the files below
data/asean_panel_analysis_ready.csv
model/                       exported by the R script; the app reads ONLY these files
    fe_coefficients.csv  fe_vcov_driscoll_kraay.csv  fe_country_effects.csv  model_constants.csv
    test_cases_R.csv  diagnostics_summary.csv  vif.csv  robustness_table.csv  out_of_sample.csv
    (descriptive_stats.csv, correlation_matrix.csv are also exported for the report)
```

## Run it (Windows, Command Prompt or PowerShell)
```
cd C:\Users\ACER\OneDrive\Desktop\Asean\app
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at http://localhost:8501. If `streamlit` is not recognised, use `python -m streamlit run app.py`.

## Tabs
Overview, Data explorer, Trends, Relationships (correlation, live VIF, PCA), Model results (coefficients, EKC curve,
robustness, live re-estimation), Diagnostics, Scenario analyzer, Verification, Findings and guide.

## Keeping dashboard and analyzer consistent
Both read the same CSV files. If you change the model in R, rerun the script and replace the contents of `model/`
(and `data/` if the data change). No numbers are typed into app.py.

## Verification built into the app
Verification tab: (1) analyzer vs R fitted values for 10 test cases, (2) independent numpy re-estimation vs R,
(3) a worked hand calculation. Replicate the fixed-effects model in EViews as a third check.

## Responsible use
The model is explanatory. Scenario results are model-implied associations, not forecasts or causal effects.
