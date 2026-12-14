# Predictive Maintenance for Industrial Machines

Predict machine failure from sensor data (AI4I 2020 schema), with cost-based threshold tuning, SHAP explainability and a Streamlit dashboard.

## Structure
```
data/ai4i2020.csv                 dataset (synthetic, AI4I schema; replace with the real UCI CSV)
src/generate_data.py              regenerates the synthetic dataset
src/pipeline.py                   loading, feature engineering, cost model
src/train.py                      full pipeline -> models/, reports/
notebooks/predictive_maintenance.ipynb   narrated, executed notebook
app.py                            Streamlit failure-risk dashboard
reports/report.md                 short project report
reports/figures/                  EDA, evaluation, SHAP plots
models/best_model.joblib          trained model + tuned threshold
```

## Run
```bash
pip install -r requirements.txt
python src/train.py              # trains, saves model + reports
streamlit run app.py             # dashboard
jupyter notebook notebooks/predictive_maintenance.ipynb
```

## Using the real dataset
Download *AI4I 2020 Predictive Maintenance Dataset* from UCI
(https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
save it as `data/ai4i2020.csv` (same column names), then re-run `python src/train.py`.
Update the numbers in `reports/report.md` afterwards.

## Key result (synthetic data, test set)
Random Forest, threshold 0.08: recall 0.95, precision 0.50, PR-AUC 0.91; ~90% lower cost than reactive maintenance under the assumed costs (missed failure 10,000 vs false alarm 500).
