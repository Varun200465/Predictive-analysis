# Predictive Maintenance for Industrial Machines: Project Report

## 1. Problem
Unplanned machine failure halts production and triggers emergency repairs. Fixed-schedule maintenance avoids some failures but replaces healthy parts. **Goal:** use sensor readings to flag machines likely to fail, so inspections happen only when the risk justifies them.

## 2. Data
10,000 machine-cycles following the AI4I 2020 schema: product type (L/M/H), air and process temperature, rotational speed, torque, tool wear, and a binary `Machine failure` label (5 failure modes: TWF, HDF, PWF, OSF, RNF). Failures are rare (**5.25%**, 525 of 10,000).

> **Note on data:** the dataset in this project was generated from the published AI4I failure rules because the UCI site was not reachable when building. Results below therefore reflect that synthetic data and should be re-run on the real file (drop it at `data/ai4i2020.csv` and run `python src/train.py`).

## 3. Method
- **Leakage control:** the five failure-mode flags were removed from the features since they define the label.
- **Features:** 5 raw sensors + type, plus engineered `temp_diff` (process − air), `power_w` (torque × angular speed), `wear_x_torque`.
- **Imbalance:** class weights (and SMOTE as a comparison), not accuracy-driven training.
- **Split:** 60% train / 20% validation (threshold tuning) / 20% test (used once). Stratified.
- **Models:** Logistic Regression (baseline), Random Forest, Random Forest + SMOTE, XGBoost. Isolation Forest as an unsupervised reference.
- **Decision threshold:** chosen on validation data to minimise cost, with assumed costs of **10,000 per missed failure** and **500 per false alarm**.

## 4. Results (held-out test set, 2,000 cycles, 105 failures)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Total cost |
|---|---|---|---|---|---|
| Random Forest (class weights) | **0.915** | 0.981 | 0.50 | **0.95** | **100,000** |
| XGBoost | 0.914 | 0.983 | 0.44 | 0.97 | 95,000 |
| Random Forest + SMOTE | 0.883 | 0.979 | 0.41 | 0.95 | 123,000 |
| Logistic Regression (baseline) | 0.271 | 0.819 | 0.16 | 0.71 | 504,000 |

Selected model: **Random Forest (class weights)**, threshold 0.08 (XGBoost is statistically tied; RF was chosen by the PR-AUC ranking). Confusion matrix: **TP 100, FN 5, FP 100, TN 1,795**. 5-fold cross-validation gives recall 0.97 / precision 0.51, consistent with the test result. Isolation Forest, with no labels, reaches only 0.25 recall, so supervised learning clearly adds value here.

![Evaluation](figures/03_evaluation.png)

## 5. Explainability
SHAP ranks **tool wear**, **mechanical power**, and **temperature difference** as the strongest drivers of failure risk, followed by rotational speed and wear × torque. This matches the physical failure modes (tool wear, power failure, heat dissipation, overstrain), which supports trusting the model.

![SHAP](figures/05_shap_summary.png)

## 6. Business impact
On the test set, with no model every one of the 105 failures is a surprise (cost 1,050,000 under the assumed costs). With the model, 100 of 105 failures are caught early; cost drops to 100,000 including 100 false alarms, an estimated **90% reduction (≈950,000 saved per 2,000 machine-cycles)**. Precision is 50%: half of alerts are false alarms, an acceptable trade when an inspection is 20x cheaper than a failure.

## 7. Limitations & next steps
- Synthetic data is cleaner than real sensor streams; expect lower scores on real data.
- Cost figures are assumptions: plug in plant-specific numbers (`src/pipeline.py`) and re-tune the threshold.
- Rows are independent snapshots; real deployments should use rolling time windows and **Remaining Useful Life** models (e.g. NASA C-MAPSS).
- Add drift monitoring and periodic retraining before production use.
