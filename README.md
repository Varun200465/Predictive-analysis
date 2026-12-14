# Predictive Maintenance for Industrial Machines

An AI-powered Predictive Maintenance System that uses Machine Learning to predict potential industrial machine failures based on sensor readings. The system helps identify high-risk machines in advance, reduce unexpected downtime, and optimize maintenance operations.

## 1. Problem Statement

Unexpected machine failures in industrial environments can result in production downtime, expensive emergency repairs, and operational losses.

Traditional maintenance approaches, such as reactive and scheduled maintenance, either respond after a failure or perform maintenance at fixed intervals without considering the actual condition of the machine.

**This project aims to develop a Machine Learning-based Predictive Maintenance System that analyzes machine sensor data and identifies potential failures before they occur.**

## 2. Proposed Solution

The system analyzes industrial machine sensor readings and predicts the probability of machine failure using a trained Random Forest classification model.

It provides an interactive Streamlit dashboard where users can:

- Enter machine sensor parameters.
- Generate machine failure risk predictions.
- View failure probability and risk classification.
- Monitor important sensor parameters.
- Understand the factors influencing failure predictions.
- Receive maintenance recommendations based on predicted risk.

## 3. Technical Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib, Seaborn |
| Model Explainability | SHAP |
| Model Serialization | Joblib |
| Frontend / Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## 4. Machine Learning Approach

The project follows these implementation stages:

1. **Data Collection:** Uses the AI4I 2020 Predictive Maintenance Dataset schema.
2. **Data Preprocessing:** Handles data preparation and feature selection.
3. **Feature Engineering:** Creates additional features such as temperature difference, mechanical power, and wear multiplied by torque.
4. **Model Training:** Trains and compares multiple classification algorithms.
5. **Model Evaluation:** Evaluates models using Precision, Recall, F1-score, PR-AUC, and ROC-AUC.
6. **Threshold Optimization:** Uses a cost-based approach to select an appropriate prediction threshold.
7. **Explainable AI:** Uses SHAP to identify the most influential features.
8. **Deployment:** Integrates the trained model into an interactive Streamlit dashboard.

## 5. Models Implemented

The following algorithms were evaluated:

- Logistic Regression
- Random Forest Classifier
- Random Forest with SMOTE
- XGBoost
- Isolation Forest (unsupervised reference model)

**Selected Model:** Random Forest Classifier with class weights.

## 6. Model Performance

The selected model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Precision | 49.51% |
| Recall | 96.19% |
| F1-Score | 65.37% |
| PR-AUC | 0.917 |
| Prediction Threshold | 0.08 |

The model was trained and evaluated using a dataset containing 10,000 machine-cycle records, with a 5.25% failure rate.

The cost-based evaluation assumes:
- Missed machine failure: 10,000 cost units.
- False alarm: 500 cost units.

Under these assumptions, the model estimates approximately 91.3% lower maintenance-related cost compared with taking no predictive action.

## 7. Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) is used to understand how different sensor parameters influence machine failure predictions.

The most influential features identified include:

- Tool Wear
- Temperature Difference
- Mechanical Power
- Rotational Speed
- Wear × Torque

This improves model interpretability and helps users understand the factors contributing to machine failure risk.

## 8. Project Structure

```text
predictive_maintenance/
│
├── app.py
│
├── data/
│   └── ai4i2020.csv
│
├── models/
│   └── best_model.joblib
│
├── notebooks/
│   └── predictive_maintenance.ipynb
│
├── reports/
│   ├── figures/
│   │   ├── 01_eda.png
│   │   ├── 02_failure_modes.png
│   │   ├── 03_evaluation.png
│   │   ├── 04_threshold_cost.png
│   │   └── 05_shap_summary.png
│   │
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── report.md
│
├── src/
│   ├── generate_data.py
│   ├── pipeline.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

## 9. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd predictive_maintenance
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Train the Machine Learning Model

```bash
python src/train.py
```

This executes the training pipeline and generates the trained model and evaluation reports.

### Step 5: Launch the Dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the interactive dashboard.

## 10. Dataset

This project follows the AI4I 2020 Predictive Maintenance Dataset schema.

Dataset source:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

**Important:** The CSV currently included in this repository was synthetically generated using the published AI4I failure rules. It is not the original downloaded UCI dataset. Model performance should therefore be independently validated using real industrial data.

## 11. Limitations and Future Enhancements

- Validate the model using real industrial sensor datasets.
- Integrate real-time IoT sensor data.
- Implement continuous machine health monitoring.
- Introduce Remaining Useful Life (RUL) prediction.
- Add model drift detection and periodic retraining.
- Integrate maintenance alerts and notifications.

## 12. Conclusion

The Predictive Maintenance System demonstrates how Machine Learning and Explainable AI can be applied to industrial maintenance.

By analyzing sensor readings, identifying potential failures, and presenting predictions through an interactive dashboard, the project provides a foundation for reducing unexpected machine downtime and supporting data-driven maintenance decisions.

---

**Project Domain:** Artificial Intelligence | Machine Learning | Predictive Analytics

**Technologies:** Python, Scikit-learn, Random Forest, XGBoost, SHAP, Streamlit
