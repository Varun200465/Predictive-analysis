"""End-to-end training: EDA figures, model comparison, threshold tuning, SHAP, saved artifacts."""
import json, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, joblib, shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score,
                             roc_auc_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from pipeline import ROOT, load, get_xy, add_features, FEATURES, expected_cost, best_threshold

warnings.filterwarnings("ignore")
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")

df = load()
X, y = get_xy(df)
print(f"Rows: {len(df)}, failures: {y.sum()} ({y.mean():.2%})")

# ---------- EDA figures ----------
eda = add_features(df)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
y.value_counts().rename({0: "No failure", 1: "Failure"}).plot.bar(ax=ax[0], color=["#4c72b0", "#c44e52"]); ax[0].set_title("Class balance")
ax[0].tick_params(axis="x", rotation=0)
sns.heatmap(eda[FEATURES + ["failure"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax[1], annot_kws={"size": 7}, cbar=False); ax[1].set_title("Correlation heatmap")
sns.scatterplot(data=eda, x="rpm", y="torque", hue=eda["failure"].map({0: "OK", 1: "Failure"}), palette={"OK": "#c7d3e8", "Failure": "#c44e52"}, s=10, ax=ax[2]); ax[2].set_title("Torque vs rotational speed")
plt.tight_layout(); plt.savefig(FIG / "01_eda.png", dpi=140); plt.close()

modes = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum().sort_values(ascending=False)
plt.figure(figsize=(5, 3.2)); modes.plot.bar(color="#55a868"); plt.title("Failures by mode"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(FIG / "02_failure_modes.png", dpi=140); plt.close()

# ---------- split: train / validation (threshold tuning) / test (final, untouched) ----------
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
spw = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression (baseline)": Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", max_iter=2000))]),
    "Random Forest (class weights)": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
    "Random Forest + SMOTE": ImbPipeline([("sm", SMOTE(random_state=SEED)), ("m", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED))]),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                             scale_pos_weight=spw ** 0.5, eval_metric="aucpr", random_state=SEED, n_jobs=-1),
}

rows, fitted = [], {}
for name, m in models.items():
    m.fit(X_train, y_train); fitted[name] = m
    pv = m.predict_proba(X_val)[:, 1]; pt = m.predict_proba(X_test)[:, 1]
    thr = best_threshold(y_val, pv)                       # tuned on validation, applied to test
    pred = (pt >= thr).astype(int); pred05 = (pt >= 0.5).astype(int)
    rows.append({"model": name, "PR-AUC": average_precision_score(y_test, pt), "ROC-AUC": roc_auc_score(y_test, pt),
                 "threshold": thr, "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred), "recall@0.5": recall_score(y_test, pred05),
                 "cost_tuned": expected_cost(y_test, pred), "cost@0.5": expected_cost(y_test, pred05)})
res = pd.DataFrame(rows).round(3).sort_values("PR-AUC", ascending=False)
print(res.to_string(index=False))
res.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

best_name = res.iloc[0]["model"]; best = fitted[best_name]
thr = float(res.iloc[0]["threshold"])
pt = best.predict_proba(X_test)[:, 1]; pred = (pt >= thr).astype(int)
print("Best:", best_name, "threshold:", thr)

# ---------- evaluation plots ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, m in fitted.items():
    p, r, _ = precision_recall_curve(y_test, m.predict_proba(X_test)[:, 1]); ax[0].plot(r, p, label=f"{name} (AP={average_precision_score(y_test, m.predict_proba(X_test)[:, 1]):.2f})")
ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title("Precision-Recall curves (test)"); ax[0].legend(fontsize=7)
ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["OK", "Failure"]).plot(ax=ax[1], cmap="Blues", colorbar=False)
ax[1].set_title(f"Confusion matrix: {best_name}\n(threshold={thr:.2f})", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "03_evaluation.png", dpi=140); plt.close()

# cost vs threshold (validation) to justify threshold choice
pv = best.predict_proba(X_val)[:, 1]; grid = np.linspace(0.02, 0.95, 94)
plt.figure(figsize=(6, 3.5)); plt.plot(grid, [expected_cost(y_val, pv >= t) for t in grid]); plt.axvline(thr, color="r", ls="--", label=f"chosen = {thr:.2f}")
plt.xlabel("Decision threshold"); plt.ylabel("Total cost (validation)"); plt.title("Cost-based threshold tuning"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "04_threshold_cost.png", dpi=140); plt.close()

# ---------- 5-fold CV sanity check on the winning model ----------
cv_pred = cross_val_predict(best, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
cv_rec = recall_score(y, cv_pred >= thr); cv_prec = precision_score(y, cv_pred >= thr)

# ---------- SHAP (tree model) ----------
shap_name = "XGBoost" if "XGBoost" in fitted else best_name
xgb = fitted["XGBoost"]
sv = shap.TreeExplainer(xgb).shap_values(X_test)
plt.figure(); shap.summary_plot(sv, X_test, show=False, plot_size=(8, 4.5)); plt.tight_layout()
plt.savefig(FIG / "05_shap_summary.png", dpi=140, bbox_inches="tight"); plt.close()
shap_rank = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)

# ---------- Isolation Forest (unsupervised anomaly view) ----------
iso = IsolationForest(contamination=float(y_train.mean()), random_state=SEED).fit(X_train)
iso_pred = (iso.predict(X_test) == -1).astype(int)

# ---------- business case ----------
n_fail = int(y_test.sum()); tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
cost_reactive = n_fail * 10_000                     # no model: every failure is a surprise
cost_model = expected_cost(y_test, pred)
summary = {
    "dataset_rows": int(len(df)), "failure_rate": float(y.mean()), "best_model": best_name, "threshold": thr,
    "test": {"n": int(len(y_test)), "failures": n_fail, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
             "precision": float(precision_score(y_test, pred)), "recall": float(recall_score(y_test, pred)),
             "F1": float(f1_score(y_test, pred)), "PR_AUC": float(average_precision_score(y_test, pt))},
    "cv5": {"precision": float(cv_prec), "recall": float(cv_rec)},
    "isolation_forest": {"precision": float(precision_score(y_test, iso_pred)), "recall": float(recall_score(y_test, iso_pred))},
    "shap_top": shap_rank.round(3).to_dict(),
    "business": {"cost_no_model": cost_reactive, "cost_with_model": cost_model, "saving": cost_reactive - cost_model,
                 "saving_pct": float((cost_reactive - cost_model) / max(cost_reactive, 1)),
                 "assumptions": {"missed_failure_cost": 10000, "false_alarm_cost": 500}},
}
json.dump(summary, open(ROOT / "reports" / "metrics.json", "w"), indent=2)
joblib.dump({"model": best, "threshold": thr, "features": FEATURES, "name": best_name}, ROOT / "models" / "best_model.joblib")
print(json.dumps(summary, indent=2))
