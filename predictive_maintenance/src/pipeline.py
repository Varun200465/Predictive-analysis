"""Shared data loading + feature engineering for the predictive maintenance project."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ai4i2020.csv"

RENAME = {
    "Air temperature [K]": "air_temp", "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque", "Tool wear [min]": "tool_wear",
    "Machine failure": "failure",
}
LEAKY = ["TWF", "HDF", "PWF", "OSF", "RNF"]   # failure-mode flags: they ARE the label, so never use as features
BASE = ["air_temp", "process_temp", "rpm", "torque", "tool_wear", "type_enc"]
ENGINEERED = ["temp_diff", "power_w", "wear_x_torque"]
FEATURES = BASE + ENGINEERED
TYPE_MAP = {"L": 0, "M": 1, "H": 2}

def load(path=DATA):
    df = pd.read_csv(path).rename(columns=RENAME)
    df["type_enc"] = df["Type"].map(TYPE_MAP)
    return df

def add_features(df):
    df = df.copy()
    if "type_enc" not in df and "Type" in df:
        df["type_enc"] = df["Type"].map(TYPE_MAP)
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["power_w"] = df["torque"] * df["rpm"] * 2 * np.pi / 60
    df["wear_x_torque"] = df["tool_wear"] * df["torque"]
    return df

def get_xy(df):
    df = add_features(df)
    return df[FEATURES], df["failure"]

def expected_cost(y_true, y_pred, c_fn=10_000, c_fp=500):
    """Cost model (assumptions, edit to taste): a missed failure costs c_fn (unplanned downtime +
    emergency repair); an unnecessary inspection costs c_fp (technician time + short stop)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = int(((y_true == 1) & (y_pred == 0)).sum()); fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return fn * c_fn + fp * c_fp

def best_threshold(y_true, proba, c_fn=10_000, c_fp=500):
    grid = np.linspace(0.02, 0.95, 94)
    costs = [expected_cost(y_true, proba >= t, c_fn, c_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])
