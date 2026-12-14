"""Generate a synthetic dataset following the AI4I 2020 Predictive Maintenance schema and
documented failure rules. Use this only if you can't download the real file from UCI:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
Save the real CSV as data/ai4i2020.csv to use it instead."""
import numpy as np, pandas as pd
from pathlib import Path

def generate(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    typ = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = 300 + np.cumsum(rng.normal(0, 0.05, n)) 
    air = 300 + (air - air.mean()) / air.std() * 2.0
    proc = air + 10 + rng.normal(0, 1, n)
    torque = np.clip(rng.normal(40, 10, n), 3, 77)
    power_target = rng.normal(6900, 1000, n)           # watts (approx.)
    speed = np.clip(power_target / torque * 9.5493, 1170, 2880).astype(int)
    inc = {"L": 2.0, "M": 3.0, "H": 5.0}
    wear = np.array([max(0, rng.normal(108 * inc[t] / 3.0, 62)) for t in typ]).clip(0, 253).round().astype(int)
    df = pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": [f"{t}{47000 + i}" for i, t in enumerate(typ)],
        "Type": typ,
        "Air temperature [K]": air.round(1),
        "Process temperature [K]": proc.round(1),
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque.round(1),
        "Tool wear [min]": wear,
    })
    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    dT = df["Process temperature [K]"] - df["Air temperature [K]"]
    limit = df["Type"].map({"L": 11000, "M": 12000, "H": 13000})
    twf_threshold = rng.integers(200, 240, n)
    df["TWF"] = ((df["Tool wear [min]"] >= twf_threshold) & (rng.random(n) < 0.22)).astype(int)
    df["HDF"] = ((dT < 8.6) & (df["Rotational speed [rpm]"] < 1380)).astype(int)
    df["PWF"] = ((power < 3500) | (power > 9000)).astype(int)
    df["OSF"] = ((df["Tool wear [min]"] * df["Torque [Nm]"]) > limit).astype(int)
    df["RNF"] = (rng.random(n) < 0.001).astype(int)
    df["Machine failure"] = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)
    return df

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"
    d = generate(); d.to_csv(out, index=False)
    print(d.shape, "failure rate:", round(d["Machine failure"].mean() * 100, 2), "%")
    print(d[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum().to_dict())
