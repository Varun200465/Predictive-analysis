"""Interactive predictive maintenance dashboard."""
import sys
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from pipeline import FEATURES, TYPE_MAP, add_features

st.set_page_config(
    page_title="Mantix | Predictive Maintenance",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
    --bg: #090d14;
    --panel: #10151f;
    --panel-2: #151c29;
    --line: #202938;
    --text: #f4f7fb;
    --muted: #8993a5;
    --lime: #c8ff3d;
    --green: #53d39b;
    --amber: #ffb547;
    --red: #ff6b72;
}
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", sans-serif; }
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 78% 8%, rgba(200,255,61,.045), transparent 22rem),
        linear-gradient(145deg, #090d14 0%, #0c111b 100%);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: #0d121b;
    border-right: 1px solid #1a2230;
    padding-top: 1.35rem;
}
.block-container { max-width: 1320px; padding: 1.35rem 2.1rem 3rem; }
h1, h2, h3, h4, p, label, span { color: var(--text); }
.topbar {
    display: flex; justify-content: space-between; align-items: center;
    min-height: 58px; margin-bottom: 1.25rem;
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-mark {
    width: 38px; height: 38px; border-radius: 10px;
    background: var(--lime); color: #111600;
    display: grid; place-items: center; font-size: 15px; font-weight: 900;
    box-shadow: 0 8px 24px rgba(200,255,61,.16);
}
.brand-name { font-size: 18px; font-weight: 800; letter-spacing: -.02em; }
.brand-sub { color: var(--muted); font-size: 11px; margin-top: 2px; text-transform: uppercase; letter-spacing: .12em; }
.top-actions { display: flex; align-items: center; gap: 9px; }
.live-pill, .model-pill {
    height: 34px; display: flex; align-items: center; gap: 8px;
    border: 1px solid var(--line); border-radius: 8px; padding: 0 11px;
    color: #aab4c4; background: rgba(16,21,31,.82); font-size: 12px;
}
.live-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }
.sidebar-brand { display: flex; align-items: center; gap: 10px; margin: 0 10px 24px; }
.sidebar-brand-mark { width: 34px; height: 34px; border-radius: 9px; background: var(--lime); color: #111600; display:grid; place-items:center; font-weight:900; }
.nav-label { color: #667187; font-size: 10px; text-transform: uppercase; letter-spacing: .15em; margin: 18px 12px 8px; }
.nav-item {
    height: 42px; margin: 3px 6px; padding: 0 12px; border-radius: 8px;
    display:flex; align-items:center; gap:10px; color:#8792a5; font-size:13px;
}
.nav-item.active { color:#dce5ef; background:#19212d; border:1px solid #263247; }
.nav-icon { width:18px; text-align:center; color:var(--lime); }
.asset-card {
    margin: 24px 8px 0; padding: 14px; border:1px solid var(--line);
    border-radius:12px; background:linear-gradient(145deg,#131a25,#0f141d);
}
.asset-card-title { color:#69758a; font-size:10px; text-transform:uppercase; letter-spacing:.12em; }
.asset-card-value { color:#edf3f8; font-size:17px; font-weight:800; margin:7px 0 12px; }
.health-track { height:4px; border-radius:99px; background:#273143; overflow:hidden; }
.health-fill { height:100%; width:82%; background:var(--lime); border-radius:99px; }
.section-head { display:flex; align-items:end; justify-content:space-between; margin: 4px 0 12px; }
.section-head h3 { margin:0; font-size:14px; letter-spacing:.01em; }
.section-head p { margin:3px 0 0; color:var(--muted); font-size:11px; }
.panel {
    background: linear-gradient(145deg, rgba(17,23,34,.98), rgba(14,19,28,.98));
    border: 1px solid var(--line); border-radius: 14px;
}
.st-key-sensor-panel {
    background: linear-gradient(145deg, rgba(17,23,34,.98), rgba(14,19,28,.98));
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px;
}
.kpi-grid { display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; margin-bottom:12px; }
.kpi-card {
    min-height: 78px; padding:13px 14px; border:1px solid var(--line);
    border-radius:11px; background:#111620;
}
.kpi-label { color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:.09em; }
.kpi-value { color:#f7fafc; font-size:20px; font-weight:800; margin-top:7px; }
.kpi-foot { color:#77849a; font-size:10px; margin-top:3px; }
.preset-row { display:grid; grid-template-columns: repeat(3,1fr); gap:8px; margin-bottom:13px; }
div.stButton > button {
    height:38px; border-radius:8px; border:1px solid #293446;
    background:#151b27; color:#aab4c4; font-size:11px;
}
div.stButton > button p {
    margin:0;
    color:inherit;
    font-size:11px !important;
    font-weight:700;
    white-space:nowrap;
}
div.stButton > button:hover { border-color:var(--lime); color:var(--lime); background:#192126; }
div[data-baseweb="select"] > div { background:#151b27; border-color:#293446; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: var(--lime) !important;
    border: 3px solid #111620 !important;
    box-shadow: 0 0 0 1px var(--lime), 0 4px 14px rgba(200,255,61,.18);
}
[data-testid="stSlider"] [data-testid="stTickBar"] > div { background:#293345; }
.hero-panel {
    min-height: 354px; position: relative; overflow:hidden;
    border:1px solid var(--line); border-radius:14px; padding:18px;
    background:
        radial-gradient(circle at 50% 43%, rgba(200,255,61,.055), transparent 9rem),
        linear-gradient(145deg, #111720, #0d121b);
}
.hero-panel.high {
    background: radial-gradient(circle at 50% 43%, rgba(255,107,114,.07), transparent 9rem), linear-gradient(145deg,#17141a,#0d121b);
}
.hero-panel.warn {
    background: radial-gradient(circle at 50% 43%, rgba(255,181,71,.07), transparent 9rem), linear-gradient(145deg,#17161a,#0d121b);
}
.hero-top { display:flex; justify-content:space-between; align-items:center; }
.hero-label { color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:.12em; }
.state-chip { height:26px; border-radius:99px; display:flex; align-items:center; gap:6px; padding:0 9px; font-size:10px; font-weight:800; }
.state-chip.normal { color:var(--green); background:rgba(83,211,155,.09); border:1px solid rgba(83,211,155,.25); }
.state-chip.warn { color:var(--amber); background:rgba(255,181,71,.09); border:1px solid rgba(255,181,71,.25); }
.state-chip.high { color:var(--red); background:rgba(255,107,114,.09); border:1px solid rgba(255,107,114,.25); }
.gauge-wrap { height:190px; display:grid; place-items:center; }
.gauge {
    --gauge-angle: 0deg; --gauge-color: var(--green);
    width:176px; height:176px; border-radius:50%; position:relative;
    background: conic-gradient(var(--gauge-color) var(--gauge-angle), #253044 0);
    display:grid; place-items:center;
    box-shadow:0 18px 50px rgba(0,0,0,.22);
}
.gauge:before { content:""; position:absolute; inset:10px; border-radius:50%; background:#101620; }
.gauge:after { content:""; position:absolute; inset:-1px; border-radius:50%; border:1px solid rgba(255,255,255,.025); }
.gauge-inner { position:relative; z-index:2; text-align:center; }
.gauge-value { font-size:41px; line-height:1; font-weight:800; letter-spacing:-.06em; }
.gauge-unit { color:var(--muted); font-size:10px; margin-top:8px; text-transform:uppercase; letter-spacing:.11em; }
.threshold-row { display:flex; justify-content:space-between; color:#77849a; font-size:10px; border-top:1px solid #202938; padding-top:12px; }
.threshold-row strong { color:#ccd4df; }
.recommendation { margin-top:10px; border:1px solid var(--line); border-radius:12px; background:#111620; padding:13px 14px; display:flex; gap:11px; align-items:flex-start; }
.recommendation-icon { width:30px; height:30px; border-radius:8px; display:grid; place-items:center; flex-shrink:0; font-size:14px; }
.recommendation.normal .recommendation-icon { color:var(--green); background:rgba(83,211,155,.1); }
.recommendation.warn .recommendation-icon { color:var(--amber); background:rgba(255,181,71,.1); }
.recommendation.high .recommendation-icon { color:var(--red); background:rgba(255,107,114,.1); }
.recommendation-title { font-size:12px; font-weight:800; margin-bottom:3px; }
.recommendation-copy { color:var(--muted); font-size:10px; line-height:1.45; }
.signal-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:12px; }
.signal-card { border:1px solid var(--line); border-radius:11px; background:#111620; padding:13px 14px; min-height:94px; }
.signal-top { display:flex; justify-content:space-between; align-items:center; }
.signal-label { color:var(--muted); font-size:9px; text-transform:uppercase; letter-spacing:.1em; }
.signal-status { width:7px; height:7px; border-radius:50%; display:inline-block; }
.signal-status.normal { background:var(--green); box-shadow:0 0 8px rgba(83,211,155,.45); }
.signal-status.warn { background:var(--amber); box-shadow:0 0 8px rgba(255,181,71,.45); }
.signal-status.high { background:var(--red); box-shadow:0 0 8px rgba(255,107,114,.45); }
.signal-value { font-size:20px; font-weight:800; margin:8px 0 7px; }
.signal-bar { height:3px; background:#293245; border-radius:99px; overflow:hidden; }
.signal-bar div { height:100%; border-radius:99px; background:linear-gradient(90deg,var(--lime),#79ae38); }
.lower-grid { display:grid; grid-template-columns:1.45fr 1fr; gap:12px; margin-top:12px; }
.feature-panel, .model-panel { border:1px solid var(--line); border-radius:12px; background:#111620; padding:14px; }
.feature-row { display:grid; grid-template-columns:120px 1fr 42px; align-items:center; gap:9px; margin:9px 0; font-size:10px; }
.feature-name { color:#abb5c4; }
.feature-track { height:5px; border-radius:99px; background:#293245; overflow:hidden; }
.feature-fill { height:100%; border-radius:99px; background:var(--lime); }
.feature-score { color:#dde4ed; text-align:right; }
.model-row { display:flex; justify-content:space-between; border-bottom:1px solid #202938; padding:8px 0; font-size:10px; }
.model-row:last-child { border-bottom:none; }
.model-row span { color:var(--muted); }
.model-row strong { color:#dfe6ef; font-size:10px; }
.muted { color:var(--muted) !important; }
.small { font-size:10px; }
div[data-testid="stExpander"] { border:1px solid var(--line); background:#111620; border-radius:10px; }
div[data-testid="stProgress"] > div > div > div { background:var(--lime); }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius:8px;
    padding:6px 8px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:#19212d;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    gap:2px;
}
[data-testid="stSidebar"] [data-testid="stButton"] button {
    width:100%;
    margin-top:8px;
}
@media (max-width: 760px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .kpi-grid, .signal-grid { grid-template-columns: 1fr; }
    .lower-grid { grid-template-columns: 1fr; }
    .top-actions { display:none; }
    .feature-row { grid-template-columns: 100px 1fr 38px; }
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "models" / "best_model.joblib")

try:
    art = load_model()
except FileNotFoundError:
    st.error("Model not found. Run `python src/train.py` first.")
    st.stop()

metrics_path = Path(__file__).parent / "reports" / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

PRESETS = {
    "Normal operation": {"type": "L", "air": 300.0, "process": 310.0, "rpm": 1500, "torque": 40.0, "wear": 100},
    "High stress": {"type": "M", "air": 303.5, "process": 309.0, "rpm": 1250, "torque": 68.0, "wear": 215},
    "Tool wear risk": {"type": "H", "air": 301.0, "process": 310.5, "rpm": 1450, "torque": 62.0, "wear": 245},
}

RESET_VALUES = {
    "type": "L",
    "air": 300.0,
    "process": 310.0,
    "rpm": 1500,
    "torque": 40.0,
    "wear": 100,
}

for key, value in {
    **RESET_VALUES,
}.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("active_preset", "Normal operation")

def apply_preset(name):
    preset = PRESETS[name]
    for key, value in preset.items():
        st.session_state[key] = value
    st.session_state.active_preset = name

def reset_inputs():
    for key, value in RESET_VALUES.items():
        st.session_state[key] = value
    st.session_state.active_preset = "Normal operation"

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-brand-mark">M</div>
      <div><div style="font-weight:800;font-size:14px;">Mantix</div>
      <div class="small" style="color:#667187;">Industrial AI</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Risk monitor", "Fleet overview", "Diagnostics", "Maintenance plan", "Activity log"],
        label_visibility="collapsed",
        key="active_page",
    )
    st.button("Reset inputs", width="stretch", on_click=reset_inputs)
    st.markdown("""
    <div class="asset-card">
      <div class="asset-card-title">Active asset</div>
      <div class="asset-card-value">MILLING UNIT — 04</div>
      <div class="health-track"><div class="health-fill"></div></div>
      <div style="display:flex;justify-content:space-between;margin-top:8px;">
        <span class="small" style="color:#667187;">Asset health</span><strong style="font-size:11px;">82%</strong>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="topbar">
  <div class="brand">
    <div class="brand-mark">M</div>
    <div><div class="brand-name">Machine Intelligence</div>
    <div class="brand-sub">Predictive operations</div></div>
  </div>
  <div class="top-actions">
    <div class="live-pill"><span class="live-dot"></span> Interactive simulator</div>
    <div class="model-pill">Model ready</div>
  </div>
</div>
""", unsafe_allow_html=True)

if page != "Risk monitor":
    st.markdown(f"""
    <div class="section-head"><div><h3>{page}</h3><p>Mantix industrial operations workspace</p></div></div>
    """, unsafe_allow_html=True)

    if page == "Fleet overview":
        data_path = Path(__file__).parent / "data" / "ai4i2020.csv"
        fleet = pd.read_csv(data_path)
        st.markdown(f"""
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">Dataset assets</div><div class="kpi-value">{len(fleet):,}</div><div class="kpi-foot">Recorded operating cycles</div></div>
          <div class="kpi-card"><div class="kpi-label">Recorded failures</div><div class="kpi-value">{int(fleet["Machine failure"].sum())}</div><div class="kpi-foot">Historical failure events</div></div>
          <div class="kpi-card"><div class="kpi-label">Failure rate</div><div class="kpi-value">{fleet["Machine failure"].mean():.2%}</div><div class="kpi-foot">Across all operating cycles</div></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("### Fleet operating distribution")
        st.dataframe(
            fleet[["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure"]].head(100),
            width="stretch",
            height=420,
        )

    elif page == "Diagnostics":
        metrics_path = Path(__file__).parent / "reports" / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        test = metrics.get("test", {})
        st.markdown(f"""
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">Precision</div><div class="kpi-value">{test.get("precision", 0):.1%}</div><div class="kpi-foot">Test set</div></div>
          <div class="kpi-card"><div class="kpi-label">Recall</div><div class="kpi-value">{test.get("recall", 0):.1%}</div><div class="kpi-foot">Test set</div></div>
          <div class="kpi-card"><div class="kpi-label">PR-AUC</div><div class="kpi-value">{test.get("PR_AUC", 0):.1%}</div><div class="kpi-foot">Test set</div></div>
        </div>
        """, unsafe_allow_html=True)
        shap_top = metrics.get("shap_top", {})
        if shap_top:
            st.markdown("### Feature influence")
            influence = pd.DataFrame(
                [{"Feature": name, "Influence": value} for name, value in shap_top.items()]
            ).sort_values("Influence", ascending=False)
            st.bar_chart(influence.set_index("Feature"), height=280)

    elif page == "Maintenance plan":
        st.markdown("""
        <div class="recommendation normal">
          <div class="recommendation-icon">◎</div>
          <div><div class="recommendation-title">Inspection planning</div>
          <div class="recommendation-copy">Use the live risk assessment to prioritize inspections. High-risk readings are classified above the cost-tuned alert threshold.</div></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("### Response protocol")
        st.markdown("""
        1. **Nominal:** Continue normal operation and retain live monitoring.
        2. **Elevated:** Increase monitoring frequency and verify sensor stability.
        3. **Critical:** Schedule inspection, isolate as required, and review thermal, mechanical, and wear signals.
        """)

    elif page == "Activity log":
        st.markdown("### Session activity")
        preset_name = st.session_state.get("active_preset", "Default configuration")
        st.dataframe(
            pd.DataFrame([
                {"Time": "Current session", "Event": "Dashboard opened", "Status": "Completed"},
                {"Time": "Current session", "Event": "Model loaded", "Status": "Online"},
                {"Time": "Current session", "Event": "Telemetry configuration", "Status": preset_name},
            ]),
            width="stretch",
            hide_index=True,
        )
    st.stop()

left, right = st.columns([1.42, 1], gap="large")

with left:
    st.markdown("""
    <div class="section-head"><div><h3>Sensor configuration</h3><p>Live operating parameters</p></div></div>
    """, unsafe_allow_html=True)
    with st.container(border=True, key="sensor-panel"):
        preset_cols = st.columns(3)
        for col, name in zip(preset_cols, PRESETS):
            with col:
                st.button(name, width="stretch", on_click=apply_preset, args=(name,))

        sensor_left, sensor_right = st.columns(2)
        with sensor_left:
            mtype = st.selectbox("Product quality", ["L", "M", "H"], key="type")
            air = st.slider("Air temperature", 295.0, 305.0, key="air", format="%.1f K")
            proc = st.slider("Process temperature", 305.0, 314.0, key="process", format="%.1f K")
        with sensor_right:
            rpm = st.slider("Rotational speed", 1100, 2900, key="rpm", format="%d rpm")
            torque = st.slider("Torque", 3.0, 77.0, key="torque", format="%.1f Nm")
            wear = st.slider("Tool wear", 0, 255, key="wear", format="%d min")

row = pd.DataFrame([{
    "air_temp": air, "process_temp": proc, "rpm": rpm, "torque": torque,
    "tool_wear": wear, "type_enc": TYPE_MAP[mtype],
}])
X = add_features(row)[art["features"]]
p = float(art["model"].predict_proba(X)[:, 1][0])
thr = art["threshold"]
d = add_features(row).iloc[0]

if p >= thr:
    risk_class, risk_text, risk_label = "high", "Critical", "Inspection required"
    gauge_color = "#ff6b72"
    action_title = "Maintenance intervention"
    action_copy = "Schedule an inspection now. Review thermal, mechanical, and tool-wear conditions."
elif p >= thr * 0.75:
    risk_class, risk_text, risk_label = "warn", "Elevated", "Enhanced monitoring"
    gauge_color = "#ffb547"
    action_title = "Increase monitoring"
    action_copy = "The asset is approaching the alert threshold. Prepare maintenance support."
else:
    risk_class, risk_text, risk_label = "normal", "Nominal", "Operating normally"
    gauge_color = "#53d39b"
    action_title = "No action required"
    action_copy = "Current readings remain below the cost-tuned failure threshold."

with right:
    st.markdown("""
    <div class="section-head"><div><h3>Failure assessment</h3><p>Cost-optimized probability</p></div></div>
    """, unsafe_allow_html=True)
    gauge_angle = min(p, 1.0) * 360
    st.markdown(f"""
    <div class="hero-panel {risk_class}">
      <div class="hero-top">
        <div class="hero-label">Machine failure probability</div>
        <div class="state-chip {risk_class}"><span>●</span> {risk_text}</div>
      </div>
      <div class="gauge-wrap">
        <div class="gauge" style="--gauge-angle:{gauge_angle:.1f}deg;--gauge-color:{gauge_color};">
          <div class="gauge-inner">
            <div class="gauge-value" style="color:{gauge_color};">{p:.1%}</div>
            <div class="gauge-unit">Failure risk</div>
          </div>
        </div>
      </div>
      <div class="threshold-row"><span>Alert threshold</span><strong>{thr:.1%}</strong></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class="recommendation {risk_class}">
      <div class="recommendation-icon">↗</div>
      <div><div class="recommendation-title">{action_title}</div>
      <div class="recommendation-copy">{action_copy}</div></div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="section-head" style="margin-top:16px;"><div><h3>Operating telemetry</h3><p>Derived and live sensor signals</p></div></div>
""", unsafe_allow_html=True)

wear_pct = min(wear / 255 * 100, 100)
temp_pct = min(max((d.temp_diff - 5) / 10 * 100, 5), 100)
power_pct = min(d.power_w / 9000 * 100, 100)
temp_status = "high" if d.temp_diff < 8.6 and rpm < 1380 else ("warn" if d.temp_diff < 8.6 else "normal")
power_status = "high" if d.power_w < 3500 or d.power_w > 9000 else "normal"
wear_status = "high" if d.wear_x_torque > 13000 else ("warn" if d.wear_x_torque >= 11000 else "normal")
st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card"><div class="kpi-label">Air temperature</div><div class="kpi-value">{air:.1f} K</div><div class="kpi-foot">Ambient sensor</div></div>
  <div class="kpi-card"><div class="kpi-label">Process temperature</div><div class="kpi-value">{proc:.1f} K</div><div class="kpi-foot">Machine sensor</div></div>
  <div class="kpi-card"><div class="kpi-label">Alert threshold</div><div class="kpi-value">{thr:.1%}</div><div class="kpi-foot">Cost-tuned limit</div></div>
</div>
<div class="signal-grid">
  <div class="signal-card"><div class="signal-top"><div class="signal-label">Temperature differential</div><div class="signal-status {temp_status}"></div></div><div class="signal-value">{d.temp_diff:.1f} K</div><div class="signal-bar"><div style="width:{temp_pct:.0f}%"></div></div></div>
  <div class="signal-card"><div class="signal-top"><div class="signal-label">Mechanical power</div><div class="signal-status {power_status}"></div></div><div class="signal-value">{d.power_w:,.0f} W</div><div class="signal-bar"><div style="width:{power_pct:.0f}%"></div></div></div>
  <div class="signal-card"><div class="signal-top"><div class="signal-label">Wear-load index</div><div class="signal-status {wear_status}"></div></div><div class="signal-value">{d.wear_x_torque:,.0f}</div><div class="signal-bar"><div style="width:{wear_pct:.0f}%"></div></div></div>
</div>
""", unsafe_allow_html=True)

feature_labels = {
    "tool_wear": "Tool wear",
    "power_w": "Mechanical power",
    "temp_diff": "Temperature delta",
    "rpm": "Rotational speed",
    "wear_x_torque": "Wear × torque",
}
feature_importance = metrics.get("shap_top", {})
feature_scores = sorted(
    [
        (feature_labels.get(name, name), score)
        for name, score in feature_importance.items()
    ],
    key=lambda item: item[1],
    reverse=True,
)
max_feature_score = max((score for _, score in feature_scores), default=0) or 1
feature_rows = []
for name, score in feature_scores[:5]:
    width = score / max_feature_score * 100
    feature_rows.append(f'<div class="feature-row"><div class="feature-name">{name}</div><div class="feature-track"><div class="feature-fill" style="width:{width:.0f}%"></div></div><div class="feature-score">{score:.2f}</div></div>')

test_metrics = metrics.get("test", {})
feature_column, model_column = st.columns([1.45, 1], gap="medium")
with feature_column:
    st.markdown(
        f'<div class="feature-panel"><div class="asset-card-title">Model feature influence</div>{"".join(feature_rows) or "<p class=muted>Feature influence is unavailable.</p>"}</div>',
        unsafe_allow_html=True,
    )
with model_column:
    st.markdown(f"""
    <div class="model-panel">
      <div class="asset-card-title">Model summary</div>
      <div class="model-row"><span>Algorithm</span><strong>{art["name"]}</strong></div>
      <div class="model-row"><span>Test recall</span><strong>{test_metrics.get("recall", 0):.1%}</strong></div>
      <div class="model-row"><span>Test precision</span><strong>{test_metrics.get("precision", 0):.1%}</strong></div>
      <div class="model-row"><span>PR-AUC</span><strong>{test_metrics.get("PR_AUC", 0):.1%}</strong></div>
      <div class="model-row"><span>Quality / Asset</span><strong>{mtype} / 04</strong></div>
    </div>
    """, unsafe_allow_html=True)

assessment = pd.DataFrame([{
    "product_quality": mtype,
    "air_temperature_k": air,
    "process_temperature_k": proc,
    "rpm": rpm,
    "torque_nm": torque,
    "tool_wear_min": wear,
    "temperature_difference_k": d.temp_diff,
    "mechanical_power_w": d.power_w,
    "wear_load_index": d.wear_x_torque,
    "failure_probability": p,
    "alert_threshold": thr,
    "status": risk_text,
}])
st.download_button(
    "Download assessment",
    assessment.to_csv(index=False).encode("utf-8"),
    file_name="machine_risk_assessment.csv",
    mime="text/csv",
    width="content",
)
