import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AQI Predictor", page_icon="🌫️", layout="wide")

BASE = Path(__file__).parent / "model_files"
MODEL_FILES = {"Random Forest": "random_forest", "ANN (MLP)": "ann", "Linear Regression": "linear_regression"}
BANDS = [
    (50, "Good", "#2e9e4f", "Air quality is satisfactory. No precautions needed."),
    (100, "Moderate", "#d4a017", "Acceptable. Unusually sensitive people should limit prolonged outdoor exertion."),
    (150, "Unhealthy for Sensitive Groups", "#e67e22", "Children, older adults and people with respiratory conditions should reduce outdoor exertion."),
    (200, "Unhealthy", "#d9382c", "Everyone may start to feel effects. Limit prolonged outdoor activity."),
    (300, "Very Unhealthy", "#8e44ad", "Health alert: avoid outdoor exertion."),
    (500, "Hazardous", "#7b1f2e", "Emergency conditions. Stay indoors."),
]
LABELS = {
    "PT08.S1(CO)": "CO sensor (PT08.S1)", "PT08.S2(NMHC)": "NMHC sensor (PT08.S2)",
    "PT08.S3(NOx)": "NOx sensor (PT08.S3)", "PT08.S4(NO2)": "NO2 sensor (PT08.S4)",
    "PT08.S5(O3)": "O3 sensor (PT08.S5)", "C6H6(GT)": "Benzene (µg/m³)", "NOx(GT)": "NOx (ppb)",
    "T": "Temperature (°C)", "RH": "Relative humidity (%)", "AH": "Absolute humidity",
    "Hour": "Hour of day", "Month": "Month",
}
GROUPS = {
    "Gas sensors": ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"],
    "Pollutants": ["C6H6(GT)", "NOx(GT)"],
    "Weather": ["T", "RH", "AH"],
    "Time": ["Hour", "Month"],
}
INT = {"Hour", "Month"}


@st.cache_resource
def load():
    models = {n: pickle.loads((BASE / f"{f}.pkl").read_bytes()) for n, f in MODEL_FILES.items()}
    return models, pickle.loads((BASE / "meta.pkl").read_bytes())


def category(v):
    return next((b for b in BANDS if v <= b[0]), BANDS[-1])


def rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[:2], 16)},{int(h[2:4], 16)},{int(h[4:], 16)},{a})"


def cast(f, v):
    return int(round(v)) if f in INT else float(v)


models, meta = load()
FEATURES, lo, hi, default = meta["features"], meta["min"], meta["max"], meta["default"]
results, extra = meta["results"], meta.get("extra")

for f in FEATURES:
    st.session_state.setdefault(f"in_{f}", cast(f, default[f]))


def span(f, q):
    return lo[f] + q * (hi[f] - lo[f])


def apply_preset(name):
    s = st.session_state
    for f in FEATURES:
        s[f"in_{f}"] = cast(f, default[f])
    over = {
        "Winter rush hour": {"Hour": 8, "Month": 1, "T": span("T", .2), "RH": span("RH", .7),
                             "NOx(GT)": span("NOx(GT)", .3), "C6H6(GT)": span("C6H6(GT)", .3)},
        "Summer afternoon": {"Hour": 15, "Month": 7, "T": span("T", .8), "RH": span("RH", .3)},
        "Quiet night": {"Hour": 3, "NOx(GT)": span("NOx(GT)", .05), "C6H6(GT)": span("C6H6(GT)", .05)},
    }.get(name, {})
    for f, v in over.items():
        s[f"in_{f}"] = cast(f, v)


def gauge(v, color):
    steps = [{"range": [a, b], "color": rgba(BANDS[i][2], .25)} for i, (a, b) in enumerate([(0, 50), (50, 100), (100, 150), (150, 200)])]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v, number={"font": {"size": 56, "color": color}},
        gauge={"axis": {"range": [0, 200]}, "bar": {"color": color, "thickness": 0.3}, "steps": steps}))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=0))
    return fig


# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🌫️ AQI Predictor")
    model_name = st.selectbox("Model", list(models))
    st.caption("Quick scenarios")
    cols = st.columns(2)
    for i, name in enumerate(["Typical day", "Winter rush hour", "Summer afternoon", "Quiet night"]):
        cols[i % 2].button(name, on_click=apply_preset, args=(name,))
    for group, feats in GROUPS.items():
        with st.expander(group, expanded=True):
            for f in feats:
                if f in INT:
                    st.slider(LABELS[f], cast(f, lo[f]), cast(f, hi[f]), key=f"in_{f}")
                else:
                    st.slider(LABELS[f], float(lo[f]), float(hi[f]), key=f"in_{f}",
                              step=(float(hi[f]) - float(lo[f])) / 200)

X_new = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])[FEATURES]
preds = {n: float(m.predict(X_new)[0]) for n, m in models.items()}
aqi = preds[model_name]
_, label, color, advice = category(aqi)

st.title("Air Quality Index Prediction")
st.caption("AQI is derived from CO and NO2 (US EPA scale) and predicted from sensor, pollutant, weather and time inputs.")

tab_pred, tab_cmp, tab_ins, tab_batch, tab_about = st.tabs(
    ["🎯 Predict", "📊 Compare Models", "🔍 Data Insights", "📁 Batch Predict", "ℹ️ About"])

# ------------------------------------------------------------ predict
with tab_pred:
    left, right = st.columns([1.1, 1])
    with left, st.container(border=True):
        st.plotly_chart(gauge(min(aqi, 200), color))
    with right, st.container(border=True):
        st.caption(f"Predicted by {model_name}")
        st.markdown(
            f"<span style='background:{color};color:white;padding:6px 16px;border-radius:20px;"
            f"font-weight:600;font-size:1.05rem'>{label}</span>", unsafe_allow_html=True)
        st.write("")
        st.write(advice)
        m1, m2 = st.columns(2)
        m1.metric("Model range", f"{min(preds.values()):.0f} – {max(preds.values()):.0f}")
        m2.metric("Model spread", f"{max(preds.values()) - min(preds.values()):.1f}")

    with st.container(border=True):
        st.subheader("All models")
        d = pd.DataFrame({"Model": list(preds), "AQI": list(preds.values())})
        fig = px.bar(d, x="AQI", y="Model", orientation="h", text_auto=".1f", color="Model",
                     color_discrete_map={n: color if n == model_name else "#9aa5b1" for n in preds})
        fig.update_layout(showlegend=False, height=220, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None)
        st.plotly_chart(fig)

# ------------------------------------------------------------ compare
with tab_cmp:
    st.subheader("Test-set performance")
    st.dataframe(results.style.format("{:.3f}")
                 .highlight_max(subset=["Test R2", "CV R2"], color="#c8e6c9")
                 .highlight_min(subset=["MAE", "RMSE"], color="#c8e6c9"))
    long = results[["Test R2", "CV R2"]].reset_index().melt("Model", var_name="Metric", value_name="R²")
    fig = px.bar(long, x="Model", y="R²", color="Metric", barmode="group", text_auto=".3f")
    fig.update_layout(yaxis_range=[0, 1.05], height=380)
    st.plotly_chart(fig)

    if extra:
        c1, c2 = st.columns(2)
        with c1:
            pick = st.selectbox("Actual vs predicted", list(models), key="avp")
            t = extra["test"]
            fig = px.scatter(t, x="Actual", y=pick, opacity=0.4, title=f"{pick}")
            fig.add_shape(type="line", x0=0, y0=0, x1=t["Actual"].max(), y1=t["Actual"].max(),
                          line=dict(color="red", dash="dash"))
            st.plotly_chart(fig)
        with c2:
            imp = extra["importance"].sort_values()
            st.markdown("**Random Forest feature importance**")
            fig = px.bar(imp, orientation="h", labels={"value": "Importance", "index": ""})
            fig.update_layout(showlegend=False, height=420)
            st.plotly_chart(fig)

# ------------------------------------------------------------ insights
with tab_ins:
    if not extra:
        st.info("Re-run the Step 1 save cell in Colab and replace meta.pkl to enable these charts.")
    else:
        st.subheader("Correlation matrix")
        fig = px.imshow(extra["corr"], text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(height=600)
        st.plotly_chart(fig)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(extra["hourly"], markers=True, title="Mean AQI by hour",
                                labels={"value": "AQI", "Hour": "Hour"}).update_layout(showlegend=False))
        c2.plotly_chart(px.line(extra["monthly"], markers=True, title="Mean AQI by month",
                                labels={"value": "AQI", "Month": "Month"}).update_layout(showlegend=False))
        st.plotly_chart(px.histogram(extra["aqi"], nbins=40, title="AQI distribution",
                                     labels={"value": "AQI"}).update_layout(showlegend=False))

# ------------------------------------------------------------ batch
with tab_batch:
    st.subheader("Predict from a CSV")
    st.write(f"Required columns: `{', '.join(FEATURES)}`")
    st.download_button("Download template", pd.DataFrame(columns=FEATURES).to_csv(index=False), "template.csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up:
        data = pd.read_csv(up)
        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data = data.dropna(subset=FEATURES)
            out = data.copy()
            for n, m in models.items():
                out[f"AQI ({n})"] = m.predict(data[FEATURES]).round(1)
            out["Category"] = out[f"AQI ({model_name})"].map(lambda v: category(v)[1])
            st.dataframe(out)
            st.download_button("Download predictions", out.to_csv(index=False), "aqi_predictions.csv")
            st.plotly_chart(px.histogram(out, x=f"AQI ({model_name})", color="Category", nbins=30))

# ------------------------------------------------------------ about
with tab_about:
    st.markdown("""
**Dataset:** UCI Air Quality (hourly readings from a multisensor device in an Italian city, Mar 2004 – Apr 2005).

**Target:** the dataset has no AQI column, so AQI is computed as the higher of the CO and NO2 sub-indices
using US EPA breakpoints. CO(GT) and NO2(GT) are excluded from the inputs so the models cannot read the answer directly.

**Cleaning:** `-200` replaced with missing, `NMHC(GT)` dropped (~90% missing), rows without a target or sensor readings removed.

**Models:** Linear Regression and ANN (MLP) use a StandardScaler inside their pipeline; Random Forest does not need one.

**Caveat:** scores on a random split are higher than on a time-ordered split (train on the past, test on the future),
because sensors drift over time. Expect lower accuracy on genuinely new data.
""")