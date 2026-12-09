"""
Food Delivery Time Predictor  -  Streamlit UI
Run with:  streamlit run app.py

Keep these files in the SAME folder as app.py:
    best_delivery_rf_model.pkl
    label_encoders.pkl
    Food_Delivery_Times.csv      (optional - only used for comparison charts)
"""

from datetime import datetime, timedelta
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_delivery_rf_model.pkl"
ENCODER_PATH = BASE_DIR / "label_encoders.pkl"
DATA_PATH = BASE_DIR / "Food_Delivery_Times.csv"

# Must match the column order the model was trained on (Order_ID excluded)
FEATURES = [
    "Distance_km",
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
]
CATEGORICAL = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]

ICONS = {
    "Weather": {"Clear": "☀️", "Foggy": "🌫️", "Rainy": "🌧️", "Snowy": "❄️", "Windy": "💨"},
    "Traffic_Level": {"Low": "🟢", "Medium": "🟡", "High": "🔴"},
    "Time_of_Day": {"Morning": "🌅", "Afternoon": "🌞", "Evening": "🌇", "Night": "🌙"},
    "Vehicle_Type": {"Bike": "🚲", "Scooter": "🛵", "Car": "🚗"},
}
# Logical display order (the encoders store classes alphabetically)
ORDER = {
    "Weather": ["Clear", "Windy", "Foggy", "Rainy", "Snowy"],
    "Traffic_Level": ["Low", "Medium", "High"],
    "Time_of_Day": ["Morning", "Afternoon", "Evening", "Night"],
    "Vehicle_Type": ["Bike", "Scooter", "Car"],
}

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1250px;}
    .hero {
        background: linear-gradient(120deg, #ff6b35 0%, #f7931e 55%, #ffc837 100%);
        padding: 1.8rem 2rem; border-radius: 20px; color: white;
        box-shadow: 0 10px 30px rgba(255,107,53,.25); margin-bottom: 1.4rem;
    }
    .hero h1 {margin: 0; font-size: 2.2rem; font-weight: 800; color: white;}
    .hero p  {margin: .35rem 0 0 0; opacity: .95; font-size: 1.02rem;}
    .section-title {
        font-weight: 700; font-size: 1.05rem; margin: .2rem 0 .6rem 0;
        padding-left: .6rem; border-left: 4px solid #ff6b35;
    }
    .result-card {
        background: linear-gradient(160deg, #1f2937 0%, #111827 100%);
        border-radius: 20px; padding: 1.6rem 1.4rem; text-align: center;
        color: #f9fafb; box-shadow: 0 10px 30px rgba(0,0,0,.25);
        border: 1px solid rgba(255,255,255,.06);
    }
    .result-label {text-transform: uppercase; letter-spacing: .12em;
        font-size: .75rem; color: #9ca3af;}
    .result-value {font-size: 4.2rem; font-weight: 800; line-height: 1.05;
        background: linear-gradient(90deg, #ff6b35, #ffc837);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
    .result-unit {font-size: 1.1rem; color: #d1d5db; margin-top: -.2rem;}
    .pill {
        display: inline-block; padding: .3rem .9rem; border-radius: 999px;
        font-weight: 700; font-size: .85rem; margin-top: .8rem;
    }
    .pill-fast   {background: #064e3b; color: #6ee7b7;}
    .pill-normal {background: #78350f; color: #fcd34d;}
    .pill-slow   {background: #7f1d1d; color: #fca5a5;}
    .eta {margin-top: 1rem; font-size: .95rem; color: #d1d5db;}
    .eta b {color: #ffc837; font-size: 1.15rem;}
    .placeholder {
        border: 2px dashed #d1d5db; border-radius: 20px; padding: 3rem 1.5rem;
        text-align: center; color: #6b7280;
    }
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(90deg, #ff6b35, #f7931e); color: white;
        border: none; font-weight: 700; font-size: 1.05rem; padding: .7rem 1rem;
        border-radius: 12px;
    }
    div[data-testid="stFormSubmitButton"] button:hover {filter: brightness(1.08); color: white;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODER_PATH)
    return model, encoders


@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


try:
    model, encoders = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Could not find a required file: **{e.filename}**. Put "
        "`best_delivery_rf_model.pkl` and `label_encoders.pkl` in the same folder as `app.py`."
    )
    st.stop()

df = load_data()


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def build_row(values: dict) -> pd.DataFrame:
    """Encode categorical values with the saved LabelEncoders, keep training column order."""
    row = dict(values)
    for col in CATEGORICAL:
        row[col] = int(encoders[col].transform([row[col]])[0])
    return pd.DataFrame([row])[FEATURES]


def predict(values: dict) -> float:
    return float(model.predict(build_row(values))[0])


def predict_range(values: dict, low=10, high=90):
    """Spread of the individual trees = a rough uncertainty band (not a formal interval)."""
    X = build_row(values).to_numpy()
    tree_preds = np.array([t.predict(X)[0] for t in model.estimators_])
    return float(np.percentile(tree_preds, low)), float(np.percentile(tree_preds, high))


def options(col):
    known = list(encoders[col].classes_)
    ordered = [o for o in ORDER[col] if o in known]
    return ordered + [o for o in known if o not in ordered]


def fmt_opt(col):
    return lambda v: f"{ICONS[col].get(v, '')}  {v}"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🍔 About")
    st.write(
        "Predicts how many minutes a food order will take to reach the customer, "
        "using a **Random Forest Regressor**."
    )
    st.markdown("**Model**")
    st.caption(
        f"Trees: {model.n_estimators}  \n"
        f"Max depth: {model.max_depth}  \n"
        f"Input features: {model.n_features_in_}"
    )
    if df is not None:
        st.markdown("**Training data snapshot**")
        c1, c2 = st.columns(2)
        c1.metric("Orders", f"{len(df):,}")
        c2.metric("Avg time", f"{df['Delivery_Time_min'].mean():.0f} min")
        st.caption(
            f"Range: {df['Delivery_Time_min'].min()}–{df['Delivery_Time_min'].max()} min"
        )
    st.divider()
    st.caption(
        "⚠️ This is a statistical estimate. Treat it as a guide, "
        "especially for inputs far from the training data."
    )

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🛵 Food Delivery Time Predictor</h1>
        <p>Enter the order details and get an estimated delivery time in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.35, 1], gap="large")

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
with left:
    with st.form("order_form"):
        st.markdown('<div class="section-title">📍 Trip</div>', unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        distance = t1.slider("Distance (km)", 0.5, 20.0, 8.0, 0.1)
        prep = t2.slider("Preparation time (min)", 5, 30, 15, 1)

        st.markdown('<div class="section-title">🌦️ Conditions</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        weather = c1.selectbox("Weather", options("Weather"), format_func=fmt_opt("Weather"))
        traffic = c2.selectbox(
            "Traffic level", options("Traffic_Level"), format_func=fmt_opt("Traffic_Level")
        )
        tod = c3.selectbox(
            "Time of day", options("Time_of_Day"), format_func=fmt_opt("Time_of_Day")
        )

        st.markdown('<div class="section-title">🧑‍🍳 Courier</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        vehicle = d1.selectbox(
            "Vehicle type", options("Vehicle_Type"), format_func=fmt_opt("Vehicle_Type")
        )
        exp = d2.slider("Courier experience (years)", 0.0, 10.0, 3.0, 0.5)

        submitted = st.form_submit_button("🔮 Predict delivery time", width="stretch")

if submitted:
    st.session_state["inputs"] = {
        "Distance_km": float(distance),
        "Weather": weather,
        "Traffic_Level": traffic,
        "Time_of_Day": tod,
        "Vehicle_Type": vehicle,
        "Preparation_Time_min": int(prep),
        "Courier_Experience_yrs": float(exp),
    }

inputs = st.session_state.get("inputs")

# ----------------------------------------------------------------------------
# Result
# ----------------------------------------------------------------------------
with right:
    if inputs is None:
        st.markdown(
            '<div class="placeholder"><div style="font-size:3rem">⏱️</div>'
            "<b>Your prediction will appear here</b><br>"
            "Fill in the order details and press <i>Predict</i>.</div>",
            unsafe_allow_html=True,
        )
    else:
        minutes = predict(inputs)
        lo, hi = predict_range(inputs)

        if df is not None:
            q33, q66 = df["Delivery_Time_min"].quantile([0.33, 0.66])
        else:
            q33, q66 = 45, 65
        if minutes <= q33:
            label, cls = "⚡ Fast delivery", "pill-fast"
        elif minutes <= q66:
            label, cls = "🙂 Typical delivery", "pill-normal"
        else:
            label, cls = "🐢 Slow delivery", "pill-slow"

        eta = datetime.now() + timedelta(minutes=minutes)
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated delivery time</div>
                <div class="result-value">{minutes:.0f}</div>
                <div class="result-unit">minutes</div>
                <span class="pill {cls}">{label}</span>
                <div class="eta">Likely range: <b>{lo:.0f}–{hi:.0f} min</b><br>
                If ordered now, arrives around <b>{eta:%I:%M %p}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if df is not None:
            avg = df["Delivery_Time_min"].mean()
            diff = minutes - avg
            st.metric(
                "vs. dataset average",
                f"{minutes:.0f} min",
                f"{diff:+.0f} min vs {avg:.0f} min avg",
                delta_color="inverse",
            )

# ----------------------------------------------------------------------------
# Insights
# ----------------------------------------------------------------------------
st.write("")
tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 What-if: Distance", "🧩 Factor importance", "📊 Data explorer", "🧾 Input summary"]
)

with tab1:
    if inputs is None:
        st.info("Run a prediction first to see how delivery time changes with distance.")
    else:
        dists = np.round(np.arange(0.5, 20.01, 0.5), 1)
        curve = pd.DataFrame(
            {
                "Distance (km)": dists,
                "Predicted time (min)": [predict({**inputs, "Distance_km": d}) for d in dists],
            }
        )
        line = (
            alt.Chart(curve)
            .mark_line(color="#ff6b35", strokeWidth=3, interpolate="monotone")
            .encode(x="Distance (km):Q", y=alt.Y("Predicted time (min):Q", scale=alt.Scale(zero=False)))
        )
        point = (
            alt.Chart(
                pd.DataFrame(
                    {
                        "Distance (km)": [inputs["Distance_km"]],
                        "Predicted time (min)": [predict(inputs)],
                    }
                )
            )
            .mark_point(color="#111827", size=160, filled=True)
            .encode(x="Distance (km):Q", y="Predicted time (min):Q")
        )
        st.altair_chart((line + point).properties(height=340), width="stretch")
        st.caption("Everything except distance is held fixed. The dark dot is your current order.")

with tab2:
    imp = (
        pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
    )
    imp["Feature"] = imp["Feature"].str.replace("_", " ")
    bar = (
        alt.Chart(imp)
        .mark_bar(color="#f7931e", cornerRadiusEnd=6)
        .encode(
            x=alt.X("Importance:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".1%")],
        )
        .properties(height=320)
    )
    st.altair_chart(bar, width="stretch")
    st.caption(
        "Importance = how much each feature reduced the model's error across all trees. "
        "It shows what the model relies on, not cause and effect."
    )

with tab3:
    if df is None:
        st.info("Place `Food_Delivery_Times.csv` next to `app.py` to enable this tab.")
    else:
        pick = st.selectbox(
            "Average delivery time by…",
            ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"],
            format_func=lambda c: c.replace("_", " "),
        )
        grp = (
            df.dropna(subset=[pick])
            .groupby(pick)["Delivery_Time_min"]
            .mean()
            .reset_index()
            .rename(columns={"Delivery_Time_min": "Avg delivery time (min)"})
        )
        chart = (
            alt.Chart(grp)
            .mark_bar(color="#ff6b35", cornerRadiusEnd=6)
            .encode(
                x=alt.X(f"{pick}:N", sort="-y", title=pick.replace("_", " ")),
                y="Avg delivery time (min):Q",
                tooltip=[pick, alt.Tooltip("Avg delivery time (min):Q", format=".1f")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")

        sc = (
            alt.Chart(df)
            .mark_circle(opacity=0.45, size=45, color="#f7931e")
            .encode(
                x=alt.X("Distance_km:Q", title="Distance (km)"),
                y=alt.Y("Delivery_Time_min:Q", title="Delivery time (min)"),
                tooltip=["Distance_km", "Delivery_Time_min", "Traffic_Level", "Weather"],
            )
            .properties(height=300)
        )
        st.altair_chart(sc, width="stretch")

with tab4:
    if inputs is None:
        st.info("Nothing to show yet.")
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": [k.replace("_", " ") for k in inputs],
                    "Value": [str(v) for v in inputs.values()],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        enc = build_row(inputs)
        with st.expander("Encoded values sent to the model"):
            st.dataframe(enc, hide_index=True, width="stretch")