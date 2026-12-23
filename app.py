"""Condition-based maintenance dashboard. Run: streamlit run app.py"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras
from xgboost import XGBRegressor

from src import config as C
from src import preprocessing as P
from src.train_anomaly import alarms, errors

st.set_page_config(page_title="Turbofan health monitor", layout="wide")


@st.cache_resource
def load_models():
    xgb = XGBRegressor()
    xgb.load_model(C.XGB_PATH)
    return (joblib.load(C.PREPROCESSOR_PATH), xgb,
            keras.models.load_model(C.LSTM_PATH),
            keras.models.load_model(C.AE_PATH),
            joblib.load(C.THRESHOLD_PATH))


@st.cache_data
def load_fleet(source):
    train = P.add_rul(P.load_raw(C.TRAIN_FILE))
    if source == "Holdout (run to failure)":
        return train[train["unit"].isin(P.split_units(train)[2])]
    test = P.load_raw(C.TEST_FILE)
    end = pd.read_csv(C.RUL_FILE, sep=r"\s+", header=None).iloc[:, 0]
    last = test.groupby("unit")["cycle"].transform("max")
    rul = test["unit"].map(lambda u: end.iloc[u - 1]) + last - test["cycle"]
    return test.assign(RUL=rul.clip(upper=C.RUL_CAP))


def predict_rul(X):
    a = xgb.predict(P.window_features(X))
    b = lstm.predict(X, verbose=0).ravel() * C.RUL_CAP
    return np.clip(a, 0, C.RUL_CAP), np.clip(b, 0, C.RUL_CAP)


def status(rul):
    if rul <= C.CRITICAL_RUL:
        return "Critical"
    return "Warning" if rul <= C.WARNING_RUL else "Normal"


try:
    prep, xgb, lstm, ae, threshold = load_models()
    source = st.sidebar.radio("Fleet", ["Test (truncated)", "Holdout (run to failure)"])
    fleet = load_fleet(source)
except (OSError, ValueError) as exc:
    st.error(f"Could not load data or models. Run the three training scripts first. {exc}")
    st.stop()

unit = st.sidebar.selectbox("Engine", sorted(fleet["unit"].unique()))
model_name = st.sidebar.radio("Status model", ["LSTM", "XGBoost"])
engine = fleet[fleet["unit"] == unit]
upto = st.sidebar.slider("Replay up to cycle", 1, int(engine["cycle"].max()),
                         int(engine["cycle"].max()))
engine = engine[engine["cycle"] <= upto]

values = P.transform(engine, prep)
xgb_rul, lstm_rul = predict_rul(P.windows(values))
current = (lstm_rul if model_name == "LSTM" else xgb_rul)[-1]
per_sensor = errors(ae, values)
score = per_sensor.mean(1)
flag = alarms(score, threshold)

st.title(f"Engine {unit} health")
a, b, c, d = st.columns(4)
a.metric("Predicted RUL (cycles)", f"{current:.0f}")
b.metric("True RUL (capped)", f"{engine['RUL'].iloc[-1]:.0f}")
c.metric("RUL status", status(current))
d.metric("Anomaly alarm", "Active" if flag[-1] else "Clear")
if upto < C.WINDOW:
    st.warning(f"Fewer than {C.WINDOW} cycles: the window is padded, so treat RUL with caution.")

cycles = pd.Index(engine["cycle"], name="cycle")
st.subheader("Remaining useful life")
st.line_chart(pd.DataFrame({"True": engine["RUL"].to_numpy(), "XGBoost": xgb_rul,
                            "LSTM": lstm_rul}, index=cycles))

st.subheader("Anomaly score against alarm threshold")
st.line_chart(pd.DataFrame({"Score": score, "Threshold": threshold}, index=cycles))
if flag.any():
    st.write(f"First sustained alarm at cycle {engine['cycle'].iloc[int(np.argmax(flag))]}.")

left, right = st.columns(2)
contrib = pd.Series(per_sensor[-C.PERSISTENCE:].mean(0), index=prep["features"])
with left:
    st.subheader("Largest reconstruction errors")
    st.bar_chart(contrib.sort_values(ascending=False).head(8))
with right:
    st.subheader("Sensor trend")
    sensor = st.selectbox("Sensor", contrib.sort_values(ascending=False).index)
    trend = engine[sensor].set_axis(cycles)
    st.line_chart(pd.DataFrame({"Raw": trend, "10-cycle mean": trend.rolling(10, 1).mean()}))

st.subheader("Fleet ranked by predicted RUL (latest cycle of each engine)")
groups = list(fleet.groupby("unit"))
last_X = np.stack([P.windows(P.transform(g, prep))[-1] for _, g in groups])
pred = predict_rul(last_X)[0 if model_name == "XGBoost" else 1]
table = pd.DataFrame({"Engine": [u for u, _ in groups], "Predicted RUL": pred.round(),
                      "Status": [status(r) for r in pred]})
st.dataframe(table.sort_values("Predicted RUL"), hide_index=True)
