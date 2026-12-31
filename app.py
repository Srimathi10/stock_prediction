
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib

# Load trained model

saved = joblib.load("model.pkl")

model = saved["model"]
features = saved["features"]

st.title("Stock Market Direction Prediction")

st.write(
    "Machine Learning dashboard for predicting "
    "the next trading session's price direction."
)

# Stock selection

ticker = st.selectbox(
    "Select Stock",
    ["AAPL", "MSFT", "TSLA", "AMZN", "NVDA"]
)

if st.button("Predict Market Direction"):

    df = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Feature engineering

    df["Return"] = df["Close"].pct_change()

    df["MA5"] = df["Close"].rolling(5).mean()

    df["MA20"] = df["Close"].rolling(20).mean()

    df["Volatility"] = df["Return"].rolling(10).std()

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    df = df.dropna()

    # Latest available features

    latest = df[features].iloc[[-1]]

    # Prediction

    prediction = model.predict(latest)[0]

    probability = model.predict_proba(latest)[0]

    st.subheader("Prediction Result")

    st.metric(
        "Probability of UP",
        f"{probability[1] * 100:.2f}%"
    )

    st.metric(
        "Probability of DOWN",
        f"{probability[0] * 100:.2f}%"
    )

    if prediction == 1:

        st.success(
            "Model prediction: UP"
        )

    else:

        st.error(
            "Model prediction: DOWN"
        )

    st.line_chart(df["Close"])

    st.caption(
        "Educational prediction only. "
        "Not a recommendation to buy or sell."
    )
