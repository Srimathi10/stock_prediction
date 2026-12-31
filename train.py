
import yfinance as yf
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Download historical data

ticker = "AAPL"

df = yf.download(
    ticker,
    period="5y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

# Handle yfinance column format
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

# 2. Feature engineering

df["Return"] = df["Close"].pct_change()

df["MA5"] = df["Close"].rolling(5).mean()

df["MA20"] = df["Close"].rolling(20).mean()

df["Volatility"] = df["Return"].rolling(10).std()

# Relative Strength Index (RSI)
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

# 3. Create target

# Predict next day's direction
df["Target"] = (
    df["Close"].shift(-1) > df["Close"]
).astype(int)

# Remove missing values
df = df.dropna()

# 4. Select features

features = [
    "Return",
    "MA5",
    "MA20",
    "Volatility",
    "RSI",
    "Volume"
]

X = df[features]
y = df["Target"]

# 5. Chronological train-test split

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 6. Train model

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# 7. Predictions

predictions = model.predict(X_test)

print("Accuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 8. Save model

joblib.dump(
    {
        "model": model,
        "features": features,
        "ticker": ticker
    },
    "model.pkl"
)

print("\nModel saved successfully!")
