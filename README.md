# Install dependencies (quiet to keep output clean)
!pip install -q yfinance pandas numpy scikit-learn plotly

import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
import plotly.express as px

# -----------------------------
# 1. DATA DOWNLOAD (STABLE)
# -----------------------------
# Use daily data to avoid intraday/yfinance quirks
ETF_TICKER = "SPY"      # proxy for ETF
INDEX_TICKER = "^GSPC"  # proxy for benchmark index
PERIOD = "6mo"
INTERVAL = "1d"

etf = yf.download(ETF_TICKER, period=PERIOD, interval=INTERVAL)
index = yf.download(INDEX_TICKER, period=PERIOD, interval=INTERVAL)

if etf.empty or index.empty:
    raise ValueError("Download failed: ETF or Index data is empty. Try changing tickers or period.")

# Align on common dates
common_idx = etf.index.intersection(index.index)
etf = etf.loc[common_idx]
index = index.loc[common_idx]

# -----------------------------
# 2. FEATURE ENGINEERING
# -----------------------------
data = pd.DataFrame(index=common_idx)
data["etf_close"] = etf["Close"]
data["index_close"] = index["Close"]

data["ret_etf"] = data["etf_close"].pct_change()
data["ret_index"] = data["index_close"].pct_change()
data["nav_divergence"] = data["ret_etf"] - data["ret_index"]
data["etf_vol_5d"] = data["ret_etf"].rolling(5).std()
data["index_vol_5d"] = data["ret_index"].rolling(5).std()
data = data.dropna()

# -----------------------------
# 3. ANOMALY MODELS
# -----------------------------
features = data[["nav_divergence", "etf_vol_5d", "index_vol_5d"]]

# Isolation Forest
iso = IsolationForest(
    contamination=0.05,
    random_state=42,
)
data["iso_flag"] = iso.fit_predict(features)  # -1 = anomaly, 1 = normal

# One-Class SVM
svm = OneClassSVM(
    nu=0.05,
    kernel="rbf",
    gamma="scale"
)
data["svm_flag"] = svm.fit_predict(features)  # -1 = anomaly, 1 = normal

# -----------------------------
# 4. RISK SCORE & ALERTS
# -----------------------------
# Map flags to 0/1 and create risk score 0–100
data["iso_anom"] = (data["iso_flag"] == -1).astype(int)
data["svm_anom"] = (data["svm_flag"] == -1).astype(int)

data["risk_score"] = (data["iso_anom"] + data["svm_anom"]) * 50  # 0, 50, 100

# Simple textual label
def label_risk(score):
    if score >= 80:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    else:
        return "LOW"

data["risk_bucket"] = data["risk_score"].apply(label_risk)

# Latest day snapshot (like “today’s” manipulation risk)
latest = data.iloc[-1]
print("=== ETF SENTINEL – LATEST SNAPSHOT ===")
print(f"Date: {latest.name.date()}")
print(f"ETF: {ETF_TICKER}, Index: {INDEX_TICKER}")
print(f"Risk score: {int(latest['risk_score'])} ({latest['risk_bucket']})")
print(f"Last ETF return: {latest['ret_etf']:.3%}")
print(f"Last Index return: {latest['ret_index']:.3%}")
print(f"NAV divergence: {latest['nav_divergence']:.3%}")
print("---------------------------------------\n")

# Flag suspicious days
alerts = data[data["risk_score"] >= 50]
print("=== SUSPICIOUS SESSIONS (MEDIUM/HIGH RISK) ===")
if alerts.empty:
    print("No suspicious sessions in the lookback window.")
else:
    display(alerts[["etf_close", "index_close", "nav_divergence", "risk_score", "risk_bucket"]].tail(10))

# -----------------------------
# 5. VISUAL OUTPUTS
# -----------------------------

# 5.1 Risk score over time
fig_score = px.line(
    data,
    x=data.index,
    y="risk_score",
    title="ETF Sentinel – Manipulation Risk Score Over Time"
)
fig_score.update_layout(xaxis_title="Date", yaxis_title="Risk Score (0–100)")
fig_score.show()

# 5.2 ETF vs Index with color-coded risk
fig_scatter = px.scatter(
    data,
    x="ret_index",
    y="ret_etf",
    color="risk_bucket",
    title="ETF vs Index Daily Returns (Risk-Colored)",
    labels={"ret_index": "Index Return", "ret_etf": "ETF Return"},
)
fig_scatter.show()

# 5.3 NAV divergence timeline with highlights
fig_div = px.line(
    data,
    x=data.index,
    y="nav_divergence",
    color="risk_bucket",
    title="NAV Divergence (ETF Return – Index Return)"
)
fig_div.update_layout(xaxis_title="Date", yaxis_title="Divergence")
fig_div.show()
