import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="NSE Stock & Time-Series Forecaster",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Financial Time-Series Forecaster (NSE India)")
st.markdown(
    "Live market data, technical indicators (**SMA**, **RSI**), and a"
    " **30-day trend forecast** built with Python, `yfinance`, Scikit-Learn,"
    " and Plotly."
)

# Sidebar
st.sidebar.header("Configuration")

STOCK_OPTIONS = {
    "Nifty 50 Index": "^NSEI",
    "Reliance Industries": "RELIANCE.NS",
    "TCS (Tata Consultancy)": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "State Bank of India": "SBIN.NS",
}

selected_name = st.sidebar.selectbox(
    "Select Stock / Index", list(STOCK_OPTIONS.keys())
)
custom_ticker = (
    st.sidebar.text_input("Or enter custom ticker (optional)", "")
    .strip()
    .upper()
)
ticker = custom_ticker if custom_ticker else STOCK_OPTIONS[selected_name]
period = st.sidebar.selectbox(
    "Historical Timeframe", ["6mo", "1y", "2y", "5y"], index=1
)
forecast_days = st.sidebar.slider("Forecast Horizon (Days)", 7, 60, 30)
show_sma = st.sidebar.checkbox("Show Moving Averages (SMA 20 & 50)", value=True)


@st.cache_data(ttl=1800)
def load_data(symbol: str, hist_period: str):
    try:
        df = yf.download(
            symbol, period=hist_period, progress=False, auto_adjust=True
        )
        if df is None or df.empty:
            return None, "Yahoo Finance returned empty data."
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        return df, None
    except Exception as e:
        return None, str(e)


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


with st.spinner(f"Loading data for {ticker}..."):
    data, err = load_data(ticker, period)

if err:
    st.error(f"Could not load data for `{ticker}`: {err}")
    st.info(
        "If Yahoo Finance is temporarily rate-limiting Streamlit Cloud, try"
        " switching the ticker or waiting a moment and clicking Rerun."
    )
    st.stop()

data["SMA_20"] = data["Close"].rolling(window=20).mean()
data["SMA_50"] = data["Close"].rolling(window=50).mean()
data["RSI_14"] = compute_rsi(data["Close"], 14)

latest_close = float(data["Close"].iloc[-1])
prev_close = float(data["Close"].iloc[-2])
day_change_pct = ((latest_close - prev_close) / prev_close) * 100
latest_rsi = (
    float(data["RSI_14"].iloc[-1]) if pd.notna(data["RSI_14"].iloc[-1]) else 0.0
)
rsi_status = (
    "Overbought"
    if latest_rsi > 70
    else ("Oversold" if latest_rsi < 30 else "Neutral")
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Latest Close", f"₹{latest_close:,.2f}", f"{day_change_pct:+.2f}% today"
)
c2.metric(f"{period.upper()} High", f"₹{float(data['High'].max()):,.2f}")
c3.metric(f"{period.upper()} Low", f"₹{float(data['Low'].min()):,.2f}")
c4.metric("RSI (14-Day)", f"{latest_rsi:.1f}", rsi_status)

st.subheader(
    f"{selected_name if not custom_ticker else ticker} — Candlestick & RSI"
)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.72, 0.28],
    subplot_titles=("Candlestick Chart", "RSI (14-Day)"),
)
fig.add_trace(
    go.Candlestick(
        x=data["Date"],
        open=data["Open"],
        high=data["High"],
        low=data["Low"],
        close=data["Close"],
        name="Price",
    ),
    row=1,
    col=1,
)
if show_sma:
    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["SMA_20"],
            line=dict(color="#FFA500", width=1.5),
            name="SMA 20",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["SMA_50"],
            line=dict(color="#00BFFF", width=1.5),
            name="SMA 50",
        ),
        row=1,
        col=1,
    )

fig.add_trace(
    go.Scatter(
        x=data["Date"],
        y=data["RSI_14"],
        line=dict(color="#A855F7", width=1.5),
        name="RSI 14",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
fig.update_layout(
    height=540,
    xaxis_rangeslider_visible=False,
    template="plotly_dark",
    margin=dict(l=20, r=20, t=40, b=20),
)
st.plotly_chart(fig, use_container_width=True)

st.subheader(f"🔮 {forecast_days}-Day Price Forecast")


def build_features(t_vals, total_len):
    t_norm = t_vals / max(total_len, 1.0)
    return np.column_stack([
        t_norm,
        t_norm**2,
        np.sin(2 * np.pi * t_vals / 7.0),
        np.cos(2 * np.pi * t_vals / 7.0),
        np.sin(2 * np.pi * t_vals / 30.44),
        np.cos(2 * np.pi * t_vals / 30.44),
    ])


t_all = np.arange(len(data), dtype=float)
y_all = data["Close"].values.astype(float)

split_idx = max(int(len(data) * 0.8), 10)
eval_model = Ridge(alpha=1.0).fit(
    build_features(t_all[:split_idx], len(data)), y_all[:split_idx]
)
y_pred_test = eval_model.predict(build_features(t_all[split_idx:], len(data)))
mae = mean_absolute_error(y_all[split_idx:], y_pred_test)
rmse = np.sqrt(mean_squared_error(y_all[split_idx:], y_pred_test))

full_model = Ridge(alpha=1.0).fit(build_features(t_all, len(data)), y_all)
residual_std = float(
    np.std(y_all - full_model.predict(build_features(t_all, len(data))))
)

future_dates = pd.bdate_range(
    start=data["Date"].iloc[-1] + datetime.timedelta(days=1),
    periods=forecast_days,
)
t_future = np.arange(len(data), len(data) + forecast_days, dtype=float)
future_preds = full_model.predict(build_features(t_future, len(data)))
horizon_scale = np.sqrt(np.linspace(1.0, 2.5, forecast_days))

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Close (₹)": np.round(future_preds, 2),
    "Lower Bound (90% CI)": np.round(
        future_preds - 1.645 * residual_std * horizon_scale, 2
    ),
    "Upper Bound (90% CI)": np.round(
        future_preds + 1.645 * residual_std * horizon_scale, 2
    ),
})

fc_fig = go.Figure()
fc_fig.add_trace(
    go.Scatter(
        x=data["Date"],
        y=data["Close"],
        name="Historical Close",
        line=dict(color="#60A5FA", width=2),
    )
)
fc_fig.add_trace(
    go.Scatter(
        x=forecast_df["Date"],
        y=forecast_df["Predicted Close (₹)"],
        name="Forecast",
        line=dict(color="#FBBF24", width=2.5, dash="dash"),
    )
)
fc_fig.add_trace(
    go.Scatter(
        x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
        y=pd.concat([
            forecast_df["Upper Bound (90% CI)"],
            forecast_df["Lower Bound (90% CI)"][::-1],
        ]),
        fill="toself",
        fillcolor="rgba(251, 191, 36, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        name="90% Confidence Interval",
    )
)
fc_fig.update_layout(
    height=420, template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20)
)
st.plotly_chart(fc_fig, use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("Backtest MAE", f"₹{mae:,.2f}")
m2.metric("Backtest RMSE", f"₹{rmse:,.2f}")
expected_end = float(forecast_df["Predicted Close (₹)"].iloc[-1])
m3.metric(
    f"Projected Close ({forecast_days}d)",
    f"₹{expected_end:,.2f}",
    f"{((expected_end - latest_close) / latest_close) * 100:+.2f}%",
)

with st.expander("View Forecast Table"):
    st.dataframe(forecast_df, use_container_width=True)
    st.download_button(
        "Download Forecast CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_forecast.csv",
        mime="text/csv",
    )
