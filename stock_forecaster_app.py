import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="NSE Stock & Time-Series Forecaster",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Financial Time-Series Forecaster (NSE India)")
st.markdown(
    "Live market data, technical indicators (**SMA**, **RSI**), and a **30-day"
    " trend forecast** built with Python, `yfinance`, Scikit-Learn, and Plotly."
)

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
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
custom_ticker = st.sidebar.text_input("Or enter custom Yahoo Finance ticker (optional)", "").strip().upper()
