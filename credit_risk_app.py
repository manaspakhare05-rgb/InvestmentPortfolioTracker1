import sqlite3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="SQL Credit Risk & Expense Analyzer",
    page_icon="💳",
    layout="wide",
)

st.title("💳 SQL + Python Expense & Credit Risk Analyzer")
st.markdown(
    "An end-to-end **SQLite + Streamlit** fintech dashboard that runs real"
    " **SQL queries (CTEs & Window Functions)** to analyze spending behavior,"
    " detect anomalies, and simulate a credit risk score."
)


# ---------------------------------------------------------
# 1. Build In-Memory SQLite Database (Realistic Sample Data)
# ---------------------------------------------------------
@st.cache_resource
def init_db():
  conn = sqlite3.connect(":memory:", check_same_thread=False)
  rng = np.random.default_rng(42)

  categories = {
      "Rent": (8000, 15000),
      "Groceries": (2500, 6000),
      "Dining": (800, 4500),
      "Transport": (500, 2800),
      "Utilities": (1200, 3200),
      "Shopping": (1000, 7500),
      "EMI / Debt": (3000, 9000),
  }

  rows = []
  dates = pd.date_range("2026-07-01", "2026-12-28", freq="D")
  txn_id = 1

  for d in dates:
    if d.day == 1:
      rows.append(
          (txn_id, d.strftime("%Y-%m-%d"), "Salary", "Income", 48000.0)
      )
      txn_id += 1
    if d.day == 5:
      rows.append((txn_id, d.strftime("%Y-%m-%d"), "Rent", "Expense", 12000.0))
      txn_id += 1
      rows.append(
          (txn_id, d.strftime("%Y-%m-%d"), "EMI / Debt", "Expense", 6500.0)
      )
      txn_id += 1
    if rng.random() < 0.65:
      cat = rng.choice(
          ["Groceries", "Dining", "Transport", "Utilities", "Shopping"]
      )
      low, high = categories[cat]
      amt = float(np.round(rng.uniform(low * 0.25, high * 0.45), 2))
      if rng.random() < 0.04:
        amt = float(np.round(amt * 3.5, 2))
      rows.append((txn_id, d.strftime("%Y-%m-%d"), cat, "Expense", amt))
      txn_id += 1

  df = pd.DataFrame(
      rows, columns=["txn_id", "txn_date", "category", "txn_type", "amount"]
  )
  df.to_sql("transactions", conn, index=False, if_exists="replace")
  return conn


conn = init_db()

# ---------------------------------------------------------
# 2. Core SQL Analytics (CTEs + Window Functions)
# ---------------------------------------------------------
monthly_sql = """
WITH monthly_totals AS (
    SELECT
        strftime('%Y-%m', txn_date) AS month,
        SUM(CASE WHEN txn_type = 'Income' THEN amount ELSE 0 END) AS income,
        SUM(CASE WHEN txn_type = 'Expense' THEN amount ELSE 0 END) AS expenses,
        SUM(CASE WHEN category = 'EMI / Debt' THEN amount ELSE 0 END) AS debt_emi
    FROM transactions
    GROUP BY month
)
SELECT
    month,
    ROUND(income, 2) AS income,
    ROUND(expenses, 2) AS expenses,
    ROUND(income - expenses, 2) AS net_savings,
    ROUND((debt_emi * 100.0) / NULLIF(income, 0), 1) AS dti_ratio_pct,
    ROUND(AVG(expenses) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS rolling_3m_expense
FROM monthly_totals
ORDER BY month;
"""

category_sql = """
SELECT
    category,
    COUNT(*) AS txn_count,
    ROUND(SUM(amount), 2) AS total_spent,
    ROUND(AVG(amount), 2) AS avg_txn,
    ROUND(MAX(amount), 2) AS max_txn
FROM transactions
WHERE txn_type = 'Expense'
GROUP BY category
ORDER BY total_spent DESC;
"""

anomaly_sql = """
WITH cat_stats AS (
    SELECT
        category,
        AVG(amount) AS mean_amt
    FROM transactions
    WHERE txn_type = 'Expense'
    GROUP BY category
)
SELECT
    t.txn_date AS date,
    t.category,
    ROUND(t.amount, 2) AS amount,
    ROUND(c.mean_amt, 2) AS category_avg,
    ROUND(t.amount / c.mean_amt, 2) AS ratio_to_avg
FROM transactions t
JOIN cat_stats c ON t.category = c.category
WHERE t.txn_type = 'Expense'
  AND t.amount > c.mean_amt * 2.5
ORDER BY ratio_to_avg DESC
LIMIT 15;
"""

monthly_df = pd.read_sql_query(monthly_sql, conn)
category_df = pd.read_sql_query(category_sql, conn)
anomaly_df = pd.read_sql_query(anomaly_sql, conn)

# ---------------------------------------------------------
# 3. KPI Overview Row
# ---------------------------------------------------------
avg_income = float(monthly_df["income"].mean())
avg_expense = float(monthly_df["expenses"].mean())
avg_savings = float(monthly_df["net_savings"].mean())
avg_dti = float(monthly_df["dti_ratio_pct"].mean())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg Monthly Income", f"₹{avg_income:,.0f}")
c2.metric("Avg Monthly Expense", f"₹{avg_expense:,.0f}")
c3.metric("Avg Net Savings", f"₹{avg_savings:,.0f}")
c4.metric("Debt-to-Income (DTI)", f"{avg_dti:.1f}%")

# ---------------------------------------------------------
# 4. Tabs: Dashboard | Risk Simulator | SQL Explorer
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Spending Dashboard",
    "🧮 Credit Risk Simulator",
    "🗄️ SQL Query Explorer",
])

with tab1:
  left, right = st.columns(2)
  with left:
    fig_m = go.Figure()
    fig_m.add_trace(
        go.Bar(
            x=monthly_df["month"],
            y=monthly_df["income"],
            name="Income",
            marker_color="#22C55E",
        )
    )
    fig_m.add_trace(
        go.Bar(
            x=monthly_df["month"],
            y=monthly_df["expenses"],
            name="Expenses",
            marker_color="#EF4444",
        )
    )
    fig_m.add_trace(
        go.Scatter(
            x=monthly_df["month"],
            y=monthly_df["rolling_3m_expense"],
            name="3M Rolling Avg",
            line=dict(color="#FBBF24", width=2.5),
        )
    )
    fig_m.update_layout(
        title="Monthly Income vs. Expenses (SQL Window Avg)",
        barmode="group",
        template="plotly_dark",
        height=380,
    )
    st.plotly_chart(fig_m, use_container_width=True)

  with right:
    fig_c = px.pie(
        category_df,
        values="total_spent",
        names="category",
        hole=0.45,
        title="Total Spending by Category",
        template="plotly_dark",
    )
    fig_c.update_layout(height=380)
    st.plotly_chart(fig_c, use_container_width=True)

  st.subheader("🚨 Detected Spending Anomalies (> 2.5x Category Average)")
  st.dataframe(anomaly_df, use_container_width=True)

with tab2:
  st.subheader("Simulate Your Alternative Credit Score")
  col_a, col_b = st.columns(2)

  with col_a:
    sim_income = st.slider(
        "Monthly Income (₹)", 15000, 150000, int(avg_income), step=1000
    )
    sim_expense = st.slider(
        "Monthly Non-Debt Expenses (₹)", 5000, 100000, 22000, step=1000
    )
    sim_emi = st.slider("Monthly Debt / EMI (₹)", 0, 50000, 6500, step=500)
    on_time_pct = st.slider("On-Time Bill Payment Rate (%)", 50, 100, 92)

  dti = (sim_emi / max(sim_income, 1)) * 100
  savings_rate = ((sim_income - sim_expense - sim_emi) / max(sim_income, 1)) * 100

  score = 500
  score += int(on_time_pct * 2.2)
  score += int(max(min(savings_rate, 40), -20) * 3.0)
  score -= int(max(dti - 15, 0) * 4.5)
  score = max(300, min(900, score))

  risk_tier = (
      "Low Risk (Prime)"
      if score >= 750
      else ("Medium Risk (Near-Prime)" if score >= 650 else "High Risk (Sub-Prime)")
  )
  bar_color = (
      "#22C55E" if score >= 750 else ("#FBBF24" if score >= 650 else "#EF4444")
  )

  with col_b:
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": f"Simulated Credit Score — {risk_tier}"},
            gauge={
                "axis": {"range": [300, 900]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [300, 650], "color": "rgba(239,68,68,0.2)"},
                    {"range": [650, 750], "color": "rgba(251,191,36,0.2)"},
                    {"range": [750, 900], "color": "rgba(34,197,94,0.2)"},
                ],
            },
        )
    )
    gauge.update_layout(template="plotly_dark", height=320)
    st.plotly_chart(gauge, use_container_width=True)
    st.caption(
        f"Calculated DTI: **{dti:.1f}%** | Savings Rate: **{savings_rate:.1f}%**"
    )

with tab3:
  st.subheader("Run Live SQL Against the SQLite Database")
  preset = st.selectbox(
      "Choose a query template",
      [
          "Monthly Summary (CTE + Window Avg)",
          "Category Breakdown",
          "Spending Anomalies (JOIN + Subquery)",
      ],
  )
  default_query = (
      monthly_sql
      if preset.startswith("Monthly")
      else (category_sql if preset.startswith("Category") else anomaly_sql)
  )
  user_query = st.text_area(
      "SQL Query", value=default_query.strip(), height=220
  )

  if st.button("Execute SQL"):
    try:
      res = pd.read_sql_query(user_query, conn)
      st.success(f"Returned {len(res)} rows.")
      st.dataframe(res, use_container_width=True)
    except Exception as e:
      st.error(f"SQL Error: {e}")

st.caption("Built for educational and data science portfolio purposes only.")
