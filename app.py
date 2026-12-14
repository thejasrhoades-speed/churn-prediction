import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Churn Retention Targeting", layout="wide")


@st.cache_data
def load():
    return pd.read_csv("scored_customers.csv"), pd.read_csv("shap_importance.csv")


df, imp = load()

st.title("Customer Churn: Retention Targeting")
st.caption("Online Retail II | churn = no purchase in the 90 days after the cutoff | scores are for held-out test customers")

# ---- sidebar assumptions ----
st.sidebar.header("Assumptions")
pct = st.sidebar.slider("Customers to target (%)", 5, 50, 20, 5)
success = st.sidebar.slider("Win-back rate of an offer (%)", 5, 50, 20, 5) / 100
cost = st.sidebar.slider("Cost per contact (GBP)", 0.0, 10.0, 2.0, 0.5)
rank_by = st.sidebar.radio("Rank customers by", ["Risk x value", "Risk only"])
col = "exp_loss" if rank_by == "Risk x value" else "p"

total_churn_value = (df["churn"] * df["q_value"]).sum()


def net_gain(col_name, share):
    n = int(len(df) * share)
    s = df.sort_values(col_name, ascending=False).iloc[:n]
    return (s["churn"] * s["q_value"]).sum() * success - n * cost


def random_gain(share):
    n = int(len(df) * share)
    return total_churn_value * share * success - n * cost


n_target = int(len(df) * pct / 100)
model_gain, rand_gain = net_gain(col, pct / 100), random_gain(pct / 100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers targeted", f"{n_target:,}")
c2.metric("Net gain (model)", f"£{model_gain:,.0f}")
c3.metric("Net gain (random)", f"£{rand_gain:,.0f}")
c4.metric("Model vs random", f"{model_gain / rand_gain:.1f}x" if rand_gain > 0 else "n/a")

# ---- gain curve ----
shares = np.arange(0.05, 0.55, 0.05)
curve = pd.DataFrame({
    "Target %": (shares * 100).astype(int),
    "Risk x value": [net_gain("exp_loss", s) for s in shares],
    "Risk only": [net_gain("p", s) for s in shares],
    "Random": [random_gain(s) for s in shares],
}).set_index("Target %")

left, right = st.columns(2)
with left:
    st.subheader("Net gain by targeting strategy (GBP)")
    st.line_chart(curve)
with right:
    st.subheader("What drives churn (mean |SHAP|)")
    st.bar_chart(imp.set_index("feature")["mean_abs_shap"])

# ---- customer list ----
st.subheader(f"Top {n_target} customers to contact ({rank_by.lower()})")
top = df.sort_values(col, ascending=False).head(n_target).copy()
top["churn risk"] = (top["p"] * 100).round(1)
top["quarterly value (GBP)"] = top["q_value"].round(0)
show = top[["Customer ID", "churn risk", "quarterly value (GBP)", "recency", "frequency", "monetary"]]
st.dataframe(show, use_container_width=True, hide_index=True)
st.download_button("Download list (CSV)", show.to_csv(index=False), "target_customers.csv", "text/csv")

st.caption(
    "Gains are simulated: a saved customer is worth their average quarterly spend, "
    "and win-back rate and contact cost are assumptions set in the sidebar. "
    "Test set only, so treat figures as estimates."
)
