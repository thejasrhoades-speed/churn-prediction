# Customer Churn Prediction & Retention Targeting

Predicts which retail customers will not return in the next 90 days, explains why, and estimates the value of targeting them with retention offers.

**Data:** Online Retail II (UCI / Kaggle), ~5.3K customers with purchase history.

## Approach
1. **Churn definition:** a customer active before a cutoff date who makes no purchase in the following 90 days (churn rate 56.6%).
2. **No leakage:** all features (recency, frequency, monetary, tenure, product variety, last-90-day activity) use data before the cutoff only.
3. **Models:** logistic regression baseline vs XGBoost (stratified 80/20 split).
4. **Explainability:** SHAP for global churn drivers.
5. **Business simulation:** compare targeting by risk, by risk x value (churn probability x quarterly customer value), and at random.

## Results (held-out test set)
| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression | 0.793 | 0.813 |
| XGBoost | 0.796 | 0.812 |

XGBoost matched the baseline, so the simpler model is a valid choice.

Targeting the top 20% of test customers (simulated net gain):
| Strategy | Net gain |
|---|---|
| Risk x value | £23,199 |
| Random | £6,985 |
| Risk only | £3,109 |

##**Live demo:**
https://churn-prediction-pqqbyzzwbp3d4cvkyfhktu.streamlit.app

**Key finding:** ranking by churn risk alone performed worse than random, because the customers most likely to churn are low-value. Weighting by customer value fixed it.

## Assumptions and limitations
## Assumptions and limitations
- Win-back rate (20%) and cost per contact (£2) are assumptions, adjustable in the dashboard.
- A saved customer is valued at their average quarterly spend.
- Retail spend is highly skewed: the top 20 customers (about 2% of the test set) hold about 30% of total quarterly value. Excluding them, risk x value targeting still beats random (£11.5K vs £4.3K net gain at 20% targeting).
- Test set is ~1,000 customers; results are estimates, not guarantees.
- Single time cutoff; a rolling-window backtest would be a stronger validation.
## Files
- `churn_online_retail_ii.ipynb`: full analysis (cleaning, features, models, SHAP, ROI simulation)
- `app.py`: Streamlit dashboard
- `scored_customers.csv`, `shap_importance.csv`: outputs of the notebook that the dashboard reads
- `requirements.txt`: dashboard dependencies

## Reproduce
1. Download the Online Retail II dataset (UCI Machine Learning Repository / Kaggle).
2. Open the notebook in Google Colab, upload the CSV when prompted, and run all cells.
3. The last cells export the two CSVs used by the dashboard.

## Run the dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
Needs `scored_customers.csv` and `shap_importance.csv` (exported from the notebook) in the same folder.


