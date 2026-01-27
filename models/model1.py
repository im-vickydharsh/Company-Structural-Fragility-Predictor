import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler

#from utils.data_loader import load_financial_data
#from features.feature_engg import compute_features
#from features.proxy_label import compute_proxy_fragility

def load_financial_data(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["ticker", "date"])

    core_cols = [
        "revenue", "gross_margin", "op_cash_flow",
        "capex", "debt", "equity_raised",
        "interest_rate", "sector_funding_index"
    ]

    df = df.dropna(subset=core_cols)

    return df


def rolling_slope(series):
    x = np.arange(len(series))
    if len(series) < 2:
        return 0.0
    return np.polyfit(x, series, 1)[0]

def compute_features(df, window=4):
    rows = []

    for ticker, group in df.groupby("ticker"):
        group = group.sort_values("date").reset_index(drop=True)

        for i in range(window - 1, len(group)):
            w = group.iloc[i - window + 1:i + 1]

            revenue_growth = rolling_slope(w["revenue"])
            margin_trend = rolling_slope(w["gross_margin"])
            ocf_trend = rolling_slope(w["op_cash_flow"])

            fcf = w["op_cash_flow"] - w["capex"]
            fcf_volatility = fcf.std()

            revenue_margin_divergence = revenue_growth - margin_trend

            external_capital_ratio = (
                w["equity_raised"].sum() / (w["revenue"].sum() + 1e-6)
            )

            burn_rate = -w["op_cash_flow"]
            burn_acceleration = rolling_slope(burn_rate)

            funding_idx = w[w["equity_raised"] > 0].index
            time_since_last_funding = (
                w.index[-1] - funding_idx[-1]
                if len(funding_idx) > 0 else window
            )

            debt_growth = rolling_slope(w["debt"])

            interest_rate_change = rolling_slope(w["interest_rate"])
            sector_funding_change = rolling_slope(w["sector_funding_index"])

            rows.append({
                "ticker": ticker,
                "date": group.loc[i, "date"],

                "revenue_growth": revenue_growth,
                "margin_trend": margin_trend,
                "ocf_trend": ocf_trend,
                "fcf_volatility": fcf_volatility,
                "revenue_margin_divergence": revenue_margin_divergence,

                "external_capital_ratio": external_capital_ratio,
                "burn_acceleration": burn_acceleration,
                "time_since_last_funding": time_since_last_funding,
                "debt_growth": debt_growth,

                "interest_rate_change": interest_rate_change,
                "sector_funding_change": sector_funding_change
            })

    return pd.DataFrame(rows)

from sklearn.preprocessing import MinMaxScaler

def compute_proxy_fragility(df):
    proxy = (
        0.40 * df["burn_acceleration"] +
        0.30 * df["external_capital_ratio"] -
        0.20 * df["ocf_trend"] -
        0.10 * df["margin_trend"]
    )

    scaler = MinMaxScaler()
    proxy_scaled = scaler.fit_transform(proxy.values.reshape(-1, 1)).flatten()

    df["proxy_fragility"] = proxy_scaled
    return df

DATA_PATH = "financials.csv"

def train_xgboost():
    df = load_financial_data(DATA_PATH)

    features = compute_features(df)
    features = compute_proxy_fragility(features)

    X = features.drop(columns=["ticker", "date", "proxy_fragility"])
    y = features["proxy_fragility"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42
    )

    model.fit(X_scaled, y)

    joblib.dump(model, "xgb_fragility.pkl")
    joblib.dump(scaler, "xgb_scaler.pkl")

    features["fragility_xgb"] = model.predict(X_scaled)
    features.to_csv("fragility_xgb.csv", index=False)

    print("\nXGBoost training complete.")
    print(features[["ticker", "date", "fragility_xgb"]].head())

if __name__ == "__main__":
    train_xgboost()
