import numpy as np
import pandas as pd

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
