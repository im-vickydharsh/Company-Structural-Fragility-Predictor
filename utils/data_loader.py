import pandas as pd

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
