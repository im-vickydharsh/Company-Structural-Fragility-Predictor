import yfinance as yf
import pandas as pd
from datetime import datetime

TICKERS = [
    "AAPL", "AMZN", "TSLA", "META", "NFLX",
    "UBER", "SNAP", "ZM", "COIN", "SHOP",
    "WMT", "TGT", "COST", "DIS",
    "JNJ", "PFE", "MRNA",
    "GE", "BA", "F",
    "PLTR", "RIVN", "LCID",
    "INTC", "AMD", "NVDA",
    "ORCL", "IBM", "CSCO",
    "ADBE", "CRM", "NOW",
    "PYPL", "SQ", "ABNB",
    "ROKU", "SPOT", "TWLO",
    "DOCU", "DDOG", "SNOW"
]

def fetch_quarterly_data(ticker):
    stock = yf.Ticker(ticker)

    income = stock.quarterly_financials.T
    cashflow = stock.quarterly_cashflow.T
    balance = stock.quarterly_balance_sheet.T

    if income.empty or cashflow.empty or balance.empty:
        raise ValueError("One or more financial statements are empty.")

    df = income.join(cashflow, how="outer").join(balance, how="outer")
    df["ticker"] = ticker
    df["date"] = df.index

    keep_cols = {
        "ticker": "ticker",
        "date": "date",
        "Total Revenue": "revenue",
        "Gross Profit": "gross_profit",
        "Operating Cash Flow": "op_cash_flow",
        "Capital Expenditure": "capex",
        "Total Debt": "debt"
    }

    df = df[list(keep_cols.keys())]
    df.rename(columns=keep_cols, inplace=True)

    df["gross_margin"] = df["gross_profit"] / df["revenue"]

    df = df.reset_index(drop=True)
    return df


def main():
    all_data = []

    for t in TICKERS:
        try:
            print(f"Downloading {t}...")
            company_df = fetch_quarterly_data(t)
            all_data.append(company_df)
            print(f"  → {len(company_df)} rows")
        except Exception as e:
            print(f"Failed for {t}: {e}")

    final_df = pd.concat(all_data)

    
    
    final_df = final_df.sort_values(["ticker", "date"])
    final_df.to_csv("data/raw/financials_quarterly.csv", index=False)

    print("\nSaved → data/raw/financials_quarterly.csv")
    print("Final shape:", final_df.shape)


if __name__ == "__main__":
    main()
