import yfinance as yf
import pandas as pd
from datetime import datetime

TICKERS = [
    "AAPL", "AMZN", "TSLA", "META", "NFLX",
    "UBER", "SNAP", "ZM", "COIN", "SHOP",
    "WMT", "TGT", "COST", "DIS",
    "JNJ", "PFE", "MRNA",
    "GE", "BA", "F",
    "PLTR", "RIVN", "LCID"
]

START_YEAR = 2013
END_YEAR = datetime.now().year

def fetch_company_data(ticker):
    stock = yf.Ticker(ticker)

    income = stock.financials.T
    cashflow = stock.cashflow.T
    balance = stock.balance_sheet.T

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


all_data = []

for t in TICKERS:
    try:
        print(f"Downloading {t}...")
        company_df = fetch_company_data(t)
        all_data.append(company_df)
    except Exception as e:
        print(f"Failed for {t}: {e}")

final_df = pd.concat(all_data)
final_df.to_csv("data/raw/financials_raw.csv", index=False)

print("Saved data/raw/financials_raw.csv")
