from fredapi import Fred
import pandas as pd

fred = Fred(api_key="b9c7894990a548e6c17661914dc2d1d4")

SERIES = {
    "FEDFUNDS": "interest_rate",
    "BAA10Y": "credit_spread",
    "USREC": "recession_flag"
}

def main():
    macro = pd.DataFrame()

    for code, name in SERIES.items():
        print(f"Downloading {code}...")
        s = fred.get_series(code)
        macro[name] = s

    macro = macro.reset_index()
    macro.rename(columns={"index": "date"}, inplace=True)

    macro["date"] = pd.to_datetime(macro["date"])
    macro.to_csv("data/raw/macro_data.csv", index=False)

    print("Saved → data/raw/macro_data.csv")
    print("Final shape:", macro.shape)


if __name__ == "__main__":
    main()
