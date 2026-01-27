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
