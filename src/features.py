"""
Shared feature engineering for anomaly scoring. Used identically at training time and at
inference time inside the Lambda handler, so training/serving skew can't creep in.
"""
import pandas as pd


FEATURE_COLUMNS = ["latency_ms", "rolling_mean", "rolling_std", "z_score", "pct_change"]


def build_features(df: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """Adds rolling-window statistics and a z-score per service.

    `window=12` at a 5-minute cadence is a 1-hour trailing window -- long enough to smooth
    normal jitter, short enough to react to a genuine regime change.
    """
    df = df.sort_values(["service_id", "timestamp"]).copy()

    grouped = df.groupby("service_id")["latency_ms"]
    df["rolling_mean"] = grouped.transform(lambda s: s.rolling(window, min_periods=3).mean())
    df["rolling_std"] = grouped.transform(lambda s: s.rolling(window, min_periods=3).std())
    df["rolling_std"] = df["rolling_std"].replace(0, 1e-6)

    df["z_score"] = (df["latency_ms"] - df["rolling_mean"]) / df["rolling_std"]
    df["pct_change"] = grouped.transform(lambda s: s.pct_change())

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(0)
    return df
