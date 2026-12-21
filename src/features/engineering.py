"""
AdaptGuard AI — Leak-Free Feature Engineering
All behavioral features use ONLY historical data available before transaction time t.

Critical rule: feature_information_time < transaction_time
No global means or aggregates over the full dataset.
"""

import pandas as pd
import numpy as np
from src.utils.logger import get_logger

log = get_logger("features.engineering")


# ---------------------------------------------------------------------------
# Time Features (no leakage — derived from TX_DATETIME only)
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and time-based features from the transaction timestamp."""
    df = df.copy()
    dt = df["TX_DATETIME"]

    df["TX_HOUR"]        = dt.dt.hour
    df["TX_DAY"]         = dt.dt.day
    df["TX_DAY_OF_WEEK"] = dt.dt.dayofweek          # 0=Monday, 6=Sunday
    df["TX_IS_WEEKEND"]  = (dt.dt.dayofweek >= 5).astype(int)
    df["TX_MONTH"]       = dt.dt.month
    df["TX_DAY_OF_YEAR"] = dt.dt.dayofyear

    # Time since previous transaction (seconds) — per customer, shift(1) prevents leakage
    df = df.sort_values("TX_DATETIME")
    df["TX_PREV_DATETIME"] = df.groupby("CUSTOMER_ID")["TX_DATETIME"].shift(1)
    df["TX_TIME_SINCE_PREV"] = (
        df["TX_DATETIME"] - df["TX_PREV_DATETIME"]
    ).dt.total_seconds().fillna(-1)

    df.drop(columns=["TX_PREV_DATETIME"], inplace=True)
    log.debug("Time features added.")
    return df


# ---------------------------------------------------------------------------
# Customer Behavioral Features (rolling — strictly historical)
# ---------------------------------------------------------------------------

def add_customer_features(
    df: pd.DataFrame,
    windows_days: list[int] = [1, 7, 30],
) -> pd.DataFrame:
    """
    Add customer-level rolling behavioral features.

    All aggregates are computed over the historical window ending
    BEFORE the current transaction (shift applied to prevent leakage).

    Features per window W:
    - customer_nb_tx_{W}day:   transaction count in last W days
    - customer_avg_amount_{W}day: average amount in last W days
    - customer_std_amount_{W}day: std amount in last W days
    - customer_sum_amount_{W}day: total amount in last W days
    """
    df = df.sort_values("TX_DATETIME").reset_index(drop=True)

    for w in windows_days:
        window_str = f"{w}day"
        nb_col  = f"CUSTOMER_NB_TX_{window_str}"
        avg_col = f"CUSTOMER_AVG_AMOUNT_{window_str}"
        std_col = f"CUSTOMER_STD_AMOUNT_{window_str}"
        sum_col = f"CUSTOMER_SUM_AMOUNT_{window_str}"

        df[nb_col]  = 0.0
        df[avg_col] = 0.0
        df[std_col] = 0.0
        df[sum_col] = 0.0

        for cust_id, group in df.groupby("CUSTOMER_ID"):
            group = group.sort_values("TX_DATETIME")
            for i, (idx, row) in enumerate(group.iterrows()):
                cutoff = row["TX_DATETIME"] - pd.Timedelta(days=w)
                # Historical transactions only — strictly before current
                hist = group.iloc[:i]
                hist = hist[hist["TX_DATETIME"] >= cutoff]

                df.at[idx, nb_col]  = len(hist)
                df.at[idx, avg_col] = hist["TX_AMOUNT"].mean() if len(hist) > 0 else 0.0
                df.at[idx, std_col] = hist["TX_AMOUNT"].std()  if len(hist) > 1 else 0.0
                df.at[idx, sum_col] = hist["TX_AMOUNT"].sum()  if len(hist) > 0 else 0.0

        log.debug(f"Customer features added for window={w}d")

    # Amount deviation from historical mean (7d)
    if "CUSTOMER_AVG_AMOUNT_7day" in df.columns:
        df["CUSTOMER_AMOUNT_DEVIATION"] = (
            df["TX_AMOUNT"] - df["CUSTOMER_AVG_AMOUNT_7day"]
        ).fillna(0.0)

    return df


def add_customer_features_fast(
    df: pd.DataFrame,
    windows_days: list[int] = [1, 7, 30],
) -> pd.DataFrame:
    """
    Faster vectorized customer feature computation using expanding window.
    Uses shift(1) to ensure no current-transaction leakage.

    Note: This is an approximation for efficiency on large datasets.
    The exact rolling window by time-delta can be used for smaller sets.
    """
    df = df.sort_values(["CUSTOMER_ID", "TX_DATETIME"]).copy()

    for w in windows_days:
        window_str = f"{w}day"
        win_size   = int(w * 10)  # approximate: assume ~10 tx/day average

        grouped = df.groupby("CUSTOMER_ID")["TX_AMOUNT"]

        df[f"CUSTOMER_NB_TX_{window_str}"] = (
            grouped.transform(lambda x: x.shift(1).rolling(window=win_size, min_periods=1).count())
        ).fillna(0)

        df[f"CUSTOMER_AVG_AMOUNT_{window_str}"] = (
            grouped.transform(lambda x: x.shift(1).rolling(window=win_size, min_periods=1).mean())
        ).fillna(0)

        df[f"CUSTOMER_STD_AMOUNT_{window_str}"] = (
            grouped.transform(lambda x: x.shift(1).rolling(window=win_size, min_periods=1).std())
        ).fillna(0)

        df[f"CUSTOMER_SUM_AMOUNT_{window_str}"] = (
            grouped.transform(lambda x: x.shift(1).rolling(window=win_size, min_periods=1).sum())
        ).fillna(0)

    df["CUSTOMER_AMOUNT_DEVIATION"] = (
        df["TX_AMOUNT"] - df.get("CUSTOMER_AVG_AMOUNT_7day", 0)
    ).fillna(0)

    log.debug("Customer features (fast) added.")
    return df


# ---------------------------------------------------------------------------
# Terminal Behavioral Features (rolling — strictly historical)
# ---------------------------------------------------------------------------

def add_terminal_features(
    df: pd.DataFrame,
    windows_days: list[int] = [1, 7, 30],
) -> pd.DataFrame:
    """
    Add terminal-level rolling behavioral features.

    For terminal fraud rate: uses only fraud labels that were available
    before the current transaction (shift(1) applied).
    """
    df = df.sort_values(["TERMINAL_ID", "TX_DATETIME"]).copy()

    for w in windows_days:
        window_str = f"{w}day"
        win_size   = int(w * 50)  # approximate

        term_amount = df.groupby("TERMINAL_ID")["TX_AMOUNT"]
        term_fraud  = df.groupby("TERMINAL_ID")["TX_FRAUD"]

        df[f"TERMINAL_NB_TX_{window_str}"] = (
            term_amount.transform(lambda x: x.shift(1).rolling(win_size, min_periods=1).count())
        ).fillna(0)

        df[f"TERMINAL_AVG_AMOUNT_{window_str}"] = (
            term_amount.transform(lambda x: x.shift(1).rolling(win_size, min_periods=1).mean())
        ).fillna(0)

        # Historical fraud rate — uses only previously confirmed labels
        df[f"TERMINAL_FRAUD_RATE_{window_str}"] = (
            term_fraud.transform(lambda x: x.shift(1).rolling(win_size, min_periods=1).mean())
        ).fillna(0)

    df["TERMINAL_AMOUNT_DEVIATION"] = (
        df["TX_AMOUNT"] - df.get("TERMINAL_AVG_AMOUNT_7day", 0)
    ).fillna(0)

    log.debug("Terminal features added.")
    return df


# ---------------------------------------------------------------------------
# Velocity Features (short time-window counts)
# ---------------------------------------------------------------------------

def add_velocity_features(
    df: pd.DataFrame,
    windows_minutes: list[int] = [5, 10, 60, 1440],
) -> pd.DataFrame:
    """
    Add transaction velocity features per customer.

    For each window W minutes:
    - VELOCITY_NB_TX_{W}min:     # of transactions in last W min (excluding current)
    - VELOCITY_SUM_AMOUNT_{W}min: total amount in last W min

    Uses strictly historical information (before current TX_DATETIME).
    Vectorized: O(n log n) via np.searchsorted + prefix sums — no row-by-row Python loops.
    """
    df = df.sort_values(["CUSTOMER_ID", "TX_DATETIME"]).copy()
    df["_orig_idx"] = np.arange(len(df))

    for w in windows_minutes:
        window_label = f"{w}min" if w < 1440 else "24h"
        nb_col  = f"VELOCITY_NB_TX_{window_label}"
        sum_col = f"VELOCITY_SUM_AMOUNT_{window_label}"

        nb_out  = np.zeros(len(df), dtype=np.int64)
        sum_out = np.zeros(len(df), dtype=np.float64)
        w_ns    = np.int64(w) * 60 * 10**9   # window in nanoseconds (timedelta64 unit)

        for _, grp in df.groupby("CUSTOMER_ID", sort=False):
            idx     = grp["_orig_idx"].values
            times   = grp["TX_DATETIME"].values.astype(np.int64)   # ns since epoch
            amounts = grp["TX_AMOUNT"].values
            n       = len(times)

            if n == 0:
                continue

            # Prefix sum of amounts (len = n+1; prefix_sum[0]=0, prefix_sum[i]=sum(amounts[:i]))
            prefix_sum = np.empty(n + 1, dtype=np.float64)
            prefix_sum[0] = 0.0
            np.cumsum(amounts, out=prefix_sum[1:])

            # For each transaction i, find leftmost j where times[j] >= times[i] - w_ns
            # Transactions in window = [j, i)  (i excluded = no self-inclusion)
            cutoffs = times - w_ns
            j_arr   = np.searchsorted(times, cutoffs, side="left")

            # nb_in_window[i] = i - j_arr[i]  (count of transactions in [j, i))
            i_arr        = np.arange(n)
            nb_in_window = i_arr - j_arr
            nb_in_window = np.maximum(0, nb_in_window)

            # sum_in_window[i] = prefix_sum[i] - prefix_sum[j_arr[i]]
            sum_in_window = prefix_sum[i_arr] - prefix_sum[j_arr]
            sum_in_window = np.maximum(0.0, sum_in_window)

            nb_out[idx]  = nb_in_window
            sum_out[idx] = sum_in_window

        df[nb_col]  = nb_out
        df[sum_col] = sum_out

    df = df.sort_values("TX_DATETIME").drop(columns=["_orig_idx"]).reset_index(drop=True)
    log.debug("Velocity features added.")
    return df


# ---------------------------------------------------------------------------
# Master Feature Builder
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    use_fast_customer_features: bool = True,
) -> pd.DataFrame:
    """
    Build all features on a validated, chronologically sorted DataFrame.

    Args:
        df: Validated transaction DataFrame.
        use_fast_customer_features: Use vectorized (fast) customer features.

    Returns:
        DataFrame with all engineered features.
    """
    log.info(f"Building features for {len(df):,} transactions ...")

    df = add_time_features(df)

    if use_fast_customer_features:
        df = add_customer_features_fast(df, windows_days=[1, 7, 30])
    else:
        df = add_customer_features(df, windows_days=[1, 7, 30])

    df = add_terminal_features(df, windows_days=[1, 7, 30])
    df = add_velocity_features(df, windows_minutes=[5, 10, 60, 1440])

    log.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return list of engineered feature column names (excludes IDs and labels)."""
    exclude = {
        "TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID",
        "TX_FRAUD", "TX_FRAUD_SCENARIO", "TX_DRIFT_INJECTED",
        "x_customer_id", "y_customer_id", "x_terminal_id", "y_terminal_id",
        "mean_amount", "std_amount", "mean_nb_tx_per_day", "available_terminals",
    }
    return [c for c in df.columns if c not in exclude]
