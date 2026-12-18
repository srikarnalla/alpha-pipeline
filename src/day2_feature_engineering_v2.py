#!/usr/bin/env python3
"""
Day 2: Feature Engineering for Alpha Pipeline (v2 - Panel/Long Format)
Transforms raw returns into predictive features in long format for ML.

Run from project root: python src/day2_feature_engineering_v2.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd

# Ensure we're in project root
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
elif os.path.basename(os.getcwd()) == "src":
    os.chdir("..")

PROJECT_ROOT = os.getcwd()
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

print(f"Working from: {PROJECT_ROOT}")


def load_data():
    """Load prices and returns from Day 1."""
    prices_path = os.path.join(DATA_DIR, "prices.parquet")
    returns_path = os.path.join(DATA_DIR, "returns.parquet")

    if not os.path.exists(prices_path) or not os.path.exists(returns_path):
        raise FileNotFoundError("Run Day 1 first! Missing prices.parquet or returns.parquet")

    prices_full = pd.read_parquet(prices_path)
    close = prices_full["Close"].unstack("Ticker")
    volume = prices_full["Volume"].unstack("Ticker")
    ret = pd.read_parquet(returns_path)

    print(f"Loaded: {close.shape[0]} days x {close.shape[1]} stocks")
    print(f"Date range: {close.index[0].date()} to {close.index[-1].date()}")
    print(f"NaN in returns: {ret.isna().sum().sum():,}")

    return close, volume, ret


def add_features_wide(ret, close, volume):
    """Add all features in wide format (date x stock), then stack to long."""

    features_wide = {}

    # === MOMENTUM ===
    for h in [5, 21, 63, 126]:
        log_ret = np.log1p(ret)
        mom = np.expm1(log_ret.rolling(h).sum())
        features_wide[f"mom_{h}"] = mom

    # === MEAN REVERSION ===
    # RSI
    delta = ret
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    features_wide["rsi_14"] = rsi

    # Z-score
    z_mean = ret.rolling(20).mean()
    z_std = ret.rolling(20).std()
    zscore = (ret - z_mean) / z_std.replace(0, np.nan)
    features_wide["zscore_20"] = zscore

    # Distance from recent high/low (63d ~ quarter)
    high_63 = close.rolling(63).max()
    low_63 = close.rolling(63).min()
    features_wide["dist_from_high_63"] = (close - high_63) / high_63
    features_wide["dist_from_low_63"] = (close - low_63) / low_63

    # === VOLATILITY ===
    for w in [21, 63]:
        vol = ret.rolling(w).std() * np.sqrt(252)
        features_wide[f"vol_{w}"] = vol

    # EWMA vol (no warmup issues)
    ewma_vol = ret.ewm(span=21).std() * np.sqrt(252)
    features_wide["vol_ewma_21"] = ewma_vol

    # === VOLUME ===
    dollar_vol = close * volume
    features_wide["dollar_vol"] = dollar_vol
    features_wide["avg_dvol_21"] = dollar_vol.rolling(21).mean()

    # OBV
    price_change = close.diff()
    obv = (volume * np.sign(price_change)).cumsum()
    features_wide["obv"] = obv

    # === CROSS-SECTIONAL RANKS ===
    # Rank momentum
    for h in [21, 126]:
        mom_key = f"mom_{h}"
        if mom_key in features_wide:
            rank = features_wide[mom_key].rank(axis=1, pct=True)
            features_wide[f"cs_rank_{mom_key}"] = rank

    # Rank volatility
    vol_rank = features_wide["vol_21"].rank(axis=1, pct=True)
    features_wide["cs_rank_vol_21"] = vol_rank

    # Rank dollar volume
    dvol_rank = dollar_vol.rank(axis=1, pct=True)
    features_wide["cs_rank_dvol"] = dvol_rank

    # Relative return vs market
    mkt_ret = ret.mean(axis=1)
    rel_ret = ret.rolling(21).sum().sub(mkt_ret.rolling(21).sum(), axis=0)
    features_wide["rel_ret_21"] = rel_ret

    print(f"Built {len(features_wide)} feature groups in wide format")

    # Stack to long format: each row = (date, stock)
    long_frames = []
    for feat_name, feat_df in features_wide.items():
        # Stack: columns become rows (pandas 2.x compatible)
        stacked = feat_df.stack(future_stack=True).rename(feat_name)
        long_frames.append(stacked)

    features_long = pd.concat(long_frames, axis=1)
    features_long.index.names = ["date", "ticker"]

    print(f"Long format shape: {features_long.shape}")
    return features_long


def create_targets_long(ret, horizons=[5, 10, 21]):
    """Create forward return targets in long format."""
    targets_long_list = []

    for h in horizons:
        fwd = ret.shift(-h).rolling(h).sum()
        stacked = fwd.stack(future_stack=True).rename(f"fwd_ret_{h}d")
        targets_long_list.append(stacked)

    targets_long = pd.concat(targets_long_list, axis=1)
    targets_long.index.names = ["date", "ticker"]
    return targets_long


def main():
    print("=" * 60)
    print("DAY 2: FEATURE ENGINEERING (Panel/Long Format)")
    print("=" * 60)

    # Load data
    close, volume, ret = load_data()

    print("\n[1/4] Building features in wide format...")
    features_long = add_features_wide(ret, close, volume)

    print("\n[2/4] Creating targets...")
    targets_long = create_targets_long(ret)

    print("\n[3/4] Aligning features and targets...")
    # Shift features by 1 (known at prediction time)
    features_aligned = features_long.groupby(level="ticker").shift(1)

    # Combine
    data = pd.concat([features_aligned, targets_long], axis=1)

    print(f"Combined shape: {data.shape}")
    print(f"NaN count: {data.isna().sum().sum():,}")

    # Drop rows where ALL targets are NaN (end of series)
    target_cols = [c for c in data.columns if c.startswith("fwd")]
    data = data.dropna(subset=target_cols, how="all")

    print(f"After dropping all-NaN targets: {data.shape}")

    # For each target horizon, drop rows where that target is NaN
    # This gives us the maximum data for each horizon
    feature_cols = [c for c in data.columns if not c.startswith("fwd")]

    # Forward fill features within each stock (handles warmup)
    print("\n[4/4] Forward-filling feature warmup periods...")
    data[feature_cols] = data.groupby(level="ticker")[feature_cols].ffill()

    # Drop any remaining rows with NaN in key features
    key_features = [c for c in feature_cols if any(c.startswith(p) for p in
                      ["mom_5", "mom_21", "rsi_", "vol_21", "cs_rank_", "rel_ret"])]
    data = data.dropna(subset=key_features + target_cols[:1])  # at least 1 target

    print(f"Final shape: {data.shape}")

    # Save
    features_path = os.path.join(DATA_DIR, "features_long.parquet")
    data.to_parquet(features_path)
    print(f"\nSaved to: {features_path}")

    # Metadata
    metadata = {
        "feature_columns": feature_cols,
        "target_columns": target_cols,
        "n_samples": int(len(data)),
        "date_range": [str(data.index.get_level_values("date")[0].date()),
                       str(data.index.get_level_values("date")[-1].date())],
        "n_stocks": int(data.index.get_level_values("ticker").nunique()),
        "format": "long_panel"
    }
    meta_path = os.path.join(DATA_DIR, "feature_metadata_long.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {meta_path}")

    # Quick correlation check
    print("\n" + "=" * 60)
    print("TOP FEATURES BY CORRELATION WITH 21D FORWARD RETURN")
    print("=" * 60)
    target_col = "fwd_ret_21d"
    if target_col in data.columns:
        valid = data[[target_col] + feature_cols].dropna()
        if len(valid) > 100:
            correlations = valid[feature_cols].corrwith(valid[target_col])
            top_corr = correlations.abs().sort_values(ascending=False).head(15)
            for feat in top_corr.index:
                print(f"  {feat:30s}  {correlations[feat]:.4f}")

    print("\n[SUCCESS] Day 2 complete! Ready for Day 3: Model Training")


if __name__ == "__main__":
    main()