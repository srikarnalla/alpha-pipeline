#!/usr/bin/env python3
"""
Day 2: Feature Engineering for Alpha Pipeline
Transforms raw returns into predictive features for ML modeling.

Run from project root: python src/day2_feature_engineering.py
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

    # Prices: wide format (dates x stocks)
    prices_full = pd.read_parquet(prices_path)
    close = prices_full["Close"].unstack("Ticker")
    volume = prices_full["Volume"].unstack("Ticker")

    # Returns: already cleaned wide format
    ret = pd.read_parquet(returns_path)

    print(f"Loaded: {close.shape[0]} days × {close.shape[1]} stocks")
    print(f"Date range: {close.index[0].date()} to {close.index[-1].date()}")

    return close, volume, ret


def add_momentum_features(ret, horizons=[5, 21, 63, 126]):
    """Rolling cumulative returns over multiple horizons.
    Using shorter horizons: 5d (week), 21d (month), 63d (quarter), 126d (half-year)
    """
    features_list = []

    for h in horizons:
        log_ret = np.log1p(ret)
        momentum = log_ret.rolling(h).sum()
        feat = np.expm1(momentum)
        feat.columns = [f"mom_{h}_{c}" for c in feat.columns]
        features_list.append(feat)

    return pd.concat(features_list, axis=1)


def add_mean_reversion_features(ret, close, rsi_window=14, z_window=20):
    """RSI, z-score, distance from recent high/low."""
    features_list = []

    # RSI
    delta = ret
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(rsi_window).mean()
    avg_loss = loss.rolling(rsi_window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi.columns = [f"rsi_{rsi_window}_{c}" for c in rsi.columns]
    features_list.append(rsi)

    # Z-score of returns
    rolling_mean = ret.rolling(z_window).mean()
    rolling_std = ret.rolling(z_window).std()
    z_score = (ret - rolling_mean) / rolling_std.replace(0, np.nan)
    z_score.columns = [f"zscore_{z_window}_{c}" for c in z_score.columns]
    features_list.append(z_score)

    # Distance from recent high/low (shorter window for more data)
    rolling_max = close.rolling(63).max()  # ~3 months
    rolling_min = close.rolling(63).min()
    dist_high = (close - rolling_max) / rolling_max
    dist_high.columns = [f"dist_from_63d_high_{c}" for c in dist_high.columns]
    features_list.append(dist_high)

    dist_low = (close - rolling_min) / rolling_min
    dist_low.columns = [f"dist_from_63d_low_{c}" for c in dist_low.columns]
    features_list.append(dist_low)

    return pd.concat(features_list, axis=1)


def add_volatility_features(ret, windows=[21, 63]):
    """Realized vol, vol-of-vol, EWMA vol."""
    features_list = []

    for w in windows:
        vol = ret.rolling(w).std() * np.sqrt(252)
        vol.columns = [f"vol_{w}_{c}" for c in vol.columns]
        features_list.append(vol)

        vol_of_vol = vol.rolling(w).std()
        vol_of_vol.columns = [f"vol_of_vol_{w}_{c}" for c in vol_of_vol.columns]
        features_list.append(vol_of_vol)

    # EWMA volatility (no warmup needed beyond first value)
    ewma_vol = ret.ewm(span=21).std() * np.sqrt(252)
    ewma_vol.columns = [f"vol_ewma_21_{c}" for c in ewma_vol.columns]
    features_list.append(ewma_vol)

    return pd.concat(features_list, axis=1)


def add_volume_features(close, volume, ret, windows=[21, 63]):
    """Dollar volume, OBV, volume momentum, VWAP return."""
    features_list = []

    # Dollar volume (liquidity)
    dollar_vol = close * volume
    dollar_vol.columns = [f"dollar_vol_{c}" for c in dollar_vol.columns]
    features_list.append(dollar_vol)

    for w in windows:
        avg_dvol = dollar_vol.rolling(w).mean()
        avg_dvol.columns = [f"avg_dvol_{w}_{c}" for c in avg_dvol.columns]
        features_list.append(avg_dvol)

        # Volume momentum
        vol_pct = volume.pct_change()
        vol_mom = vol_pct.rolling(w).apply(
            lambda x: np.prod(1 + x.dropna()) - 1 if len(x.dropna()) > 0 else np.nan
        )
        vol_mom.columns = [f"vol_mom_{w}_{c}" for c in vol_mom.columns]
        features_list.append(vol_mom)

    # On-Balance Volume
    price_change = close.diff()
    obv = (volume * np.sign(price_change)).cumsum()
    obv.columns = [f"obv_{c}" for c in obv.columns]
    features_list.append(obv)

    # Volume-weighted return
    vwap_ret = (ret * volume).rolling(21).sum() / volume.rolling(21).sum()
    vwap_ret.columns = [f"vwap_ret_21_{c}" for c in vwap_ret.columns]
    features_list.append(vwap_ret)

    return pd.concat(features_list, axis=1)


def add_cross_sectional_features(ret, close, volume, momentum_features):
    """Cross-sectional ranks vs peers."""
    features_list = []

    # Rank of momentum - need to extract the correct columns from momentum_features
    mom_21_cols = [c for c in momentum_features.columns if c.startswith("mom_21_")]
    mom_126_cols = [c for c in momentum_features.columns if c.startswith("mom_126_")]

    if mom_21_cols:
        cs_mom_21 = momentum_features[mom_21_cols].rank(axis=1, pct=True)
        cs_mom_21.columns = [f"cs_rank_mom_21_{c.replace('mom_21_', '')}" for c in cs_mom_21.columns]
        features_list.append(cs_mom_21)

    if mom_126_cols:
        cs_mom_126 = momentum_features[mom_126_cols].rank(axis=1, pct=True)
        cs_mom_126.columns = [f"cs_rank_mom_126_{c.replace('mom_126_', '')}" for c in cs_mom_126.columns]
        features_list.append(cs_mom_126)

    # Rank of volatility
    vol_21 = ret.rolling(21).std()
    cs_vol = vol_21.rank(axis=1, pct=True)
    cs_vol.columns = [f"cs_rank_vol_21_{c}" for c in cs_vol.columns]
    features_list.append(cs_vol)

    # Rank of dollar volume
    dollar_vol = close * volume
    cs_dvol = dollar_vol.rank(axis=1, pct=True)
    cs_dvol.columns = [f"cs_rank_dvol_{c}" for c in cs_dvol.columns]
    features_list.append(cs_dvol)

    # Relative to equal-weight market
    mkt_ret = ret.mean(axis=1)
    rel_ret = ret.rolling(21).sum().sub(mkt_ret.rolling(21).sum(), axis=0)
    rel_ret.columns = [f"rel_ret_21_{c}" for c in rel_ret.columns]
    features_list.append(rel_ret)

    return pd.concat(features_list, axis=1)


def create_targets(ret, horizons=[5, 10, 21]):
    """Forward returns as prediction targets."""
    targets_list = []

    for h in horizons:
        # Sum of next h days' returns
        fwd_ret = ret.shift(-h).rolling(h).sum()
        fwd_ret.columns = [f"fwd_ret_{h}d_{c}" for c in fwd_ret.columns]
        targets_list.append(fwd_ret)

    return pd.concat(targets_list, axis=1)


def main():
    print("=" * 60)
    print("DAY 2: FEATURE ENGINEERING")
    print("=" * 60)

    # Load data
    close, volume, ret = load_data()

    print("\n[1/7] Building momentum features...")
    mom_features = add_momentum_features(ret)
    print(f"  Created {mom_features.shape[1]} features")

    print("\n[2/7] Building mean reversion features...")
    mr_features = add_mean_reversion_features(ret, close)
    print(f"  Created {mr_features.shape[1]} features")

    print("\n[3/7] Building volatility features...")
    vol_features = add_volatility_features(ret)
    print(f"  Created {vol_features.shape[1]} features")

    print("\n[4/7] Building volume features...")
    volfeat_features = add_volume_features(close, volume, ret)
    print(f"  Created {volfeat_features.shape[1]} features")

    print("\n[5/7] Building cross-sectional features...")
    cs_features = add_cross_sectional_features(ret, close, volume, mom_features)
    print(f"  Created {cs_features.shape[1]} features")

    print("\n[6/7] Creating targets...")
    targets = create_targets(ret)
    print(f"  Created {targets.shape[1]} targets")

    print("\n[7/7] Aligning and saving...")

    # Combine all features (they already have prefixes from their functions)
    all_features = pd.concat([
        mom_features,
        mr_features,
        vol_features,
        volfeat_features,
        cs_features,
    ], axis=1)

    # CRITICAL: Shift features by 1 so they're known at prediction time
    # Features at day t use data up to close of day t-1
    features_aligned = all_features.shift(1)

    # Combine with targets
    data = pd.concat([features_aligned, targets], axis=1)

    # Drop NaN: only require targets and a few key features to be valid
    # (with 2800 features, requiring ALL to be valid loses too much data)
    target_cols = [c for c in data.columns if c.startswith("fwd")]
    key_feature_cols = [c for c in data.columns if any(c.startswith(p) for p in
                          ["mom_5_", "mom_21_", "rsi_", "vol_21_", "cs_rank_", "rel_ret_"])]

    required_cols = target_cols + key_feature_cols[:50]  # targets + first 50 key features
    data_clean = data.dropna(subset=required_cols)

    # Forward fill remaining feature NaNs (for features with longer warmup)
    feature_cols_all = [c for c in data_clean.columns if not c.startswith("fwd")]
    data_clean[feature_cols_all] = data_clean[feature_cols_all].ffill()

    # Final dropna on targets only
    data_clean = data_clean.dropna(subset=target_cols)

    print(f"\nFinal dataset: {data_clean.shape[0]} samples × {data_clean.shape[1]} columns")
    feature_cols = [c for c in data_clean.columns if not c.startswith("fwd")]
    target_cols = [c for c in data_clean.columns if c.startswith("fwd")]
    print(f"  Features: {len(feature_cols)}")
    print(f"  Targets: {len(target_cols)}")

    # Save
    features_path = os.path.join(DATA_DIR, "features.parquet")
    data_clean.to_parquet(features_path)
    print(f"\nSaved features to: {features_path}")

    # Save metadata
    metadata = {
        "feature_columns": feature_cols,
        "target_columns": target_cols,
        "n_samples": int(len(data_clean)),
        "date_range": [str(data_clean.index[0].date()), str(data_clean.index[-1].date())],
        "n_stocks": int(data_clean.shape[1] / len(target_cols))  # approximate
    }
    meta_path = os.path.join(DATA_DIR, "feature_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {meta_path}")

    # Quick correlation check
    print("\n" + "=" * 60)
    print("TOP FEATURES BY CORRELATION WITH 21D FORWARD RETURN")
    print("=" * 60)
    target_col = "fwd_ret_21d"
    if target_col in data_clean.columns:
        correlations = data_clean[feature_cols].corrwith(data_clean[target_col])
        top_corr = correlations.abs().sort_values(ascending=False).head(15)
        for feat in top_corr.index:
            print(f"  {feat:30s}  {correlations[feat]:.4f}")

    print("\n[SUCCESS] Day 2 complete! Ready for Day 3: Model Training")


if __name__ == "__main__":
    main()