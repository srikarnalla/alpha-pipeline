# Day 2 Complete: Feature Engineering

## What We Built

### Data Structure: Long/Panel Format
- **233,242 rows** × **22 columns** (19 features + 3 targets)
- **Date range**: 2016-07-08 to 2026-12-10 (~10 years)
- **99 stocks** (1 had no data)
- **~2,575 samples per stock** on average

### Features (19)

| Category | Features | Description |
|----------|----------|-------------|
| **Momentum** | `mom_5`, `mom_21`, `mom_63`, `mom_126` | 1W, 1M, 3M, 6M cumulative returns |
| **Mean Reversion** | `rsi_14`, `zscore_20` | RSI(14), z-score of daily returns |
| | `dist_from_high_63`, `dist_from_low_63` | Position in 3M range |
| **Volatility** | `vol_21`, `vol_63` | Realized vol (annualized) |
| | `vol_ewma_21` | EWMA vol (reacts faster) |
| **Volume** | `dollar_vol`, `avg_dvol_21` | Dollar volume, 1M avg |
| | `obv` | On-Balance Volume |
| **Cross-Sectional** | `cs_rank_mom_21`, `cs_rank_mom_126` | Momentum rank vs peers |
| | `cs_rank_vol_21` | Volatility rank vs peers |
| | `cs_rank_dvol` | Dollar volume rank vs peers |
| | `rel_ret_21` | Return vs equal-weight market |

### Targets (3)
- `fwd_ret_5d` - 5-day forward return (mean=0.46%, std=4.9%)
- `fwd_ret_10d` - 10-day forward return (mean=0.93%, std=7.0%)
- `fwd_ret_21d` - 21-day forward return (mean=1.94%, std=10.3%)

### Key Technical Decisions

1. **Long format (panel data)**: Each row = (date, ticker) - standard for ML on financial panels
2. **No lookahead bias**: Features shifted by 1 day (`shift(1)`) so they use only data available at prediction time
3. **Forward-fill warmup**: Used `groupby(ticker).ffill()` to handle rolling window warmup periods
4. **Cross-sectional ranks**: More robust than raw values - normalize across stocks each day

### Top Correlations with 21-Day Forward Return
| Feature | Correlation |
|---------|-------------|
| `vol_63` | +0.103 |
| `vol_ewma_21` | +0.085 |
| `vol_21` | +0.078 |
| `dist_from_low_63` | +0.073 |
| `dist_from_high_63` | -0.065 |

*Interpretation*: Higher volatility → higher future returns (risk premium). Stocks near 3M lows outperform.

## Files Created
- `data/features_long.parquet` - Main training dataset
- `data/feature_metadata_long.json` - Metadata (columns, date range, etc.)

## Ready for Day 3: Model Training