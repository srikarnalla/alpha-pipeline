# Alpha Pipeline

**A systematic equity alpha research pipeline for NIFTY 100 stocks**

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![pandas](https://img.shields.io/badge/pandas-2.2+-green.svg)](https://pandas.pydata.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-orange.svg)](https://lightgbm.readthedocs.io)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org)

---

## 📈 Project Overview

This project builds an end-to-end **quantitative alpha research pipeline** from raw market data to predictive signals. It demonstrates production-grade practices: bias-free feature engineering, walk-forward validation, and rigorous backtesting.

### Current Status
| Day | Status | Description |
|-----|--------|-------------|
| **Day 1** | ✅ Complete | Data ingestion, cleaning, return calculation |
| **Day 2** | ✅ Complete | Feature engineering (19 factors, 233K samples) |
| **Day 3** | 🔄 Planned | LightGBM training, walk-forward validation |
| **Day 4** | 🔄 Planned | Backtesting, portfolio construction, reporting |

---

## 🏗️ Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Yahoo      │     │  Feature    │     │  Model      │     │  Backtest   │
│  Finance    │ ──▶ │  Engineering│ ──▶ │  Training   │ ──▶ │  & Signals  │
│  (Day 1)    │     │  (Day 2)    │     │  (Day 3)    │     │  (Day 4)    │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │                   │
       ▼                   ▼                   ▼                   ▼
  prices.parquet      features_long.parquet  model.txt         signals.parquet
  returns.parquet     (233K × 22)            predictions.parquet
```

---

## 📊 Day 1: Data Ingestion & Cleaning

**Notebook**: `notebooks/01.ipynb`  
**Script**: `src/day1_data_ingestion.py`

### What it does
- Downloads **NIFTY 100** constituents from `data/nifty100.csv`
- Fetches daily OHLCV from **Yahoo Finance** (2016-present) via `yfinance`
- Handles **survivorship bias** (current constituents applied historically - documented limitation)
- Removes **corporate action artifacts**:
  - VEDL demerger (2026-04-30): -64.9% artificial drop → NaN
  - TMPV demerger (2025-10-14): -40.2% artificial drop → NaN
  - TRENT adjustment (2026-01-01): -33% suspected error → NaN
- Saves clean data:
  - `data/prices.parquet` — OHLCV panel (2707 days × 100 stocks)
  - `data/returns.parquet` — Daily returns, demerger-cleaned

### Key Learning
> **Survivorship bias is unavoidable** with current constituent lists. Production systems use point-in-time universes. This is documented in the data limitations.

---

## 🧮 Day 2: Feature Engineering

**Script**: `src/day2_feature_engineering_v2.py`  
**Output**: `data/features_long.parquet` (233,242 rows × 22 cols)

### Feature Categories (19 features)

| Category | Features | Financial Theory |
|----------|----------|------------------|
| **Momentum** | `mom_5`, `mom_21`, `mom_63`, `mom_126` | Jegadeesh & Titman (1993) - 1W to 6M trends |
| **Mean Reversion** | `rsi_14`, `zscore_20`, `dist_from_high_63`, `dist_from_low_63` | Wilder RSI, Bollinger-style bands, 3M range position |
| **Volatility** | `vol_21`, `vol_63`, `vol_ewma_21` | Mandelbrot clustering, GARCH-style EWMA, risk regimes |
| **Volume** | `dollar_vol`, `avg_dvol_21`, `obv` | Institutional footprint, liquidity, OBV accumulation |
| **Cross-Sectional** | `cs_rank_mom_21`, `cs_rank_mom_126`, `cs_rank_vol_21`, `cs_rank_dvol`, `rel_ret_21` | Relative strength vs universe, percentile ranks |

### Targets (3 horizons)
- `fwd_ret_5d` — 1-week forward return
- `fwd_ret_10d` — 2-week forward return
- `fwd_ret_21d` — **Primary**: 1-month forward return

### Technical Rigor
| Practice | Implementation |
|----------|----------------|
| **No lookahead bias** | `features.shift(1)` — day t features use data through day t-1 |
| **Panel format** | Long format: each row = (date, ticker) — ML-native, handles variable IPO dates |
| **Warmup handling** | `groupby(ticker).ffill()` — per-stock forward-fill for rolling windows |
| **Robust scaling** | Cross-sectional percentiles (`rank(pct=True)`) — outlier-resistant, sector-neutral |

### Exploratory Findings
| Feature | Corr with 21d Return | Interpretation |
|---------|---------------------|----------------|
| `vol_63` | **+0.103** | Low vol anomaly — higher 3M vol → higher forward returns |
| `dist_from_low_63` | +0.073 | Mean reversion — near 3M lows outperform |
| `dist_from_high_63` | -0.065 | Near 3M highs underperform |
| `vol_ewma_21` | +0.085 | Current vol regime predictive |
| `cs_rank_mom_126` | +0.023 | 6M relative momentum works |

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install pandas numpy yfinance lightgbm scikit-learn matplotlib pyarrow
```

### Run Pipeline
```bash
# Day 1: Download data (run once)
cd notebooks && jupyter notebook 01.ipynb

# Day 2: Feature engineering
python src/day2_feature_engineering_v2.py

# Day 3: Model training (coming soon)
python src/day3_model_training.py
```

### Inspect Data
```python
import pandas as pd

# Features
df = pd.read_parquet("data/features_long.parquet")
print(df.shape)  # (233242, 22)
print(df.columns.tolist())

# Metadata
import json
with open("data/feature_metadata_long.json") as f:
    print(json.load(f))
```

---

## 📁 Project Structure

```
alpha-pipeline/
├── data/
│   ├── nifty100.csv              # Constituent list
│   ├── prices.parquet            # OHLCV (Day 1 output)
│   ├── returns.parquet           # Clean returns (Day 1 output)
│   ├── features_long.parquet     # Features + targets (Day 2 output)
│   └── feature_metadata_long.json
├── notebooks/
│   └── 01.ipynb                  # Day 1: Data ingestion (interactive)
├── src/
│   ├── day1_data_ingestion.py    # Day 1: Script version
│   └── day2_feature_engineering_v2.py  # Day 2: Feature engineering
├── DAY2_SUMMARY.md               # Detailed Day 2 documentation
└── README.md                     # This file
```

---

## 🎯 Key Design Decisions (for interviews)

| Decision | Rationale |
|----------|-----------|
| **Long/panel format** | ML libraries expect `(n_samples, n_features)`; handles 99 stocks with different IPO dates |
| **Shift(1) for features** | Prevents lookahead bias — at prediction time, today's close is unknown |
| **Cross-sectional ranks** | Alpha is relative; percentiles are robust to outliers and regime changes |
| **Multiple momentum horizons** | Captures different regime frequencies (1W to 6M) |
| **Volatility as feature** | Low vol anomaly is one of the most robust equity factors |
| **Forward-fill warmup** | Each stock has different history length; groupby respects this |

---

## 📚 References & Theory

- **Momentum**: Jegadeesh & Titman (1993) *Returns to Buying Winners and Selling Losers*
- **Low Vol Anomaly**: Baker, Bradley, Wurgler (2011) *Benchmarks as Limits to Arbitrage*
- **RSI**: Wilder (1978) *New Concepts in Technical Trading Systems*
- **Cross-Sectional Rank**: Standard quant practice (e.g., AQR, WorldQuant)
- **Walk-Forward Validation**: López de Prado (2018) *Advances in Financial Machine Learning*

---

## 🔮 Roadmap

### Day 3: Model Training
- [ ] Walk-forward validation (expanding window: train→validate→test)
- [ ] LightGBM with `objective='regression'`, early stopping
- [ ] Feature importance (gain, cover, SHAP)
- [ ] Information Coefficient (IC) time series

### Day 4: Backtesting & Signals
- [ ] Quintile portfolio: Long top 20%, short bottom 20%
- [ ] Metrics: Sharpe, Sortino, Max Drawdown, Turnover, IC
- [ ] Transaction cost modeling (slippage, commission)
- [ ] Daily signal generation script

### Future Enhancements
- [ ] Sector-neutralization
- [ ] Alternative data (fundamentals, sentiment)
- [ ] Online learning / model retraining
- [ ] Risk model integration (barra-style)

---

## 📝 License

MIT License — feel free to use for learning and research.

---

## 🤝 Contributing

This is a personal learning project. Issues and suggestions welcome!

---

*Built with Python, pandas, LightGBM, and financial theory. For educational purposes — not investment advice.*