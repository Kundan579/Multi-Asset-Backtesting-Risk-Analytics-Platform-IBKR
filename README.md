# Multi-Asset Backtesting & Risk Analytics Platform (IBKR Data)

A Python platform that sources multi-year historical OHLCV and options data directly from **Interactive Brokers TWS API**, backtests trading strategies, and runs **Monte Carlo simulations** to estimate portfolio VaR and Expected Shortfall.

---

## Features

| Feature | Detail |
|---|---|
| **IBKR data sourcing** | Historical bars via `reqHistoricalData`; options chains via `reqSecDefOptParams` |
| **OI Trend strategy** | Open Interest divergence — trend continuation and reversal signals |
| **Volatility strategy** | Implied vs Realised volatility regime detection (HV20 vs HV30 MA) |
| **Full backtester** | Event-driven engine with slippage, commission, long/short support |
| **Monte Carlo VaR** | 10,000-path GBM simulation for single-asset and portfolio risk |
| **Expected Shortfall** | CVaR computed at 95% confidence level |
| **Charts** | Equity curve, drawdown, and MC distribution saved to `results/` |
| **Multi-asset** | Portfolio VaR using correlated returns from IBKR data |

---

## Setup

### 1. TWS / IB Gateway + Paper Account
Same as Project 1. Paper trading port: **7497**.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> Install `ibapi` from the TWS API package (see Project 1 README).

---

## Usage

```bash
# Backtest OI strategy on AAPL (pulls 5Y of IBKR data)
python main.py --symbols AAPL --strategy oi

# Volatility strategy on MSFT
python main.py --symbols MSFT --strategy vol

# Multi-asset portfolio VaR (AAPL + MSFT + TSLA, equal-weighted)
python main.py --symbols AAPL MSFT TSLA --strategy vol --portfolio

# Offline mode (use previously saved CSV data)
python main.py --symbols AAPL --strategy oi --offline
```

---

## Project Structure

```
project2_ibkr_backtest/
├── main.py                    # Entry point — orchestrates data, backtest, risk
├── requirements.txt
├── src/
│   ├── ibkr_data_fetcher.py   # IBKR TWS historical data + options chain fetcher
│   ├── backtester.py          # Event-driven backtest engine + signal helpers
│   └── risk_analytics.py      # Monte Carlo VaR / Expected Shortfall
├── data/
│   └── AAPL_daily.csv         # Cached IBKR price data (auto-created)
└── results/
    ├── AAPL_OI_equity.png     # Equity curve + drawdown chart
    ├── AAPL_MC_VaR.png        # Monte Carlo loss distribution
    └── AAPL_trades.csv        # Full trade log
```

---

## Strategy Logic

### OI Trend-Continuation
```
Rising OI + Rising Price  →  BUY  (trend confirmation)
Rising OI + Falling Price →  SELL (bearish divergence)
Falling OI                →  HOLD (trend weakening)
```

### IV vs RV Volatility
```
EMA(10) > EMA(30)  AND  HV20 < HV30_MA  AND  RSI < 60  →  BUY
HV20 > HV30_MA × 1.2  OR  RSI > 70                     →  SELL
```

---

## Risk Output Example

```
==================================================
  RISK REPORT — AAPL
==================================================
  Confidence Level   : 95%
  Horizon            : 10 days
  Simulations        : 10,000
  VaR (95%)          : 4.21%  ($4,210.00)
  Expected Shortfall : 5.84%  ($5,840.00)
  Worst Case         : 18.32%
  Best Case          : 12.45%
==================================================
```

---

## Backtest Output Example

```
==================================================
  OI Trend-Continuation — AAPL
==================================================
  Total Return       : 34.18%
  Annualised Return  : 6.12%
  Sharpe Ratio       : 0.8741
  Max Drawdown       : -12.45%
  Win Rate           : 54.32%
  Total Trades       : 87
==================================================
```

---

## Disclaimer
Educational and research use only. Not financial advice.
