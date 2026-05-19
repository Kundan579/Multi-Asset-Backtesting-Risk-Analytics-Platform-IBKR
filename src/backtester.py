"""
backtester.py
Event-driven backtesting engine.
Supports: OI-based futures strategy, volatility (IV vs RV) strategy.
Computes full performance report: returns, drawdown, Sharpe, win rate.
"""

import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    total_return_pct: float
    annualised_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    total_trades: int
    equity_curve: pd.Series
    trade_log: pd.DataFrame

    def summary(self) -> str:
        return (
            f"\n{'='*50}\n"
            f"  {self.strategy_name} — {self.symbol}\n"
            f"{'='*50}\n"
            f"  Annualised Return  : {self.annualised_return_pct:.2f}%\n"
            f"  Sharpe Ratio       : {self.sharpe_ratio:.4f}\n"
            f"  Max Drawdown       : {self.max_drawdown_pct:.2f}%\n"
            f"  Win Rate           : {self.win_rate_pct:.2f}%\n"
            f"  Total Trades       : {self.total_trades}\n"
            f"{'='*50}\n"
        )


# ──────────────────────────────────────────────────────────────────────
# Signal helpers
# ──────────────────────────────────────────────────────────────────────

def compute_sma(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w).mean()

def compute_ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def compute_rsi(s: pd.Series, period: int = 14) -> pd.Series:
    d = s.diff()
    gain = d.clip(lower=0).rolling(period).mean()
    loss = (-d.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_historical_volatility(s: pd.Series, window: int = 20) -> pd.Series:
    """Annualised historical (realised) volatility."""
    log_ret = np.log(s / s.shift(1))
    return log_ret.rolling(window).std() * np.sqrt(252)

def compute_open_interest_signal(oi: pd.Series, price: pd.Series,
                                  oi_window: int = 5) -> pd.Series:
    """
    OI-price divergence signal:
      - Rising OI + Rising price  → trend continuation (BUY)
      - Rising OI + Falling price → bearish (SELL)
      - Falling OI                → trend weakening (HOLD)
    """
    oi_change    = oi.diff(oi_window)
    price_change = price.diff(oi_window)
    signal = pd.Series("HOLD", index=oi.index)
    signal[(oi_change > 0) & (price_change > 0)] = "BUY"
    signal[(oi_change > 0) & (price_change < 0)] = "SELL"
    return signal


# ──────────────────────────────────────────────────────────────────────
# Core backtesting engine
# ──────────────────────────────────────────────────────────────────────

class Backtester:
    """
    Simple long/short backtester.
    Slippage and commission are applied on every trade.
    """

    def __init__(self, initial_capital: float = 100_000,
                 slippage_pct: float = 0.001,
                 commission_per_trade: float = 1.0):
        self.initial_capital = initial_capital
        self.slippage_pct    = slippage_pct
        self.commission      = commission_per_trade

    def run(self, df: pd.DataFrame, signal_col: str = "signal",
            price_col: str = "close", strategy_name: str = "Strategy",
            symbol: str = "UNKNOWN") -> BacktestResult:

        df = df.copy().dropna(subset=[price_col, signal_col])
        prices  = df[price_col].values
        signals = df[signal_col].values
        dates   = df.index

        # Fixed position size — buy fixed shares based on initial capital only
        initial_shares = int(self.initial_capital * 0.95 / prices[0])
        cash     = self.initial_capital
        position = 0        # 1 = long, 0 = flat
        entry_price = 0.0
        trades = []
        equity_curve = []

        for i, (price, signal) in enumerate(zip(prices, signals)):

            if signal == "BUY" and position == 0:
                # Buy fixed shares
                cost = initial_shares * price * (1 + self.slippage_pct) + self.commission
                if cost <= cash:
                    cash -= cost
                    entry_price = price
                    position = 1
                    trades.append({"date": dates[i], "action": "BUY",
                                   "price": price, "pnl": 0.0})

            elif signal == "SELL" and position == 1:
                # Close long
                proceeds = initial_shares * price * (1 - self.slippage_pct) - self.commission
                pnl = proceeds - (initial_shares * entry_price * (1 + self.slippage_pct) + self.commission)
                cash += proceeds
                position = 0
                entry_price = 0.0
                trades.append({"date": dates[i], "action": "SELL",
                               "price": price, "pnl": round(pnl, 2)})

            # Mark to market
            if position == 1:
                equity = cash + initial_shares * price
            else:
                equity = cash
            equity_curve.append(equity)

        # Close open position at end
        if position == 1:
            proceeds = initial_shares * prices[-1] * (1 - self.slippage_pct) - self.commission
            pnl = proceeds - (initial_shares * entry_price * (1 + self.slippage_pct) + self.commission)
            cash += proceeds
            trades.append({"date": dates[-1], "action": "CLOSE_LONG",
                           "price": prices[-1], "pnl": round(pnl, 2)})

        equity_series = pd.Series(equity_curve, index=dates)
        trade_df = pd.DataFrame(trades)

        # ── Metrics ──────────────────────────────────────────────────
        total_ret = (equity_series.iloc[-1] / self.initial_capital - 1) * 100
        days = (dates[-1] - dates[0]).days or 1
        ann_ret = ((1 + total_ret / 100) ** (365 / days) - 1) * 100

        daily_ret = equity_series.pct_change().dropna()
        sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)
                  if daily_ret.std() > 0 else 0)

        peak = equity_series.cummax()
        dd = ((equity_series - peak) / peak * 100).min()

        closed = trade_df[trade_df["pnl"] != 0]
        win_rate = (closed["pnl"] > 0).sum() / len(closed) * 100 if len(closed) else 0

        result = BacktestResult(
            strategy_name=strategy_name,
            symbol=symbol,
            total_return_pct=round(float(total_ret), 2),
            annualised_return_pct=round(float(ann_ret), 2),
            sharpe_ratio=round(float(sharpe), 4),
            max_drawdown_pct=round(float(dd), 2),
            win_rate_pct=round(float(win_rate), 2),
            total_trades=len(trades),
            equity_curve=equity_series,
            trade_log=trade_df,
        )
        logger.info(result.summary())
        return result
