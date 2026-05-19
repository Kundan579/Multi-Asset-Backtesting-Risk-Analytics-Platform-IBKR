"""
risk_analytics.py
Monte Carlo simulation for Value at Risk (VaR) and Expected Shortfall (CVaR).
Stress-tests strategy equity curves using IBKR-sourced price series.
"""

import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RiskReport:
    symbol: str
    confidence_level: float
    n_simulations: int
    horizon_days: int
    var_pct: float          # VaR as % of portfolio
    var_dollar: float       # VaR in $
    es_pct: float           # Expected Shortfall (CVaR) as %
    es_dollar: float        # Expected Shortfall in $
    worst_case_pct: float   # Worst simulated outcome %
    best_case_pct: float

    def summary(self) -> str:
        cl = int(self.confidence_level * 100)
        return (
            f"\n{'='*50}\n"
            f"  RISK REPORT — {self.symbol}\n"
            f"{'='*50}\n"
            f"  Confidence Level   : {cl}%\n"
            f"  Horizon            : {self.horizon_days} days\n"
            f"  Simulations        : {self.n_simulations:,}\n"
            f"  VaR ({cl}%)          : {self.var_pct:.2f}%  (${self.var_dollar:,.2f})\n"
            f"  Expected Shortfall : {self.es_pct:.2f}%  (${self.es_dollar:,.2f})\n"
            f"  Worst Case         : {self.worst_case_pct:.2f}%\n"
            f"  Best Case          : {self.best_case_pct:.2f}%\n"
            f"{'='*50}\n"
        )


class MonteCarloRisk:
    """
    Parametric Monte Carlo using log-normal price model (GBM).
    Fits mu and sigma from historical returns then simulates `n_sims`
    paths over `horizon` days.
    """

    def __init__(self, n_sims: int = 10_000, confidence: float = 0.95,
                 horizon: int = 10, seed: int = 42):
        self.n_sims     = n_sims
        self.confidence = confidence
        self.horizon    = horizon
        self.seed       = seed

    def compute(self, price_series: pd.Series, portfolio_value: float,
                symbol: str = "PORTFOLIO") -> RiskReport:
        """
        price_series : daily close prices (pd.Series)
        portfolio_value : current portfolio value in $
        """
        np.random.seed(self.seed)
        log_ret = np.log(price_series / price_series.shift(1)).dropna()

        mu    = log_ret.mean()
        sigma = log_ret.std()

        logger.info("MC params  mu=%.6f  sigma=%.6f  horizon=%d  sims=%d",
                    mu, sigma, self.horizon, self.n_sims)

        # Simulate n_sims paths of length horizon
        # Each daily return ~ N(mu - 0.5*sigma², sigma)
        drift = mu - 0.5 * sigma ** 2
        shocks = np.random.normal(drift, sigma, (self.n_sims, self.horizon))
        simulated_returns = np.exp(shocks.sum(axis=1)) - 1   # total return per path

        # Losses (negative returns)
        losses = -simulated_returns  # positive = loss

        var_pct = np.percentile(losses, self.confidence * 100)
        es_pct  = losses[losses >= var_pct].mean()

        report = RiskReport(
            symbol=symbol,
            confidence_level=self.confidence,
            n_simulations=self.n_sims,
            horizon_days=self.horizon,
            var_pct=round(var_pct * 100, 4),
            var_dollar=round(var_pct * portfolio_value, 2),
            es_pct=round(es_pct * 100, 4),
            es_dollar=round(es_pct * portfolio_value, 2),
            worst_case_pct=round(losses.max() * 100, 2),
            best_case_pct=round(-losses.min() * 100, 2),
        )
        logger.info(report.summary())
        return report

    def compute_portfolio(
        self,
        price_dict: dict[str, pd.Series],
        weights: dict[str, float],
        portfolio_value: float,
    ) -> RiskReport:
        """
        Multi-asset portfolio VaR using correlated returns.
        price_dict : {symbol: price_series}
        weights    : {symbol: weight}  (must sum to 1)
        """
        np.random.seed(self.seed)

        symbols = list(price_dict.keys())
        log_rets = pd.DataFrame({s: np.log(p / p.shift(1))
                                  for s, p in price_dict.items()}).dropna()

        mu_vec    = log_rets.mean().values
        cov_mat   = log_rets.cov().values
        w         = np.array([weights[s] for s in symbols])

        # Portfolio parameters
        port_mu    = w @ mu_vec
        port_sigma = np.sqrt(w @ cov_mat @ w)

        drift = port_mu - 0.5 * port_sigma ** 2
        shocks = np.random.normal(drift, port_sigma, (self.n_sims, self.horizon))
        simulated_returns = np.exp(shocks.sum(axis=1)) - 1
        losses = -simulated_returns

        var_pct = np.percentile(losses, self.confidence * 100)
        es_pct  = losses[losses >= var_pct].mean()

        report = RiskReport(
            symbol="PORTFOLIO(" + ",".join(symbols) + ")",
            confidence_level=self.confidence,
            n_simulations=self.n_sims,
            horizon_days=self.horizon,
            var_pct=round(var_pct * 100, 4),
            var_dollar=round(var_pct * portfolio_value, 2),
            es_pct=round(es_pct * 100, 4),
            es_dollar=round(es_pct * portfolio_value, 2),
            worst_case_pct=round(losses.max() * 100, 2),
            best_case_pct=round(-losses.min() * 100, 2),
        )
        logger.info(report.summary())
        return report
