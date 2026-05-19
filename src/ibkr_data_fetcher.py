"""
ibkr_data_fetcher.py
Fetches multi-year historical OHLCV and options chain data from IBKR TWS.
Used as the data source for the backtesting and risk analytics platform.
"""

import time
import threading
import logging
import pandas as pd
from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract
from ibapi.common import BarData

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# IBKR Fetcher App
# ──────────────────────────────────────────────────────────────────────

class IBKRDataFetcher(EWrapper, EClient):
    """
    Connects to TWS and fetches:
      - Historical OHLCV bars  (reqHistoricalData)
      - Options chain metadata (reqSecDefOptParams)
      - Options market data    (reqMktData per contract)
    """

    def __init__(self):
        EClient.__init__(self, self)
        self._ready = threading.Event()
        self.next_order_id = None
        self.bars: dict[int, list] = {}
        self._bar_done: dict[int, bool] = {}
        self.opt_params: list[dict] = []
        self._opt_params_done = threading.Event()

    # ------------------------------------------------------------------
    # Connect
    # ------------------------------------------------------------------

    def connect_and_run(self, host="127.0.0.1", port=7497, client_id=2):
        self.connect(host, port, client_id)
        t = threading.Thread(target=self.run, daemon=True)
        t.start()
        if not self._ready.wait(timeout=10):
            raise ConnectionError("Could not connect to TWS. Is it running?")
        logger.info("IBKR data fetcher connected (port=%d)", port)

    def nextValidId(self, orderId):
        self.next_order_id = orderId
        self._ready.set()

    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        if errorCode not in (2104, 2106, 2158):
            logger.error("[%d] %d: %s", reqId, errorCode, errorString)

    # ------------------------------------------------------------------
    # Historical OHLCV
    # ------------------------------------------------------------------

    def fetch_ohlcv(
        self,
        symbol: str,
        duration: str = "5 Y",
        bar_size: str = "1 day",
        what_to_show: str = "TRADES",
        req_id: int = 100,
    ) -> pd.DataFrame:
        """
        Fetch historical bars for a stock.
        duration: "1 Y", "5 Y", "10 Y", etc.
        bar_size: "1 day", "1 hour", "5 mins", "1 min"
        """
        contract = self._stock_contract(symbol)
        self.bars[req_id] = []
        self._bar_done[req_id] = False

        self.reqHistoricalData(req_id, contract, "", duration, bar_size,
                               what_to_show, 1, 1, False, [])
        logger.info("Fetching %s bars for %s (duration=%s)", bar_size, symbol, duration)

        # Wait for data
        deadline = time.time() + 120
        while not self._bar_done.get(req_id, False):
            if time.time() > deadline:
                raise TimeoutError(f"Timeout fetching {symbol} historical data")
            time.sleep(0.2)

        df = pd.DataFrame(self.bars[req_id])
        if df.empty:
            logger.warning("No data returned for %s", symbol)
            return df

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col])

        logger.info("Fetched %d bars for %s", len(df), symbol)
        return df

    def historicalData(self, reqId, bar: BarData):
        self.bars[reqId].append({
            "date": bar.date, "open": bar.open, "high": bar.high,
            "low": bar.low, "close": bar.close, "volume": bar.volume,
        })

    def historicalDataEnd(self, reqId, start, end):
        self._bar_done[reqId] = True

    # ------------------------------------------------------------------
    # Options chain (reqSecDefOptParams)
    # ------------------------------------------------------------------

    def fetch_options_params(self, symbol: str, req_id: int = 200) -> list[dict]:
        """
        Fetch available expiries and strikes for a symbol's options.
        Returns a list of dicts with keys: exchange, expirations, strikes.
        """
        self.opt_params = []
        self._opt_params_done.clear()
        self.reqSecDefOptParams(req_id, symbol, "", "STK", 0)
        logger.info("Requesting options params for %s", symbol)

        if not self._opt_params_done.wait(timeout=30):
            logger.warning("Options params request timed out for %s", symbol)
        return self.opt_params

    def securityDefinitionOptionParameter(
        self, reqId, exchange, underlyingConId,
        tradingClass, multiplier, expirations, strikes
    ):
        self.opt_params.append({
            "exchange": exchange,
            "expirations": sorted(expirations),
            "strikes": sorted(strikes),
            "multiplier": multiplier,
        })

    def securityDefinitionOptionParameterEnd(self, reqId):
        self._opt_params_done.set()
        logger.info("Options params received: %d exchanges", len(self.opt_params))

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _stock_contract(symbol: str) -> Contract:
        c = Contract()
        c.symbol = symbol
        c.secType = "STK"
        c.exchange = "SMART"
        c.currency = "USD"
        return c

    def disconnect_safe(self):
        self.disconnect()
        logger.info("Disconnected from TWS")
