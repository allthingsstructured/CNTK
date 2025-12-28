"""
Data Loader for Tail Risk Trading Strategy

Handles fetching and preprocessing market data:
- Historical price data (OHLCV)
- Options chains with Greeks
- Volatility data (VIX, implied volatility)
- Real-time quotes

Supports multiple data sources:
- Yahoo Finance (free, delayed)
- Alpha Vantage (free tier available)
- Polygon.io (paid, real-time)
- Broker APIs (Alpaca, IBKR)
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Tuple, Any
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OHLCV:
    """OHLCV bar data."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: Optional[float] = None
    adj_close: Optional[float] = None

    @property
    def typical_price(self) -> float:
        """Calculate typical price (HLC average)."""
        return (self.high + self.low + self.close) / 3

    @property
    def range(self) -> float:
        """Calculate bar range."""
        return self.high - self.low

    @property
    def body(self) -> float:
        """Calculate candle body size."""
        return abs(self.close - self.open)

    @property
    def is_bullish(self) -> bool:
        """Check if bullish candle."""
        return self.close > self.open


@dataclass
class VolatilityData:
    """Volatility metrics for a symbol."""
    symbol: str
    timestamp: datetime
    historical_vol_20d: float         # 20-day historical volatility
    historical_vol_60d: float         # 60-day historical volatility
    implied_vol_atm: Optional[float] = None  # ATM implied volatility
    iv_rank: Optional[float] = None   # IV rank (0-100)
    iv_percentile: Optional[float] = None  # IV percentile
    vix: Optional[float] = None       # VIX level (for reference)
    rv_iv_ratio: Optional[float] = None  # Realized/Implied vol ratio


@dataclass
class OptionsSnapshot:
    """Options market snapshot for a symbol."""
    symbol: str
    timestamp: datetime
    underlying_price: float
    calls: List[Any]  # List of OptionContract
    puts: List[Any]   # List of OptionContract
    put_call_ratio: Optional[float] = None
    total_call_volume: int = 0
    total_put_volume: int = 0
    total_call_oi: int = 0
    total_put_oi: int = 0


class DataLoader(ABC):
    """Abstract base class for data loaders."""

    @abstractmethod
    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1d"
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data."""
        pass

    @abstractmethod
    def get_current_price(self, symbol: str) -> float:
        """Get current price for a symbol."""
        pass

    @abstractmethod
    def get_volatility_data(self, symbol: str) -> VolatilityData:
        """Get volatility metrics for a symbol."""
        pass

    def calculate_returns(self, data: List[OHLCV]) -> np.ndarray:
        """Calculate log returns from OHLCV data."""
        closes = np.array([bar.close for bar in data])
        returns = np.diff(np.log(closes))
        return returns

    def calculate_historical_volatility(
        self,
        data: List[OHLCV],
        window: int = 20
    ) -> float:
        """
        Calculate annualized historical volatility.

        Args:
            data: OHLCV data
            window: Rolling window size

        Returns:
            Annualized volatility (as decimal, e.g., 0.25 for 25%)
        """
        returns = self.calculate_returns(data)
        if len(returns) < window:
            window = len(returns)
        recent_returns = returns[-window:]
        daily_vol = np.std(recent_returns)
        annual_vol = daily_vol * np.sqrt(252)
        return float(annual_vol)

    def calculate_beta(
        self,
        stock_data: List[OHLCV],
        market_data: List[OHLCV],
        window: int = 60
    ) -> float:
        """
        Calculate beta relative to market.

        Args:
            stock_data: Stock OHLCV data
            market_data: Market (SPY) OHLCV data
            window: Lookback window

        Returns:
            Beta coefficient
        """
        stock_returns = self.calculate_returns(stock_data)[-window:]
        market_returns = self.calculate_returns(market_data)[-window:]

        # Ensure same length
        min_len = min(len(stock_returns), len(market_returns))
        stock_returns = stock_returns[-min_len:]
        market_returns = market_returns[-min_len:]

        covariance = np.cov(stock_returns, market_returns)[0, 1]
        market_variance = np.var(market_returns)

        if market_variance == 0:
            return 1.0

        return float(covariance / market_variance)


class YahooFinanceLoader(DataLoader):
    """
    Yahoo Finance data loader using yfinance library.

    Free, delayed data suitable for backtesting and analysis.
    """

    def __init__(self):
        self._yf = None
        self._check_dependencies()

    def _check_dependencies(self):
        """Check if yfinance is installed."""
        try:
            import yfinance as yf
            self._yf = yf
        except ImportError:
            logger.warning("yfinance not installed. Run: pip install yfinance")

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1d"
    ) -> List[OHLCV]:
        """Fetch historical data from Yahoo Finance."""
        if self._yf is None:
            raise RuntimeError("yfinance not available")

        try:
            ticker = self._yf.Ticker(symbol)
            df = ticker.history(
                start=start_date.strftime("%Y-%m-%d"),
                end=end_date.strftime("%Y-%m-%d"),
                interval=timeframe
            )

            result = []
            for idx, row in df.iterrows():
                result.append(OHLCV(
                    timestamp=idx.to_pydatetime(),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=int(row["Volume"]),
                    adj_close=float(row["Close"])  # Yahoo adjusts by default
                ))

            return result

        except Exception as e:
            logger.error(f"Failed to fetch data for {symbol}: {e}")
            return []

    def get_current_price(self, symbol: str) -> float:
        """Get current/last price from Yahoo Finance."""
        if self._yf is None:
            raise RuntimeError("yfinance not available")

        try:
            ticker = self._yf.Ticker(symbol)
            info = ticker.info
            return float(info.get("regularMarketPrice", info.get("previousClose", 0)))
        except Exception as e:
            logger.error(f"Failed to get current price for {symbol}: {e}")
            return 0.0

    def get_volatility_data(self, symbol: str) -> VolatilityData:
        """Calculate volatility metrics using Yahoo Finance data."""
        end_date = date.today()
        start_date = end_date - timedelta(days=90)

        data = self.get_historical_data(symbol, start_date, end_date)

        if not data:
            return VolatilityData(
                symbol=symbol,
                timestamp=datetime.now(),
                historical_vol_20d=0.0,
                historical_vol_60d=0.0
            )

        vol_20d = self.calculate_historical_volatility(data, 20)
        vol_60d = self.calculate_historical_volatility(data, 60)

        # Try to get VIX for reference
        vix_value = None
        try:
            vix_data = self.get_historical_data("^VIX", end_date - timedelta(days=5), end_date)
            if vix_data:
                vix_value = vix_data[-1].close / 100  # Convert to decimal
        except Exception:
            pass

        return VolatilityData(
            symbol=symbol,
            timestamp=datetime.now(),
            historical_vol_20d=vol_20d,
            historical_vol_60d=vol_60d,
            vix=vix_value
        )

    def get_options_chain(self, symbol: str) -> OptionsSnapshot:
        """Get options chain from Yahoo Finance."""
        if self._yf is None:
            raise RuntimeError("yfinance not available")

        try:
            ticker = self._yf.Ticker(symbol)
            current_price = self.get_current_price(symbol)

            # Get all expiration dates
            expirations = ticker.options

            all_calls = []
            all_puts = []
            total_call_vol = 0
            total_put_vol = 0
            total_call_oi = 0
            total_put_oi = 0

            for exp in expirations[:4]:  # Limit to next 4 expirations
                try:
                    chain = ticker.option_chain(exp)

                    # Process calls
                    for _, row in chain.calls.iterrows():
                        from broker_api import OptionContract, OptionType
                        contract = OptionContract(
                            symbol=symbol,
                            expiration=datetime.strptime(exp, "%Y-%m-%d").date(),
                            strike=float(row["strike"]),
                            option_type=OptionType.CALL,
                            bid=float(row.get("bid", 0)),
                            ask=float(row.get("ask", 0)),
                            last=float(row.get("lastPrice", 0)),
                            volume=int(row.get("volume", 0) or 0),
                            open_interest=int(row.get("openInterest", 0) or 0),
                            implied_volatility=float(row.get("impliedVolatility", 0) or 0)
                        )
                        all_calls.append(contract)
                        total_call_vol += contract.volume or 0
                        total_call_oi += contract.open_interest or 0

                    # Process puts
                    for _, row in chain.puts.iterrows():
                        contract = OptionContract(
                            symbol=symbol,
                            expiration=datetime.strptime(exp, "%Y-%m-%d").date(),
                            strike=float(row["strike"]),
                            option_type=OptionType.PUT,
                            bid=float(row.get("bid", 0)),
                            ask=float(row.get("ask", 0)),
                            last=float(row.get("lastPrice", 0)),
                            volume=int(row.get("volume", 0) or 0),
                            open_interest=int(row.get("openInterest", 0) or 0),
                            implied_volatility=float(row.get("impliedVolatility", 0) or 0)
                        )
                        all_puts.append(contract)
                        total_put_vol += contract.volume or 0
                        total_put_oi += contract.open_interest or 0

                except Exception as e:
                    logger.warning(f"Failed to get chain for {exp}: {e}")
                    continue

            put_call_ratio = total_put_vol / total_call_vol if total_call_vol > 0 else None

            return OptionsSnapshot(
                symbol=symbol,
                timestamp=datetime.now(),
                underlying_price=current_price,
                calls=all_calls,
                puts=all_puts,
                put_call_ratio=put_call_ratio,
                total_call_volume=total_call_vol,
                total_put_volume=total_put_vol,
                total_call_oi=total_call_oi,
                total_put_oi=total_put_oi
            )

        except Exception as e:
            logger.error(f"Failed to get options chain for {symbol}: {e}")
            return OptionsSnapshot(
                symbol=symbol,
                timestamp=datetime.now(),
                underlying_price=0,
                calls=[],
                puts=[]
            )


class AlphaVantageLoader(DataLoader):
    """
    Alpha Vantage data loader.

    Free tier: 5 API calls/min, 500 calls/day
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://www.alphavantage.co/query"

    def _make_request(self, params: Dict) -> Dict:
        """Make API request to Alpha Vantage."""
        import requests

        params["apikey"] = self.api_key
        response = requests.get(self.base_url, params=params)
        response.raise_for_status()
        return response.json()

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1d"
    ) -> List[OHLCV]:
        """Fetch historical data from Alpha Vantage."""
        try:
            if timeframe == "1d":
                params = {
                    "function": "TIME_SERIES_DAILY_ADJUSTED",
                    "symbol": symbol,
                    "outputsize": "full"
                }
            else:
                params = {
                    "function": "TIME_SERIES_INTRADAY",
                    "symbol": symbol,
                    "interval": timeframe,
                    "outputsize": "full"
                }

            data = self._make_request(params)

            # Parse response
            time_series_key = [k for k in data.keys() if "Time Series" in k][0]
            time_series = data[time_series_key]

            result = []
            for date_str, values in time_series.items():
                bar_date = datetime.strptime(date_str.split()[0], "%Y-%m-%d").date()

                if bar_date < start_date or bar_date > end_date:
                    continue

                result.append(OHLCV(
                    timestamp=datetime.strptime(date_str, "%Y-%m-%d"),
                    open=float(values["1. open"]),
                    high=float(values["2. high"]),
                    low=float(values["3. low"]),
                    close=float(values["4. close"]),
                    volume=int(values["5. volume"]) if "5. volume" in values else int(values["6. volume"]),
                    adj_close=float(values.get("5. adjusted close", values["4. close"]))
                ))

            # Sort by date ascending
            result.sort(key=lambda x: x.timestamp)
            return result

        except Exception as e:
            logger.error(f"Failed to fetch data from Alpha Vantage for {symbol}: {e}")
            return []

    def get_current_price(self, symbol: str) -> float:
        """Get current price from Alpha Vantage."""
        try:
            params = {
                "function": "GLOBAL_QUOTE",
                "symbol": symbol
            }
            data = self._make_request(params)
            quote = data.get("Global Quote", {})
            return float(quote.get("05. price", 0))
        except Exception as e:
            logger.error(f"Failed to get price for {symbol}: {e}")
            return 0.0

    def get_volatility_data(self, symbol: str) -> VolatilityData:
        """Calculate volatility using Alpha Vantage data."""
        end_date = date.today()
        start_date = end_date - timedelta(days=90)

        data = self.get_historical_data(symbol, start_date, end_date)

        if not data:
            return VolatilityData(
                symbol=symbol,
                timestamp=datetime.now(),
                historical_vol_20d=0.0,
                historical_vol_60d=0.0
            )

        vol_20d = self.calculate_historical_volatility(data, 20)
        vol_60d = self.calculate_historical_volatility(data, 60)

        return VolatilityData(
            symbol=symbol,
            timestamp=datetime.now(),
            historical_vol_20d=vol_20d,
            historical_vol_60d=vol_60d
        )


class PolygonLoader(DataLoader):
    """
    Polygon.io data loader.

    Paid service with real-time data and options.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.polygon.io"

    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Make API request to Polygon."""
        import requests

        if params is None:
            params = {}
        params["apiKey"] = self.api_key

        url = f"{self.base_url}{endpoint}"
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json()

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1d"
    ) -> List[OHLCV]:
        """Fetch historical data from Polygon."""
        try:
            # Map timeframe to Polygon format
            tf_map = {
                "1m": ("minute", 1),
                "5m": ("minute", 5),
                "15m": ("minute", 15),
                "1h": ("hour", 1),
                "1d": ("day", 1),
            }
            timespan, multiplier = tf_map.get(timeframe, ("day", 1))

            endpoint = f"/v2/aggs/ticker/{symbol}/range/{multiplier}/{timespan}/{start_date}/{end_date}"
            data = self._make_request(endpoint, {"adjusted": "true", "sort": "asc"})

            result = []
            for bar in data.get("results", []):
                result.append(OHLCV(
                    timestamp=datetime.fromtimestamp(bar["t"] / 1000),
                    open=float(bar["o"]),
                    high=float(bar["h"]),
                    low=float(bar["l"]),
                    close=float(bar["c"]),
                    volume=int(bar["v"]),
                    vwap=float(bar.get("vw", 0))
                ))

            return result

        except Exception as e:
            logger.error(f"Failed to fetch data from Polygon for {symbol}: {e}")
            return []

    def get_current_price(self, symbol: str) -> float:
        """Get current price from Polygon."""
        try:
            endpoint = f"/v2/last/trade/{symbol}"
            data = self._make_request(endpoint)
            return float(data.get("results", {}).get("p", 0))
        except Exception as e:
            logger.error(f"Failed to get price for {symbol}: {e}")
            return 0.0

    def get_volatility_data(self, symbol: str) -> VolatilityData:
        """Calculate volatility using Polygon data."""
        end_date = date.today()
        start_date = end_date - timedelta(days=90)

        data = self.get_historical_data(symbol, start_date, end_date)

        if not data:
            return VolatilityData(
                symbol=symbol,
                timestamp=datetime.now(),
                historical_vol_20d=0.0,
                historical_vol_60d=0.0
            )

        vol_20d = self.calculate_historical_volatility(data, 20)
        vol_60d = self.calculate_historical_volatility(data, 60)

        return VolatilityData(
            symbol=symbol,
            timestamp=datetime.now(),
            historical_vol_20d=vol_20d,
            historical_vol_60d=vol_60d
        )

    def get_options_chain(
        self,
        symbol: str,
        expiration_date: date = None
    ) -> OptionsSnapshot:
        """Get options chain from Polygon."""
        try:
            from broker_api import OptionContract, OptionType

            endpoint = f"/v3/reference/options/contracts"
            params = {"underlying_ticker": symbol, "limit": 250}

            if expiration_date:
                params["expiration_date"] = expiration_date.strftime("%Y-%m-%d")

            data = self._make_request(endpoint, params)
            current_price = self.get_current_price(symbol)

            all_calls = []
            all_puts = []

            for contract in data.get("results", []):
                opt_type = OptionType.CALL if contract["contract_type"] == "call" else OptionType.PUT

                opt = OptionContract(
                    symbol=symbol,
                    expiration=datetime.strptime(contract["expiration_date"], "%Y-%m-%d").date(),
                    strike=float(contract["strike_price"]),
                    option_type=opt_type,
                    contract_symbol=contract["ticker"]
                )

                if opt_type == OptionType.CALL:
                    all_calls.append(opt)
                else:
                    all_puts.append(opt)

            return OptionsSnapshot(
                symbol=symbol,
                timestamp=datetime.now(),
                underlying_price=current_price,
                calls=all_calls,
                puts=all_puts
            )

        except Exception as e:
            logger.error(f"Failed to get options chain for {symbol}: {e}")
            return OptionsSnapshot(
                symbol=symbol,
                timestamp=datetime.now(),
                underlying_price=0,
                calls=[],
                puts=[]
            )


class CachedDataLoader:
    """
    Wrapper that adds caching to any data loader.

    Reduces API calls by caching historical data.
    """

    def __init__(self, loader: DataLoader, cache_dir: str = "Data/cache"):
        self.loader = loader
        self.cache_dir = cache_dir
        self._memory_cache: Dict[str, Any] = {}

    def _get_cache_key(self, symbol: str, start: date, end: date, tf: str) -> str:
        """Generate cache key."""
        return f"{symbol}_{start}_{end}_{tf}"

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1d"
    ) -> List[OHLCV]:
        """Get data with caching."""
        cache_key = self._get_cache_key(symbol, start_date, end_date, timeframe)

        # Check memory cache
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        # Fetch from loader
        data = self.loader.get_historical_data(symbol, start_date, end_date, timeframe)

        # Cache in memory
        self._memory_cache[cache_key] = data

        return data

    def get_current_price(self, symbol: str) -> float:
        """Get current price (not cached for real-time)."""
        return self.loader.get_current_price(symbol)

    def get_volatility_data(self, symbol: str) -> VolatilityData:
        """Get volatility data."""
        return self.loader.get_volatility_data(symbol)

    def clear_cache(self):
        """Clear all caches."""
        self._memory_cache.clear()


def create_data_loader(
    source: str = "yahoo",
    api_key: str = None,
    use_cache: bool = True
) -> DataLoader:
    """
    Factory function to create data loader.

    Args:
        source: Data source ("yahoo", "alphavantage", "polygon")
        api_key: API key for paid services
        use_cache: Whether to wrap with caching layer

    Returns:
        DataLoader instance
    """
    loaders = {
        "yahoo": YahooFinanceLoader,
        "alphavantage": lambda: AlphaVantageLoader(api_key),
        "polygon": lambda: PolygonLoader(api_key),
    }

    if source not in loaders:
        raise ValueError(f"Unknown data source: {source}")

    if source == "yahoo":
        loader = loaders[source]()
    else:
        if api_key is None:
            raise ValueError(f"API key required for {source}")
        loader = loaders[source]()

    if use_cache:
        loader = CachedDataLoader(loader)

    return loader
