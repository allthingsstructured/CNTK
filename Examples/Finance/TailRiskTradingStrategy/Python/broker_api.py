"""
Broker API Abstraction Layer

Provides unified interface for multiple brokers:
- Alpaca (paper and live trading)
- Interactive Brokers (TWS API)
- Paper trading (simulated)

Supports both stock and options trading for tail risk strategies.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import time

from config import BrokerType, TailRiskConfig

logger = logging.getLogger(__name__)


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"
    BUY_TO_OPEN = "buy_to_open"
    BUY_TO_CLOSE = "buy_to_close"
    SELL_TO_OPEN = "sell_to_open"
    SELL_TO_CLOSE = "sell_to_close"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class OptionType(Enum):
    CALL = "call"
    PUT = "put"


@dataclass
class OptionContract:
    """Represents an options contract."""
    symbol: str                      # Underlying symbol
    expiration: date                 # Expiration date
    strike: float                    # Strike price
    option_type: OptionType          # Call or Put
    contract_symbol: str = ""        # Full OCC symbol (e.g., NVDA240119C00500000)

    # Greeks (optional, populated by market data)
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    implied_volatility: Optional[float] = None

    # Pricing
    bid: Optional[float] = None
    ask: Optional[float] = None
    last: Optional[float] = None
    volume: Optional[int] = None
    open_interest: Optional[int] = None

    def __post_init__(self):
        if not self.contract_symbol:
            self.contract_symbol = self._generate_occ_symbol()

    def _generate_occ_symbol(self) -> str:
        """Generate OCC-format option symbol."""
        # Format: SYMBOL + YY + MM + DD + C/P + STRIKE*1000 (8 digits)
        exp_str = self.expiration.strftime("%y%m%d")
        opt_char = "C" if self.option_type == OptionType.CALL else "P"
        strike_str = f"{int(self.strike * 1000):08d}"
        return f"{self.symbol}{exp_str}{opt_char}{strike_str}"

    @property
    def mid_price(self) -> Optional[float]:
        """Calculate mid price from bid/ask."""
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        return self.last

    @property
    def spread_pct(self) -> Optional[float]:
        """Calculate bid-ask spread as percentage."""
        if self.bid and self.ask and self.bid > 0:
            return (self.ask - self.bid) / self.bid
        return None

    def days_to_expiry(self, from_date: date = None) -> int:
        """Calculate days until expiration."""
        if from_date is None:
            from_date = date.today()
        return (self.expiration - from_date).days


@dataclass
class Position:
    """Represents a position (stock or option)."""
    symbol: str
    quantity: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    is_option: bool = False
    option_contract: Optional[OptionContract] = None


@dataclass
class Order:
    """Represents an order."""
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: int = 0
    filled_avg_price: Optional[float] = None
    created_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    is_option: bool = False
    option_contract: Optional[OptionContract] = None


@dataclass
class AccountInfo:
    """Account information."""
    account_id: str
    buying_power: float
    cash: float
    portfolio_value: float
    equity: float
    margin_used: float = 0.0
    day_trades_remaining: int = 3
    options_level: int = 2  # Options approval level


class BrokerAPI(ABC):
    """Abstract base class for broker APIs."""

    @abstractmethod
    def connect(self) -> bool:
        """Connect to the broker."""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect from the broker."""
        pass

    @abstractmethod
    def get_account_info(self) -> AccountInfo:
        """Get account information."""
        pass

    @abstractmethod
    def get_positions(self) -> List[Position]:
        """Get all open positions."""
        pass

    @abstractmethod
    def get_option_chain(
        self,
        symbol: str,
        expiration_range: Tuple[date, date] = None
    ) -> List[OptionContract]:
        """Get options chain for a symbol."""
        pass

    @abstractmethod
    def get_quote(self, symbol: str) -> Dict[str, float]:
        """Get current quote for a symbol."""
        pass

    @abstractmethod
    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.LIMIT,
        limit_price: Optional[float] = None,
        option_contract: Optional[OptionContract] = None
    ) -> Order:
        """Place an order."""
        pass

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        pass

    @abstractmethod
    def get_order_status(self, order_id: str) -> Order:
        """Get order status."""
        pass

    @abstractmethod
    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1Day"
    ) -> List[Dict]:
        """Get historical price data."""
        pass


class AlpacaBroker(BrokerAPI):
    """
    Alpaca broker implementation.

    Supports both paper and live trading.
    Note: Alpaca options trading requires specific account approval.
    """

    def __init__(self, config: TailRiskConfig):
        self.config = config
        self.api = None
        self.trading_client = None
        self.data_client = None
        self.options_client = None
        self._connected = False

    def connect(self) -> bool:
        """Connect to Alpaca API."""
        try:
            # Import Alpaca SDK
            from alpaca.trading.client import TradingClient
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.historical.option import OptionHistoricalDataClient

            api_key = self.config.api_key
            api_secret = self.config.api_secret
            paper = self.config.broker_type == BrokerType.PAPER

            # Initialize trading client
            self.trading_client = TradingClient(
                api_key=api_key,
                secret_key=api_secret,
                paper=paper
            )

            # Initialize data clients
            self.data_client = StockHistoricalDataClient(
                api_key=api_key,
                secret_key=api_secret
            )

            # Options data client (if available)
            try:
                self.options_client = OptionHistoricalDataClient(
                    api_key=api_key,
                    secret_key=api_secret
                )
            except Exception as e:
                logger.warning(f"Options client not available: {e}")
                self.options_client = None

            self._connected = True
            logger.info("Connected to Alpaca API")
            return True

        except ImportError:
            logger.error("Alpaca SDK not installed. Run: pip install alpaca-py")
            return False
        except Exception as e:
            logger.error(f"Failed to connect to Alpaca: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from Alpaca."""
        self._connected = False
        self.trading_client = None
        self.data_client = None
        self.options_client = None
        logger.info("Disconnected from Alpaca API")

    def get_account_info(self) -> AccountInfo:
        """Get Alpaca account information."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        account = self.trading_client.get_account()

        return AccountInfo(
            account_id=account.account_number,
            buying_power=float(account.buying_power),
            cash=float(account.cash),
            portfolio_value=float(account.portfolio_value),
            equity=float(account.equity),
            margin_used=float(account.initial_margin) if account.initial_margin else 0.0,
            day_trades_remaining=account.daytrade_count if hasattr(account, 'daytrade_count') else 3,
            options_level=2  # Check actual options level with Alpaca
        )

    def get_positions(self) -> List[Position]:
        """Get all Alpaca positions."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        positions = self.trading_client.get_all_positions()
        result = []

        for pos in positions:
            result.append(Position(
                symbol=pos.symbol,
                quantity=int(pos.qty),
                avg_cost=float(pos.avg_entry_price),
                current_price=float(pos.current_price),
                market_value=float(pos.market_value),
                unrealized_pnl=float(pos.unrealized_pl),
                unrealized_pnl_pct=float(pos.unrealized_plpc) * 100,
                is_option=False  # Check if options position
            ))

        return result

    def get_option_chain(
        self,
        symbol: str,
        expiration_range: Tuple[date, date] = None
    ) -> List[OptionContract]:
        """Get options chain from Alpaca."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        if self.options_client is None:
            logger.warning("Options client not available")
            return []

        try:
            from alpaca.data.requests import OptionChainRequest

            request = OptionChainRequest(underlying_symbol=symbol)
            if expiration_range:
                request.expiration_date_gte = expiration_range[0]
                request.expiration_date_lte = expiration_range[1]

            chain_data = self.options_client.get_option_chain(request)

            contracts = []
            for contract_symbol, data in chain_data.items():
                # Parse OCC symbol
                contracts.append(OptionContract(
                    symbol=symbol,
                    expiration=data.expiration_date,
                    strike=data.strike_price,
                    option_type=OptionType.CALL if data.type == "call" else OptionType.PUT,
                    contract_symbol=contract_symbol,
                    bid=data.bid_price,
                    ask=data.ask_price,
                    last=data.last_price,
                    volume=data.volume,
                    open_interest=data.open_interest,
                    implied_volatility=data.implied_volatility,
                    delta=data.delta,
                    gamma=data.gamma,
                    theta=data.theta,
                    vega=data.vega
                ))

            return contracts

        except Exception as e:
            logger.error(f"Failed to get option chain for {symbol}: {e}")
            return []

    def get_quote(self, symbol: str) -> Dict[str, float]:
        """Get current quote from Alpaca."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        try:
            from alpaca.data.requests import StockLatestQuoteRequest

            request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
            quote = self.data_client.get_stock_latest_quote(request)

            q = quote[symbol]
            return {
                "bid": float(q.bid_price),
                "ask": float(q.ask_price),
                "bid_size": int(q.bid_size),
                "ask_size": int(q.ask_size),
                "last": float(q.bid_price + q.ask_price) / 2,  # Mid price
            }

        except Exception as e:
            logger.error(f"Failed to get quote for {symbol}: {e}")
            return {}

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.LIMIT,
        limit_price: Optional[float] = None,
        option_contract: Optional[OptionContract] = None
    ) -> Order:
        """Place an order through Alpaca."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        try:
            from alpaca.trading.requests import (
                MarketOrderRequest,
                LimitOrderRequest
            )
            from alpaca.trading.enums import OrderSide as AlpacaSide, TimeInForce

            # Determine symbol to use
            order_symbol = option_contract.contract_symbol if option_contract else symbol

            # Map order side
            alpaca_side = AlpacaSide.BUY if side in [
                OrderSide.BUY, OrderSide.BUY_TO_OPEN, OrderSide.BUY_TO_CLOSE
            ] else AlpacaSide.SELL

            # Create order request
            if order_type == OrderType.MARKET:
                request = MarketOrderRequest(
                    symbol=order_symbol,
                    qty=quantity,
                    side=alpaca_side,
                    time_in_force=TimeInForce.DAY
                )
            else:
                if limit_price is None:
                    raise ValueError("Limit price required for limit orders")
                request = LimitOrderRequest(
                    symbol=order_symbol,
                    qty=quantity,
                    side=alpaca_side,
                    limit_price=limit_price,
                    time_in_force=TimeInForce.DAY
                )

            # Submit order
            order = self.trading_client.submit_order(request)

            return Order(
                order_id=str(order.id),
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                limit_price=limit_price,
                status=OrderStatus.PENDING,
                created_at=order.created_at,
                is_option=option_contract is not None,
                option_contract=option_contract
            )

        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        try:
            self.trading_client.cancel_order_by_id(order_id)
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def get_order_status(self, order_id: str) -> Order:
        """Get order status from Alpaca."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        try:
            order = self.trading_client.get_order_by_id(order_id)

            status_map = {
                "new": OrderStatus.PENDING,
                "filled": OrderStatus.FILLED,
                "partially_filled": OrderStatus.PARTIALLY_FILLED,
                "cancelled": OrderStatus.CANCELLED,
                "expired": OrderStatus.EXPIRED,
                "rejected": OrderStatus.REJECTED,
            }

            return Order(
                order_id=str(order.id),
                symbol=order.symbol,
                side=OrderSide.BUY if order.side == "buy" else OrderSide.SELL,
                order_type=OrderType.LIMIT if order.type == "limit" else OrderType.MARKET,
                quantity=int(order.qty),
                limit_price=float(order.limit_price) if order.limit_price else None,
                status=status_map.get(order.status, OrderStatus.PENDING),
                filled_qty=int(order.filled_qty) if order.filled_qty else 0,
                filled_avg_price=float(order.filled_avg_price) if order.filled_avg_price else None,
                created_at=order.created_at,
                filled_at=order.filled_at
            )

        except Exception as e:
            logger.error(f"Failed to get order status for {order_id}: {e}")
            raise

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1Day"
    ) -> List[Dict]:
        """Get historical data from Alpaca."""
        if not self._connected:
            raise ConnectionError("Not connected to Alpaca")

        try:
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame

            tf_map = {
                "1Min": TimeFrame.Minute,
                "5Min": TimeFrame.Minute * 5,
                "15Min": TimeFrame.Minute * 15,
                "1Hour": TimeFrame.Hour,
                "1Day": TimeFrame.Day,
            }

            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                start=datetime.combine(start_date, datetime.min.time()),
                end=datetime.combine(end_date, datetime.max.time()),
                timeframe=tf_map.get(timeframe, TimeFrame.Day)
            )

            bars = self.data_client.get_stock_bars(request)

            result = []
            for bar in bars[symbol]:
                result.append({
                    "timestamp": bar.timestamp,
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": int(bar.volume),
                    "vwap": float(bar.vwap) if bar.vwap else None
                })

            return result

        except Exception as e:
            logger.error(f"Failed to get historical data for {symbol}: {e}")
            return []


class InteractiveBrokersBroker(BrokerAPI):
    """
    Interactive Brokers implementation using ib_insync.

    Requires TWS or IB Gateway running locally.
    """

    def __init__(self, config: TailRiskConfig):
        self.config = config
        self.ib = None
        self._connected = False
        self.host = config.base_url or "127.0.0.1"
        self.port = 7497  # TWS paper: 7497, TWS live: 7496, Gateway: 4001/4002

    def connect(self) -> bool:
        """Connect to Interactive Brokers TWS/Gateway."""
        try:
            from ib_insync import IB

            self.ib = IB()

            # Determine port based on trading mode
            if self.config.broker_type == BrokerType.PAPER:
                port = 7497  # TWS Paper
            else:
                port = 7496  # TWS Live

            self.ib.connect(self.host, port, clientId=1)
            self._connected = True
            logger.info(f"Connected to Interactive Brokers at {self.host}:{port}")
            return True

        except ImportError:
            logger.error("ib_insync not installed. Run: pip install ib_insync")
            return False
        except Exception as e:
            logger.error(f"Failed to connect to IB: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from Interactive Brokers."""
        if self.ib and self._connected:
            self.ib.disconnect()
        self._connected = False
        logger.info("Disconnected from Interactive Brokers")

    def get_account_info(self) -> AccountInfo:
        """Get IB account information."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        account_values = self.ib.accountValues()
        values = {v.tag: float(v.value) for v in account_values if v.value.replace('.', '').replace('-', '').isdigit()}

        return AccountInfo(
            account_id=self.ib.managedAccounts()[0] if self.ib.managedAccounts() else "Unknown",
            buying_power=values.get("BuyingPower", 0),
            cash=values.get("CashBalance", 0),
            portfolio_value=values.get("NetLiquidation", 0),
            equity=values.get("EquityWithLoanValue", 0),
            margin_used=values.get("MaintMarginReq", 0),
            options_level=4  # IB typically has full options approval
        )

    def get_positions(self) -> List[Position]:
        """Get all IB positions."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        positions = self.ib.positions()
        result = []

        for pos in positions:
            contract = pos.contract
            is_option = contract.secType == "OPT"

            option_contract = None
            if is_option:
                option_contract = OptionContract(
                    symbol=contract.symbol,
                    expiration=datetime.strptime(contract.lastTradeDateOrContractMonth, "%Y%m%d").date(),
                    strike=float(contract.strike),
                    option_type=OptionType.CALL if contract.right == "C" else OptionType.PUT,
                    contract_symbol=contract.localSymbol
                )

            # Get current market data
            self.ib.qualifyContracts(contract)
            ticker = self.ib.reqMktData(contract)
            self.ib.sleep(1)  # Wait for data

            current_price = ticker.marketPrice() if ticker.marketPrice() else pos.avgCost
            market_value = pos.position * current_price * (100 if is_option else 1)
            cost_basis = pos.position * pos.avgCost * (100 if is_option else 1)
            unrealized_pnl = market_value - cost_basis

            result.append(Position(
                symbol=contract.symbol,
                quantity=int(pos.position),
                avg_cost=float(pos.avgCost),
                current_price=current_price,
                market_value=market_value,
                unrealized_pnl=unrealized_pnl,
                unrealized_pnl_pct=(unrealized_pnl / cost_basis * 100) if cost_basis else 0,
                is_option=is_option,
                option_contract=option_contract
            ))

        return result

    def get_option_chain(
        self,
        symbol: str,
        expiration_range: Tuple[date, date] = None
    ) -> List[OptionContract]:
        """Get options chain from IB."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        try:
            from ib_insync import Stock, Option

            # Create underlying contract
            stock = Stock(symbol, "SMART", "USD")
            self.ib.qualifyContracts(stock)

            # Get option chains
            chains = self.ib.reqSecDefOptParams(
                stock.symbol, "", stock.secType, stock.conId
            )

            if not chains:
                logger.warning(f"No option chains found for {symbol}")
                return []

            # Use SMART exchange chain
            chain = next((c for c in chains if c.exchange == "SMART"), chains[0])

            contracts = []
            for exp in chain.expirations:
                exp_date = datetime.strptime(exp, "%Y%m%d").date()

                # Filter by expiration range
                if expiration_range:
                    if exp_date < expiration_range[0] or exp_date > expiration_range[1]:
                        continue

                for strike in chain.strikes:
                    for right in ["C", "P"]:
                        opt = Option(symbol, exp, strike, right, "SMART")
                        contracts.append(OptionContract(
                            symbol=symbol,
                            expiration=exp_date,
                            strike=float(strike),
                            option_type=OptionType.CALL if right == "C" else OptionType.PUT,
                        ))

            # Get market data for contracts (in batches)
            # Note: This is simplified; production code should batch requests

            return contracts

        except Exception as e:
            logger.error(f"Failed to get option chain for {symbol}: {e}")
            return []

    def get_quote(self, symbol: str) -> Dict[str, float]:
        """Get current quote from IB."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        try:
            from ib_insync import Stock

            stock = Stock(symbol, "SMART", "USD")
            self.ib.qualifyContracts(stock)

            ticker = self.ib.reqMktData(stock, "", False, False)
            self.ib.sleep(2)  # Wait for data

            return {
                "bid": float(ticker.bid) if ticker.bid else 0,
                "ask": float(ticker.ask) if ticker.ask else 0,
                "bid_size": int(ticker.bidSize) if ticker.bidSize else 0,
                "ask_size": int(ticker.askSize) if ticker.askSize else 0,
                "last": float(ticker.last) if ticker.last else 0,
                "volume": int(ticker.volume) if ticker.volume else 0
            }

        except Exception as e:
            logger.error(f"Failed to get quote for {symbol}: {e}")
            return {}

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.LIMIT,
        limit_price: Optional[float] = None,
        option_contract: Optional[OptionContract] = None
    ) -> Order:
        """Place an order through IB."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        try:
            from ib_insync import Stock, Option, LimitOrder, MarketOrder

            # Create contract
            if option_contract:
                contract = Option(
                    option_contract.symbol,
                    option_contract.expiration.strftime("%Y%m%d"),
                    option_contract.strike,
                    "C" if option_contract.option_type == OptionType.CALL else "P",
                    "SMART"
                )
            else:
                contract = Stock(symbol, "SMART", "USD")

            self.ib.qualifyContracts(contract)

            # Determine action
            action = "BUY" if side in [
                OrderSide.BUY, OrderSide.BUY_TO_OPEN, OrderSide.BUY_TO_CLOSE
            ] else "SELL"

            # Create order
            if order_type == OrderType.MARKET:
                ib_order = MarketOrder(action, quantity)
            else:
                if limit_price is None:
                    raise ValueError("Limit price required for limit orders")
                ib_order = LimitOrder(action, quantity, limit_price)

            # Place order
            trade = self.ib.placeOrder(contract, ib_order)

            return Order(
                order_id=str(trade.order.orderId),
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                limit_price=limit_price,
                status=OrderStatus.PENDING,
                created_at=datetime.now(),
                is_option=option_contract is not None,
                option_contract=option_contract
            )

        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an IB order."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        try:
            # Find the trade by order ID
            for trade in self.ib.openTrades():
                if str(trade.order.orderId) == order_id:
                    self.ib.cancelOrder(trade.order)
                    return True
            return False

        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def get_order_status(self, order_id: str) -> Order:
        """Get IB order status."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        try:
            for trade in self.ib.trades():
                if str(trade.order.orderId) == order_id:
                    status_map = {
                        "Submitted": OrderStatus.PENDING,
                        "Filled": OrderStatus.FILLED,
                        "Cancelled": OrderStatus.CANCELLED,
                        "ApiCancelled": OrderStatus.CANCELLED,
                    }

                    return Order(
                        order_id=order_id,
                        symbol=trade.contract.symbol,
                        side=OrderSide.BUY if trade.order.action == "BUY" else OrderSide.SELL,
                        order_type=OrderType.LIMIT if trade.order.orderType == "LMT" else OrderType.MARKET,
                        quantity=int(trade.order.totalQuantity),
                        limit_price=float(trade.order.lmtPrice) if trade.order.lmtPrice else None,
                        status=status_map.get(trade.orderStatus.status, OrderStatus.PENDING),
                        filled_qty=int(trade.orderStatus.filled),
                        filled_avg_price=float(trade.orderStatus.avgFillPrice) if trade.orderStatus.avgFillPrice else None,
                    )

            raise ValueError(f"Order {order_id} not found")

        except Exception as e:
            logger.error(f"Failed to get order status for {order_id}: {e}")
            raise

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1Day"
    ) -> List[Dict]:
        """Get historical data from IB."""
        if not self._connected:
            raise ConnectionError("Not connected to IB")

        try:
            from ib_insync import Stock

            stock = Stock(symbol, "SMART", "USD")
            self.ib.qualifyContracts(stock)

            # Calculate duration
            days = (end_date - start_date).days
            duration = f"{days} D"

            # Map timeframe
            bar_size_map = {
                "1Min": "1 min",
                "5Min": "5 mins",
                "15Min": "15 mins",
                "1Hour": "1 hour",
                "1Day": "1 day",
            }

            bars = self.ib.reqHistoricalData(
                stock,
                endDateTime=datetime.combine(end_date, datetime.max.time()),
                durationStr=duration,
                barSizeSetting=bar_size_map.get(timeframe, "1 day"),
                whatToShow="TRADES",
                useRTH=True
            )

            result = []
            for bar in bars:
                result.append({
                    "timestamp": bar.date,
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": int(bar.volume),
                    "vwap": float(bar.average) if bar.average else None
                })

            return result

        except Exception as e:
            logger.error(f"Failed to get historical data for {symbol}: {e}")
            return []


class PaperBroker(BrokerAPI):
    """
    Paper trading broker for backtesting and simulation.

    Simulates order execution without real money.
    """

    def __init__(self, config: TailRiskConfig, initial_capital: float = 100000.0):
        self.config = config
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.order_counter = 0
        self._connected = False

        # Simulated market data (would be populated from data loader)
        self.market_prices: Dict[str, float] = {}
        self.option_chains: Dict[str, List[OptionContract]] = {}

    def connect(self) -> bool:
        """Connect to paper trading."""
        self._connected = True
        logger.info("Connected to Paper Trading")
        return True

    def disconnect(self) -> None:
        """Disconnect from paper trading."""
        self._connected = False
        logger.info("Disconnected from Paper Trading")

    def set_market_price(self, symbol: str, price: float):
        """Set simulated market price."""
        self.market_prices[symbol] = price

    def set_option_chain(self, symbol: str, chain: List[OptionContract]):
        """Set simulated option chain."""
        self.option_chains[symbol] = chain

    def get_account_info(self) -> AccountInfo:
        """Get paper trading account information."""
        if not self._connected:
            raise ConnectionError("Not connected to paper trading")

        portfolio_value = self.cash
        for pos in self.positions.values():
            portfolio_value += pos.market_value

        return AccountInfo(
            account_id="PAPER001",
            buying_power=self.cash,
            cash=self.cash,
            portfolio_value=portfolio_value,
            equity=portfolio_value,
            margin_used=0,
            options_level=4
        )

    def get_positions(self) -> List[Position]:
        """Get all paper positions."""
        if not self._connected:
            raise ConnectionError("Not connected to paper trading")
        return list(self.positions.values())

    def get_option_chain(
        self,
        symbol: str,
        expiration_range: Tuple[date, date] = None
    ) -> List[OptionContract]:
        """Get simulated option chain."""
        if not self._connected:
            raise ConnectionError("Not connected to paper trading")

        chain = self.option_chains.get(symbol, [])

        if expiration_range:
            chain = [
                c for c in chain
                if expiration_range[0] <= c.expiration <= expiration_range[1]
            ]

        return chain

    def get_quote(self, symbol: str) -> Dict[str, float]:
        """Get simulated quote."""
        if not self._connected:
            raise ConnectionError("Not connected to paper trading")

        price = self.market_prices.get(symbol, 100.0)
        spread = price * 0.001  # 0.1% spread

        return {
            "bid": price - spread / 2,
            "ask": price + spread / 2,
            "bid_size": 100,
            "ask_size": 100,
            "last": price,
        }

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.LIMIT,
        limit_price: Optional[float] = None,
        option_contract: Optional[OptionContract] = None
    ) -> Order:
        """Place a paper order (immediate fill simulation)."""
        if not self._connected:
            raise ConnectionError("Not connected to paper trading")

        self.order_counter += 1
        order_id = f"PAPER{self.order_counter:06d}"

        # Get execution price
        if option_contract:
            exec_price = option_contract.mid_price or limit_price or 1.0
            symbol_key = option_contract.contract_symbol
            multiplier = 100  # Options multiplier
        else:
            quote = self.get_quote(symbol)
            if side in [OrderSide.BUY, OrderSide.BUY_TO_OPEN, OrderSide.BUY_TO_CLOSE]:
                exec_price = quote["ask"]
            else:
                exec_price = quote["bid"]
            symbol_key = symbol
            multiplier = 1

        # Check limit price
        if order_type == OrderType.LIMIT and limit_price:
            if side in [OrderSide.BUY, OrderSide.BUY_TO_OPEN, OrderSide.BUY_TO_CLOSE]:
                if exec_price > limit_price:
                    # Order not filled at limit
                    order = Order(
                        order_id=order_id,
                        symbol=symbol,
                        side=side,
                        order_type=order_type,
                        quantity=quantity,
                        limit_price=limit_price,
                        status=OrderStatus.PENDING,
                        created_at=datetime.now(),
                        is_option=option_contract is not None,
                        option_contract=option_contract
                    )
                    self.orders[order_id] = order
                    return order
            else:
                if exec_price < limit_price:
                    order = Order(
                        order_id=order_id,
                        symbol=symbol,
                        side=side,
                        order_type=order_type,
                        quantity=quantity,
                        limit_price=limit_price,
                        status=OrderStatus.PENDING,
                        created_at=datetime.now(),
                        is_option=option_contract is not None,
                        option_contract=option_contract
                    )
                    self.orders[order_id] = order
                    return order
            exec_price = limit_price

        # Execute order
        total_cost = exec_price * quantity * multiplier

        if side in [OrderSide.BUY, OrderSide.BUY_TO_OPEN, OrderSide.BUY_TO_CLOSE]:
            if self.cash < total_cost:
                raise ValueError("Insufficient funds")
            self.cash -= total_cost

            # Update or create position
            if symbol_key in self.positions:
                pos = self.positions[symbol_key]
                new_qty = pos.quantity + quantity
                new_cost = (pos.avg_cost * pos.quantity + exec_price * quantity) / new_qty
                pos.quantity = new_qty
                pos.avg_cost = new_cost
            else:
                self.positions[symbol_key] = Position(
                    symbol=symbol,
                    quantity=quantity,
                    avg_cost=exec_price,
                    current_price=exec_price,
                    market_value=total_cost,
                    unrealized_pnl=0,
                    unrealized_pnl_pct=0,
                    is_option=option_contract is not None,
                    option_contract=option_contract
                )
        else:
            # Sell
            if symbol_key not in self.positions:
                raise ValueError(f"No position in {symbol_key}")
            pos = self.positions[symbol_key]
            if pos.quantity < quantity:
                raise ValueError("Insufficient shares")

            self.cash += total_cost
            pos.quantity -= quantity

            if pos.quantity == 0:
                del self.positions[symbol_key]

        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            status=OrderStatus.FILLED,
            filled_qty=quantity,
            filled_avg_price=exec_price,
            created_at=datetime.now(),
            filled_at=datetime.now(),
            is_option=option_contract is not None,
            option_contract=option_contract
        )

        self.orders[order_id] = order
        return order

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a paper order."""
        if order_id in self.orders:
            order = self.orders[order_id]
            if order.status == OrderStatus.PENDING:
                order.status = OrderStatus.CANCELLED
                return True
        return False

    def get_order_status(self, order_id: str) -> Order:
        """Get paper order status."""
        if order_id not in self.orders:
            raise ValueError(f"Order {order_id} not found")
        return self.orders[order_id]

    def get_historical_data(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        timeframe: str = "1Day"
    ) -> List[Dict]:
        """Get historical data (placeholder - use data_loader for real data)."""
        return []


def create_broker(config: TailRiskConfig) -> BrokerAPI:
    """
    Factory function to create appropriate broker instance.

    Args:
        config: Trading strategy configuration

    Returns:
        BrokerAPI instance for the configured broker type
    """
    broker_map = {
        BrokerType.ALPACA: AlpacaBroker,
        BrokerType.INTERACTIVE_BROKERS: InteractiveBrokersBroker,
        BrokerType.PAPER: PaperBroker,
    }

    broker_class = broker_map.get(config.broker_type)
    if broker_class is None:
        raise ValueError(f"Unsupported broker type: {config.broker_type}")

    return broker_class(config)
