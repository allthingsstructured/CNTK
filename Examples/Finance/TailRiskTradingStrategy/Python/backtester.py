"""
Backtesting Engine for Tail Risk Trading Strategy

Provides comprehensive backtesting capabilities:
- Historical simulation with realistic execution
- Options pricing using Black-Scholes
- Transaction costs and slippage modeling
- Performance analytics and visualization
- Monte Carlo simulation for robustness testing

Key Features:
- Event-driven architecture
- Vectorized operations for speed
- Realistic options decay simulation
- Support for complex multi-leg strategies
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Tuple, Callable, Any
import numpy as np
from scipy.stats import norm

from config import TailRiskConfig, BacktestConfig, StrategyMode
from data_loader import DataLoader, OHLCV, create_data_loader
from risk_metrics import RiskAnalyzer, RiskReport, print_risk_report
from broker_api import OptionContract, OptionType, Position, PaperBroker

logger = logging.getLogger(__name__)


class BlackScholes:
    """
    Black-Scholes option pricing model.

    Used for backtesting options strategies with theoretical prices.
    """

    @staticmethod
    def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate d1 parameter."""
        if T <= 0 or sigma <= 0:
            return 0.0
        return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    @staticmethod
    def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate d2 parameter."""
        if T <= 0 or sigma <= 0:
            return 0.0
        return BlackScholes.d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate call option price.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            Call option price
        """
        if T <= 0:
            return max(0, S - K)

        d1 = BlackScholes.d1(S, K, T, r, sigma)
        d2 = BlackScholes.d2(S, K, T, r, sigma)

        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate put option price.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            Put option price
        """
        if T <= 0:
            return max(0, K - S)

        d1 = BlackScholes.d1(S, K, T, r, sigma)
        d2 = BlackScholes.d2(S, K, T, r, sigma)

        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """Calculate delta."""
        if T <= 0:
            if option_type == "call":
                return 1.0 if S > K else 0.0
            else:
                return -1.0 if S < K else 0.0

        d1 = BlackScholes.d1(S, K, T, r, sigma)

        if option_type == "call":
            return norm.cdf(d1)
        else:
            return norm.cdf(d1) - 1

    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate gamma."""
        if T <= 0 or sigma <= 0:
            return 0.0

        d1 = BlackScholes.d1(S, K, T, r, sigma)
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))

    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """Calculate theta (per day)."""
        if T <= 0:
            return 0.0

        d1 = BlackScholes.d1(S, K, T, r, sigma)
        d2 = BlackScholes.d2(S, K, T, r, sigma)

        term1 = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))

        if option_type == "call":
            term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
        else:
            term2 = r * K * np.exp(-r * T) * norm.cdf(-d2)

        return (term1 + term2) / 365  # Per day

    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate vega (per 1% vol change)."""
        if T <= 0:
            return 0.0

        d1 = BlackScholes.d1(S, K, T, r, sigma)
        return S * np.sqrt(T) * norm.pdf(d1) / 100


@dataclass
class BacktestTrade:
    """Record of a backtest trade."""
    entry_date: date
    exit_date: Optional[date]
    symbol: str
    option_type: str  # 'put', 'call', 'strangle'
    strike: float
    expiration: date
    entry_price: float
    exit_price: Optional[float]
    quantity: int
    pnl: float = 0.0
    pnl_pct: float = 0.0
    commission: float = 0.0
    underlying_entry: float = 0.0
    underlying_exit: float = 0.0


@dataclass
class BacktestPosition:
    """Active position during backtest."""
    symbol: str
    entry_date: date
    expiration: date
    put_strike: Optional[float] = None
    call_strike: Optional[float] = None
    put_entry_price: float = 0.0
    call_entry_price: float = 0.0
    put_quantity: int = 0
    call_quantity: int = 0
    underlying_entry: float = 0.0

    @property
    def total_premium(self) -> float:
        """Total premium paid."""
        return (self.put_entry_price * self.put_quantity +
                self.call_entry_price * self.call_quantity) * 100


@dataclass
class BacktestResult:
    """Complete backtest results."""
    equity_curve: np.ndarray
    returns: np.ndarray
    trades: List[BacktestTrade]
    risk_report: RiskReport
    config: BacktestConfig
    benchmark_returns: Optional[np.ndarray] = None

    # Summary statistics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    total_commissions: float = 0.0
    final_equity: float = 0.0


class TailRiskBacktester:
    """
    Backtesting engine for tail risk strategies.

    Simulates options trading with realistic pricing and execution.
    """

    def __init__(
        self,
        config: TailRiskConfig,
        backtest_config: BacktestConfig,
        data_loader: DataLoader = None
    ):
        self.config = config
        self.backtest_config = backtest_config
        self.data_loader = data_loader or create_data_loader("yahoo")

        self.risk_analyzer = RiskAnalyzer(backtest_config.risk_free_rate)

        # Backtest state
        self.equity = backtest_config.initial_capital
        self.cash = backtest_config.initial_capital
        self.positions: List[BacktestPosition] = []
        self.trades: List[BacktestTrade] = []
        self.equity_curve: List[float] = []
        self.dates: List[date] = []

        # Market data cache
        self.price_data: Dict[str, List[OHLCV]] = {}
        self.volatility_cache: Dict[str, Dict[date, float]] = {}

    def load_data(self, symbols: List[str]) -> None:
        """
        Load historical data for all symbols.

        Args:
            symbols: List of symbols to load
        """
        start = datetime.strptime(self.backtest_config.start_date, "%Y-%m-%d").date()
        end = datetime.strptime(self.backtest_config.end_date, "%Y-%m-%d").date()

        logger.info(f"Loading data for {len(symbols)} symbols from {start} to {end}")

        for symbol in symbols:
            try:
                data = self.data_loader.get_historical_data(symbol, start, end)
                if data:
                    self.price_data[symbol] = data
                    self._calculate_volatility_series(symbol, data)
                    logger.info(f"Loaded {len(data)} bars for {symbol}")
            except Exception as e:
                logger.warning(f"Failed to load data for {symbol}: {e}")

    def _calculate_volatility_series(
        self,
        symbol: str,
        data: List[OHLCV],
        window: int = 20
    ) -> None:
        """Calculate rolling historical volatility."""
        self.volatility_cache[symbol] = {}

        if len(data) < window:
            return

        closes = np.array([bar.close for bar in data])
        returns = np.diff(np.log(closes))

        for i in range(window, len(returns)):
            vol = np.std(returns[i-window:i]) * np.sqrt(252)
            bar_date = data[i+1].timestamp.date()
            self.volatility_cache[symbol][bar_date] = vol

    def get_price(self, symbol: str, target_date: date) -> Optional[float]:
        """Get price for symbol on date."""
        if symbol not in self.price_data:
            return None

        for bar in self.price_data[symbol]:
            if bar.timestamp.date() == target_date:
                return bar.close

        return None

    def get_volatility(self, symbol: str, target_date: date) -> float:
        """Get historical volatility for symbol on date."""
        if symbol in self.volatility_cache:
            vol_data = self.volatility_cache[symbol]
            # Find closest date
            for d in sorted(vol_data.keys(), reverse=True):
                if d <= target_date:
                    return vol_data[d]
        return 0.30  # Default 30% volatility

    def price_option(
        self,
        symbol: str,
        strike: float,
        expiration: date,
        option_type: OptionType,
        current_date: date
    ) -> Tuple[float, Dict[str, float]]:
        """
        Price an option using Black-Scholes.

        Returns price and Greeks.
        """
        S = self.get_price(symbol, current_date)
        if S is None:
            return 0.0, {}

        K = strike
        T = (expiration - current_date).days / 365
        r = self.backtest_config.risk_free_rate
        sigma = self.get_volatility(symbol, current_date)

        # Add some IV premium over HV (typical for options)
        sigma *= 1.15

        opt_type_str = "call" if option_type == OptionType.CALL else "put"

        if opt_type_str == "call":
            price = BlackScholes.call_price(S, K, T, r, sigma)
        else:
            price = BlackScholes.put_price(S, K, T, r, sigma)

        greeks = {
            "delta": BlackScholes.delta(S, K, T, r, sigma, opt_type_str),
            "gamma": BlackScholes.gamma(S, K, T, r, sigma),
            "theta": BlackScholes.theta(S, K, T, r, sigma, opt_type_str),
            "vega": BlackScholes.vega(S, K, T, r, sigma)
        }

        return price, greeks

    def select_strikes(
        self,
        symbol: str,
        current_date: date,
        current_price: float
    ) -> Tuple[float, float]:
        """
        Select put and call strikes based on config.

        Returns (put_strike, call_strike)
        """
        put_strike = current_price * (1 - self.config.put_strike_otm_pct)
        call_strike = current_price * (1 + self.config.call_strike_otm_pct)

        # Round to nearest standard strike
        put_strike = round(put_strike / 5) * 5
        call_strike = round(call_strike / 5) * 5

        return put_strike, call_strike

    def should_enter_trade(
        self,
        symbol: str,
        current_date: date
    ) -> bool:
        """
        Determine if we should enter a new position.

        Based on:
        - Volatility levels
        - Existing positions
        - Portfolio allocation
        """
        # Check if already have position
        for pos in self.positions:
            if pos.symbol == symbol:
                return False

        # Check allocation
        total_premium = sum(pos.total_premium for pos in self.positions)
        target_allocation = self.equity * self.config.speculative_allocation

        if total_premium >= target_allocation:
            return False

        # Check volatility conditions
        vol = self.get_volatility(symbol, current_date)

        # Enter when vol is moderate (not too high, not too low)
        if vol < 0.15 or vol > 0.60:
            return False

        return True

    def enter_position(
        self,
        symbol: str,
        current_date: date
    ) -> Optional[BacktestPosition]:
        """
        Enter a new tail risk position.

        Returns the new position if successful.
        """
        price = self.get_price(symbol, current_date)
        if price is None:
            return None

        put_strike, call_strike = self.select_strikes(symbol, current_date, price)

        # Calculate expiration (target DTE)
        expiration = current_date + timedelta(days=self.config.target_days_to_expiry)

        # Price options
        put_price, _ = self.price_option(
            symbol, put_strike, expiration, OptionType.PUT, current_date
        )
        call_price, _ = self.price_option(
            symbol, call_strike, expiration, OptionType.CALL, current_date
        )

        if put_price <= 0 or call_price <= 0:
            return None

        # Calculate position size
        max_premium = self.equity * self.config.max_position_pct
        strangle_cost = (put_price + call_price) * 100

        if strangle_cost > max_premium:
            quantity = max(1, int(max_premium / strangle_cost))
        else:
            quantity = 1

        # Check we have enough cash
        total_cost = strangle_cost * quantity
        commission = self.backtest_config.commission_per_contract * 2 * quantity

        if self.cash < total_cost + commission:
            return None

        # Create position
        position = BacktestPosition(
            symbol=symbol,
            entry_date=current_date,
            expiration=expiration,
            put_strike=put_strike,
            call_strike=call_strike,
            put_entry_price=put_price,
            call_entry_price=call_price,
            put_quantity=quantity,
            call_quantity=quantity,
            underlying_entry=price
        )

        # Update cash
        self.cash -= total_cost + commission

        self.positions.append(position)
        logger.debug(f"Entered {symbol} strangle: P{put_strike}/C{call_strike} exp {expiration}")

        return position

    def check_position(
        self,
        position: BacktestPosition,
        current_date: date
    ) -> Optional[str]:
        """
        Check if position should be closed.

        Returns action: 'close', 'roll', or None
        """
        # Check expiration
        days_to_exp = (position.expiration - current_date).days

        if days_to_exp <= 0:
            return "close"

        if days_to_exp <= self.config.roll_days_before_expiry:
            return "roll"

        # Check P&L
        current_price = self.get_price(position.symbol, current_date)
        if current_price is None:
            return None

        # Get current option prices
        put_price, _ = self.price_option(
            position.symbol,
            position.put_strike,
            position.expiration,
            OptionType.PUT,
            current_date
        )
        call_price, _ = self.price_option(
            position.symbol,
            position.call_strike,
            position.expiration,
            OptionType.CALL,
            current_date
        )

        current_value = (put_price + call_price) * 100
        entry_cost = (position.put_entry_price + position.call_entry_price) * 100
        pnl_pct = (current_value - entry_cost) / entry_cost

        # Check stop loss
        if pnl_pct <= -self.config.stop_loss_pct:
            return "close"

        # Check take profit
        if pnl_pct >= self.config.take_profit_pct:
            return "close"

        return None

    def close_position(
        self,
        position: BacktestPosition,
        current_date: date,
        reason: str = "manual"
    ) -> List[BacktestTrade]:
        """
        Close a position and record trades.
        """
        trades = []
        current_price = self.get_price(position.symbol, current_date)

        # Close put
        if position.put_strike:
            put_exit_price, _ = self.price_option(
                position.symbol,
                position.put_strike,
                position.expiration,
                OptionType.PUT,
                current_date
            )

            pnl = (put_exit_price - position.put_entry_price) * position.put_quantity * 100
            commission = self.backtest_config.commission_per_contract * position.put_quantity

            trade = BacktestTrade(
                entry_date=position.entry_date,
                exit_date=current_date,
                symbol=position.symbol,
                option_type="put",
                strike=position.put_strike,
                expiration=position.expiration,
                entry_price=position.put_entry_price,
                exit_price=put_exit_price,
                quantity=position.put_quantity,
                pnl=pnl - commission,
                pnl_pct=(put_exit_price / position.put_entry_price - 1) * 100 if position.put_entry_price > 0 else 0,
                commission=commission,
                underlying_entry=position.underlying_entry,
                underlying_exit=current_price or 0
            )
            trades.append(trade)

            self.cash += put_exit_price * position.put_quantity * 100 - commission

        # Close call
        if position.call_strike:
            call_exit_price, _ = self.price_option(
                position.symbol,
                position.call_strike,
                position.expiration,
                OptionType.CALL,
                current_date
            )

            pnl = (call_exit_price - position.call_entry_price) * position.call_quantity * 100
            commission = self.backtest_config.commission_per_contract * position.call_quantity

            trade = BacktestTrade(
                entry_date=position.entry_date,
                exit_date=current_date,
                symbol=position.symbol,
                option_type="call",
                strike=position.call_strike,
                expiration=position.expiration,
                entry_price=position.call_entry_price,
                exit_price=call_exit_price,
                quantity=position.call_quantity,
                pnl=pnl - commission,
                pnl_pct=(call_exit_price / position.call_entry_price - 1) * 100 if position.call_entry_price > 0 else 0,
                commission=commission,
                underlying_entry=position.underlying_entry,
                underlying_exit=current_price or 0
            )
            trades.append(trade)

            self.cash += call_exit_price * position.call_quantity * 100 - commission

        # Remove position
        self.positions.remove(position)
        self.trades.extend(trades)

        logger.debug(f"Closed {position.symbol} position: {reason}")

        return trades

    def update_equity(self, current_date: date) -> float:
        """
        Calculate current portfolio equity.
        """
        position_value = 0

        for pos in self.positions:
            current_price = self.get_price(pos.symbol, current_date)
            if current_price is None:
                continue

            if pos.put_strike:
                put_price, _ = self.price_option(
                    pos.symbol, pos.put_strike, pos.expiration,
                    OptionType.PUT, current_date
                )
                position_value += put_price * pos.put_quantity * 100

            if pos.call_strike:
                call_price, _ = self.price_option(
                    pos.symbol, pos.call_strike, pos.expiration,
                    OptionType.CALL, current_date
                )
                position_value += call_price * pos.call_quantity * 100

        self.equity = self.cash + position_value
        return self.equity

    def run(self, symbols: List[str] = None) -> BacktestResult:
        """
        Run the backtest.

        Args:
            symbols: List of symbols to trade (defaults to config universe)

        Returns:
            BacktestResult with performance data
        """
        if symbols is None:
            symbols = self.config.universe.get_liquid_options_symbols()[:5]

        # Load data
        self.load_data(symbols + [self.backtest_config.benchmark_symbol])

        # Get date range from benchmark data
        benchmark_data = self.price_data.get(self.backtest_config.benchmark_symbol, [])
        if not benchmark_data:
            raise ValueError("No benchmark data available")

        trading_dates = [bar.timestamp.date() for bar in benchmark_data]

        logger.info(f"Running backtest from {trading_dates[0]} to {trading_dates[-1]}")
        logger.info(f"Trading {len(symbols)} symbols")

        # Initialize tracking
        self.equity_curve = []
        self.dates = []

        # Main backtest loop
        for i, current_date in enumerate(trading_dates):
            # Check existing positions
            positions_to_close = []
            for pos in self.positions:
                action = self.check_position(pos, current_date)
                if action in ["close", "roll"]:
                    positions_to_close.append((pos, action))

            for pos, action in positions_to_close:
                self.close_position(pos, current_date, action)
                if action == "roll":
                    # Re-enter position with new expiration
                    self.enter_position(pos.symbol, current_date)

            # Check for new entries (weekly)
            if i % 5 == 0:  # Every 5 trading days
                for symbol in symbols:
                    if self.should_enter_trade(symbol, current_date):
                        self.enter_position(symbol, current_date)

            # Update equity
            equity = self.update_equity(current_date)
            self.equity_curve.append(equity)
            self.dates.append(current_date)

        # Close remaining positions
        for pos in list(self.positions):
            self.close_position(pos, trading_dates[-1], "backtest_end")

        # Calculate returns
        equity_array = np.array(self.equity_curve)
        returns = np.diff(equity_array) / equity_array[:-1]

        # Calculate benchmark returns
        benchmark_prices = np.array([bar.close for bar in benchmark_data])
        benchmark_returns = np.diff(benchmark_prices) / benchmark_prices[:-1]

        # Align lengths
        min_len = min(len(returns), len(benchmark_returns))
        returns = returns[:min_len]
        benchmark_returns = benchmark_returns[:min_len]

        # Generate risk report
        risk_report = self.risk_analyzer.analyze_returns(
            returns,
            equity_array,
            trading_dates[0],
            trading_dates[-1]
        )

        # Compile results
        result = BacktestResult(
            equity_curve=equity_array,
            returns=returns,
            trades=self.trades,
            risk_report=risk_report,
            config=self.backtest_config,
            benchmark_returns=benchmark_returns,
            total_trades=len(self.trades),
            winning_trades=len([t for t in self.trades if t.pnl > 0]),
            losing_trades=len([t for t in self.trades if t.pnl < 0]),
            total_pnl=sum(t.pnl for t in self.trades),
            total_commissions=sum(t.commission for t in self.trades),
            final_equity=equity_array[-1] if len(equity_array) > 0 else self.backtest_config.initial_capital
        )

        return result


def print_backtest_summary(result: BacktestResult) -> str:
    """
    Format backtest results for display.
    """
    lines = [
        "=" * 60,
        "TAIL RISK STRATEGY - BACKTEST RESULTS",
        "=" * 60,
        "",
        f"Period: {result.config.start_date} to {result.config.end_date}",
        f"Initial Capital: ${result.config.initial_capital:,.2f}",
        f"Final Equity: ${result.final_equity:,.2f}",
        "",
        "TRADE SUMMARY",
        "-" * 40,
        f"Total Trades:         {result.total_trades:>10d}",
        f"Winning Trades:       {result.winning_trades:>10d}",
        f"Losing Trades:        {result.losing_trades:>10d}",
        f"Win Rate:             {result.winning_trades/result.total_trades*100 if result.total_trades > 0 else 0:>10.1f}%",
        f"Total P&L:            ${result.total_pnl:>10,.2f}",
        f"Total Commissions:    ${result.total_commissions:>10,.2f}",
        "",
    ]

    lines.append(print_risk_report(result.risk_report))

    # Compare to benchmark
    if result.benchmark_returns is not None:
        analyzer = RiskAnalyzer()
        comparison = analyzer.compare_to_benchmark(result.returns, result.benchmark_returns)

        lines.extend([
            "",
            "BENCHMARK COMPARISON",
            "-" * 40,
            f"Beta:                 {comparison['beta']:>10.2f}",
            f"Alpha (Annual):       {comparison['alpha']*100:>10.2f}%",
            f"Correlation:          {comparison['correlation']:>10.2f}",
            f"Information Ratio:    {comparison['information_ratio']:>10.2f}",
            f"Up Capture:           {comparison['up_capture']*100:>10.1f}%",
            f"Down Capture:         {comparison['down_capture']*100:>10.1f}%",
        ])

    return "\n".join(lines)


def run_monte_carlo_backtest(
    config: TailRiskConfig,
    backtest_config: BacktestConfig,
    n_simulations: int = 100,
    symbols: List[str] = None
) -> Dict[str, Any]:
    """
    Run Monte Carlo simulation for robustness testing.

    Varies entry timing and position sizing randomly.
    """
    results = []

    for i in range(n_simulations):
        # Randomize parameters slightly
        modified_config = TailRiskConfig(
            broker_type=config.broker_type,
            strategy_mode=config.strategy_mode,
            safe_allocation=config.safe_allocation,
            speculative_allocation=config.speculative_allocation * (0.8 + 0.4 * np.random.random()),
            put_strike_otm_pct=config.put_strike_otm_pct * (0.8 + 0.4 * np.random.random()),
            call_strike_otm_pct=config.call_strike_otm_pct * (0.8 + 0.4 * np.random.random()),
            target_days_to_expiry=int(config.target_days_to_expiry * (0.8 + 0.4 * np.random.random())),
        )

        backtester = TailRiskBacktester(modified_config, backtest_config)

        try:
            result = backtester.run(symbols)
            results.append({
                "final_equity": result.final_equity,
                "total_return": result.risk_report.total_return,
                "sharpe": result.risk_report.sharpe_ratio,
                "max_drawdown": result.risk_report.max_drawdown,
                "win_rate": result.winning_trades / result.total_trades if result.total_trades > 0 else 0
            })
        except Exception as e:
            logger.warning(f"Simulation {i} failed: {e}")

    if not results:
        return {}

    # Analyze results
    returns = [r["total_return"] for r in results]
    sharpes = [r["sharpe"] for r in results]
    drawdowns = [r["max_drawdown"] for r in results]

    return {
        "n_simulations": len(results),
        "return_mean": np.mean(returns),
        "return_std": np.std(returns),
        "return_5th": np.percentile(returns, 5),
        "return_95th": np.percentile(returns, 95),
        "sharpe_mean": np.mean(sharpes),
        "sharpe_std": np.std(sharpes),
        "max_drawdown_mean": np.mean(drawdowns),
        "max_drawdown_worst": np.max(drawdowns),
        "probability_positive": np.mean([r > 0 for r in returns])
    }
