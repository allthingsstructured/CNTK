"""
Risk Metrics for Tail Risk Trading Strategy

Implements comprehensive risk measurement including:
- Value at Risk (VaR) - parametric, historical, Monte Carlo
- Conditional VaR (CVaR / Expected Shortfall)
- Maximum Drawdown (MDD)
- Sharpe, Sortino, Calmar ratios
- Tail-specific metrics
- Options Greeks analysis

Based on best practices from quantitative finance and
Taleb's work on fat-tailed distributions.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import List, Dict, Optional, Tuple
import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class RiskReport:
    """Comprehensive risk report for a portfolio or strategy."""

    # Basic statistics
    total_return: float = 0.0
    annualized_return: float = 0.0
    volatility: float = 0.0
    annualized_volatility: float = 0.0

    # Risk-adjusted returns
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    omega_ratio: float = 0.0

    # Drawdown metrics
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0  # Days
    current_drawdown: float = 0.0
    avg_drawdown: float = 0.0

    # Value at Risk
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_95: float = 0.0
    cvar_99: float = 0.0

    # Tail metrics
    skewness: float = 0.0
    kurtosis: float = 0.0
    tail_ratio: float = 0.0  # Right tail / left tail
    gain_to_pain_ratio: float = 0.0

    # Win/Loss statistics
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    best_day: float = 0.0
    worst_day: float = 0.0

    # Period info
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    trading_days: int = 0


class RiskAnalyzer:
    """
    Comprehensive risk analysis for tail risk strategies.

    Focuses on:
    - Fat-tailed distribution analysis
    - Tail risk measurement
    - Convexity analysis
    - Black swan exposure
    """

    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize risk analyzer.

        Args:
            risk_free_rate: Annual risk-free rate (default 5%)
        """
        self.risk_free_rate = risk_free_rate
        self.daily_rf = (1 + risk_free_rate) ** (1/252) - 1

    def calculate_returns(
        self,
        prices: np.ndarray,
        log_returns: bool = True
    ) -> np.ndarray:
        """
        Calculate returns from price series.

        Args:
            prices: Array of prices
            log_returns: Use log returns (default True)

        Returns:
            Array of returns
        """
        if log_returns:
            return np.diff(np.log(prices))
        else:
            return np.diff(prices) / prices[:-1]

    def calculate_var(
        self,
        returns: np.ndarray,
        confidence: float = 0.95,
        method: str = "historical"
    ) -> float:
        """
        Calculate Value at Risk.

        Args:
            returns: Array of returns
            confidence: Confidence level (default 95%)
            method: 'historical', 'parametric', or 'monte_carlo'

        Returns:
            VaR as positive number (potential loss)
        """
        if method == "historical":
            # Historical simulation
            var = -np.percentile(returns, (1 - confidence) * 100)

        elif method == "parametric":
            # Assumes normal distribution
            mu = np.mean(returns)
            sigma = np.std(returns)
            z = stats.norm.ppf(1 - confidence)
            var = -(mu + z * sigma)

        elif method == "monte_carlo":
            # Monte Carlo simulation
            mu = np.mean(returns)
            sigma = np.std(returns)
            n_simulations = 10000
            simulated = np.random.normal(mu, sigma, n_simulations)
            var = -np.percentile(simulated, (1 - confidence) * 100)

        else:
            raise ValueError(f"Unknown VaR method: {method}")

        return float(var)

    def calculate_cvar(
        self,
        returns: np.ndarray,
        confidence: float = 0.95
    ) -> float:
        """
        Calculate Conditional VaR (Expected Shortfall).

        CVaR is the expected loss given that we're in the tail.
        More informative than VaR for fat-tailed distributions.

        Args:
            returns: Array of returns
            confidence: Confidence level

        Returns:
            CVaR as positive number (expected loss in tail)
        """
        var = self.calculate_var(returns, confidence, "historical")
        tail_losses = returns[returns < -var]

        if len(tail_losses) > 0:
            cvar = -np.mean(tail_losses)
        else:
            cvar = var

        return float(cvar)

    def calculate_max_drawdown(
        self,
        prices: np.ndarray
    ) -> Tuple[float, int, int]:
        """
        Calculate maximum drawdown and duration.

        Args:
            prices: Array of prices/equity curve

        Returns:
            Tuple of (max_drawdown, peak_idx, trough_idx)
        """
        peak = prices[0]
        peak_idx = 0
        max_dd = 0
        max_dd_peak = 0
        max_dd_trough = 0

        for i, price in enumerate(prices):
            if price > peak:
                peak = price
                peak_idx = i

            dd = (peak - price) / peak

            if dd > max_dd:
                max_dd = dd
                max_dd_peak = peak_idx
                max_dd_trough = i

        return float(max_dd), max_dd_peak, max_dd_trough

    def calculate_sharpe_ratio(
        self,
        returns: np.ndarray,
        annualize: bool = True
    ) -> float:
        """
        Calculate Sharpe ratio.

        Args:
            returns: Array of returns
            annualize: Annualize the ratio

        Returns:
            Sharpe ratio
        """
        excess_returns = returns - self.daily_rf
        mean_excess = np.mean(excess_returns)
        std_excess = np.std(excess_returns)

        if std_excess == 0:
            return 0.0

        sharpe = mean_excess / std_excess

        if annualize:
            sharpe *= np.sqrt(252)

        return float(sharpe)

    def calculate_sortino_ratio(
        self,
        returns: np.ndarray,
        annualize: bool = True
    ) -> float:
        """
        Calculate Sortino ratio (uses downside deviation).

        Better for asymmetric return distributions typical of
        tail risk strategies.

        Args:
            returns: Array of returns
            annualize: Annualize the ratio

        Returns:
            Sortino ratio
        """
        excess_returns = returns - self.daily_rf
        mean_excess = np.mean(excess_returns)

        # Downside deviation (only negative returns)
        downside_returns = excess_returns[excess_returns < 0]
        if len(downside_returns) == 0:
            return float('inf')

        downside_std = np.sqrt(np.mean(downside_returns ** 2))

        if downside_std == 0:
            return float('inf')

        sortino = mean_excess / downside_std

        if annualize:
            sortino *= np.sqrt(252)

        return float(sortino)

    def calculate_calmar_ratio(
        self,
        returns: np.ndarray,
        prices: np.ndarray
    ) -> float:
        """
        Calculate Calmar ratio (return / max drawdown).

        Args:
            returns: Array of returns
            prices: Array of prices

        Returns:
            Calmar ratio
        """
        annual_return = np.mean(returns) * 252
        max_dd, _, _ = self.calculate_max_drawdown(prices)

        if max_dd == 0:
            return float('inf')

        return float(annual_return / max_dd)

    def calculate_omega_ratio(
        self,
        returns: np.ndarray,
        threshold: float = 0.0
    ) -> float:
        """
        Calculate Omega ratio.

        Ratio of gains above threshold to losses below threshold.
        Captures entire return distribution.

        Args:
            returns: Array of returns
            threshold: Return threshold

        Returns:
            Omega ratio
        """
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]

        sum_gains = np.sum(gains)
        sum_losses = np.sum(losses)

        if sum_losses == 0:
            return float('inf')

        return float(sum_gains / sum_losses)

    def calculate_tail_metrics(
        self,
        returns: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate tail-specific metrics.

        Important for Taleb-style strategies that focus on tail events.

        Args:
            returns: Array of returns

        Returns:
            Dictionary of tail metrics
        """
        metrics = {}

        # Skewness (positive = right tail, good for long vol)
        metrics["skewness"] = float(stats.skew(returns))

        # Kurtosis (higher = fatter tails)
        metrics["kurtosis"] = float(stats.kurtosis(returns))

        # Excess kurtosis over normal distribution
        metrics["excess_kurtosis"] = metrics["kurtosis"] - 3

        # Tail ratio (95th percentile / 5th percentile in absolute terms)
        p95 = np.percentile(returns, 95)
        p5 = np.percentile(returns, 5)
        if p5 != 0:
            metrics["tail_ratio"] = abs(p95 / p5)
        else:
            metrics["tail_ratio"] = float('inf')

        # Probability of extreme moves
        std = np.std(returns)
        if std > 0:
            metrics["prob_3sigma"] = float(np.mean(np.abs(returns) > 3 * std))
            metrics["prob_5sigma"] = float(np.mean(np.abs(returns) > 5 * std))
        else:
            metrics["prob_3sigma"] = 0.0
            metrics["prob_5sigma"] = 0.0

        # Gain-to-pain ratio
        total_gains = np.sum(returns[returns > 0])
        total_losses = abs(np.sum(returns[returns < 0]))
        if total_losses > 0:
            metrics["gain_to_pain"] = float(total_gains / total_losses)
        else:
            metrics["gain_to_pain"] = float('inf')

        return metrics

    def calculate_drawdown_series(
        self,
        prices: np.ndarray
    ) -> np.ndarray:
        """
        Calculate drawdown series.

        Args:
            prices: Array of prices

        Returns:
            Array of drawdowns at each point
        """
        peak = np.maximum.accumulate(prices)
        drawdown = (peak - prices) / peak
        return drawdown

    def calculate_underwater_periods(
        self,
        prices: np.ndarray
    ) -> List[Dict]:
        """
        Calculate underwater periods (time spent in drawdown).

        Args:
            prices: Array of prices

        Returns:
            List of underwater period dictionaries
        """
        drawdowns = self.calculate_drawdown_series(prices)
        periods = []

        in_drawdown = False
        start_idx = 0
        max_dd = 0

        for i, dd in enumerate(drawdowns):
            if dd > 0 and not in_drawdown:
                # Start of drawdown
                in_drawdown = True
                start_idx = i
                max_dd = dd
            elif dd > 0 and in_drawdown:
                # Continuing drawdown
                max_dd = max(max_dd, dd)
            elif dd == 0 and in_drawdown:
                # End of drawdown
                in_drawdown = False
                periods.append({
                    "start_idx": start_idx,
                    "end_idx": i,
                    "duration": i - start_idx,
                    "max_drawdown": max_dd
                })

        # Handle ongoing drawdown
        if in_drawdown:
            periods.append({
                "start_idx": start_idx,
                "end_idx": len(drawdowns) - 1,
                "duration": len(drawdowns) - 1 - start_idx,
                "max_drawdown": max_dd
            })

        return periods

    def analyze_returns(
        self,
        returns: np.ndarray,
        prices: np.ndarray = None,
        start_date: date = None,
        end_date: date = None
    ) -> RiskReport:
        """
        Generate comprehensive risk report.

        Args:
            returns: Array of returns
            prices: Optional price series (for drawdown analysis)
            start_date: Start date of period
            end_date: End date of period

        Returns:
            RiskReport with all metrics
        """
        if prices is None:
            # Reconstruct prices from returns
            prices = np.cumprod(1 + returns) * 100

        report = RiskReport()

        # Basic statistics
        report.total_return = float(np.prod(1 + returns) - 1)
        report.annualized_return = float((1 + report.total_return) ** (252 / len(returns)) - 1)
        report.volatility = float(np.std(returns))
        report.annualized_volatility = report.volatility * np.sqrt(252)

        # Risk-adjusted returns
        report.sharpe_ratio = self.calculate_sharpe_ratio(returns)
        report.sortino_ratio = self.calculate_sortino_ratio(returns)
        report.calmar_ratio = self.calculate_calmar_ratio(returns, prices)
        report.omega_ratio = self.calculate_omega_ratio(returns)

        # Drawdown metrics
        max_dd, peak_idx, trough_idx = self.calculate_max_drawdown(prices)
        report.max_drawdown = max_dd
        report.max_drawdown_duration = trough_idx - peak_idx

        underwater = self.calculate_underwater_periods(prices)
        if underwater:
            report.avg_drawdown = float(np.mean([p["max_drawdown"] for p in underwater]))
        report.current_drawdown = float(self.calculate_drawdown_series(prices)[-1])

        # VaR/CVaR
        report.var_95 = self.calculate_var(returns, 0.95)
        report.var_99 = self.calculate_var(returns, 0.99)
        report.cvar_95 = self.calculate_cvar(returns, 0.95)
        report.cvar_99 = self.calculate_cvar(returns, 0.99)

        # Tail metrics
        tail = self.calculate_tail_metrics(returns)
        report.skewness = tail["skewness"]
        report.kurtosis = tail["kurtosis"]
        report.tail_ratio = tail["tail_ratio"]
        report.gain_to_pain_ratio = tail["gain_to_pain"]

        # Win/Loss statistics
        wins = returns[returns > 0]
        losses = returns[returns < 0]

        if len(returns) > 0:
            report.win_rate = len(wins) / len(returns)
        if len(losses) > 0 and np.sum(np.abs(losses)) > 0:
            report.profit_factor = np.sum(wins) / np.sum(np.abs(losses))
        if len(wins) > 0:
            report.avg_win = float(np.mean(wins))
        if len(losses) > 0:
            report.avg_loss = float(np.mean(np.abs(losses)))

        report.best_day = float(np.max(returns))
        report.worst_day = float(np.min(returns))

        # Period info
        report.start_date = start_date
        report.end_date = end_date
        report.trading_days = len(returns)

        return report

    def compare_to_benchmark(
        self,
        strategy_returns: np.ndarray,
        benchmark_returns: np.ndarray
    ) -> Dict[str, float]:
        """
        Compare strategy to benchmark.

        Args:
            strategy_returns: Strategy return series
            benchmark_returns: Benchmark return series

        Returns:
            Comparison metrics
        """
        # Align lengths
        min_len = min(len(strategy_returns), len(benchmark_returns))
        strat = strategy_returns[-min_len:]
        bench = benchmark_returns[-min_len:]

        comparison = {}

        # Beta
        covariance = np.cov(strat, bench)[0, 1]
        bench_variance = np.var(bench)
        comparison["beta"] = float(covariance / bench_variance) if bench_variance > 0 else 0

        # Alpha (annualized)
        strat_annual = np.mean(strat) * 252
        bench_annual = np.mean(bench) * 252
        comparison["alpha"] = float(strat_annual - comparison["beta"] * bench_annual)

        # Correlation
        comparison["correlation"] = float(np.corrcoef(strat, bench)[0, 1])

        # Information ratio
        tracking_error = np.std(strat - bench) * np.sqrt(252)
        excess_return = strat_annual - bench_annual
        comparison["information_ratio"] = float(excess_return / tracking_error) if tracking_error > 0 else 0

        # Up/Down capture
        up_periods = bench > 0
        down_periods = bench < 0

        if np.sum(up_periods) > 0:
            comparison["up_capture"] = float(np.mean(strat[up_periods]) / np.mean(bench[up_periods]))
        else:
            comparison["up_capture"] = 0

        if np.sum(down_periods) > 0:
            comparison["down_capture"] = float(np.mean(strat[down_periods]) / np.mean(bench[down_periods]))
        else:
            comparison["down_capture"] = 0

        return comparison


class OptionsGreeksAnalyzer:
    """
    Analyze portfolio Greeks for risk management.

    Important for tail risk strategies using options.
    """

    def __init__(self):
        pass

    def calculate_portfolio_greeks(
        self,
        positions: List[Dict]
    ) -> Dict[str, float]:
        """
        Calculate aggregate portfolio Greeks.

        Args:
            positions: List of position dictionaries with Greeks

        Returns:
            Portfolio-level Greeks
        """
        portfolio = {
            "delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "rho": 0.0
        }

        for pos in positions:
            multiplier = pos.get("quantity", 0) * 100  # Options multiplier

            if pos.get("delta"):
                portfolio["delta"] += pos["delta"] * multiplier
            if pos.get("gamma"):
                portfolio["gamma"] += pos["gamma"] * multiplier
            if pos.get("theta"):
                portfolio["theta"] += pos["theta"] * multiplier
            if pos.get("vega"):
                portfolio["vega"] += pos["vega"] * multiplier
            if pos.get("rho"):
                portfolio["rho"] += pos["rho"] * multiplier

        return portfolio

    def calculate_greek_exposure(
        self,
        portfolio_greeks: Dict[str, float],
        portfolio_value: float
    ) -> Dict[str, float]:
        """
        Calculate Greeks as percentage of portfolio.

        Args:
            portfolio_greeks: Aggregate Greeks
            portfolio_value: Total portfolio value

        Returns:
            Greeks as percentage exposure
        """
        if portfolio_value == 0:
            return {k: 0.0 for k in portfolio_greeks}

        return {
            f"{k}_pct": v / portfolio_value * 100
            for k, v in portfolio_greeks.items()
        }

    def stress_test_greeks(
        self,
        portfolio_greeks: Dict[str, float],
        scenarios: List[Dict]
    ) -> List[Dict]:
        """
        Stress test portfolio under various scenarios.

        Args:
            portfolio_greeks: Current Greeks
            scenarios: List of scenario dictionaries

        Returns:
            P&L estimates for each scenario
        """
        results = []

        for scenario in scenarios:
            pnl = 0.0

            # Delta impact (price move)
            if "price_change_pct" in scenario:
                pnl += portfolio_greeks["delta"] * scenario["price_change_pct"]

            # Gamma impact (convexity)
            if "price_change_pct" in scenario:
                pnl += 0.5 * portfolio_greeks["gamma"] * (scenario["price_change_pct"] ** 2)

            # Vega impact (volatility change)
            if "vol_change" in scenario:
                pnl += portfolio_greeks["vega"] * scenario["vol_change"]

            # Theta impact (time decay)
            if "days" in scenario:
                pnl += portfolio_greeks["theta"] * scenario["days"]

            results.append({
                "scenario": scenario.get("name", "Unknown"),
                "pnl": pnl,
                "parameters": scenario
            })

        return results


def generate_stress_scenarios() -> List[Dict]:
    """
    Generate common stress test scenarios for tail risk portfolios.

    Returns:
        List of scenario dictionaries
    """
    return [
        {"name": "Market Crash -20%", "price_change_pct": -0.20, "vol_change": 0.30, "days": 5},
        {"name": "Market Crash -10%", "price_change_pct": -0.10, "vol_change": 0.20, "days": 3},
        {"name": "Market Drop -5%", "price_change_pct": -0.05, "vol_change": 0.10, "days": 1},
        {"name": "Flat Market", "price_change_pct": 0.0, "vol_change": 0.0, "days": 30},
        {"name": "Market Rally +5%", "price_change_pct": 0.05, "vol_change": -0.05, "days": 5},
        {"name": "Market Melt-up +10%", "price_change_pct": 0.10, "vol_change": 0.05, "days": 10},
        {"name": "Black Swan -30%", "price_change_pct": -0.30, "vol_change": 0.50, "days": 3},
        {"name": "Vol Spike Only", "price_change_pct": -0.02, "vol_change": 0.25, "days": 1},
        {"name": "Vol Crush", "price_change_pct": 0.01, "vol_change": -0.15, "days": 7},
        {"name": "Time Decay 30 days", "price_change_pct": 0.0, "vol_change": 0.0, "days": 30},
    ]


def print_risk_report(report: RiskReport) -> str:
    """
    Format risk report for display.

    Args:
        report: RiskReport instance

    Returns:
        Formatted string
    """
    lines = [
        "=" * 60,
        "TAIL RISK STRATEGY - RISK REPORT",
        "=" * 60,
        "",
        "RETURN METRICS",
        "-" * 40,
        f"Total Return:         {report.total_return:>10.2%}",
        f"Annualized Return:    {report.annualized_return:>10.2%}",
        f"Volatility (Annual):  {report.annualized_volatility:>10.2%}",
        "",
        "RISK-ADJUSTED RETURNS",
        "-" * 40,
        f"Sharpe Ratio:         {report.sharpe_ratio:>10.2f}",
        f"Sortino Ratio:        {report.sortino_ratio:>10.2f}",
        f"Calmar Ratio:         {report.calmar_ratio:>10.2f}",
        f"Omega Ratio:          {report.omega_ratio:>10.2f}",
        "",
        "DRAWDOWN METRICS",
        "-" * 40,
        f"Maximum Drawdown:     {report.max_drawdown:>10.2%}",
        f"Max DD Duration:      {report.max_drawdown_duration:>10d} days",
        f"Current Drawdown:     {report.current_drawdown:>10.2%}",
        f"Average Drawdown:     {report.avg_drawdown:>10.2%}",
        "",
        "VALUE AT RISK",
        "-" * 40,
        f"VaR (95%):            {report.var_95:>10.2%}",
        f"VaR (99%):            {report.var_99:>10.2%}",
        f"CVaR (95%):           {report.cvar_95:>10.2%}",
        f"CVaR (99%):           {report.cvar_99:>10.2%}",
        "",
        "TAIL METRICS",
        "-" * 40,
        f"Skewness:             {report.skewness:>10.2f}",
        f"Kurtosis:             {report.kurtosis:>10.2f}",
        f"Tail Ratio:           {report.tail_ratio:>10.2f}",
        f"Gain/Pain Ratio:      {report.gain_to_pain_ratio:>10.2f}",
        "",
        "WIN/LOSS STATISTICS",
        "-" * 40,
        f"Win Rate:             {report.win_rate:>10.2%}",
        f"Profit Factor:        {report.profit_factor:>10.2f}",
        f"Average Win:          {report.avg_win:>10.2%}",
        f"Average Loss:         {report.avg_loss:>10.2%}",
        f"Best Day:             {report.best_day:>10.2%}",
        f"Worst Day:            {report.worst_day:>10.2%}",
        "",
        f"Trading Days:         {report.trading_days:>10d}",
        "=" * 60,
    ]

    return "\n".join(lines)
