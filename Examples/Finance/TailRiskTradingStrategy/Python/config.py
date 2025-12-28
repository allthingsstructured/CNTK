"""
Tail Risk Trading Strategy Configuration

Spitznagel/Taleb-inspired configuration for tail risk hedging
with focus on AI and Robotics sector.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum


class BrokerType(Enum):
    """Supported broker types."""
    ALPACA = "alpaca"
    INTERACTIVE_BROKERS = "interactive_brokers"
    PAPER = "paper"  # Paper trading for backtesting


class StrategyMode(Enum):
    """Strategy execution modes."""
    LONG_VOLATILITY = "long_volatility"      # Buy strangles/straddles
    TAIL_HEDGE = "tail_hedge"                 # OTM puts/calls only
    CONVEXITY = "convexity"                   # Maximum convexity positions
    BARBELL = "barbell"                       # Safe + risky positions


@dataclass
class AIRoboticsUniverse:
    """
    AI and Robotics stock universe for tail risk strategy.

    Categories:
    - AI Infrastructure: NVIDIA, AMD, etc.
    - AI Software: Microsoft, Google, etc.
    - Robotics: Tesla, Boston Dynamics (via Hyundai), etc.
    - AI Chips: Intel, Qualcomm, etc.
    - Automation: Rockwell, ABB, etc.
    """

    # Core AI Infrastructure - highest volatility, best for tail trades
    ai_infrastructure: List[str] = field(default_factory=lambda: [
        "NVDA",   # NVIDIA - AI chip leader
        "AMD",    # AMD - AI accelerators
        "AVGO",   # Broadcom - AI networking
        "MRVL",   # Marvell - AI infrastructure
        "ARM",    # ARM Holdings - chip architecture
    ])

    # AI Software & Cloud - large caps with options liquidity
    ai_software: List[str] = field(default_factory=lambda: [
        "MSFT",   # Microsoft - Azure AI, OpenAI partner
        "GOOGL",  # Alphabet - DeepMind, Gemini
        "META",   # Meta - LLaMA, AI research
        "AMZN",   # Amazon - AWS AI services
        "CRM",    # Salesforce - Einstein AI
        "PLTR",   # Palantir - AI analytics
        "SNOW",   # Snowflake - AI data platform
        "AI",     # C3.ai - Enterprise AI
    ])

    # Robotics & Autonomous Systems
    robotics: List[str] = field(default_factory=lambda: [
        "TSLA",   # Tesla - Optimus robot, FSD
        "ISRG",   # Intuitive Surgical - surgical robots
        "ROK",    # Rockwell Automation
        "ABB",    # ABB Ltd - industrial robots
        "FANUY",  # Fanuc - robotics leader
        "IRBT",   # iRobot - consumer robotics
        "PATH",   # UiPath - RPA software
    ])

    # AI Semiconductor
    ai_semiconductor: List[str] = field(default_factory=lambda: [
        "INTC",   # Intel - AI chips
        "QCOM",   # Qualcomm - edge AI
        "MU",     # Micron - AI memory
        "AMAT",   # Applied Materials - chip equipment
        "LRCX",   # Lam Research - chip equipment
        "ASML",   # ASML - lithography
        "TSM",    # TSMC - chip manufacturing
    ])

    # ETFs for broad AI/Robotics exposure
    sector_etfs: List[str] = field(default_factory=lambda: [
        "BOTZ",   # Global X Robotics & AI ETF
        "ROBO",   # ROBO Global Robotics ETF
        "ARKQ",   # ARK Autonomous Tech & Robotics
        "AIQ",    # Global X AI & Technology ETF
        "SMH",    # VanEck Semiconductor ETF
        "SOXX",   # iShares Semiconductor ETF
    ])

    # Market indices for hedging
    indices: List[str] = field(default_factory=lambda: [
        "SPY",    # S&P 500 ETF
        "QQQ",    # Nasdaq 100 ETF
        "IWM",    # Russell 2000 ETF
        "VIX",    # Volatility Index (for reference)
    ])

    def get_all_symbols(self) -> List[str]:
        """Get all tradeable symbols."""
        return (
            self.ai_infrastructure +
            self.ai_software +
            self.robotics +
            self.ai_semiconductor +
            self.sector_etfs +
            self.indices
        )

    def get_high_beta_symbols(self) -> List[str]:
        """Get highest beta symbols for maximum tail exposure."""
        return self.ai_infrastructure + ["TSLA", "PLTR", "AI", "PATH"]

    def get_liquid_options_symbols(self) -> List[str]:
        """Get symbols with most liquid options markets."""
        return [
            "NVDA", "AMD", "TSLA", "MSFT", "GOOGL", "META", "AMZN",
            "SPY", "QQQ", "SMH", "SOXX"
        ]


@dataclass
class TailRiskConfig:
    """
    Main configuration for the tail risk trading strategy.

    Based on Nassim Taleb's barbell strategy and Mark Spitznagel's
    tail hedging approach from Universa Investments.
    """

    # Broker configuration
    broker_type: BrokerType = BrokerType.PAPER
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    base_url: Optional[str] = None  # For paper trading endpoints

    # Strategy mode
    strategy_mode: StrategyMode = StrategyMode.LONG_VOLATILITY

    # Portfolio allocation (Taleb's barbell)
    # 85-90% in safe assets, 10-15% in speculative tail bets
    safe_allocation: float = 0.85          # Treasury/cash allocation
    speculative_allocation: float = 0.15   # Tail risk allocation

    # Options parameters for tail trades
    min_days_to_expiry: int = 30           # Minimum DTE
    max_days_to_expiry: int = 90           # Maximum DTE
    target_days_to_expiry: int = 45        # Target DTE for new positions

    # Strike selection for OTM options (as % from current price)
    put_strike_otm_pct: float = 0.15       # 15% OTM puts
    call_strike_otm_pct: float = 0.15      # 15% OTM calls
    strangle_width: float = 0.10           # Width for strangles

    # Position sizing
    max_position_pct: float = 0.02         # Max 2% per single position
    max_sector_exposure: float = 0.05      # Max 5% per sector
    max_single_name: float = 0.03          # Max 3% single stock

    # Greeks limits
    target_delta: float = 0.10             # Target delta for OTM options
    max_delta_per_position: float = 0.15   # Maximum delta
    min_gamma: float = 0.01                # Minimum gamma (convexity)
    max_theta_daily: float = -0.005        # Max daily theta decay (0.5%)

    # Volatility parameters
    min_iv_percentile: int = 20            # Don't buy when IV < 20th percentile
    max_iv_percentile: int = 80            # Don't buy when IV > 80th percentile
    target_iv_rank: float = 0.35           # Ideal IV rank for entry

    # Risk management
    stop_loss_pct: float = 0.50            # Cut position at 50% loss
    take_profit_pct: float = 3.00          # Take profit at 300% gain
    max_portfolio_risk: float = 0.10       # Max 10% portfolio at risk

    # Rebalancing
    rebalance_frequency_days: int = 7      # Weekly rebalancing
    roll_days_before_expiry: int = 14      # Roll 2 weeks before expiry

    # Execution
    limit_order_offset_pct: float = 0.02   # 2% offset for limit orders
    max_slippage_pct: float = 0.05         # Maximum acceptable slippage

    # Universe
    universe: AIRoboticsUniverse = field(default_factory=AIRoboticsUniverse)


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""

    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    initial_capital: float = 100000.0
    commission_per_contract: float = 0.65
    slippage_model: str = "percentage"  # 'percentage' or 'fixed'
    slippage_value: float = 0.01        # 1% or $0.01

    # Benchmark
    benchmark_symbol: str = "SPY"

    # Risk-free rate for Sharpe calculation
    risk_free_rate: float = 0.05  # 5% annual


# Default configurations for different risk profiles

CONSERVATIVE_CONFIG = TailRiskConfig(
    safe_allocation=0.90,
    speculative_allocation=0.10,
    put_strike_otm_pct=0.20,
    call_strike_otm_pct=0.20,
    max_position_pct=0.01,
    strategy_mode=StrategyMode.TAIL_HEDGE,
)

MODERATE_CONFIG = TailRiskConfig(
    safe_allocation=0.85,
    speculative_allocation=0.15,
    put_strike_otm_pct=0.15,
    call_strike_otm_pct=0.15,
    max_position_pct=0.02,
    strategy_mode=StrategyMode.LONG_VOLATILITY,
)

AGGRESSIVE_CONFIG = TailRiskConfig(
    safe_allocation=0.75,
    speculative_allocation=0.25,
    put_strike_otm_pct=0.10,
    call_strike_otm_pct=0.10,
    max_position_pct=0.03,
    strategy_mode=StrategyMode.CONVEXITY,
)
