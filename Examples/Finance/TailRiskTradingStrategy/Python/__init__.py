"""
Tail Risk Trading Strategy

A Spitznagel/Taleb-inspired tail risk hedging strategy
focused on AI and Robotics sector using options.

Key Components:
- config: Strategy configuration and stock universe
- broker_api: Unified broker interface (Alpaca, IBKR, Paper)
- data_loader: Market data and options chain fetching
- tail_risk_strategy: Core strategy implementation
- risk_metrics: VaR, CVaR, drawdown, and performance analytics
- backtester: Historical simulation engine
- main: Command-line interface

Example Usage:
    from config import TailRiskConfig, MODERATE_CONFIG
    from broker_api import create_broker
    from data_loader import create_data_loader
    from tail_risk_strategy import create_strategy

    config = MODERATE_CONFIG
    broker = create_broker(config)
    data_loader = create_data_loader("yahoo")
    strategy = create_strategy(config, broker, data_loader)

    broker.connect()
    signals = strategy.generate_signals()
    for signal in signals:
        strategy.execute_signal(signal)
    broker.disconnect()
"""

from config import (
    TailRiskConfig,
    BacktestConfig,
    BrokerType,
    StrategyMode,
    AIRoboticsUniverse,
    CONSERVATIVE_CONFIG,
    MODERATE_CONFIG,
    AGGRESSIVE_CONFIG
)

from broker_api import (
    BrokerAPI,
    AlpacaBroker,
    InteractiveBrokersBroker,
    PaperBroker,
    create_broker,
    OptionContract,
    OptionType,
    OrderSide,
    OrderType,
    Position,
    Order
)

from data_loader import (
    DataLoader,
    YahooFinanceLoader,
    create_data_loader,
    OHLCV,
    VolatilityData
)

from tail_risk_strategy import (
    TailRiskStrategy,
    TailRiskPosition,
    TradeSignal,
    create_strategy
)

from risk_metrics import (
    RiskAnalyzer,
    RiskReport,
    OptionsGreeksAnalyzer,
    print_risk_report,
    generate_stress_scenarios
)

from backtester import (
    TailRiskBacktester,
    BacktestResult,
    print_backtest_summary,
    run_monte_carlo_backtest,
    BlackScholes
)

__version__ = "1.0.0"
__author__ = "CNTK Finance Examples"
