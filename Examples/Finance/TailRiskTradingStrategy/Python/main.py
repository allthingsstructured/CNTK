#!/usr/bin/env python3
"""
Tail Risk Trading Strategy - Main Execution Script

Spitznagel/Taleb-inspired tail risk hedging strategy focused on
AI and Robotics sector using options for asymmetric payoffs.

Usage:
    # Run backtest
    python main.py backtest

    # Run paper trading
    python main.py paper --broker alpaca

    # Run live trading (with confirmation)
    python main.py live --broker alpaca --confirm

    # Analyze portfolio
    python main.py analyze

    # Generate signals only
    python main.py signals

Example:
    export ALPACA_API_KEY=your_key
    export ALPACA_API_SECRET=your_secret
    python main.py paper --broker alpaca
"""

import argparse
import logging
import os
import sys
from datetime import datetime, date, timedelta
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
from broker_api import create_broker, BrokerAPI
from data_loader import create_data_loader, DataLoader
from tail_risk_strategy import TailRiskStrategy, create_strategy
from backtester import (
    TailRiskBacktester,
    print_backtest_summary,
    run_monte_carlo_backtest
)
from risk_metrics import RiskAnalyzer, print_risk_report, generate_stress_scenarios

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('tail_risk_strategy.log')
    ]
)
logger = logging.getLogger(__name__)


def get_config_from_args(args) -> TailRiskConfig:
    """Create configuration from command line arguments."""
    # Start with preset if specified
    if args.preset == "conservative":
        config = CONSERVATIVE_CONFIG
    elif args.preset == "aggressive":
        config = AGGRESSIVE_CONFIG
    else:
        config = MODERATE_CONFIG

    # Override with command line args
    if args.broker:
        broker_map = {
            "alpaca": BrokerType.ALPACA,
            "ibkr": BrokerType.INTERACTIVE_BROKERS,
            "paper": BrokerType.PAPER
        }
        config.broker_type = broker_map.get(args.broker, BrokerType.PAPER)

    if args.mode:
        mode_map = {
            "volatility": StrategyMode.LONG_VOLATILITY,
            "hedge": StrategyMode.TAIL_HEDGE,
            "convexity": StrategyMode.CONVEXITY,
            "barbell": StrategyMode.BARBELL
        }
        config.strategy_mode = mode_map.get(args.mode, StrategyMode.LONG_VOLATILITY)

    # API credentials from environment or args
    config.api_key = args.api_key or os.environ.get("ALPACA_API_KEY")
    config.api_secret = args.api_secret or os.environ.get("ALPACA_API_SECRET")

    if args.allocation:
        config.speculative_allocation = args.allocation / 100

    return config


def run_backtest(args):
    """Run historical backtest."""
    logger.info("Starting backtest...")

    config = get_config_from_args(args)

    backtest_config = BacktestConfig(
        start_date=args.start_date or "2020-01-01",
        end_date=args.end_date or datetime.now().strftime("%Y-%m-%d"),
        initial_capital=args.capital or 100000,
        benchmark_symbol=args.benchmark or "SPY"
    )

    # Get symbols to trade
    if args.symbols:
        symbols = args.symbols.split(",")
    else:
        universe = AIRoboticsUniverse()
        symbols = universe.get_liquid_options_symbols()[:args.num_symbols or 5]

    logger.info(f"Backtesting {len(symbols)} symbols: {symbols}")

    backtester = TailRiskBacktester(config, backtest_config)
    result = backtester.run(symbols)

    # Print results
    print("\n" + print_backtest_summary(result))

    # Run Monte Carlo if requested
    if args.monte_carlo:
        logger.info(f"Running {args.monte_carlo} Monte Carlo simulations...")
        mc_results = run_monte_carlo_backtest(
            config, backtest_config,
            n_simulations=args.monte_carlo,
            symbols=symbols
        )
        print("\nMONTE CARLO ANALYSIS")
        print("-" * 40)
        print(f"Simulations:          {mc_results['n_simulations']:>10d}")
        print(f"Mean Return:          {mc_results['return_mean']*100:>10.1f}%")
        print(f"Std Dev Return:       {mc_results['return_std']*100:>10.1f}%")
        print(f"5th Percentile:       {mc_results['return_5th']*100:>10.1f}%")
        print(f"95th Percentile:      {mc_results['return_95th']*100:>10.1f}%")
        print(f"Mean Sharpe:          {mc_results['sharpe_mean']:>10.2f}")
        print(f"Worst Max Drawdown:   {mc_results['max_drawdown_worst']*100:>10.1f}%")
        print(f"P(Positive Return):   {mc_results['probability_positive']*100:>10.1f}%")

    return result


def run_paper_trading(args):
    """Run paper trading simulation."""
    logger.info("Starting paper trading...")

    config = get_config_from_args(args)
    config.broker_type = BrokerType.PAPER

    # Create components
    broker = create_broker(config)
    data_loader = create_data_loader("yahoo")
    strategy = create_strategy(config, broker, data_loader)

    # Connect to broker
    if not broker.connect():
        logger.error("Failed to connect to paper broker")
        return

    try:
        # Get symbols
        if args.symbols:
            symbols = args.symbols.split(",")
        else:
            symbols = config.universe.get_liquid_options_symbols()[:5]

        logger.info(f"Paper trading {len(symbols)} symbols: {symbols}")

        # Generate and execute signals
        signals = strategy.generate_signals(symbols)

        print("\n" + "=" * 60)
        print("TAIL RISK STRATEGY - PAPER TRADING")
        print("=" * 60)
        print(f"\nGenerated {len(signals)} signals:")

        for signal in signals[:10]:  # Top 10 signals
            print(f"\n{signal.symbol}: {signal.signal_type}")
            print(f"  Strength: {signal.strength:.1%}")
            print(f"  Rationale: {signal.rationale}")

            if args.execute:
                orders = strategy.execute_signal(signal)
                for order in orders:
                    print(f"  Order: {order.order_id} - {order.status.value}")

        # Show portfolio summary
        summary = strategy.get_portfolio_summary()
        print("\n" + "-" * 40)
        print("PORTFOLIO SUMMARY")
        print("-" * 40)
        print(f"Portfolio Value:      ${summary['account']['portfolio_value']:,.2f}")
        print(f"Cash:                 ${summary['account']['cash']:,.2f}")
        print(f"Tail Risk Allocation: {summary['tail_risk_allocation']['allocation_pct']:.1f}%")
        print(f"Target Allocation:    {summary['target_allocation_pct']:.1f}%")
        print(f"Active Positions:     {summary['num_positions']}")

    finally:
        broker.disconnect()


def run_live_trading(args):
    """Run live trading (with safety checks)."""
    if not args.confirm:
        print("ERROR: Live trading requires --confirm flag")
        print("This will use REAL money. Are you sure?")
        return

    logger.info("Starting LIVE trading...")
    logger.warning("CAUTION: Using real money!")

    config = get_config_from_args(args)

    if not config.api_key or not config.api_secret:
        print("ERROR: API credentials required for live trading")
        print("Set ALPACA_API_KEY and ALPACA_API_SECRET environment variables")
        return

    # Create components
    broker = create_broker(config)
    data_loader = create_data_loader("yahoo")
    strategy = create_strategy(config, broker, data_loader)

    # Connect to broker
    if not broker.connect():
        logger.error("Failed to connect to broker")
        return

    try:
        # Show account info first
        account = broker.get_account_info()
        print("\n" + "=" * 60)
        print("TAIL RISK STRATEGY - LIVE TRADING")
        print("=" * 60)
        print(f"\nAccount: {account.account_id}")
        print(f"Portfolio Value: ${account.portfolio_value:,.2f}")
        print(f"Buying Power: ${account.buying_power:,.2f}")
        print(f"Options Level: {account.options_level}")

        # Get current positions
        positions = broker.get_positions()
        print(f"\nCurrent Positions: {len(positions)}")

        # Generate signals
        symbols = config.universe.get_liquid_options_symbols()[:5]
        signals = strategy.generate_signals(symbols)

        print(f"\nGenerated {len(signals)} signals")

        for signal in signals[:5]:
            print(f"\n{signal.symbol}: {signal.signal_type} (strength: {signal.strength:.1%})")
            print(f"  {signal.rationale}")

            # Confirm each trade
            if args.auto_execute:
                response = "y"
            else:
                response = input("  Execute? (y/n): ")

            if response.lower() == "y":
                orders = strategy.execute_signal(signal)
                for order in orders:
                    print(f"  Executed: {order.order_id} - {order.status.value}")

        # Show updated summary
        summary = strategy.get_portfolio_summary()
        print("\n" + "-" * 40)
        print("UPDATED PORTFOLIO")
        print("-" * 40)
        print(f"Portfolio Value: ${summary['account']['portfolio_value']:,.2f}")
        print(f"Tail Risk Allocation: {summary['tail_risk_allocation']['allocation_pct']:.1f}%")

    finally:
        broker.disconnect()


def analyze_portfolio(args):
    """Analyze current portfolio risk."""
    logger.info("Analyzing portfolio...")

    config = get_config_from_args(args)
    broker = create_broker(config)
    data_loader = create_data_loader("yahoo")
    strategy = create_strategy(config, broker, data_loader)

    if not broker.connect():
        logger.error("Failed to connect to broker")
        return

    try:
        # Get portfolio summary
        summary = strategy.get_portfolio_summary()

        print("\n" + "=" * 60)
        print("TAIL RISK PORTFOLIO ANALYSIS")
        print("=" * 60)

        print("\nACCOUNT OVERVIEW")
        print("-" * 40)
        print(f"Portfolio Value:      ${summary['account']['portfolio_value']:,.2f}")
        print(f"Cash:                 ${summary['account']['cash']:,.2f}")
        print(f"Buying Power:         ${summary['account']['buying_power']:,.2f}")

        print("\nTAIL RISK ALLOCATION")
        print("-" * 40)
        alloc = summary['tail_risk_allocation']
        print(f"Total Premium Paid:   ${alloc['total_premium_paid']:,.2f}")
        print(f"Current Value:        ${alloc['current_value']:,.2f}")
        print(f"P&L:                  ${alloc['pnl']:,.2f} ({alloc['pnl_pct']:.1f}%)")
        print(f"Current Allocation:   {alloc['allocation_pct']:.1f}%")
        print(f"Target Allocation:    {summary['target_allocation_pct']:.1f}%")

        print("\nPOSITIONS")
        print("-" * 40)
        for pos in summary['positions']:
            print(f"\n{pos['symbol']} ({pos['type']})")
            print(f"  Entry: {pos['entry_date']}")
            print(f"  Expiration: {pos['expiration']} ({pos['days_to_expiry']} days)")
            print(f"  Cost: ${pos['cost']:,.2f}")
            print(f"  Value: ${pos['current_value']:,.2f}")
            print(f"  P&L: ${pos['pnl']:,.2f} ({pos['pnl_pct']:.1f}%)")

        # Stress test
        from risk_metrics import OptionsGreeksAnalyzer, generate_stress_scenarios
        print("\nSTRESS TEST SCENARIOS")
        print("-" * 40)

        scenarios = generate_stress_scenarios()
        greeks_analyzer = OptionsGreeksAnalyzer()

        # Get portfolio greeks (simplified estimate)
        portfolio_greeks = {
            "delta": 0,
            "gamma": alloc['total_premium_paid'] * 0.001,  # Rough estimate
            "theta": -alloc['total_premium_paid'] * 0.01,
            "vega": alloc['total_premium_paid'] * 0.05
        }

        stress_results = greeks_analyzer.stress_test_greeks(portfolio_greeks, scenarios)

        for result in stress_results:
            pnl_str = f"${result['pnl']:+,.0f}" if result['pnl'] >= 0 else f"${result['pnl']:,.0f}"
            print(f"  {result['scenario']:<25} {pnl_str:>15}")

    finally:
        broker.disconnect()


def generate_signals(args):
    """Generate trading signals without executing."""
    logger.info("Generating signals...")

    config = get_config_from_args(args)
    broker = create_broker(config)
    data_loader = create_data_loader("yahoo")
    strategy = create_strategy(config, broker, data_loader)

    if not broker.connect():
        logger.error("Failed to connect to broker")
        return

    try:
        # Get symbols
        if args.symbols:
            symbols = args.symbols.split(",")
        else:
            symbols = config.universe.get_liquid_options_symbols()

        # Filter by sector if specified
        if args.sector:
            universe = AIRoboticsUniverse()
            sector_map = {
                "infrastructure": universe.ai_infrastructure,
                "software": universe.ai_software,
                "robotics": universe.robotics,
                "semiconductor": universe.ai_semiconductor,
                "etf": universe.sector_etfs
            }
            symbols = sector_map.get(args.sector, symbols)

        logger.info(f"Analyzing {len(symbols)} symbols")

        signals = strategy.generate_signals(symbols)

        print("\n" + "=" * 60)
        print("TAIL RISK TRADING SIGNALS")
        print("=" * 60)
        print(f"\nGenerated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Strategy Mode: {config.strategy_mode.value}")
        print(f"Symbols Analyzed: {len(symbols)}")
        print(f"Signals Generated: {len(signals)}")

        print("\nTOP SIGNALS")
        print("-" * 60)

        for i, signal in enumerate(signals[:20], 1):
            strength_bar = "█" * int(signal.strength * 10) + "░" * (10 - int(signal.strength * 10))
            print(f"\n{i}. {signal.symbol}")
            print(f"   Type: {signal.signal_type}")
            print(f"   Strength: [{strength_bar}] {signal.strength:.0%}")
            print(f"   {signal.rationale}")

            if signal.contracts:
                for contract in signal.contracts:
                    opt_type = "PUT" if contract.option_type == OptionType.PUT else "CALL"
                    print(f"   -> {opt_type} ${contract.strike:.0f} exp {contract.expiration}")

    finally:
        broker.disconnect()


def show_universe(args):
    """Display the AI/Robotics stock universe."""
    universe = AIRoboticsUniverse()

    print("\n" + "=" * 60)
    print("AI & ROBOTICS STOCK UNIVERSE")
    print("=" * 60)

    print("\nAI INFRASTRUCTURE")
    print("-" * 40)
    for symbol in universe.ai_infrastructure:
        print(f"  {symbol}")

    print("\nAI SOFTWARE & CLOUD")
    print("-" * 40)
    for symbol in universe.ai_software:
        print(f"  {symbol}")

    print("\nROBOTICS & AUTOMATION")
    print("-" * 40)
    for symbol in universe.robotics:
        print(f"  {symbol}")

    print("\nAI SEMICONDUCTOR")
    print("-" * 40)
    for symbol in universe.ai_semiconductor:
        print(f"  {symbol}")

    print("\nSECTOR ETFs")
    print("-" * 40)
    for symbol in universe.sector_etfs:
        print(f"  {symbol}")

    print("\nINDICES")
    print("-" * 40)
    for symbol in universe.indices:
        print(f"  {symbol}")

    all_symbols = universe.get_all_symbols()
    liquid = universe.get_liquid_options_symbols()
    high_beta = universe.get_high_beta_symbols()

    print(f"\nTotal Symbols: {len(all_symbols)}")
    print(f"Liquid Options: {len(liquid)}")
    print(f"High Beta: {len(high_beta)}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Tail Risk Trading Strategy - Spitznagel/Taleb Style",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run backtest with default settings
  python main.py backtest

  # Backtest specific symbols
  python main.py backtest --symbols NVDA,TSLA,AMD --start-date 2022-01-01

  # Run Monte Carlo simulation
  python main.py backtest --monte-carlo 100

  # Paper trading with Alpaca
  python main.py paper --broker alpaca

  # Generate signals only
  python main.py signals --sector robotics

  # Analyze portfolio
  python main.py analyze --broker alpaca

  # Show stock universe
  python main.py universe
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Backtest command
    backtest_parser = subparsers.add_parser("backtest", help="Run historical backtest")
    backtest_parser.add_argument("--start-date", help="Start date (YYYY-MM-DD)")
    backtest_parser.add_argument("--end-date", help="End date (YYYY-MM-DD)")
    backtest_parser.add_argument("--capital", type=float, help="Initial capital")
    backtest_parser.add_argument("--benchmark", default="SPY", help="Benchmark symbol")
    backtest_parser.add_argument("--monte-carlo", type=int, help="Number of Monte Carlo simulations")
    backtest_parser.add_argument("--num-symbols", type=int, help="Number of symbols to trade")

    # Paper trading command
    paper_parser = subparsers.add_parser("paper", help="Run paper trading")
    paper_parser.add_argument("--execute", action="store_true", help="Execute signals")

    # Live trading command
    live_parser = subparsers.add_parser("live", help="Run live trading")
    live_parser.add_argument("--confirm", action="store_true", help="Confirm live trading")
    live_parser.add_argument("--auto-execute", action="store_true", help="Auto-execute without confirmation")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze portfolio")

    # Signals command
    signals_parser = subparsers.add_parser("signals", help="Generate trading signals")
    signals_parser.add_argument("--sector", choices=["infrastructure", "software", "robotics", "semiconductor", "etf"],
                                help="Filter by sector")

    # Universe command
    universe_parser = subparsers.add_parser("universe", help="Show stock universe")

    # Common arguments for all commands
    for subparser in [backtest_parser, paper_parser, live_parser, analyze_parser, signals_parser]:
        subparser.add_argument("--broker", choices=["alpaca", "ibkr", "paper"], default="paper",
                              help="Broker to use")
        subparser.add_argument("--preset", choices=["conservative", "moderate", "aggressive"],
                              default="moderate", help="Risk preset")
        subparser.add_argument("--mode", choices=["volatility", "hedge", "convexity", "barbell"],
                              help="Strategy mode")
        subparser.add_argument("--symbols", help="Comma-separated symbols to trade")
        subparser.add_argument("--allocation", type=float, help="Tail risk allocation percentage")
        subparser.add_argument("--api-key", help="Broker API key")
        subparser.add_argument("--api-secret", help="Broker API secret")
        subparser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    # Set logging level
    if hasattr(args, 'verbose') and args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Route to appropriate command
    if args.command == "backtest":
        run_backtest(args)
    elif args.command == "paper":
        run_paper_trading(args)
    elif args.command == "live":
        run_live_trading(args)
    elif args.command == "analyze":
        analyze_portfolio(args)
    elif args.command == "signals":
        generate_signals(args)
    elif args.command == "universe":
        show_universe(args)


if __name__ == "__main__":
    main()
