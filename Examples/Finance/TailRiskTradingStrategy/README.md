# Tail Risk Trading Strategy

A **Spitznagel/Taleb-inspired** tail risk hedging strategy focused on **AI and Robotics** sector using options for asymmetric payoffs.

## Overview

This strategy implements the core concepts from:
- **Nassim Taleb's** barbell strategy and antifragility principles
- **Mark Spitznagel's** Universa Investments tail hedging approach
- Long volatility and convexity harvesting techniques

### Key Concepts

1. **Tail Risk Hedging**: Profit from large market moves (black swan events)
2. **Barbell Portfolio**: 85-90% safe assets + 10-15% speculative tail bets
3. **Convexity**: Asymmetric payoffs - small losses, large potential gains
4. **Long Volatility**: Buy options to benefit from volatility spikes

## Features

- **Multi-broker support**: Alpaca, Interactive Brokers, Paper Trading
- **AI/Robotics Focus**: Curated universe of AI, robotics, and semiconductor stocks
- **Options Trading**: Strangles, straddles, and single-leg strategies
- **Risk Analytics**: VaR, CVaR, Sharpe, Sortino, max drawdown
- **Backtesting**: Historical simulation with Black-Scholes pricing
- **Monte Carlo**: Robustness testing across parameter variations

## Installation

### Prerequisites

```bash
# Core dependencies
pip install numpy scipy pandas

# Data sources
pip install yfinance

# Broker APIs (optional)
pip install alpaca-py    # For Alpaca
pip install ib_insync    # For Interactive Brokers
```

### Quick Start

```bash
cd Examples/Finance/TailRiskTradingStrategy/Python

# Run backtest
python main.py backtest

# Generate signals
python main.py signals

# Paper trading
python main.py paper --execute

# Show stock universe
python main.py universe
```

## Strategy Modes

### 1. Long Volatility (Default)
Buy OTM strangles (puts + calls) to profit from large moves in either direction.

```bash
python main.py signals --mode volatility
```

### 2. Tail Hedge
Buy deep OTM puts only for crash protection.

```bash
python main.py signals --mode hedge
```

### 3. Convexity
Maximum gamma positions for highest convexity exposure.

```bash
python main.py signals --mode convexity
```

### 4. Barbell
Classic Taleb barbell with safe + risky allocation.

```bash
python main.py signals --mode barbell
```

## AI & Robotics Universe

The strategy focuses on high-volatility AI and robotics stocks:

### AI Infrastructure
- NVDA (NVIDIA) - AI chip leader
- AMD - AI accelerators
- AVGO (Broadcom) - AI networking
- ARM - Chip architecture

### AI Software
- MSFT (Microsoft) - Azure AI, OpenAI partner
- GOOGL (Alphabet) - DeepMind, Gemini
- META - LLaMA, AI research
- PLTR (Palantir) - AI analytics

### Robotics
- TSLA (Tesla) - Optimus robot, FSD
- ISRG (Intuitive Surgical) - Surgical robots
- PATH (UiPath) - RPA software

### Sector ETFs
- BOTZ - Global X Robotics & AI ETF
- ROBO - ROBO Global Robotics ETF
- SMH - VanEck Semiconductor ETF

## Configuration

### Risk Presets

```python
# Conservative: 10% tail allocation, 20% OTM
python main.py backtest --preset conservative

# Moderate (default): 15% allocation, 15% OTM
python main.py backtest --preset moderate

# Aggressive: 25% allocation, 10% OTM
python main.py backtest --preset aggressive
```

### Custom Configuration

```python
from config import TailRiskConfig, StrategyMode

config = TailRiskConfig(
    strategy_mode=StrategyMode.LONG_VOLATILITY,
    speculative_allocation=0.15,  # 15% in tail bets
    put_strike_otm_pct=0.15,      # 15% OTM puts
    call_strike_otm_pct=0.15,     # 15% OTM calls
    target_days_to_expiry=45,     # 45 DTE target
    max_position_pct=0.02,        # Max 2% per position
    stop_loss_pct=0.50,           # 50% stop loss
    take_profit_pct=3.00,         # 300% take profit
)
```

## Broker Integration

### Alpaca (Recommended for beginners)

```bash
export ALPACA_API_KEY=your_key
export ALPACA_API_SECRET=your_secret

# Paper trading
python main.py paper --broker alpaca --execute

# Live trading (requires confirmation)
python main.py live --broker alpaca --confirm
```

### Interactive Brokers

Requires TWS or IB Gateway running locally.

```bash
python main.py paper --broker ibkr
```

## Backtesting

### Basic Backtest

```bash
python main.py backtest \
    --start-date 2020-01-01 \
    --end-date 2024-12-31 \
    --capital 100000
```

### Monte Carlo Simulation

```bash
python main.py backtest --monte-carlo 100
```

### Custom Symbols

```bash
python main.py backtest --symbols NVDA,TSLA,AMD,MSFT,GOOGL
```

## Risk Metrics

The strategy provides comprehensive risk analytics:

### Return Metrics
- Total Return, Annualized Return
- Volatility (daily and annualized)

### Risk-Adjusted Returns
- **Sharpe Ratio**: Return per unit of risk
- **Sortino Ratio**: Return per unit of downside risk
- **Calmar Ratio**: Return / Max Drawdown
- **Omega Ratio**: Probability-weighted gains/losses

### Tail Risk Metrics
- **VaR (95%, 99%)**: Value at Risk
- **CVaR / Expected Shortfall**: Average loss in tail
- **Skewness**: Return distribution asymmetry
- **Kurtosis**: Fat-tailedness

### Drawdown Metrics
- Maximum Drawdown
- Drawdown Duration
- Underwater Periods

## Example Output

```
============================================================
TAIL RISK STRATEGY - BACKTEST RESULTS
============================================================

Period: 2020-01-01 to 2024-12-31
Initial Capital: $100,000.00
Final Equity: $127,450.00

TRADE SUMMARY
----------------------------------------
Total Trades:              156
Winning Trades:             42
Losing Trades:             114
Win Rate:                26.9%
Total P&L:           $27,450.00

RISK METRICS
----------------------------------------
Sharpe Ratio:             0.85
Sortino Ratio:            1.23
Max Drawdown:           18.5%
VaR (95%):               2.3%
CVaR (95%):              3.8%
```

## Architecture

```
TailRiskTradingStrategy/
├── Python/
│   ├── __init__.py          # Package exports
│   ├── config.py            # Configuration & universe
│   ├── broker_api.py        # Broker abstraction layer
│   ├── data_loader.py       # Market data fetching
│   ├── tail_risk_strategy.py # Core strategy logic
│   ├── risk_metrics.py      # Risk analytics
│   ├── backtester.py        # Historical simulation
│   └── main.py              # CLI interface
├── Data/                    # Historical data cache
├── Models/                  # Saved models (if any)
└── README.md               # This file
```

## API Reference

### Core Classes

```python
# Configuration
from config import TailRiskConfig, AIRoboticsUniverse

# Broker
from broker_api import create_broker, AlpacaBroker

# Strategy
from tail_risk_strategy import TailRiskStrategy, create_strategy

# Risk Analysis
from risk_metrics import RiskAnalyzer, RiskReport

# Backtesting
from backtester import TailRiskBacktester, BacktestResult
```

### Workflow Example

```python
from config import MODERATE_CONFIG
from broker_api import create_broker
from data_loader import create_data_loader
from tail_risk_strategy import create_strategy

# Setup
config = MODERATE_CONFIG
broker = create_broker(config)
data_loader = create_data_loader("yahoo")
strategy = create_strategy(config, broker, data_loader)

# Connect and trade
broker.connect()

# Generate signals
signals = strategy.generate_signals()
for signal in signals[:5]:
    print(f"{signal.symbol}: {signal.signal_type} ({signal.strength:.0%})")
    orders = strategy.execute_signal(signal)

# Check portfolio
summary = strategy.get_portfolio_summary()
print(f"Allocation: {summary['tail_risk_allocation']['allocation_pct']:.1f}%")

broker.disconnect()
```

## References

1. Taleb, N.N. (2012). *Antifragile: Things That Gain from Disorder*
2. Taleb, N.N. (2007). *The Black Swan*
3. Spitznagel, M. (2013). *The Dao of Capital*
4. Spitznagel, M. (2021). *Safe Haven: Investing for Financial Storms*

## Disclaimer

**This software is for educational purposes only.**

- Options trading involves significant risk of loss
- Past performance does not guarantee future results
- This is not financial advice
- Always consult a qualified financial advisor
- Paper trade extensively before using real money

## License

Part of CNTK (Microsoft Cognitive Toolkit) Examples.
