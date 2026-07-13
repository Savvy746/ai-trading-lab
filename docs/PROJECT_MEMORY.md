# AI Trading Lab Project Memory

## Objective

Build an educational and eventually production-quality market research,
backtesting, paper-trading, and AI-assisted investment analysis platform.

## Current stage

Version 0.1 has been completed.

The application currently:

- Downloads SPY data with yfinance.
- Calculates 20-day and 50-day simple moving averages.
- Generates entry and exit signals.
- Displays the price and signal chart.
- Calculates SPY buy-and-hold return.

## Current technology

- macOS
- Python 3.12
- uv
- pandas
- NumPy
- Matplotlib
- yfinance
- VS Code

## Current commands

Run the application:

```bash
uv run python main.py