from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

TICKER = "SPY"
START_DATE = "2015-01-01"

SHORT_WINDOW = 20
LONG_WINDOW = 50

INITIAL_CAPITAL = 10_000.0

# 0.0005 = 0.05% cost whenever the position changes.
TRADING_COST_RATE = 0.0005

# Approximate number of US stock-market trading days per year.
TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------
# Market data
# ---------------------------------------------------------

def download_market_data(
    ticker: str,
    start_date: str,
) -> pd.DataFrame:
    """
    Download daily historical market data using yfinance.

    The downloaded prices are adjusted for events such as stock
    splits and distributions because auto_adjust=True.
    """
    print(f"Downloading data for {ticker}...")

    data = yf.download(
        ticker,
        start=start_date,
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError(
            f"No market data was returned for ticker {ticker}."
        )

    # Some yfinance versions return MultiIndex columns,
    # even when requesting only one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = {
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            "Downloaded data is missing expected columns: "
            f"{sorted(missing_columns)}"
        )

    # Sort chronologically in case the data source returns
    # rows in an unexpected order.
    data = data.sort_index()

    return data.copy()


# ---------------------------------------------------------
# Indicators
# ---------------------------------------------------------

def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add 20-day and 50-day simple moving averages.
    """
    result = data.copy()

    result["SMA_20"] = (
        result["Close"]
        .rolling(window=SHORT_WINDOW)
        .mean()
    )

    result["SMA_50"] = (
        result["Close"]
        .rolling(window=LONG_WINDOW)
        .mean()
    )

    return result


# ---------------------------------------------------------
# Strategy signals
# ---------------------------------------------------------

def add_signals(data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a simple moving-average crossover signal.

    Signal = 1:
        The 20-day moving average is above the 50-day average.
        The strategy wants to be invested.

    Signal = 0:
        The 20-day moving average is not above the 50-day average.
        The strategy wants to hold cash.
    """
    result = data.copy()

    result["Signal"] = 0

    valid_rows = result["SMA_50"].notna()

    result.loc[
        valid_rows
        & (result["SMA_20"] > result["SMA_50"]),
        "Signal",
    ] = 1

    # This is useful for displaying the original crossover dates.
    #
    #  1 = entry signal
    # -1 = exit signal
    #  0 = no change
    result["PositionChange"] = (
        result["Signal"]
        .diff()
        .fillna(0)
    )

    return result


# ---------------------------------------------------------
# Backtesting
# ---------------------------------------------------------

def run_backtest(data: pd.DataFrame) -> pd.DataFrame:
    """
    Run a simple vectorized backtest.

    The signal calculated at the end of one trading day is used
    for the following trading day's return.

    This one-day shift prevents the strategy from using information
    before it would have been available.
    """
    result = data.copy()

    # Percentage change in the adjusted closing price.
    result["MarketReturn"] = (
        result["Close"]
        .pct_change()
        .fillna(0)
    )

    # Yesterday's signal determines today's position.
    #
    # Position = 1 means invested in SPY.
    # Position = 0 means holding cash.
    result["Position"] = (
        result["Signal"]
        .shift(1)
        .fillna(0)
        .astype(int)
    )

    # Strategy return before trading costs.
    result["GrossStrategyReturn"] = (
        result["Position"]
        * result["MarketReturn"]
    )

    # A trade occurs whenever the actual position changes.
    #
    # 0 -> 1 means entry.
    # 1 -> 0 means exit.
    result["Trade"] = (
        result["Position"]
        .diff()
        .abs()
        .fillna(0)
    )

    # Deduct a proportional cost on every position change.
    result["TradingCost"] = (
        result["Trade"]
        * TRADING_COST_RATE
    )

    result["StrategyReturn"] = (
        result["GrossStrategyReturn"]
        - result["TradingCost"]
    )

    # Simulated strategy account value.
    result["StrategyEquity"] = (
        INITIAL_CAPITAL
        * (1 + result["StrategyReturn"]).cumprod()
    )

    # Simulated buy-and-hold account value.
    result["BuyAndHoldEquity"] = (
        INITIAL_CAPITAL
        * (1 + result["MarketReturn"]).cumprod()
    )

    return result


# ---------------------------------------------------------
# Performance calculations
# ---------------------------------------------------------

def calculate_total_return(equity: pd.Series) -> float:
    """
    Calculate the total percentage return of an equity curve.
    """
    if equity.empty:
        raise ValueError(
            "Cannot calculate total return from an empty series."
        )

    starting_value = float(equity.iloc[0])
    ending_value = float(equity.iloc[-1])

    if starting_value <= 0:
        raise ValueError(
            "Starting equity must be greater than zero."
        )

    return (ending_value / starting_value) - 1


def calculate_annualized_return(
    equity: pd.Series,
    trading_days: int,
) -> float:
    """
    Calculate compound annual growth rate, commonly called CAGR.
    """
    if equity.empty:
        raise ValueError(
            "Cannot calculate annualized return "
            "from an empty series."
        )

    if trading_days <= 0:
        return 0.0

    years = trading_days / TRADING_DAYS_PER_YEAR

    starting_value = float(equity.iloc[0])
    ending_value = float(equity.iloc[-1])

    if (
        starting_value <= 0
        or ending_value <= 0
        or years <= 0
    ):
        return 0.0

    return (
        (ending_value / starting_value) ** (1 / years)
    ) - 1


def calculate_max_drawdown(equity: pd.Series) -> float:
    """
    Calculate the worst percentage decline from a previous peak.
    """
    if equity.empty:
        raise ValueError(
            "Cannot calculate drawdown from an empty series."
        )

    running_peak = equity.cummax()

    drawdown = (
        equity / running_peak
    ) - 1

    return float(drawdown.min())


# ---------------------------------------------------------
# Console summaries
# ---------------------------------------------------------

def print_market_summary(data: pd.DataFrame) -> None:
    """
    Print general information about the downloaded market data.
    """
    buy_and_hold_return = calculate_total_return(
        data["BuyAndHoldEquity"]
    )

    entry_signal_count = int(
        (data["PositionChange"] == 1).sum()
    )

    exit_signal_count = int(
        (data["PositionChange"] == -1).sum()
    )

    print("\n--- Market Data Summary ---")
    print(f"Ticker: {TICKER}")
    print(f"First date: {data.index.min().date()}")
    print(f"Last date: {data.index.max().date()}")
    print(f"Number of trading days: {len(data):,}")

    print(
        "First adjusted close: "
        f"${float(data['Close'].iloc[0]):,.2f}"
    )

    print(
        "Last adjusted close: "
        f"${float(data['Close'].iloc[-1]):,.2f}"
    )

    print(
        "Buy-and-hold return: "
        f"{buy_and_hold_return:.2%}"
    )

    print(f"Entry signals: {entry_signal_count}")
    print(f"Exit signals: {exit_signal_count}")


def print_backtest_summary(data: pd.DataFrame) -> None:
    """
    Print strategy performance and benchmark performance.
    """
    strategy_equity = data["StrategyEquity"]
    benchmark_equity = data["BuyAndHoldEquity"]

    strategy_ending_value = float(
        strategy_equity.iloc[-1]
    )

    benchmark_ending_value = float(
        benchmark_equity.iloc[-1]
    )

    strategy_total_return = calculate_total_return(
        strategy_equity
    )

    benchmark_total_return = calculate_total_return(
        benchmark_equity
    )

    strategy_annualized_return = (
        calculate_annualized_return(
            strategy_equity,
            len(data),
        )
    )

    benchmark_annualized_return = (
        calculate_annualized_return(
            benchmark_equity,
            len(data),
        )
    )

    strategy_max_drawdown = calculate_max_drawdown(
        strategy_equity
    )

    benchmark_max_drawdown = calculate_max_drawdown(
        benchmark_equity
    )

    # This counts entries and exits separately.
    position_changes = int(
        (data["Trade"] > 0).sum()
    )

    entries = int(
        (
            data["Position"].diff().fillna(0)
            == 1
        ).sum()
    )

    exits = int(
        (
            data["Position"].diff().fillna(0)
            == -1
        ).sum()
    )

    time_in_market = float(
        data["Position"].mean()
    )

    total_trading_cost = float(
        data["TradingCost"].sum()
    )

    print("\n--- Backtest Summary ---")
    print(
        f"Starting capital: "
        f"${INITIAL_CAPITAL:,.2f}"
    )

    print(
        f"Strategy ending value: "
        f"${strategy_ending_value:,.2f}"
    )

    print(
        f"Buy-and-hold ending value: "
        f"${benchmark_ending_value:,.2f}"
    )

    print()

    print(
        f"Strategy total return: "
        f"{strategy_total_return:.2%}"
    )

    print(
        f"Buy-and-hold total return: "
        f"{benchmark_total_return:.2%}"
    )

    print()

    print(
        f"Strategy annualized return: "
        f"{strategy_annualized_return:.2%}"
    )

    print(
        f"Buy-and-hold annualized return: "
        f"{benchmark_annualized_return:.2%}"
    )

    print()

    print(
        f"Strategy maximum drawdown: "
        f"{strategy_max_drawdown:.2%}"
    )

    print(
        f"Buy-and-hold maximum drawdown: "
        f"{benchmark_max_drawdown:.2%}"
    )

    print()

    print(f"Strategy entries: {entries}")
    print(f"Strategy exits: {exits}")
    print(f"Position changes: {position_changes}")
    print(f"Time invested: {time_in_market:.2%}")

    print(
        "Combined proportional trading costs: "
        f"{total_trading_cost:.2%}"
    )


# ---------------------------------------------------------
# Charts
# ---------------------------------------------------------

def plot_strategy(data: pd.DataFrame) -> None:
    """
    Plot the adjusted closing price, moving averages,
    and entry/exit signals.
    """
    entry_points = data[
        data["PositionChange"] == 1
    ]

    exit_points = data[
        data["PositionChange"] == -1
    ]

    plt.figure(figsize=(14, 8))

    plt.plot(
        data.index,
        data["Close"],
        label="Adjusted Close",
        linewidth=1.2,
    )

    plt.plot(
        data.index,
        data["SMA_20"],
        label="20-Day SMA",
        linewidth=1,
    )

    plt.plot(
        data.index,
        data["SMA_50"],
        label="50-Day SMA",
        linewidth=1,
    )

    plt.scatter(
        entry_points.index,
        entry_points["Close"],
        marker="^",
        s=80,
        label="Entry Signal",
    )

    plt.scatter(
        exit_points.index,
        exit_points["Close"],
        marker="v",
        s=80,
        label="Exit Signal",
    )

    plt.title(
        f"{TICKER}: Moving-Average Crossover Signals"
    )

    plt.xlabel("Date")
    plt.ylabel("Adjusted Price")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.show()


def plot_equity_curves(data: pd.DataFrame) -> None:
    """
    Compare the simulated strategy account with buy-and-hold.
    """
    plt.figure(figsize=(14, 8))

    plt.plot(
        data.index,
        data["StrategyEquity"],
        label="Moving-Average Strategy",
        linewidth=1.5,
    )

    plt.plot(
        data.index,
        data["BuyAndHoldEquity"],
        label="Buy and Hold",
        linewidth=1.5,
    )

    plt.title(
        f"{TICKER}: Strategy Versus Buy and Hold"
    )

    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.show()


# ---------------------------------------------------------
# Application entry point
# ---------------------------------------------------------

def main() -> None:
    try:
        market_data = download_market_data(
            ticker=TICKER,
            start_date=START_DATE,
        )

        market_data = add_indicators(
            market_data
        )

        market_data = add_signals(
            market_data
        )

        market_data = run_backtest(
            market_data
        )

        print_market_summary(
            market_data
        )

        print_backtest_summary(
            market_data
        )

        plot_strategy(
            market_data
        )

        plot_equity_curves(
            market_data
        )

    except Exception as exc:
        print(
            f"Program failed: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)


if __name__ == "__main__":
    main()