from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf


TICKER = "SPY"
START_DATE = "2015-01-01"
SHORT_WINDOW = 20
LONG_WINDOW = 50


def download_market_data(ticker: str, start_date: str) -> pd.DataFrame:
    """
    Download daily historical market data.

    This data is suitable for learning and research.
    It should not yet be treated as production-grade trading data.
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

    # Newer yfinance versions can return MultiIndex columns.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = {"Open", "High", "Low", "Close", "Volume"}

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {sorted(missing_columns)}"
        )

    return data.copy()


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add short-term and long-term simple moving averages.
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


def add_signals(data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a simple trend signal.

    Signal = 1 when the 20-day average is above the 50-day average.
    Signal = 0 otherwise.
    """
    result = data.copy()

    result["Signal"] = 0

    valid_rows = result["SMA_50"].notna()

    result.loc[
        valid_rows & (result["SMA_20"] > result["SMA_50"]),
        "Signal",
    ] = 1

    # PositionChange:
    #  1 means enter
    # -1 means exit
    #  0 means no change
    result["PositionChange"] = result["Signal"].diff()

    return result


def calculate_buy_and_hold_return(data: pd.DataFrame) -> float:
    """
    Calculate percentage return from the first close to the last close.
    """
    starting_price = float(data["Close"].iloc[0])
    ending_price = float(data["Close"].iloc[-1])

    total_return = (ending_price / starting_price) - 1

    return total_return


def print_summary(data: pd.DataFrame) -> None:
    buy_and_hold_return = calculate_buy_and_hold_return(data)

    entry_count = int((data["PositionChange"] == 1).sum())
    exit_count = int((data["PositionChange"] == -1).sum())

    print("\n--- Market Data Summary ---")
    print(f"Ticker: {TICKER}")
    print(f"First date: {data.index.min().date()}")
    print(f"Last date: {data.index.max().date()}")
    print(f"Number of trading days: {len(data):,}")
    print(f"First adjusted close: ${data['Close'].iloc[0]:,.2f}")
    print(f"Last adjusted close: ${data['Close'].iloc[-1]:,.2f}")
    print(f"Buy-and-hold return: {buy_and_hold_return:.2%}")
    print(f"Entry signals: {entry_count}")
    print(f"Exit signals: {exit_count}")


def plot_strategy(data: pd.DataFrame) -> None:
    """
    Plot closing price, moving averages and crossover signals.
    """
    entry_points = data[data["PositionChange"] == 1]
    exit_points = data[data["PositionChange"] == -1]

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

    plt.title(f"{TICKER}: Moving-Average Crossover Signals")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Price")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def main() -> None:
    try:
        market_data = download_market_data(
            ticker=TICKER,
            start_date=START_DATE,
        )

        market_data = add_indicators(market_data)
        market_data = add_signals(market_data)

        print_summary(market_data)
        plot_strategy(market_data)

    except Exception as exc:
        print(f"Program failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()