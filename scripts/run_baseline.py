"""
Baseline backtest runner script for TrendFollowingStrategy.

Runs backtests on AAPL, MSFT, SPY, GOOGL, AMZN, META, NVDA using 5 years of data
and saves results to runs/baseline-{ticker}/ directories.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))
# Also add src/strategies for relative imports within strategies
sys.path.insert(0, str(src_path / "strategies"))

from backtesting import Backtest
from data_loader import load_yahoo_finance_data
from trend_following_strategy import TrendFollowingStrategy


TICKERS = ["AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "META", "NVDA"]
START_DATE = "2021-01-01"
END_DATE = "2026-01-01"
INITIAL_CASH = 100000
COMMISSION = 0.002


def run_backtest(ticker: str, output_dir: Path) -> dict:
    """Run a single backtest for the given ticker and save results."""
    print(f"Running backtest for {ticker}...")

    # Load data
    data = load_yahoo_finance_data(ticker, start_date=START_DATE, end_date=END_DATE)

    # Run backtest
    bt = Backtest(
        data,
        TrendFollowingStrategy,
        cash=INITIAL_CASH,
        commission=COMMISSION,
        exclusive_orders=True,
    )

    stats = bt.run()

    # Extract key metrics
    results = {
        "ticker": ticker,
        "strategy": "TrendFollowingStrategy",
        "parameters": {
            "trend_level": TrendFollowingStrategy.trend_level,
            "entry_level": TrendFollowingStrategy.entry_level,
            "atr_lookback": TrendFollowingStrategy.atr_lookback,
        },
        "period": {
            "start": START_DATE,
            "end": END_DATE,
        },
        "metrics": {
            "return_pct": float(stats["Return [%]"]),
            "buy_hold_return_pct": float(stats["Buy & Hold Return [%]"]),
            "win_rate_pct": float(stats["Win Rate [%]"]) if stats["Win Rate [%]"] is not None else None,
            "profit_factor": float(stats["Profit Factor"]) if stats["Profit Factor"] is not None else None,
            "num_trades": int(stats["# Trades"]),
            "max_drawdown_pct": float(stats["Max. Drawdown [%]"]),
            "sharpe_ratio": float(stats["Sharpe Ratio"]) if stats["Sharpe Ratio"] is not None else None,
            "equity_final": float(stats["Equity Final [$]"]),
            "equity_peak": float(stats["Equity Peak [$]"]),
        },
        "timestamp": datetime.now().isoformat(),
    }

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results to JSON
    output_file = output_dir / "results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to {output_file}")
    return results


def print_summary_table(all_results: list[dict]) -> None:
    """Print a summary table of all backtest results."""
    print("\n" + "=" * 100)
    print("BASELINE BACKTEST SUMMARY - TrendFollowingStrategy")
    print("=" * 100)
    print(f"{'Ticker':<8} {'Return %':>12} {'Win Rate %':>12} {'Profit Factor':>14} {'Trades':>8} {'Max DD %':>12}")
    print("-" * 100)

    for result in all_results:
        metrics = result["metrics"]
        ticker = result["ticker"]
        return_pct = f"{metrics['return_pct']:.2f}%" if metrics['return_pct'] is not None else "N/A"
        win_rate = f"{metrics['win_rate_pct']:.2f}%" if metrics['win_rate_pct'] is not None else "N/A"
        profit_factor = f"{metrics['profit_factor']:.2f}" if metrics['profit_factor'] is not None else "N/A"
        trades = str(metrics['num_trades'])
        max_dd = f"{metrics['max_drawdown_pct']:.2f}%"

        print(f"{ticker:<8} {return_pct:>12} {win_rate:>12} {profit_factor:>14} {trades:>8} {max_dd:>12}")

    print("-" * 100)

    # Calculate averages for non-None values
    returns = [r["metrics"]["return_pct"] for r in all_results if r["metrics"]["return_pct"] is not None]
    win_rates = [r["metrics"]["win_rate_pct"] for r in all_results if r["metrics"]["win_rate_pct"] is not None]
    profit_factors = [r["metrics"]["profit_factor"] for r in all_results if r["metrics"]["profit_factor"] is not None]
    max_dds = [r["metrics"]["max_drawdown_pct"] for r in all_results if r["metrics"]["max_drawdown_pct"] is not None]

    avg_return = f"{sum(returns) / len(returns):.2f}%" if returns else "N/A"
    avg_win_rate = f"{sum(win_rates) / len(win_rates):.2f}%" if win_rates else "N/A"
    avg_pf = f"{sum(profit_factors) / len(profit_factors):.2f}" if profit_factors else "N/A"
    total_trades = sum(r["metrics"]["num_trades"] for r in all_results)
    avg_max_dd = f"{sum(max_dds) / len(max_dds):.2f}%" if max_dds else "N/A"

    print(f"{'AVG':<8} {avg_return:>12} {avg_win_rate:>12} {avg_pf:>14} {total_trades:>8} {avg_max_dd:>12}")
    print("=" * 100)


def main() -> None:
    """Run baseline backtests on all tickers."""
    # Determine runs directory
    project_root = Path(__file__).parent.parent
    runs_dir = project_root / "runs"

    all_results = []

    for ticker in TICKERS:
        output_dir = runs_dir / f"baseline-{ticker}"
        result = run_backtest(ticker, output_dir)
        all_results.append(result)

    print_summary_table(all_results)


if __name__ == "__main__":
    main()
