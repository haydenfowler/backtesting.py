"""
Parameter sweep runner script for TrendFollowingStrategy.

Runs backtests on all 7 tickers with specified parameters via command line
and saves results to runs/{experiment-id}/ directories.

Usage:
    python scripts/run_sweep.py --entry-mode bounce --stop-mode atr --atr-stop-mult 1.5 --min-trend-bars 3

The experiment-id is generated from the parameter values:
    e.g., 'bounce-atr1.5-trend3'
"""
from __future__ import annotations

import argparse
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


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for parameter sweep."""
    parser = argparse.ArgumentParser(
        description="Run parameter sweep for TrendFollowingStrategy"
    )

    # Entry/exit parameters
    parser.add_argument(
        "--entry-mode", type=str, default="touch",
        choices=["touch", "bounce", "breakout"],
        help="Entry mode (default: touch)"
    )
    parser.add_argument(
        "--stop-mode", type=str, default="swing",
        choices=["swing", "atr", "swing_atr"],
        help="Stop mode (default: swing)"
    )
    parser.add_argument(
        "--atr-stop-mult", type=float, default=1.0,
        help="ATR multiplier for stop calculation (default: 1.0)"
    )
    parser.add_argument(
        "--exit-on-trend-break", action="store_true",
        help="Exit position when trend structure breaks"
    )

    # Trend parameters
    parser.add_argument(
        "--trend-level", type=int, default=2,
        help="Level for trend detection (default: 2)"
    )
    parser.add_argument(
        "--entry-level", type=int, default=1,
        help="Level for entry signals (default: 1)"
    )
    parser.add_argument(
        "--min-trend-bars", type=int, default=0,
        help="Minimum bars to wait after trend is established (default: 0)"
    )

    # MA filter parameters
    parser.add_argument(
        "--use-ma-filter", action="store_true",
        help="Use moving average filter for trend confirmation"
    )
    parser.add_argument(
        "--ma-period", type=int, default=50,
        help="Period for the moving average filter (default: 50)"
    )

    # Risk management parameters
    parser.add_argument(
        "--use-risk-sizing", action="store_true",
        help="Use risk-based position sizing"
    )
    parser.add_argument(
        "--risk-per-trade", type=float, default=0.02,
        help="Risk per trade as fraction of equity (default: 0.02)"
    )

    # Re-entry parameters
    parser.add_argument(
        "--max-entries-per-trend", type=int, default=1,
        help="Maximum entries allowed per trend direction (default: 1)"
    )
    parser.add_argument(
        "--reentry-cooldown-bars", type=int, default=5,
        help="Minimum bars to wait after exit before re-entry (default: 5)"
    )

    # Structure parameters
    parser.add_argument(
        "--atr-lookback", type=int, default=14,
        help="ATR lookback period (default: 14)"
    )
    parser.add_argument(
        "--levels", type=int, default=4,
        help="Number of hierarchical levels (default: 4)"
    )

    # Custom experiment ID
    parser.add_argument(
        "--experiment-id", type=str, default=None,
        help="Custom experiment ID (auto-generated if not provided)"
    )

    return parser.parse_args()


def generate_experiment_id(args: argparse.Namespace) -> str:
    """Generate experiment ID from parameter values."""
    if args.experiment_id:
        return args.experiment_id

    parts = []

    # Entry mode
    parts.append(args.entry_mode)

    # Stop mode with multiplier
    if args.stop_mode == "swing":
        parts.append("swing")
    else:
        parts.append(f"{args.stop_mode}{args.atr_stop_mult}")

    # Min trend bars if non-default
    if args.min_trend_bars > 0:
        parts.append(f"trend{args.min_trend_bars}")

    # Exit on trend break
    if args.exit_on_trend_break:
        parts.append("trendbreak")

    # MA filter
    if args.use_ma_filter:
        parts.append(f"ma{args.ma_period}")

    # Risk sizing
    if args.use_risk_sizing:
        risk_pct = int(args.risk_per_trade * 100)
        parts.append(f"risk{risk_pct}pct")

    # Re-entry settings if non-default
    if args.max_entries_per_trend > 1:
        parts.append(f"reentry{args.max_entries_per_trend}")

    # Level settings if non-default
    if args.trend_level != 2 or args.entry_level != 1:
        parts.append(f"lvl{args.trend_level}-{args.entry_level}")

    return "-".join(parts)


def create_strategy_class(args: argparse.Namespace) -> type:
    """Create a TrendFollowingStrategy subclass with specified parameters."""
    class ConfiguredStrategy(TrendFollowingStrategy):
        trend_level = args.trend_level
        entry_level = args.entry_level
        atr_lookback = args.atr_lookback
        levels = args.levels
        min_trend_bars = args.min_trend_bars
        entry_mode = args.entry_mode
        stop_mode = args.stop_mode
        atr_stop_mult = args.atr_stop_mult
        exit_on_trend_break = args.exit_on_trend_break
        use_risk_sizing = args.use_risk_sizing
        risk_per_trade = args.risk_per_trade
        max_entries_per_trend = args.max_entries_per_trend
        reentry_cooldown_bars = args.reentry_cooldown_bars
        use_ma_filter = args.use_ma_filter
        ma_period = args.ma_period

    return ConfiguredStrategy


def get_experiment_config(args: argparse.Namespace) -> dict:
    """Extract experiment configuration from arguments."""
    return {
        "trend_level": args.trend_level,
        "entry_level": args.entry_level,
        "atr_lookback": args.atr_lookback,
        "levels": args.levels,
        "min_trend_bars": args.min_trend_bars,
        "entry_mode": args.entry_mode,
        "stop_mode": args.stop_mode,
        "atr_stop_mult": args.atr_stop_mult,
        "exit_on_trend_break": args.exit_on_trend_break,
        "use_risk_sizing": args.use_risk_sizing,
        "risk_per_trade": args.risk_per_trade,
        "max_entries_per_trend": args.max_entries_per_trend,
        "reentry_cooldown_bars": args.reentry_cooldown_bars,
        "use_ma_filter": args.use_ma_filter,
        "ma_period": args.ma_period,
    }


def run_backtest(ticker: str, strategy_class: type, output_dir: Path) -> dict:
    """Run a single backtest for the given ticker and save results."""
    print(f"Running backtest for {ticker}...")

    # Load data
    data = load_yahoo_finance_data(ticker, start_date=START_DATE, end_date=END_DATE)

    # Run backtest
    bt = Backtest(
        data,
        strategy_class,
        cash=INITIAL_CASH,
        commission=COMMISSION,
        exclusive_orders=True,
    )

    stats = bt.run()

    # Extract key metrics
    results = {
        "ticker": ticker,
        "strategy": "TrendFollowingStrategy",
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

    # Save results to JSON
    output_file = output_dir / f"{ticker}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to {output_file}")
    return results


def calculate_aggregate_metrics(all_results: list[dict]) -> dict:
    """Calculate aggregate metrics across all tickers."""
    returns = [r["metrics"]["return_pct"] for r in all_results if r["metrics"]["return_pct"] is not None]
    win_rates = [r["metrics"]["win_rate_pct"] for r in all_results if r["metrics"]["win_rate_pct"] is not None]
    profit_factors = [r["metrics"]["profit_factor"] for r in all_results if r["metrics"]["profit_factor"] is not None]
    max_dds = [r["metrics"]["max_drawdown_pct"] for r in all_results if r["metrics"]["max_drawdown_pct"] is not None]
    sharpes = [r["metrics"]["sharpe_ratio"] for r in all_results if r["metrics"]["sharpe_ratio"] is not None]
    total_trades = sum(r["metrics"]["num_trades"] for r in all_results)

    return {
        "avg_return_pct": sum(returns) / len(returns) if returns else None,
        "avg_win_rate_pct": sum(win_rates) / len(win_rates) if win_rates else None,
        "avg_profit_factor": sum(profit_factors) / len(profit_factors) if profit_factors else None,
        "avg_max_drawdown_pct": sum(max_dds) / len(max_dds) if max_dds else None,
        "avg_sharpe_ratio": sum(sharpes) / len(sharpes) if sharpes else None,
        "total_trades": total_trades,
        "ticker_count": len(all_results),
    }


def print_summary_table(all_results: list[dict], experiment_id: str) -> str:
    """Print and return a summary table of all backtest results."""
    lines = []
    lines.append(f"# Experiment: {experiment_id}")
    lines.append("")
    lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Per-Ticker Results")
    lines.append("")
    lines.append("| Ticker | Return % | Win Rate % | Profit Factor | Trades | Max DD % | Sharpe |")
    lines.append("|--------|----------|------------|---------------|--------|----------|--------|")

    for result in all_results:
        metrics = result["metrics"]
        ticker = result["ticker"]
        return_pct = f"{metrics['return_pct']:.2f}" if metrics['return_pct'] is not None else "N/A"
        win_rate = f"{metrics['win_rate_pct']:.2f}" if metrics['win_rate_pct'] is not None else "N/A"
        profit_factor = f"{metrics['profit_factor']:.2f}" if metrics['profit_factor'] is not None else "N/A"
        trades = str(metrics['num_trades'])
        max_dd = f"{metrics['max_drawdown_pct']:.2f}"
        sharpe = f"{metrics['sharpe_ratio']:.2f}" if metrics['sharpe_ratio'] is not None else "N/A"

        lines.append(f"| {ticker} | {return_pct} | {win_rate} | {profit_factor} | {trades} | {max_dd} | {sharpe} |")

    # Calculate and add averages
    agg = calculate_aggregate_metrics(all_results)
    lines.append("")
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append(f"- **Average Return:** {agg['avg_return_pct']:.2f}%" if agg['avg_return_pct'] else "- **Average Return:** N/A")
    lines.append(f"- **Average Win Rate:** {agg['avg_win_rate_pct']:.2f}%" if agg['avg_win_rate_pct'] else "- **Average Win Rate:** N/A")
    lines.append(f"- **Average Profit Factor:** {agg['avg_profit_factor']:.2f}" if agg['avg_profit_factor'] else "- **Average Profit Factor:** N/A")
    lines.append(f"- **Average Max Drawdown:** {agg['avg_max_drawdown_pct']:.2f}%" if agg['avg_max_drawdown_pct'] else "- **Average Max Drawdown:** N/A")
    lines.append(f"- **Average Sharpe Ratio:** {agg['avg_sharpe_ratio']:.2f}" if agg['avg_sharpe_ratio'] else "- **Average Sharpe Ratio:** N/A")
    lines.append(f"- **Total Trades:** {agg['total_trades']}")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    """Run parameter sweep on all tickers."""
    args = parse_args()

    # Generate experiment ID
    experiment_id = generate_experiment_id(args)
    print(f"\n{'='*80}")
    print(f"PARAMETER SWEEP: {experiment_id}")
    print(f"{'='*80}\n")

    # Determine output directory
    project_root = Path(__file__).parent.parent
    runs_dir = project_root / "runs"
    output_dir = runs_dir / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save experiment config
    config = get_experiment_config(args)
    config_file = output_dir / "config.json"
    with open(config_file, "w") as f:
        json.dump({
            "experiment_id": experiment_id,
            "parameters": config,
            "tickers": TICKERS,
            "period": {"start": START_DATE, "end": END_DATE},
            "initial_cash": INITIAL_CASH,
            "commission": COMMISSION,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)
    print(f"Config saved to {config_file}\n")

    # Print parameter configuration
    print("Parameters:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()

    # Create configured strategy class
    strategy_class = create_strategy_class(args)

    # Run backtests
    all_results = []
    for ticker in TICKERS:
        result = run_backtest(ticker, strategy_class, output_dir)
        all_results.append(result)

    # Generate summary
    summary = print_summary_table(all_results, experiment_id)

    # Save summary markdown
    summary_file = output_dir / "summary.md"
    with open(summary_file, "w") as f:
        # Add parameter config to summary
        f.write(summary)
        f.write("\n## Parameters\n\n")
        for key, value in config.items():
            f.write(f"- **{key}:** {value}\n")

    print(f"\n{summary}")
    print(f"\nSummary saved to {summary_file}")
    print(f"\n{'='*80}")
    print(f"Experiment complete: {experiment_id}")
    print(f"Results: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
