"""
Experiment comparison script for backtesting results.

Reads all JSON result files from runs/ subdirectories, calculates aggregate metrics,
ranks experiments by composite score, and outputs a markdown comparison table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentResult:
    """Container for a single experiment's results."""

    experiment_id: str
    ticker_count: int
    avg_return_pct: float
    avg_sharpe: float
    avg_max_drawdown_pct: float
    avg_win_rate_pct: float
    avg_profit_factor: float
    total_trades: int
    composite_score: float


def load_experiment_results(runs_dir: Path) -> dict[str, list[dict]]:
    """
    Load all JSON result files from runs/ subdirectories.

    Returns a dictionary mapping experiment_id to list of result dicts.
    """
    experiments: dict[str, list[dict]] = {}

    # Find all subdirectories in runs/
    for subdir in runs_dir.iterdir():
        if not subdir.is_dir():
            continue

        experiment_id = subdir.name
        experiment_results: list[dict] = []

        # Look for result JSON files in this directory
        for json_file in subdir.glob("*.json"):
            # Skip metadata files
            if json_file.name == "run_metadata.json":
                continue

            try:
                with open(json_file) as f:
                    data = json.load(f)

                # Normalize different JSON formats to a common structure
                result = normalize_result(data, json_file.name)
                if result:
                    experiment_results.append(result)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Could not parse {json_file}: {e}")
                continue

        if experiment_results:
            experiments[experiment_id] = experiment_results

    return experiments


def normalize_result(data: dict, filename: str) -> dict | None:
    """
    Normalize different JSON formats to a common structure.

    Handles:
    1. run_baseline.py format (metrics nested under "metrics" key)
    2. main.py backtesting format (flat structure with "Return [%]" keys)
    """
    # Format 1: run_baseline.py format
    if "metrics" in data:
        metrics = data["metrics"]
        return {
            "return_pct": metrics.get("return_pct"),
            "sharpe_ratio": metrics.get("sharpe_ratio"),
            "max_drawdown_pct": metrics.get("max_drawdown_pct"),
            "win_rate_pct": metrics.get("win_rate_pct"),
            "profit_factor": metrics.get("profit_factor"),
            "num_trades": metrics.get("num_trades", 0),
        }

    # Format 2: main.py backtesting format (flat with "Return [%]" keys)
    if "Return [%]" in data:
        return {
            "return_pct": data.get("Return [%]"),
            "sharpe_ratio": data.get("Sharpe Ratio"),
            "max_drawdown_pct": data.get("Max. Drawdown [%]"),
            "win_rate_pct": data.get("Win Rate [%]"),
            "profit_factor": data.get("Profit Factor"),
            "num_trades": int(data.get("# Trades", 0)),
        }

    return None


def calculate_aggregate_metrics(results: list[dict]) -> dict:
    """Calculate aggregate metrics across all tickers for an experiment."""
    # Filter out None values for each metric
    returns = [r["return_pct"] for r in results if r["return_pct"] is not None]
    sharpes = [r["sharpe_ratio"] for r in results if r["sharpe_ratio"] is not None]
    drawdowns = [r["max_drawdown_pct"] for r in results if r["max_drawdown_pct"] is not None]
    win_rates = [r["win_rate_pct"] for r in results if r["win_rate_pct"] is not None]
    profit_factors = [r["profit_factor"] for r in results if r["profit_factor"] is not None]
    trades = [r["num_trades"] for r in results if r["num_trades"] is not None]

    return {
        "ticker_count": len(results),
        "avg_return_pct": sum(returns) / len(returns) if returns else 0.0,
        "avg_sharpe": sum(sharpes) / len(sharpes) if sharpes else 0.0,
        "avg_max_drawdown_pct": sum(drawdowns) / len(drawdowns) if drawdowns else 0.0,
        "avg_win_rate_pct": sum(win_rates) / len(win_rates) if win_rates else 0.0,
        "avg_profit_factor": sum(profit_factors) / len(profit_factors) if profit_factors else 0.0,
        "total_trades": sum(trades),
    }


def calculate_composite_score(metrics: dict) -> float:
    """
    Calculate composite score: (return + sharpe - max_dd) / 3

    Note: max_dd is typically negative, so subtracting it adds to the score
    """
    return_pct = metrics["avg_return_pct"]
    sharpe = metrics["avg_sharpe"]
    max_dd = metrics["avg_max_drawdown_pct"]  # Usually negative

    return (return_pct + sharpe - max_dd) / 3


def rank_experiments(experiments: dict[str, list[dict]]) -> list[ExperimentResult]:
    """Calculate metrics and rank experiments by composite score."""
    ranked: list[ExperimentResult] = []

    for experiment_id, results in experiments.items():
        metrics = calculate_aggregate_metrics(results)
        composite_score = calculate_composite_score(metrics)

        ranked.append(
            ExperimentResult(
                experiment_id=experiment_id,
                ticker_count=metrics["ticker_count"],
                avg_return_pct=metrics["avg_return_pct"],
                avg_sharpe=metrics["avg_sharpe"],
                avg_max_drawdown_pct=metrics["avg_max_drawdown_pct"],
                avg_win_rate_pct=metrics["avg_win_rate_pct"],
                avg_profit_factor=metrics["avg_profit_factor"],
                total_trades=metrics["total_trades"],
                composite_score=composite_score,
            )
        )

    # Sort by composite score descending
    ranked.sort(key=lambda x: x.composite_score, reverse=True)
    return ranked


def format_markdown_table(ranked_experiments: list[ExperimentResult]) -> str:
    """Generate a markdown table comparing top experiments."""
    lines = [
        "# Experiment Comparison Results",
        "",
        f"Compared {len(ranked_experiments)} experiments.",
        "",
        "**Composite Score Formula:** `(avg_return + avg_sharpe - avg_max_dd) / 3`",
        "",
        "| Rank | Experiment | Tickers | Avg Return % | Avg Sharpe | Avg Max DD % | Win Rate % | Profit Factor | Trades | Score |",
        "|------|------------|---------|--------------|------------|--------------|------------|---------------|--------|-------|",
    ]

    for rank, exp in enumerate(ranked_experiments, 1):
        sharpe_str = f"{exp.avg_sharpe:.2f}" if exp.avg_sharpe != 0 else "N/A"
        win_rate_str = f"{exp.avg_win_rate_pct:.1f}" if exp.avg_win_rate_pct != 0 else "N/A"
        pf_str = f"{exp.avg_profit_factor:.2f}" if exp.avg_profit_factor != 0 else "N/A"

        lines.append(
            f"| {rank} | {exp.experiment_id} | {exp.ticker_count} | "
            f"{exp.avg_return_pct:.2f} | {sharpe_str} | {exp.avg_max_drawdown_pct:.2f} | "
            f"{win_rate_str} | {pf_str} | {exp.total_trades} | {exp.composite_score:.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Main entry point for experiment comparison."""
    # Determine runs directory
    project_root = Path(__file__).parent.parent
    runs_dir = project_root / "runs"

    if not runs_dir.exists():
        print(f"Error: runs directory not found at {runs_dir}")
        return

    print(f"Loading experiments from {runs_dir}...")
    experiments = load_experiment_results(runs_dir)

    if not experiments:
        print("No experiment results found.")
        return

    print(f"Found {len(experiments)} experiments.")

    # Rank experiments
    ranked = rank_experiments(experiments)

    # Generate markdown output
    markdown = format_markdown_table(ranked)
    print("\n" + markdown)

    # Also print a summary to stdout
    print("\n" + "=" * 80)
    print("TOP 5 EXPERIMENTS BY COMPOSITE SCORE")
    print("=" * 80)
    for i, exp in enumerate(ranked[:5], 1):
        print(f"{i}. {exp.experiment_id}: Score={exp.composite_score:.2f}, "
              f"Return={exp.avg_return_pct:.2f}%, MaxDD={exp.avg_max_drawdown_pct:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
