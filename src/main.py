#!/usr/bin/env python3
"""
Backtesting Framework Main Entry Point

Run backtests with different strategies using command line arguments.

Example usage:
    python main.py --strategy sma --symbol AAPL --cash 100000
    python main.py --strategy chatgpt --symbol SPY --period 1y --optimize
    python main.py --strategy fvg --symbol BTC-USD --start 2023-01-01 --end 2023-12-31
    python main.py --list-strategies
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
import numpy as np
import pandas as pd
from backtesting import Backtest
from data_loader import load_yahoo_finance_data
from strategies import get_strategy, list_strategies

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run backtesting strategies with customizable parameters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --strategy sma --symbol AAPL
  %(prog)s --strategy chatgpt --symbol SPY --cash 50000 --commission 0.001
  %(prog)s --strategy fvg --symbol BTC-USD --period 6mo --optimize
  %(prog)s --list-strategies
        """
    )
    
    # Strategy selection
    parser.add_argument(
        '--strategy', '-s',
        type=str,
        help=f'Strategy to use. Available: {", ".join(list_strategies())}'
    )
    
    parser.add_argument(
        '--list-strategies',
        action='store_true',
        help='List all available strategies and exit'
    )
    
    # Data parameters
    parser.add_argument(
        '--symbol',
        type=str,
        default='AAPL',
        help='Stock/crypto symbol to backtest (default: AAPL)'
    )
    
    parser.add_argument(
        '--period',
        type=str,
        help='Period for data (e.g., 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)'
    )
    
    parser.add_argument(
        '--interval',
        type=str,
        help='Data interval (e.g., 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)'
    )
    
    parser.add_argument(
        '--start',
        type=str,
        help='Start date (YYYY-MM-DD format)'
    )
    
    parser.add_argument(
        '--end',
        type=str,
        help='End date (YYYY-MM-DD format)'
    )
    
    # Backtest parameters
    parser.add_argument(
        '--cash',
        type=float,
        default=100000,
        help='Initial cash amount (default: 100000)'
    )
    
    parser.add_argument(
        '--commission',
        type=float,
        default=0.002,
        help='Commission rate (default: 0.002 = 0.2%%)'
    )
    
    parser.add_argument(
        '--exclusive-orders',
        action='store_true',
        default=True,
        help='Use exclusive orders (default: True)'
    )
    
    # Analysis options
    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Run parameter optimization'
    )
    
    parser.add_argument(
        '--plot',
        action='store_true',
        default=True,
        help='Show backtest plot (default: True)'
    )
    
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Disable plotting'
    )
    
    parser.add_argument(
        '--plot-volume',
        action='store_true',
        help='Include volume in plots'
    )
    
    parser.add_argument(
        '--json',
        action='store_true',
        help='Save results as JSON file (uses same naming convention as HTML plots)'
    )
    
    parser.add_argument(
        '--run-id',
        type=str,
        help='Unique ID for this backtest run (auto-generated if not provided). Creates a folder with this ID containing all outputs.'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='runs',
        help='Directory to store run folders (default: runs)'
    )
    
    # Strategy-specific parameters
    # SMA parameters
    parser.add_argument(
        '--n1',
        type=int,
        help='First parameter for SMA strategy (short period)'
    )
    
    parser.add_argument(
        '--n2',
        type=int,
        help='Second parameter for SMA strategy (long period)'
    )
    
    # RSI parameters
    parser.add_argument(
        '--rsi-period',
        type=int,
        help='RSI calculation period (default: 14)'
    )
    
    parser.add_argument(
        '--rsi-overbought',
        type=float,
        help='RSI overbought threshold (default: 70)'
    )
    
    parser.add_argument(
        '--rsi-oversold',
        type=float,
        help='RSI oversold threshold (default: 30)'
    )
    
    # SMA MACD parameters
    parser.add_argument(
        '--sma-period',
        type=int,
        help='SMA period for SMA MACD strategy (default: 10)'
    )
    
    parser.add_argument(
        '--macd-fast',
        type=int,
        help='MACD fast period (default: 12)'
    )
    
    parser.add_argument(
        '--macd-slow',
        type=int,
        help='MACD slow period (default: 26)'
    )
    
    parser.add_argument(
        '--macd-signal',
        type=int,
        help='MACD signal period (default: 9)'
    )

    # Trend Following strategy parameters
    parser.add_argument(
        '--trend-level',
        type=int,
        help='Trend level for trend following strategy (default: 2)'
    )

    parser.add_argument(
        '--entry-level',
        type=int,
        help='Entry level for trend following strategy (default: 1)'
    )

    parser.add_argument(
        '--tf-atr-lookback',
        type=int,
        help='ATR lookback period for trend following strategy (default: 14)'
    )

    return parser.parse_args()

def load_data(args):
    """Load price data based on command line arguments."""
    print(f"Loading data for {args.symbol}...")
    
    # Set default interval if not provided
    interval = args.interval or "1d"
    
    # Determine data loading method based on provided arguments
    if args.start and args.end:
        # Use date range
        data = load_yahoo_finance_data(
            args.symbol,
            start_date=args.start,
            end_date=args.end,
            interval=interval
        )
    elif args.period:
        # Use period
        data = load_yahoo_finance_data(
            args.symbol,
            period=args.period,
            interval=interval
        )
    else:
        # Default to recent data
        default_period = "1y"
        data = load_yahoo_finance_data(
            args.symbol,
            period=default_period,
            interval=interval
        )
    
    if data is not None and len(data) > 0:
        print(f"Loaded {len(data)} data points from {data.index[0]} to {data.index[-1]}")
    else:
        print("Warning: No data loaded!")
    return data

def create_strategy_instance(args):
    """Create strategy instance with custom parameters."""
    strategy_class = get_strategy(args.strategy)
    
    # Create a dynamic class with custom parameters if provided
    class CustomStrategy(strategy_class):
        pass
    
    # Set custom parameters for SMA strategy
    if args.strategy.lower() in ['sma', 'smacross'] and (args.n1 or args.n2):
        if args.n1:
            CustomStrategy.n1 = args.n1
        if args.n2:
            CustomStrategy.n2 = args.n2
        print(f"Using SMA parameters: n1={getattr(CustomStrategy, 'n1', 10)}, n2={getattr(CustomStrategy, 'n2', 20)}")
    
    # Set custom parameters for RSI strategy
    elif args.strategy.lower() == 'rsi':
        if args.rsi_period:
            CustomStrategy.rsi_period = args.rsi_period
        if args.rsi_overbought:
            CustomStrategy.rsi_overbought = args.rsi_overbought
        if args.rsi_oversold:
            CustomStrategy.rsi_oversold = args.rsi_oversold
        
        if any([args.rsi_period, args.rsi_overbought, args.rsi_oversold]):
            print(f"Using RSI parameters: period={getattr(CustomStrategy, 'rsi_period', 14)}, "
                  f"overbought={getattr(CustomStrategy, 'rsi_overbought', 70)}, "
                  f"oversold={getattr(CustomStrategy, 'rsi_oversold', 30)}")
    
    # Set custom parameters for SMA MACD strategy
    elif args.strategy.lower() in ['smamacd', 'sma_macd']:
        if args.sma_period:
            CustomStrategy.sma_period = args.sma_period
        if args.macd_fast:
            CustomStrategy.macd_fast = args.macd_fast
        if args.macd_slow:
            CustomStrategy.macd_slow = args.macd_slow
        if args.macd_signal:
            CustomStrategy.macd_signal = args.macd_signal

        if any([args.sma_period, args.macd_fast, args.macd_slow, args.macd_signal]):
            print(f"Using SMA MACD parameters: sma_period={getattr(CustomStrategy, 'sma_period', 10)}, "
                  f"macd_fast={getattr(CustomStrategy, 'macd_fast', 12)}, "
                  f"macd_slow={getattr(CustomStrategy, 'macd_slow', 26)}, "
                  f"macd_signal={getattr(CustomStrategy, 'macd_signal', 9)}")

    # Set custom parameters for Trend Following strategy
    elif args.strategy.lower() in ['trendfollowing', 'trend_following', 'tf']:
        if args.trend_level:
            CustomStrategy.trend_level = args.trend_level
        if args.entry_level:
            CustomStrategy.entry_level = args.entry_level
        if args.tf_atr_lookback:
            CustomStrategy.atr_lookback = args.tf_atr_lookback

        if any([args.trend_level, args.entry_level, args.tf_atr_lookback]):
            print(f"Using Trend Following parameters: trend_level={getattr(CustomStrategy, 'trend_level', 2)}, "
                  f"entry_level={getattr(CustomStrategy, 'entry_level', 1)}, "
                  f"atr_lookback={getattr(CustomStrategy, 'atr_lookback', 14)}")

    return CustomStrategy

def generate_run_id(strategy_name, args=None):
    """Generate a unique run ID based on timestamp and strategy."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # Short strategy name
    strategy_short = strategy_name[:10].lower().replace('_', '-')
    return f"{timestamp}-{strategy_short}"

def get_git_info():
    """Get current git commit hash and branch."""
    try:
        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], 
            stderr=subprocess.DEVNULL
        ).decode().strip()[:8]
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        return {'commit': commit_hash, 'branch': branch}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {'commit': None, 'branch': None}

def setup_run_directory(run_id, output_dir='runs'):
    """Create run directory and return its path."""
    run_path = os.path.join(output_dir, run_id)
    os.makedirs(run_path, exist_ok=True)
    return run_path

def save_run_metadata(run_path, args, strategy_class, data, run_id):
    """Save metadata about this run."""
    metadata = {
        'run_id': run_id,
        'timestamp': datetime.now().isoformat(),
        'command': ' '.join(sys.argv),
        'strategy': args.strategy,
        'strategy_class': strategy_class.__name__,
        'symbol': args.symbol,
        'cash': args.cash,
        'commission': args.commission,
        'data_points': len(data) if data is not None else 0,
        'data_start': data.index[0].isoformat() if data is not None and len(data) > 0 else None,
        'data_end': data.index[-1].isoformat() if data is not None and len(data) > 0 else None,
    }
    
    # Add date range info
    if args.start and args.end:
        metadata['start_date'] = args.start
        metadata['end_date'] = args.end
    elif args.period:
        metadata['period'] = args.period
    if args.interval:
        metadata['interval'] = args.interval
    
    # Add strategy-specific parameters
    strategy_params = {}
    if args.strategy.lower() in ['sma', 'smacross']:
        if args.n1:
            strategy_params['n1'] = args.n1
        if args.n2:
            strategy_params['n2'] = args.n2
    elif args.strategy.lower() == 'rsi':
        if args.rsi_period:
            strategy_params['rsi_period'] = args.rsi_period
        if args.rsi_overbought:
            strategy_params['rsi_overbought'] = args.rsi_overbought
        if args.rsi_oversold:
            strategy_params['rsi_oversold'] = args.rsi_oversold
    elif args.strategy.lower() in ['trendfollowing', 'trend_following', 'tf']:
        if args.trend_level:
            strategy_params['trend_level'] = args.trend_level
        if args.entry_level:
            strategy_params['entry_level'] = args.entry_level
        if args.tf_atr_lookback:
            strategy_params['atr_lookback'] = args.tf_atr_lookback
    
    if strategy_params:
        metadata['strategy_parameters'] = strategy_params
    
    # Add git info
    git_info = get_git_info()
    metadata['git'] = git_info
    
    # Save metadata
    metadata_path = os.path.join(run_path, 'run_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return metadata

def get_strategy_filename(strategy_class):
    """Get filename for strategy output (matches HTML naming convention)."""
    # Get the class name (extract from full class path if needed)
    class_name = strategy_class.__name__
    
    # If it's CustomStrategy, try to get the base class name
    if class_name == 'CustomStrategy':
        # Get the base class (first non-CustomStrategy in MRO)
        for base in strategy_class.__mro__:
            if base.__name__ != 'CustomStrategy' and base.__name__ != 'Strategy' and base.__name__ != 'object':
                class_name = base.__name__
                break
    
    # Build parameter string if parameters differ from defaults
    # The backtesting library formats parameters as: ClassName(param1=value1,param2=value2)
    param_parts = []
    
    # Check for common strategy parameters
    if hasattr(strategy_class, 'n1') and hasattr(strategy_class, 'n2'):
        # SMA strategy
        n1 = getattr(strategy_class, 'n1', None)
        n2 = getattr(strategy_class, 'n2', None)
        if n1 is not None and n2 is not None:
            param_parts.append(f"n1={n1},n2={n2}")
    elif hasattr(strategy_class, 'rsi_period'):
        # RSI strategy - could add params if needed
        pass
    elif hasattr(strategy_class, 'trend_level'):
        # Trend following strategy
        trend_level = getattr(strategy_class, 'trend_level', None)
        entry_level = getattr(strategy_class, 'entry_level', None)
        atr_lookback = getattr(strategy_class, 'atr_lookback', None)
        if trend_level is not None or entry_level is not None or atr_lookback is not None:
            params = []
            if trend_level is not None:
                params.append(f"trend_level={trend_level}")
            if entry_level is not None:
                params.append(f"entry_level={entry_level}")
            if atr_lookback is not None:
                params.append(f"atr_lookback={atr_lookback}")
            if params:
                param_parts.append(",".join(params))
    
    # Format filename: ClassName or ClassName(param1=val1,param2=val2)
    if param_parts:
        filename = f"{class_name}({','.join(param_parts)})"
    else:
        filename = class_name
    
    return filename

def results_to_json(stats, bt=None, args=None):
    """Convert backtest results to JSON format."""
    results_dict = {}
    
    # Convert pandas Series to dict, handling NaN and special types
    for key, value in stats.items():
        # Skip internal attributes that start with underscore
        if key.startswith('_'):
            continue
            
        # Handle NaN values
        if pd.isna(value):
            results_dict[key] = None
        # Handle numpy types
        elif isinstance(value, (np.integer, np.floating)):
            results_dict[key] = float(value) if isinstance(value, np.floating) else int(value)
        # Handle pandas Timestamp
        elif isinstance(value, pd.Timestamp):
            results_dict[key] = value.isoformat()
        # Handle timedelta
        elif isinstance(value, pd.Timedelta):
            results_dict[key] = str(value)
        # Handle other types
        else:
            try:
                # Try to convert to native Python type
                results_dict[key] = float(value) if isinstance(value, (int, float)) else str(value)
            except (ValueError, TypeError):
                results_dict[key] = str(value)
    
    # Add trades data if available
    if bt is not None and hasattr(bt, '_results') and hasattr(bt._results, '_trades'):
        trades = bt._results._trades
        if trades is not None and len(trades) > 0:
            # Convert trades DataFrame to list of dicts
            trades_list = []
            for idx, trade in trades.iterrows():
                trade_dict = {}
                for col in trades.columns:
                    val = trade[col]
                    if pd.isna(val):
                        trade_dict[col] = None
                    elif isinstance(val, (np.integer, np.floating)):
                        trade_dict[col] = float(val) if isinstance(val, np.floating) else int(val)
                    elif isinstance(val, pd.Timestamp):
                        trade_dict[col] = val.isoformat()
                    elif isinstance(val, pd.Timedelta):
                        trade_dict[col] = str(val)
                    else:
                        trade_dict[col] = str(val)
                trades_list.append(trade_dict)
            results_dict['trades'] = trades_list
            results_dict['num_trades'] = len(trades_list)
        else:
            results_dict['trades'] = []
            results_dict['num_trades'] = 0
    
    # Add metadata
    if args is not None:
        results_dict['metadata'] = {
            'symbol': args.symbol,
            'strategy': args.strategy,
            'cash': args.cash,
            'commission': args.commission,
        }
        if args.start and args.end:
            results_dict['metadata']['start_date'] = args.start
            results_dict['metadata']['end_date'] = args.end
        elif args.period:
            results_dict['metadata']['period'] = args.period
        if args.interval:
            results_dict['metadata']['interval'] = args.interval
    
    return results_dict

def run_backtest(data, strategy_class, args):
    """Run the backtest with specified parameters."""
    print(f"\nRunning backtest with {strategy_class.__name__}...")
    
    # Set up run directory if run_id is provided or json is requested
    run_path = None
    run_id = None
    if args.run_id or args.json:
        run_id = args.run_id or generate_run_id(args.strategy, args)
        run_path = setup_run_directory(run_id, args.output_dir)
        print(f"Run ID: {run_id}")
        print(f"Output directory: {run_path}")
        
        # Save data file
        if data is not None and len(data) > 0:
            data_file = os.path.join(run_path, f"{args.symbol}_data.csv")
            data.to_csv(data_file)
            print(f"Data saved to: {data_file}")
        
        # Save run metadata
        save_run_metadata(run_path, args, strategy_class, data, run_id)
    
    bt = Backtest(
        data,
        strategy_class,
        cash=args.cash,
        commission=args.commission,
        exclusive_orders=args.exclusive_orders,
    )
    
    if args.optimize:
        # Check if strategy supports optimization
        optimization_params = getattr(strategy_class, 'get_optimization_params', lambda: None)()
        
        if optimization_params is None:
            print(f"⚠️  Optimization not supported for {args.strategy} strategy")
            print("Running regular backtest instead...")
            # Fall through to regular backtest
            output = bt.run()
            print("\n" + "="*50)
            print("BACKTEST RESULTS:")
            print("="*50)
            print(output)
            
            # Save JSON if requested
            if args.json:
                json_output = results_to_json(output, bt, args)
                filename = get_strategy_filename(strategy_class) + ".json"
                if run_path:
                    filepath = os.path.join(run_path, filename)
                else:
                    filepath = os.path.join(os.getcwd(), filename)
                with open(filepath, 'w') as f:
                    json.dump(json_output, f, indent=2, default=str)
                print(f"\nJSON results saved to: {filepath}")
        else:
            print("Running optimization...")
            
            # Extract optimization parameters
            optimize_kwargs = {k: v for k, v in optimization_params.items() 
                             if k not in ['maximize', 'constraint']}
            
            # Run optimization with strategy-defined parameters
            if 'constraint' in optimization_params:
                stats = bt.optimize(
                    **optimize_kwargs,
                    maximize=optimization_params.get('maximize', 'Equity Final [$]'),
                    constraint=optimization_params['constraint']
                )
            else:
                stats = bt.optimize(
                    **optimize_kwargs,
                    maximize=optimization_params.get('maximize', 'Equity Final [$]')
                )
            
            print("\n" + "="*50)
            print("OPTIMIZATION RESULTS:")
            print("="*50)
            print(stats)
            
            # Save JSON if requested
            if args.json:
                json_output = results_to_json(stats, bt, args)
                filename = get_strategy_filename(strategy_class) + ".json"
                if run_path:
                    filepath = os.path.join(run_path, filename)
                else:
                    filepath = os.path.join(os.getcwd(), filename)
                with open(filepath, 'w') as f:
                    json.dump(json_output, f, indent=2, default=str)
                print(f"\nJSON results saved to: {filepath}")
    else:
        # Regular backtest run
        output = bt.run()
        print("\n" + "="*50)
        print("BACKTEST RESULTS:")
        print("="*50)
        print(output)
        
        # Save JSON if requested
        if args.json:
            json_output = results_to_json(output, bt, args)
            filename = get_strategy_filename(strategy_class) + ".json"
            if run_path:
                filepath = os.path.join(run_path, filename)
            else:
                filepath = os.path.join(os.getcwd(), filename)
            with open(filepath, 'w') as f:
                json.dump(json_output, f, indent=2, default=str)
            print(f"\nJSON results saved to: {filepath}")
    
    # Show plot if requested
    show_plot = args.plot and not args.no_plot
    if show_plot:
        print(f"\nGenerating plot for {args.symbol}...")
        html_filename = get_strategy_filename(strategy_class) + ".html"
        
        # If we have a run_path, save HTML directly to the run directory
        if run_path:
            html_path = os.path.join(run_path, html_filename)
            bt.plot(plot_volume=args.plot_volume, filename=html_path)
            print(f"HTML plot saved to: {html_path}")
        else:
            bt.plot(plot_volume=args.plot_volume)
    
    return bt, run_path, run_id

def main():
    """Main function."""
    args = parse_arguments()
    
    # Handle list strategies command
    if args.list_strategies:
        print("Available strategies:")
        for strategy_name in sorted(list_strategies()):
            strategy_class = get_strategy(strategy_name)
            print(f"  {strategy_name:15} - {strategy_class.__doc__ or strategy_class.__name__}")
        return
    
    # Validate required arguments
    if not args.strategy:
        print("Error: --strategy is required. Use --list-strategies to see available strategies.")
        sys.exit(1)
    
    try:
        # Load data
        data = load_data(args)
        
        # Create strategy
        strategy_class = create_strategy_instance(args)
        
        # Run backtest
        bt, run_path, run_id = run_backtest(data, strategy_class, args)
        
        if run_path:
            print(f"\nBacktest completed successfully for {args.symbol} using {args.strategy} strategy!")
            print(f"All outputs saved to: {run_path}")
        else:
            print(f"\nBacktest completed successfully for {args.symbol} using {args.strategy} strategy!")
        
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
