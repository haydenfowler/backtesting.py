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
import sys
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

def run_backtest(data, strategy_class, args):
    """Run the backtest with specified parameters."""
    print(f"\nRunning backtest with {strategy_class.__name__}...")
    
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
    else:
        # Regular backtest run
        output = bt.run()
        print("\n" + "="*50)
        print("BACKTEST RESULTS:")
        print("="*50)
        print(output)
    
    # Show plot if requested
    show_plot = args.plot and not args.no_plot
    if show_plot:
        print(f"\nGenerating plot for {args.symbol}...")
        bt.plot(plot_volume=args.plot_volume)
    
    return bt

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
        bt = run_backtest(data, strategy_class, args)
        
        print(f"\nBacktest completed successfully for {args.symbol} using {args.strategy} strategy!")
        
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
