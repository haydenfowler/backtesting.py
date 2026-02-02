"""
Strategies package for backtesting framework.

This module exports all available trading strategies and provides
a registry for easy selection via command line arguments.
"""

from .chatgpt_strategy import ChatGPTStrategy
from .fvgStrategy import FvgStrategy
from .sma_cross import SmaCross
from .rsi_strategy import RSIStrategy
from .sma_macd_strategy import SmaMacdStrategy
from .trend_following_strategy import TrendFollowingStrategy

# Strategy registry for CLI selection
STRATEGIES = {
    'chatgpt': ChatGPTStrategy,
    'fvg': FvgStrategy,
    'fairvaluegap': FvgStrategy,  # Alias for fvg
    'sma': SmaCross,
    'smacross': SmaCross,  # Alias for sma
    'rsi': RSIStrategy,
    'smamacd': SmaMacdStrategy,
    'sma_macd': SmaMacdStrategy,  # Alias for smamacd
    'trendfollowing': TrendFollowingStrategy,
    'trend_following': TrendFollowingStrategy,
    'tf': TrendFollowingStrategy,
}

# Export strategies
__all__ = [
    'ChatGPTStrategy',
    'FvgStrategy',
    'SmaCross',
    'RSIStrategy',
    'SmaMacdStrategy',
    'TrendFollowingStrategy',
    'STRATEGIES',
]

def get_strategy(name: str):
    """
    Get strategy class by name.
    
    Args:
        name (str): Strategy name (case-insensitive)
        
    Returns:
        Strategy class
        
    Raises:
        ValueError: If strategy name is not found
    """
    name_lower = name.lower()
    if name_lower not in STRATEGIES:
        available = ', '.join(STRATEGIES.keys())
        raise ValueError(f"Strategy '{name}' not found. Available strategies: {available}")
    
    return STRATEGIES[name_lower]

def list_strategies():
    """Return list of available strategy names."""
    return list(STRATEGIES.keys()) 