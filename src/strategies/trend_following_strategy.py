"""Trend following strategy using hierarchical market structure."""

import importlib.util
from pathlib import Path

from backtesting import Strategy

# Load HierarchicalExtremes from market-structure directory (hyphenated name)
_spec = importlib.util.spec_from_file_location(
    "hierarchical_extremes",
    Path(__file__).parent / "market-structure" / "hierarchical_extremes.py"
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
HierarchicalExtremes = _module.HierarchicalExtremes


class TrendFollowingStrategy(Strategy):
    """Trend following strategy using hierarchical market structure."""

    trend_level = 2
    entry_level = 1
    atr_lookback = 14
    levels = 4

    def init(self):
        pass

    def next(self):
        pass
