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
        self._he = HierarchicalExtremes(levels=self.levels, atr_lookback=self.atr_lookback)
        self._high = self.data.High.s.to_numpy()
        self._low = self.data.Low.s.to_numpy()
        self._close = self.data.Close.s.to_numpy()
        self._bar_index = 0
        self._trend = 0  # 0=neutral, 1=uptrend, -1=downtrend
        self._stop_price = None

    def next(self):
        self._he.update(self._bar_index, self.data.index, self._high, self._low, self._close)
        self._bar_index += 1
