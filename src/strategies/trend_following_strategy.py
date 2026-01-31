"""Trend following strategy using hierarchical market structure."""

import importlib.util
import math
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

        # Trend detection using higher highs/higher lows and lower highs/lower lows
        curr_high = self._he.get_level_high_price(self.trend_level, lag=0)
        prior_high = self._he.get_level_high_price(self.trend_level, lag=1)
        curr_low = self._he.get_level_low_price(self.trend_level, lag=0)
        prior_low = self._he.get_level_low_price(self.trend_level, lag=1)

        # Check for NaN values - if any are NaN, set neutral trend
        if math.isnan(curr_high) or math.isnan(prior_high) or math.isnan(curr_low) or math.isnan(prior_low):
            self._trend = 0
        elif curr_high > prior_high and curr_low > prior_low:
            # Higher high AND higher low = uptrend
            self._trend = 1
        elif curr_high < prior_high and curr_low < prior_low:
            # Lower high AND lower low = downtrend
            self._trend = -1
        else:
            # Mixed pattern = neutral
            self._trend = 0

        # Long entry logic: enter when price pulls back to swing low during uptrend
        entry_low = self._he.get_level_low_price(self.entry_level)
        if (self._trend == 1 and not self.position and
                not math.isnan(entry_low) and self.data.Low[-1] <= entry_low):
            self.buy()
            self._stop_price = self._he.get_level_low_price(self.entry_level, lag=1)

        # Short entry logic: enter when price pulls back to swing high during downtrend
        entry_high = self._he.get_level_high_price(self.entry_level)
        if (self._trend == -1 and not self.position and
                not math.isnan(entry_high) and self.data.High[-1] >= entry_high):
            self.sell()
            self._stop_price = self._he.get_level_high_price(self.entry_level, lag=1)

        # Trailing stop logic for position management
        if self.position and self._stop_price is not None:
            if self.position.is_long:
                # Update trailing stop to max of current stop and new swing low
                new_stop = self._he.get_level_low_price(self.entry_level, lag=1)
                if not math.isnan(new_stop):
                    self._stop_price = max(self._stop_price, new_stop)
                # Exit long when price hits stop
                if self.data.Low[-1] <= self._stop_price:
                    self.position.close()
                    self._stop_price = None
            else:
                # Short position: update trailing stop to min of current stop and new swing high
                new_stop = self._he.get_level_high_price(self.entry_level, lag=1)
                if not math.isnan(new_stop):
                    self._stop_price = min(self._stop_price, new_stop)
                # Exit short when price hits stop
                if self.data.High[-1] >= self._stop_price:
                    self.position.close()
                    self._stop_price = None

    @classmethod
    def get_optimization_params(cls):
        """Return optimization parameters for this strategy."""
        return {
            'trend_level': range(1, 4),
            'entry_level': range(0, 3),
            'atr_lookback': range(10, 51, 10),
            'maximize': 'Return [%]',
            'constraint': lambda param: param.entry_level < param.trend_level
        }
