"""Trend following strategy using hierarchical market structure."""
from __future__ import annotations

import math

import pandas as pd
from backtesting import Strategy

from .market_structure.hierarchical_extremes import HierarchicalExtremes


class TrendFollowingStrategy(Strategy):
    """Trend following strategy using hierarchical market structure."""

    trend_level = 2
    entry_level = 1
    atr_lookback = 14
    levels = 4
    min_trend_bars = 0  # Minimum bars to wait after trend is established before entry
    entry_mode = 'touch'  # Entry mode: 'touch', 'bounce', 'breakout'
    stop_mode = 'swing'  # Stop mode: 'swing', 'atr', 'swing_atr'
    atr_stop_mult = 1.0  # ATR multiplier for stop calculation
    exit_on_trend_break = False  # Exit position when trend structure breaks
    use_risk_sizing = False  # Use risk-based position sizing
    risk_per_trade = 0.02  # Risk per trade as fraction of equity (2% default)
    max_entries_per_trend = 1  # Maximum entries allowed per trend direction
    reentry_cooldown_bars = 5  # Minimum bars to wait after exit before re-entry
    use_ma_filter = False  # Use moving average filter for trend confirmation
    ma_period = 50  # Period for the moving average filter

    def init(self):
        self._he = HierarchicalExtremes(levels=self.levels, atr_lookback=self.atr_lookback)
        self._high = self.data.High.s.to_numpy()
        self._low = self.data.Low.s.to_numpy()
        self._close = self.data.Close.s.to_numpy()
        self._bar_index = 0
        self._trend = 0  # 0=neutral, 1=uptrend, -1=downtrend
        self._trend_start_bar = 0  # Bar when current trend was established
        self._stop_price = None
        self._entry_atr = None  # ATR value at entry for consistent stop calculation
        # Pending entry state for bounce/breakout modes
        self._pending_entry = None  # {'direction': 1/-1, 'swing_level': price, 'prior_bar_high': price, 'prior_bar_low': price}
        # Re-entry tracking
        self._entries_this_trend = 0  # Number of entries in the current trend direction
        self._last_exit_bar = -999  # Bar when last exit occurred (initialized to allow first entry)
        # Moving average filter
        self._ma = self.I(lambda x, n: pd.Series(x).rolling(n).mean(), self.data.Close, self.ma_period)

    def _get_current_atr(self) -> float:
        """Get the current ATR value from the base directional change detector."""
        return self._he._base_dc._curr_atr

    def _ma_filter_allows_entry(self, direction: int) -> bool:
        """Check if MA filter allows entry in the given direction.

        Args:
            direction: 1 for long, -1 for short

        Returns:
            True if MA filter is disabled or conditions are met
        """
        if not self.use_ma_filter:
            return True
        ma_value = self._ma[-1]
        if math.isnan(ma_value):
            return False  # Don't enter if MA not yet calculated
        close = self.data.Close[-1]
        if direction == 1:  # Long
            return close > ma_value
        else:  # Short
            return close < ma_value

    def _calculate_stop(self, direction: int, entry_price: float, swing_stop: float) -> float:
        """Calculate stop price based on stop_mode.

        Args:
            direction: 1 for long, -1 for short
            entry_price: The entry price of the trade
            swing_stop: The swing-based stop price (prior swing low for long, prior swing high for short)

        Returns:
            The calculated stop price
        """
        atr = self._get_current_atr()
        self._entry_atr = atr  # Store ATR at entry for consistent calculation

        if self.stop_mode == 'swing':
            return swing_stop
        elif self.stop_mode == 'atr':
            # Stop at entry price minus/plus atr_stop_mult * ATR
            if direction == 1:  # Long
                return entry_price - self.atr_stop_mult * atr
            else:  # Short
                return entry_price + self.atr_stop_mult * atr
        elif self.stop_mode == 'swing_atr':
            # Stop at swing level minus/plus atr_stop_mult * ATR
            if direction == 1:  # Long
                return swing_stop - self.atr_stop_mult * atr
            else:  # Short
                return swing_stop + self.atr_stop_mult * atr
        else:
            # Default to swing mode
            return swing_stop

    def _calculate_position_size(self, entry_price: float, stop_price: float) -> float | None:
        """Calculate position size based on risk per trade.

        Args:
            entry_price: The expected entry price
            stop_price: The stop loss price

        Returns:
            Position size as number of shares, or None if risk sizing is disabled.
            Returns None if stop distance is zero or negative to avoid division by zero.
        """
        if not self.use_risk_sizing:
            return None

        stop_distance = abs(entry_price - stop_price)
        if stop_distance <= 0:
            return None

        # Calculate risk amount in dollars
        risk_amount = self.equity * self.risk_per_trade

        # Calculate position size in shares
        shares = risk_amount / stop_distance

        # Clamp to available equity (calculate max affordable shares)
        max_shares = self.equity / entry_price
        shares = min(shares, max_shares)

        # Must be at least 1 share
        return max(1, int(shares))

    def next(self):
        self._he.update(self._bar_index, self.data.index, self._high, self._low, self._close)
        self._bar_index += 1

        # Trend detection using higher highs/higher lows and lower highs/lower lows
        curr_high = self._he.get_level_high_price(self.trend_level, lag=0)
        prior_high = self._he.get_level_high_price(self.trend_level, lag=1)
        curr_low = self._he.get_level_low_price(self.trend_level, lag=0)
        prior_low = self._he.get_level_low_price(self.trend_level, lag=1)

        # Check for NaN values - if any are NaN, set neutral trend
        prev_trend = self._trend
        if math.isnan(curr_high) or math.isnan(prior_high) or math.isnan(curr_low) or math.isnan(prior_low):
            new_trend = 0
        elif curr_high > prior_high and curr_low > prior_low:
            # Higher high AND higher low = uptrend
            new_trend = 1
        elif curr_high < prior_high and curr_low < prior_low:
            # Lower high AND lower low = downtrend
            new_trend = -1
        else:
            # Mixed pattern = neutral
            new_trend = 0

        # Track when trend changes from neutral or opposite direction
        if new_trend != 0 and (prev_trend == 0 or prev_trend != new_trend):
            self._trend_start_bar = self._bar_index
            self._entries_this_trend = 0  # Reset entry counter when trend changes
        self._trend = new_trend

        # Check if trend has been established long enough for entry
        bars_since_trend_start = self._bar_index - self._trend_start_bar
        trend_mature = bars_since_trend_start >= self.min_trend_bars

        # Check if re-entry is allowed (under max entries and cooldown period elapsed)
        bars_since_last_exit = self._bar_index - self._last_exit_bar
        reentry_allowed = (self._entries_this_trend < self.max_entries_per_trend and
                          bars_since_last_exit >= self.reentry_cooldown_bars)

        # Clear pending entry if trend changes
        if self._pending_entry is not None and self._trend != self._pending_entry['direction']:
            self._pending_entry = None

        # Check for pending entry confirmation (bounce/breakout modes)
        if self._pending_entry is not None and not self.position and reentry_allowed:
            pending = self._pending_entry
            if self.entry_mode == 'bounce':
                # Bounce confirmation: close must be on the right side of swing level
                if pending['direction'] == 1:  # Long
                    if self.data.Close[-1] > pending['swing_level'] and self._ma_filter_allows_entry(1):
                        entry_price = float(self.data.Close[-1])
                        swing_stop = self._he.get_level_low_price(self.entry_level, lag=1)
                        self._stop_price = self._calculate_stop(1, entry_price, swing_stop)
                        size = self._calculate_position_size(entry_price, self._stop_price)
                        if size is not None:
                            self.buy(size=size)
                        else:
                            self.buy()
                        self._entries_this_trend += 1
                        self._pending_entry = None
                    else:
                        # Confirmation failed, clear pending
                        self._pending_entry = None
                else:  # Short
                    if self.data.Close[-1] < pending['swing_level'] and self._ma_filter_allows_entry(-1):
                        entry_price = float(self.data.Close[-1])
                        swing_stop = self._he.get_level_high_price(self.entry_level, lag=1)
                        self._stop_price = self._calculate_stop(-1, entry_price, swing_stop)
                        size = self._calculate_position_size(entry_price, self._stop_price)
                        if size is not None:
                            self.sell(size=size)
                        else:
                            self.sell()
                        self._entries_this_trend += 1
                        self._pending_entry = None
                    else:
                        # Confirmation failed, clear pending
                        self._pending_entry = None
            elif self.entry_mode == 'breakout':
                # Breakout confirmation: price must break prior bar high (long) or low (short)
                if pending['direction'] == 1:  # Long
                    if self.data.High[-1] > pending['prior_bar_high'] and self._ma_filter_allows_entry(1):
                        entry_price = float(self.data.Close[-1])
                        swing_stop = self._he.get_level_low_price(self.entry_level, lag=1)
                        self._stop_price = self._calculate_stop(1, entry_price, swing_stop)
                        size = self._calculate_position_size(entry_price, self._stop_price)
                        if size is not None:
                            self.buy(size=size)
                        else:
                            self.buy()
                        self._entries_this_trend += 1
                        self._pending_entry = None
                    # Don't clear pending on failure - allow breakout to happen on later bars
                else:  # Short
                    if self.data.Low[-1] < pending['prior_bar_low'] and self._ma_filter_allows_entry(-1):
                        entry_price = float(self.data.Close[-1])
                        swing_stop = self._he.get_level_high_price(self.entry_level, lag=1)
                        self._stop_price = self._calculate_stop(-1, entry_price, swing_stop)
                        size = self._calculate_position_size(entry_price, self._stop_price)
                        if size is not None:
                            self.sell(size=size)
                        else:
                            self.sell()
                        self._entries_this_trend += 1
                        self._pending_entry = None
                    # Don't clear pending on failure - allow breakout to happen on later bars

        # Entry logic based on mode
        entry_low = self._he.get_level_low_price(self.entry_level)
        entry_high = self._he.get_level_high_price(self.entry_level)

        # Long entry logic: price pulls back to swing low during uptrend
        if (self._trend == 1 and not self.position and trend_mature and reentry_allowed and
                self._pending_entry is None and
                not math.isnan(entry_low) and self.data.Low[-1] <= entry_low):
            if self.entry_mode == 'touch' and self._ma_filter_allows_entry(1):
                entry_price = float(self.data.Close[-1])
                swing_stop = self._he.get_level_low_price(self.entry_level, lag=1)
                self._stop_price = self._calculate_stop(1, entry_price, swing_stop)
                size = self._calculate_position_size(entry_price, self._stop_price)
                if size is not None:
                    self.buy(size=size)
                else:
                    self.buy()
                self._entries_this_trend += 1
            elif self.entry_mode in ('bounce', 'breakout'):
                # Set pending entry, confirmation on next bar
                self._pending_entry = {
                    'direction': 1,
                    'swing_level': entry_low,
                    'prior_bar_high': float(self.data.High[-1]),
                    'prior_bar_low': float(self.data.Low[-1])
                }

        # Short entry logic: price pulls back to swing high during downtrend
        if (self._trend == -1 and not self.position and trend_mature and reentry_allowed and
                self._pending_entry is None and
                not math.isnan(entry_high) and self.data.High[-1] >= entry_high):
            if self.entry_mode == 'touch' and self._ma_filter_allows_entry(-1):
                entry_price = float(self.data.Close[-1])
                swing_stop = self._he.get_level_high_price(self.entry_level, lag=1)
                self._stop_price = self._calculate_stop(-1, entry_price, swing_stop)
                size = self._calculate_position_size(entry_price, self._stop_price)
                if size is not None:
                    self.sell(size=size)
                else:
                    self.sell()
                self._entries_this_trend += 1
            elif self.entry_mode in ('bounce', 'breakout'):
                # Set pending entry, confirmation on next bar
                self._pending_entry = {
                    'direction': -1,
                    'swing_level': entry_high,
                    'prior_bar_high': float(self.data.High[-1]),
                    'prior_bar_low': float(self.data.Low[-1])
                }

        # Trend-break exit logic (takes precedence over trailing stop)
        if self.exit_on_trend_break and self.position:
            if self.position.is_long and new_trend != 1 and prev_trend == 1:
                # Exit long when uptrend breaks (trend changes to neutral or downtrend)
                self.position.close()
                self._stop_price = None
                self._entry_atr = None
                self._last_exit_bar = self._bar_index
            elif self.position.is_short and new_trend != -1 and prev_trend == -1:
                # Exit short when downtrend breaks (trend changes to neutral or uptrend)
                self.position.close()
                self._stop_price = None
                self._entry_atr = None
                self._last_exit_bar = self._bar_index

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
                    self._entry_atr = None
                    self._last_exit_bar = self._bar_index
            else:
                # Short position: update trailing stop to min of current stop and new swing high
                new_stop = self._he.get_level_high_price(self.entry_level, lag=1)
                if not math.isnan(new_stop):
                    self._stop_price = min(self._stop_price, new_stop)
                # Exit short when price hits stop
                if self.data.High[-1] >= self._stop_price:
                    self.position.close()
                    self._stop_price = None
                    self._entry_atr = None
                    self._last_exit_bar = self._bar_index

    @classmethod
    def get_optimization_params(cls):
        """Return optimization parameters for this strategy."""
        return {
            'trend_level': range(1, 4),
            'entry_level': range(0, 3),
            'atr_lookback': range(10, 51, 10),
            'min_trend_bars': range(0, 11, 2),
            'ma_period': [20, 50, 100, 200],
            'maximize': 'Return [%]',
            'constraint': lambda param: param.entry_level < param.trend_level
        }
