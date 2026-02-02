# PRD: Trend Following Strategy Using Market Structure

## Introduction

Create a trend following trading strategy that leverages the existing `HierarchicalExtremes` market structure detection system. The strategy identifies trends using classic higher-high/higher-low (uptrend) and lower-high/lower-low (downtrend) patterns at a configurable "trend level", then enters on pullbacks to swing points at a lower "entry level". Positions are managed with trailing stops at prior swing points. This approach minimizes changes to the existing market_structure files while building a complete backtesting strategy.

## Goals

- Implement a trend following strategy using the existing `HierarchicalExtremes` class
- Define uptrends as higher highs + higher lows at the trend level
- Define downtrends as lower highs + lower lows at the trend level
- Enter long positions on pullbacks to swing lows at the entry level during uptrends
- Enter short positions on pullbacks to swing highs at the entry level during downtrends
- Trail stops at prior swing points for dynamic risk management
- Integrate with the existing backtesting framework (register in `strategies/__init__.py`)
- Support parameter optimization via `get_optimization_params()`

## User Stories

### US-001: Create TrendFollowingStrategy class file
**Description:** As a developer, I need a new strategy file that imports and uses HierarchicalExtremes so that the market structure logic can drive trading decisions.

**Acceptance Criteria:**
- [ ] Create `src/strategies/trend_following_strategy.py`
- [ ] Import `HierarchicalExtremes` from `strategies.market_structure.hierarchical_extremes`
- [ ] Create `TrendFollowingStrategy` class extending `backtesting.Strategy`
- [ ] Define class-level parameters: `trend_level`, `entry_level`, `atr_lookback`, `levels`
- [ ] Strategy has docstring describing its purpose

### US-002: Initialize HierarchicalExtremes in strategy init
**Description:** As a developer, I need to initialize the HierarchicalExtremes detector in the strategy's `init()` method so that swing points are tracked throughout the backtest.

**Acceptance Criteria:**
- [ ] Instantiate `HierarchicalExtremes` with configurable `levels` and `atr_lookback` parameters
- [ ] Store reference to OHLC data arrays for use in `next()`
- [ ] Initialize state variables for tracking current position and trend

### US-003: Implement trend detection logic
**Description:** As a trader, I want the strategy to identify uptrends and downtrends using higher highs/higher lows and lower highs/lower lows at the trend level so that I only trade in the direction of the trend.

**Acceptance Criteria:**
- [ ] Uptrend detected when: current high > prior high AND current low > prior low at trend_level
- [ ] Downtrend detected when: current high < prior high AND current low < prior low at trend_level
- [ ] Neutral/no-trend state when pattern is mixed (higher high + lower low, etc.)
- [ ] Use `get_level_high_price(trend_level, lag=0)` and `lag=1` for comparison
- [ ] Trend state updates on each bar in `next()`

### US-004: Implement pullback entry logic
**Description:** As a trader, I want to enter long positions when price pulls back to a swing low during an uptrend, and short positions on pullbacks to swing highs during downtrends, so that I get favorable entry prices.

**Acceptance Criteria:**
- [ ] Long entry: uptrend active AND price touches/crosses below entry_level swing low
- [ ] Short entry: downtrend active AND price touches/crosses above entry_level swing high
- [ ] Only one position at a time (use `self.position` check)
- [ ] Entry executes via `self.buy()` or `self.sell()`

### US-005: Implement trailing stop logic
**Description:** As a trader, I want my stop loss to trail at the prior swing point so that I lock in profits as the trend continues while giving the trade room to breathe.

**Acceptance Criteria:**
- [ ] Long positions: stop at prior swing low at entry_level (updates as new lows form)
- [ ] Short positions: stop at prior swing high at entry_level (updates as new highs form)
- [ ] Stop level updates each bar when a new swing point is confirmed
- [ ] Exit triggered when price crosses stop level
- [ ] Use `self.position.close()` for exits

### US-006: Register strategy in strategies package
**Description:** As a user, I want to run the strategy via CLI using `--strategy trendfollowing` so that it integrates with the existing framework.

**Acceptance Criteria:**
- [ ] Add import in `src/strategies/__init__.py`
- [ ] Register in `STRATEGIES` dict with aliases: `'trendfollowing'`, `'trend_following'`, `'tf'`
- [ ] Add to `__all__` list

### US-007: Implement optimization parameters
**Description:** As a user, I want to optimize strategy parameters so that I can find the best configuration for different markets.

**Acceptance Criteria:**
- [ ] Implement `get_optimization_params()` classmethod
- [ ] Optimize `trend_level` (range 1-3)
- [ ] Optimize `entry_level` (range 0-2)
- [ ] Optimize `atr_lookback` (range 10-50 step 10)
- [ ] Add constraint: `entry_level < trend_level`
- [ ] Maximize `Equity Final [$]` or `Return [%]`

### US-008: Add CLI parameter support
**Description:** As a user, I want to pass strategy parameters via command line so that I can test different configurations without modifying code.

**Acceptance Criteria:**
- [ ] Add `--trend-level` argument to `main.py`
- [ ] Add `--entry-level` argument to `main.py`
- [ ] Add `--atr-lookback` argument to `main.py`
- [ ] Handle parameters in `create_strategy_instance()` for trendfollowing strategy

## Functional Requirements

- FR-1: The strategy must extend `backtesting.Strategy` base class
- FR-2: The strategy must use `HierarchicalExtremes` from the existing market_structure module without modifying that module
- FR-3: The strategy must detect uptrends when the trend_level shows higher highs AND higher lows compared to prior swing points
- FR-4: The strategy must detect downtrends when the trend_level shows lower highs AND lower lows compared to prior swing points
- FR-5: The strategy must enter long positions only during confirmed uptrends when price pulls back to entry_level swing low
- FR-6: The strategy must enter short positions only during confirmed downtrends when price pulls back to entry_level swing high
- FR-7: The strategy must maintain only one position at a time
- FR-8: The strategy must trail the stop loss at the most recent swing low (for longs) or swing high (for shorts) at the entry_level
- FR-9: The strategy must exit positions when price crosses the trailing stop level
- FR-10: The strategy must be selectable via `--strategy trendfollowing` CLI argument
- FR-11: Default parameters: `trend_level=2`, `entry_level=1`, `atr_lookback=14`, `levels=4`

## Non-Goals

- No modifications to existing market_structure files (`local_extreme.py`, `atr_directional_change.py`, `hierarchical_extremes.py`)
- No take-profit targets (exits only via trailing stop or trend reversal)
- No position sizing based on volatility (uses default backtesting.py sizing)
- No multiple concurrent positions
- No time-based filters (session times, day of week, etc.)
- No additional indicators beyond market structure

## Technical Considerations

- The `HierarchicalExtremes` class requires bar-by-bar updates via its `update()` method
- The backtesting.py framework's `next()` method is called once per bar; HierarchicalExtremes must be updated each call
- Swing points are only available after sufficient history (depends on `atr_lookback` parameter)
- The strategy should handle the warmup period gracefully (no trades until structure is established)
- Import path for market_structure may need adjustment based on Python path configuration

## Success Metrics

- Strategy runs without errors on standard test symbols (AAPL, SPY, BTC-USD)
- Backtest produces valid results with reasonable trade count
- Optimization completes and finds parameter combinations
- Strategy outperforms buy-and-hold in trending markets
- Win rate and profit factor are within expected ranges for trend following (40-50% win rate, profit factor > 1.5)

## Open Questions

- Should the strategy include a minimum bars between trades to prevent overtrading?
- Should there be a maximum number of levels parameter exposed or keep it fixed at 4?
- Should the pullback entry require price to actually touch the swing level, or is approaching within X% sufficient?
