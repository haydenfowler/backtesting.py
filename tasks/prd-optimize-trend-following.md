# PRD: Optimize Trend Following Strategy for Consistent Profitability

## Introduction

The current `TrendFollowingStrategy` based on the `HierarchicalExtremes` market structure system is producing consistent losses across multiple symbols (AAPL: -36%, SPY: -19%, MSFT: -6%). The strategy has fundamental issues with its entry timing, stop placement, and trend detection that result in low win rates (14-43%) and poor profit factors (0.08-0.51). This PRD outlines a systematic approach to redesign the strategy while preserving the HierarchicalExtremes foundation, testing multiple approaches against each other to find a robust, profitable configuration that works across various market conditions.

## Goals

- Achieve positive expectancy (profit factor > 1.0) across a diverse set of US equities
- Maintain robustness across different market regimes (uptrends, downtrends, ranging)
- Avoid overfitting through walk-forward validation and multi-ticker testing
- Document each experimental approach with clear metrics for comparison
- Produce a final strategy that outperforms buy-and-hold on a risk-adjusted basis (positive alpha)

## Current State Analysis

### Baseline Performance (Default Parameters: trend_level=2, entry_level=1, atr_lookback=14)

| Symbol | Return | Win Rate | Profit Factor | # Trades | Max Drawdown |
|--------|--------|----------|---------------|----------|--------------|
| AAPL   | -36.1% | 19.4%    | 0.14          | 31       | -45.8%       |
| SPY    | -19.0% | 14.3%    | 0.08          | 14       | -21.8%       |
| MSFT   | -5.8%  | 43.8%    | 0.51          | 16       | -11.3%       |

### Identified Problems

1. **Poor Entry Timing**: Entering on pullbacks to swing lows during uptrends often catches falling knives
2. **Stops Too Tight**: Using entry_level swing points for stops gets hit by normal volatility
3. **Trend Detection Lag**: By the time HH/HL pattern confirms, much of the move is over
4. **No Trend Strength Filter**: Enters weak/choppy trends that quickly reverse
5. **No Exit on Trend Change**: Only exits via stop, not when trend structure breaks

## User Stories

### US-001: Establish baseline measurements
**Description:** As a developer, I need to measure baseline performance across all test tickers with extended history so that I have a reference point for improvements.

**Acceptance Criteria:**
- [ ] Run backtest on AAPL, MSFT, SPY, GOOGL, AMZN, META, NVDA with 5y data
- [ ] Store results in `runs/baseline-{ticker}/` directories
- [ ] Document baseline metrics in a summary comparison table
- [ ] Identify common failure patterns across tickers

### US-002: Implement trend strength filter
**Description:** As a trader, I want the strategy to only enter when trend strength is confirmed so that I avoid choppy, low-probability setups.

**Acceptance Criteria:**
- [ ] Add configurable `min_trend_bars` parameter (minimum bars since trend established)
- [ ] Add optional ADX or similar trend strength indicator filter
- [ ] Add optional higher-timeframe trend alignment check
- [ ] Test with various threshold values
- [ ] Compare results against baseline

### US-003: Redesign entry logic with confirmation
**Description:** As a trader, I want entries to require additional confirmation beyond just touching a swing level so that I avoid catching falling knives.

**Acceptance Criteria:**
- [ ] Implement "bounce confirmation" - require price to move away from swing level before entry
- [ ] Implement "breakout entry" alternative - enter on break of prior bar high/low after pullback
- [ ] Implement "close-based entry" - require bar to close above/below swing level
- [ ] Test each approach independently
- [ ] Document which approach performs best across tickers

### US-004: Implement wider/smarter stop placement
**Description:** As a trader, I want stops placed at more meaningful levels that account for volatility so that normal price fluctuations don't stop me out prematurely.

**Acceptance Criteria:**
- [ ] Implement ATR-based stop offset from swing level (e.g., swing_low - 1*ATR)
- [ ] Implement next-level-down swing point for stops (more structural)
- [ ] Implement fixed percentage stop as fallback
- [ ] Test each stop mechanism independently
- [ ] Compare stop-out frequency and average loss per trade

### US-005: Add trend-break exit logic
**Description:** As a trader, I want to exit positions when the trend structure breaks so that I don't ride losing positions down waiting for a stop hit.

**Acceptance Criteria:**
- [ ] Exit long when lower-low forms at trend_level (trend break)
- [ ] Exit long when price closes below entry_level swing low
- [ ] Exit short when higher-high forms at trend_level
- [ ] Test early-exit logic against trailing-stop-only approach
- [ ] Document impact on win rate and average trade duration

### US-006: Implement position sizing based on risk
**Description:** As a trader, I want position size calculated based on stop distance so that each trade risks a consistent percentage of capital.

**Acceptance Criteria:**
- [ ] Calculate position size as: risk_amount / stop_distance
- [ ] Add configurable `risk_per_trade` parameter (default 1-2%)
- [ ] Ensure position size respects available capital
- [ ] Test impact on overall returns and drawdown

### US-007: Add re-entry logic after stops
**Description:** As a trader, I want the ability to re-enter a trend after getting stopped out if the trend is still valid so that I don't miss the move entirely.

**Acceptance Criteria:**
- [ ] Track if stopped out of valid trend
- [ ] Allow re-entry on next valid pullback if trend persists
- [ ] Add configurable `max_entries_per_trend` parameter
- [ ] Add cooldown period between entries
- [ ] Test impact on overall profitability

### US-008: Implement walk-forward validation framework
**Description:** As a developer, I need a testing framework that validates parameter choices on out-of-sample data so that I avoid overfitting.

**Acceptance Criteria:**
- [ ] Split 5y data into 3y train / 2y test periods
- [ ] Optimize parameters on training set
- [ ] Validate on test set without re-optimization
- [ ] Report both in-sample and out-of-sample metrics
- [ ] Flag any parameter sets with >30% performance degradation

### US-009: Test alternative trend detection methods
**Description:** As a developer, I want to test whether different trend detection approaches improve results so that I use the most effective method.

**Acceptance Criteria:**
- [ ] Test using level 1 for trend detection (faster signals)
- [ ] Test using level 3 for trend detection (slower but more reliable)
- [ ] Test requiring 2 consecutive HH/HL patterns before trend confirmation
- [ ] Test adding moving average filter (price above/below MA for trend)
- [ ] Compare all approaches on consistent test data

### US-010: Implement comprehensive results comparison system
**Description:** As a developer, I need to systematically compare all experimental approaches so that I can objectively select the best configuration.

**Acceptance Criteria:**
- [ ] Each experiment run saves to `runs/{experiment-id}/`
- [ ] Create comparison script that aggregates results across experiments
- [ ] Rank experiments by composite score (return, sharpe, max_dd, consistency)
- [ ] Generate markdown summary of top 5 configurations
- [ ] Identify which changes had most positive impact

### US-011: Final integration and validation
**Description:** As a developer, I need to combine the best-performing modifications into a final strategy and validate on fresh data.

**Acceptance Criteria:**
- [ ] Integrate top 3-5 improvements that compound well together
- [ ] Run final backtest on all 7 test tickers with 5y data
- [ ] Achieve positive returns on at least 5/7 tickers
- [ ] Achieve profit factor > 1.0 on at least 5/7 tickers
- [ ] Document final parameter configuration and rationale

## Functional Requirements

- FR-1: The strategy must use `HierarchicalExtremes` as the foundation for market structure detection
- FR-2: The strategy must support configurable trend detection level (1-3)
- FR-3: The strategy must support configurable entry confirmation method
- FR-4: The strategy must support configurable stop placement method (swing-based, ATR-based, or hybrid)
- FR-5: The strategy must exit positions on trend structure breaks, not just stop hits
- FR-6: The strategy must calculate position size based on stop distance and risk percentage
- FR-7: All experiments must save complete results to the `runs/` directory with unique IDs
- FR-8: The strategy must be validated on at least 7 US equity tickers with 5+ years of data
- FR-9: Parameter optimization must use walk-forward methodology to prevent overfitting
- FR-10: The final strategy must achieve positive expectancy across diverse market conditions

## Non-Goals

- No intraday trading (daily bars only for this iteration)
- No portfolio-level position management (single position at a time)
- No machine learning or complex optimization algorithms
- No modifications to the core `HierarchicalExtremes` class
- No cryptocurrency or forex testing (US equities only for this phase)
- No transaction cost optimization beyond the standard commission model

## Technical Considerations

- Test tickers: AAPL, MSFT, SPY, GOOGL, AMZN, META, NVDA
- Data period: 5 years (2021-2026) for comprehensive market regime coverage
- Train period: 2021-2023 (includes bull market, 2022 bear market)
- Test period: 2024-2026 (out-of-sample validation)
- Each experiment should run on all tickers before drawing conclusions
- Beware of survivorship bias in ticker selection (all are mega-caps that survived)
- Commission: 0.2% round-trip (default) to account for realistic trading costs

## Experimental Approach

### Phase 1: Baseline & Diagnostics
1. Run baseline on all 7 tickers with 5y data
2. Analyze trade-by-trade results to identify failure patterns
3. Categorize losses: stopped out too early, trend never materialized, etc.

### Phase 2: Individual Improvements
Test each modification in isolation against baseline:
1. Trend strength filters (US-002)
2. Entry confirmation methods (US-003)
3. Stop placement alternatives (US-004)
4. Trend-break exits (US-005)
5. Alternative trend detection (US-009)

### Phase 3: Combination Testing
1. Identify top 3 individual improvements
2. Test combinations (A+B, A+C, B+C, A+B+C)
3. Check for synergies and conflicts between modifications

### Phase 4: Validation & Finalization
1. Walk-forward validation on best combinations
2. Final parameter selection
3. Out-of-sample testing on held-out period
4. Document final strategy configuration

## Success Metrics

| Metric | Baseline (avg) | Target |
|--------|----------------|--------|
| Return % | -20% | > 0% |
| Win Rate | 25% | > 35% |
| Profit Factor | 0.24 | > 1.2 |
| Sharpe Ratio | -1.5 | > 0.5 |
| Max Drawdown | -26% | < 20% |
| Alpha | -24% | > 0% |
| Profitable Tickers | 0/7 | >= 5/7 |

## Risk of Local Maximums

The optimization process must guard against finding parameters that work only on specific tickers or time periods:

1. **Cross-validation**: Any parameter change must improve results on at least 4/7 tickers
2. **Regime testing**: Verify improvements hold in both trending (2021, 2023-2024) and ranging/bear (2022) periods
3. **Simplicity bias**: Prefer simpler changes with intuitive rationale over complex parameter tuning
4. **Out-of-sample validation**: Final configuration must be tested on 2024-2026 data not used for optimization

## Open Questions

- Should short positions be disabled entirely given the long-term upward bias of equities?
- Should different parameters be allowed for different market regimes (detected via volatility)?
- Is the HierarchicalExtremes swing detection the right foundation, or should we consider simpler pivot detection?
- Should we add a maximum holding period to prevent capital being tied up in stagnant positions?
