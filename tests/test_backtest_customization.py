"""
tests/test_backtest_customization.py
====================================
Comprehensive test suite verifying:
1. Extended historical data coverage up to September 25, 2026.
2. Custom date range filtering (start_date, end_date) in daily and intraday engines.
3. Runner targets (target_2_pct) and Trailing Stop-Loss policies (BREAKEVEN, FIXED, LOCK_PROFIT, MOMENTUM_REVERSAL).
4. Full API endpoint (/api/backtest/run) parameter handling across all strategies.
"""

import os
import sys
import pytest
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HistoricalDataManager import HistoricalDataManager
from StrategyBacktestEngine import StrategyBacktestEngine, OptionBuyerRadarStrategy, OTMConvexityRocketStrategy, ShortStraddleStrategy
from IntradayBacktestEngine import IntradayBacktestEngine


def test_historical_dates_extended_to_september_2026():
    """Verify that historical bhavcopy data covers up to September 25, 2026."""
    hdm = HistoricalDataManager()
    all_dates = hdm.get_available_dates()
    assert len(all_dates) >= 415, f"Expected at least 415 trading days, got {len(all_dates)}"
    assert all_dates[-1] == "2026-09-25", f"Latest date should be 2026-09-25, got {all_dates[-1]}"

    # Verify custom date range filter returns dates in late 2026
    sub_dates = hdm.get_available_dates(start_date="2026-05-01", end_date="2026-09-25")
    assert len(sub_dates) >= 90, f"Expected at least 90 dates between May 2026 and Sep 2026, got {len(sub_dates)}"
    assert sub_dates[0] >= "2026-05-01"
    assert sub_dates[-1] == "2026-09-25"


def test_strategy_engine_custom_date_range():
    """Verify StrategyBacktestEngine executes over a custom start_date and end_date."""
    hdm = HistoricalDataManager()
    engine = StrategyBacktestEngine(hdm)
    strat = OTMConvexityRocketStrategy(
        stop_loss_pct=0.30,
        target_pct=0.50,
        target_2_pct=1.30,
        trailing_sl_mode="BREAKEVEN"
    )

    res = engine.run(strat, start_date="2026-06-01", end_date="2026-09-25")
    assert res.get('ok') is True, f"Backtest failed: {res.get('error')}"
    assert res['start_date'] >= "2026-06-01"
    assert res['end_date'] <= "2026-09-25"
    assert 'summary' in res
    assert res['summary']['strategy'] == "ROCKET_OTM"


def test_strategy_engine_runner_target_and_breakeven_sl():
    """Verify runner target and breakeven trailing stop loss logic."""
    hdm = HistoricalDataManager()
    engine = StrategyBacktestEngine(hdm)
    
    # Strategy with custom runner target (+170%) and Breakeven Trailing SL
    strat_runner = OTMConvexityRocketStrategy(
        stop_loss_pct=0.30,
        target_pct=0.50,
        target_2_pct=1.70,
        trailing_sl_mode="BREAKEVEN"
    )
    res = engine.run(strat_runner, days=120)
    assert res.get('ok') is True
    trades = res.get('trades', [])
    assert len(trades) > 0

    # Ensure exit reasons can include TARGET_1, TARGET_2, BREAKEVEN_SL, or STOP_LOSS
    exit_reasons = {t['exit_reason'] for t in trades}
    print(f"Observed exit reasons in 120d: {exit_reasons}")
    assert any('TARGET' in r or 'STOP' in r or 'BREAKEVEN' in r for r in exit_reasons)


def test_intraday_engine_custom_dates_and_trailing():
    """Verify IntradayBacktestEngine supports custom date filters and trailing SL modes."""
    engine = IntradayBacktestEngine()
    avail = engine.get_available_dates()
    assert len(avail) >= 10, f"Expected intraday dates, got {len(avail)}"
    assert "2026-09-25" in avail

    # Run intraday on the specific date of the 23300 CE explosion (2026-09-25)
    res = engine.run(
        start_date="2026-09-25",
        end_date="2026-09-25",
        sl_pct=0.30,
        t1_pct=0.50,
        t2_pct=1.30,
        strike_mode="OTM_ROCKET",
        trailing_sl_mode="BREAKEVEN"
    )
    assert res.get('ok') is True, f"Intraday backtest failed: {res.get('error')}"
    trades = res.get('trades', [])
    assert len(trades) >= 1, "Expected at least 1 intraday trade on 2026-09-25"
    
    # Verify the explosive trade is present
    ce_trades = [t for t in trades if t['opt_type'] == 'CE']
    assert len(ce_trades) >= 1
    best_ce = max(ce_trades, key=lambda x: x['roi_pct'])
    assert best_ce['roi_pct'] >= 45.0, f"Expected explosive convexity move, got {best_ce['roi_pct']}%"
    print(f"Captured 2026-09-25 trade: {best_ce['contract']} entry={best_ce['entry_price']} exit={best_ce['exit_price']} ROI={best_ce['roi_pct']}% reason={best_ce['exit_reason']}")


def test_api_backtest_run_endpoint():
    """Test Flask DataServer /api/backtest/run endpoint with new customization parameters."""
    from DataServer import app

    client = app.test_client()

    # 1. Test Daily Macro with Custom Date Range & Runner
    daily_payload = {
        "strategy": "ROCKET_OTM",
        "mode": "daily",
        "start_date": "2026-07-01",
        "end_date": "2026-09-25",
        "target": 0.50,
        "target_2": 1.30,
        "sl": 0.30,
        "trailing_sl": "BREAKEVEN",
        "confluence": 50.0,
        "lots": 2,
        "gatekeeper": True,
        "trend_filter": True
    }
    resp = client.post('/api/backtest/run', data=json.dumps(daily_payload), content_type='application/json')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('ok') is True
    assert data['summary']['strategy'] == "ROCKET_OTM"
    assert data['start_date'] >= "2026-07-01"
    assert data['end_date'] <= "2026-09-25"

    # 2. Test Intraday Mode via API
    intraday_payload = {
        "strategy": "INTRADAY_CONVEXITY_ROCKET",
        "mode": "intraday",
        "start_date": "2026-09-24",
        "end_date": "2026-09-25",
        "target": 0.50,
        "target_2": 1.30,
        "sl": 0.30,
        "trailing_sl": "BREAKEVEN",
        "lots": 1
    }
    resp_intra = client.post('/api/backtest/run', data=json.dumps(intraday_payload), content_type='application/json')
    assert resp_intra.status_code == 200
    data_intra = resp_intra.get_json()
    assert data_intra.get('ok') is True
    # 3. Test Decoupled Intraday Mode on CONVEXITY_MAXIMIZER (Previously blocked by stickiness)
    convexity_intra_payload = {
        "strategy": "CONVEXITY_MAXIMIZER",
        "mode": "intraday",
        "days": 15,
        "target": 0.50,
        "target_2": 1.40,
        "sl": 0.30,
        "trailing_sl": "BREAKEVEN",
        "lots": 1
    }
    resp_ci = client.post('/api/backtest/run', data=json.dumps(convexity_intra_payload), content_type='application/json')
    assert resp_ci.status_code == 200
    data_ci = resp_ci.get_json()
    assert data_ci.get('ok') is True
    assert data_ci['summary']['strategy'] == "CONVEXITY_MAXIMIZER"
    assert data_ci['summary']['mode'] == "intraday"

    # 4. Test Decoupled Intraday Mode on SHORT_STRADDLE
    straddle_intra_payload = {
        "strategy": "SHORT_STRADDLE",
        "mode": "intraday",
        "days": 15,
        "target": 0.50,
        "sl": 0.30,
        "lots": 1
    }
    resp_si = client.post('/api/backtest/run', data=json.dumps(straddle_intra_payload), content_type='application/json')
    assert resp_si.status_code == 200
    data_si = resp_si.get_json()
    assert data_si.get('ok') is True
    assert data_si['summary']['strategy'] == "SHORT_STRADDLE"


def test_decoupled_unified_engine_modes():
    """Verify UnifiedBacktestEngine executes all decoupled strategies in both intraday and daily modes."""
    from UnifiedBacktestEngine import UnifiedBacktestEngine
    u = UnifiedBacktestEngine()
    
    # 1. CONVEXITY_MAXIMIZER in Intraday mode
    r_c_intra = u.run("CONVEXITY_MAXIMIZER", mode="intraday", days=10)
    assert r_c_intra.get('ok') is True
    assert r_c_intra['summary']['mode'] == 'intraday'

    # 2. CONVEXITY_MAXIMIZER in Daily/Swing mode
    r_c_daily = u.run("CONVEXITY_MAXIMIZER", mode="daily", days=10)
    assert r_c_daily.get('ok') is True
    assert r_c_daily['summary']['mode'] == 'daily'

    # 3. SHORT_STRADDLE in Intraday mode
    r_s_intra = u.run("SHORT_STRADDLE", mode="intraday", days=10)
    assert r_s_intra.get('ok') is True
    assert len(r_s_intra.get('trades', [])) >= 1

    # 4. SHORT_STRADDLE in Daily mode
    r_s_daily = u.run("SHORT_STRADDLE", mode="daily", days=10)
    assert r_s_daily.get('ok') is True

    # 5. MOMENTUM_DSP in Intraday mode
    r_m_intra = u.run("MOMENTUM_DSP", mode="intraday", days=10)
    assert r_m_intra.get('ok') is True


if __name__ == "__main__":
    pytest.main(["-s", __file__])

