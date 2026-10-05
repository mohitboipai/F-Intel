"""
tests/test_convexity_rocket_suite.py
====================================
Comprehensive test suite verifying the OTM Convexity Rocket Strategy
(Vanna/Volga second-order Greeks acceleration engine).
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HistoricalDataManager import HistoricalDataManager
from StrategyBacktestEngine import StrategyBacktestEngine, OTMConvexityRocketStrategy
from IntradayBacktestEngine import IntradayBacktestEngine

def test_otm_convexity_rocket_initialization():
    strat = OTMConvexityRocketStrategy()
    assert strat.name == "ROCKET_OTM"
    assert strat.strategy_type == "BUYER"
    assert strat.stop_loss_pct == 0.30
    assert strat.target_pct == 0.50
    assert strat.target_2_pct == 1.30

def test_otm_convexity_rocket_multiyear_bhavcopy():
    hdm = HistoricalDataManager()
    engine = StrategyBacktestEngine(hdm)
    strat = OTMConvexityRocketStrategy()
    res = engine.run(strat, days=90)
    assert res.get('ok') is True
    summary = res['summary']
    assert summary['strategy'] == "ROCKET_OTM"
    assert summary['total_trades'] > 0
    assert summary['profit_factor'] > 1.0

def test_intraday_convexity_rocket_23300_ce_capture():
    engine = IntradayBacktestEngine()
    res = engine.run(target_dates=['2026-09-25'], strike_mode='OTM_ROCKET')
    assert res.get('ok') is True
    summary = res['summary']
    assert summary['strategy'] == 'INTRADAY_CONVEXITY_ROCKET'
    trades = res.get('trades', [])
    assert len(trades) > 0
    
    # Verify 23300 CE move was captured with Target 2 (+70% to +142% ROI)
    ce_23300_trades = [t for t in trades if '23300' in t['contract'] and t['opt_type'] == 'CE']
    assert len(ce_23300_trades) >= 1
    best_trade = max(ce_23300_trades, key=lambda t: t['roi_pct'])
    assert best_trade['roi_pct'] > 100.0
    assert best_trade['lot_pnl'] > 2000.0

def test_intraday_convexity_rocket_22950_pe_capture():
    engine = IntradayBacktestEngine()
    res = engine.run(target_dates=['2026-09-24'], strike_mode='OTM_ROCKET')
    assert res.get('ok') is True
    trades = res.get('trades', [])
    assert len(trades) > 0
    pe_trades = [t for t in trades if t['opt_type'] == 'PE']
    assert len(pe_trades) >= 1
    best_pe = max(pe_trades, key=lambda t: t['roi_pct'])
    assert best_pe['roi_pct'] > 100.0
