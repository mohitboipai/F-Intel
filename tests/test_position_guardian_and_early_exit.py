"""
test_position_guardian_and_early_exit.py
========================================
Unit tests for Stage 3 Position Guardian, Early Loss-Cutting, Dynamic Trailing,
and Pre-Flight Risk Sizing.
"""

import pytest
import os
import tempfile
import pandas as pd
from PositionGuardian import PositionGuardian
from LiveTradeTracker import LiveTradeTracker
from PortfolioManager import PortfolioManager
from OptionBuyerEngine import OptionBuyerEngine


class DummyHub:
    def __init__(self):
        self.broadcasts = []

    def broadcast(self, msg):
        self.broadcasts.append(msg)


@pytest.fixture
def temp_portfolio(tmp_path):
    fpath = str(tmp_path / "test_portfolio.json")
    pm = PortfolioManager(filepath=fpath)
    return pm


@pytest.fixture
def guardian():
    return PositionGuardian(auto_pilot=True)


@pytest.fixture
def tracker():
    return LiveTradeTracker(lot_size=65)


def test_position_guardian_autopilot_toggle():
    g = PositionGuardian(auto_pilot=False)
    assert not g.get_auto_pilot()
    g.set_auto_pilot(True)
    assert g.get_auto_pilot()
    g.set_auto_pilot(False)
    assert not g.get_auto_pilot()


def test_hard_stop_loss_auto_exit(temp_portfolio, guardian, tracker):
    # Deploy a test CE buy position
    pos = temp_portfolio.deploy(
        strategy_name="Test CE Buyer",
        legs=[{
            "opt_type": "CE",
            "strike": 23200.0,
            "action": "BUY",
            "lots": 1,
            "price": 100.0
        }],
        spot=23200.0,
        sl_premium=85.0,  # SL at 85
        target_premiums=[125.0, 155.0]
    )
    pos_id = pos["id"]
    assert len(temp_portfolio.data["active"]) == 1

    # Simulate live option price dropping to 80 (below SL of 85)
    live_chain = {"CE": {23200.0: 80.0}}
    hub = DummyHub()

    guardian.evaluate_active_positions(
        portfolio_mgr=temp_portfolio,
        live_tracker=tracker,
        spot=23150.0,
        gate_res={"allow_trade": True, "regime": "Short Gamma Expansion"},
        dsp_res={"ss_slope": -0.10, "trigger": "LONG_PUT"},
        live_chain=live_chain,
        session_window="MORNING_EXPANSION",
        hub=hub
    )

    # Position should have been auto-exited
    assert len(temp_portfolio.data["active"]) == 0
    assert len(temp_portfolio.data["history"]) == 1
    closed = temp_portfolio.data["history"][0]
    assert closed["id"] == pos_id
    assert closed["exit_reason"] in ("SL_BREACHED", "STOPPED_OUT")
    assert closed["realized_pnl"] == (80.0 - 100.0) * 65  # -1300 INR

    # Verify WebSocket broadcast
    exit_msgs = [m for m in hub.broadcasts if m.get("type") == "position_auto_exited"]
    assert len(exit_msgs) == 1
    assert exit_msgs[0]["payload"]["pos_id"] == pos_id


def test_early_loss_cut_on_dead_slope(temp_portfolio, guardian, tracker):
    # Deploy CE buy position at 100
    pos = temp_portfolio.deploy(
        strategy_name="Daily Momentum Buyer",
        legs=[{
            "opt_type": "CE",
            "strike": 23200.0,
            "action": "BUY",
            "lots": 1,
            "price": 100.0
        }],
        spot=23200.0,
        sl_premium=80.0,
        target_premiums=[125.0, 155.0]
    )
    pos_id = pos["id"]

    # Price has dropped slightly to 95 (-5% loss, NOT hit 80 SL yet)
    live_chain = {"CE": {23200.0: 95.0}}
    hub = DummyHub()

    # Adverse slope (CE position, but slope is -0.02)
    dsp_adverse = {"ss_slope": -0.02, "trigger": "NEUTRAL", "current_cog": 0.0, "current_cog_signal": 0.0}

    # 1st check: bars_slope_against becomes 1 (no exit yet)
    guardian.evaluate_active_positions(
        portfolio_mgr=temp_portfolio,
        live_tracker=tracker,
        spot=23190.0,
        dsp_res=dsp_adverse,
        live_chain=live_chain,
        session_window="MORNING_EXPANSION",
        hub=hub
    )
    assert len(temp_portfolio.data["active"]) == 1
    assert temp_portfolio.data["active"][0].get("bars_slope_against") == 1

    # 2nd check: bars_slope_against becomes 2 -> triggers SLOPE_DEAD -> Early Exit!
    guardian.evaluate_active_positions(
        portfolio_mgr=temp_portfolio,
        live_tracker=tracker,
        spot=23188.0,
        dsp_res=dsp_adverse,
        live_chain=live_chain,
        session_window="MORNING_EXPANSION",
        hub=hub
    )

    assert len(temp_portfolio.data["active"]) == 0
    assert len(temp_portfolio.data["history"]) == 1
    closed = temp_portfolio.data["history"][0]
    assert closed["exit_reason"] == "SLOPE_DEAD"
    # Loss was cut early at 95 (loss of -325 INR instead of -1300 at full SL!)
    assert closed["realized_pnl"] == (95.0 - 100.0) * 65


def test_early_loss_cut_on_momentum_invalidation(temp_portfolio, guardian, tracker):
    # Deploy CE buy position at 100
    pos = temp_portfolio.deploy(
        strategy_name="Daily Momentum Buyer",
        legs=[{
            "opt_type": "CE",
            "strike": 23200.0,
            "action": "BUY",
            "lots": 1,
            "price": 100.0
        }],
        spot=23200.0,
        sl_premium=80.0,
        target_premiums=[125.0, 155.0]
    )
    pos_id = pos["id"]

    # Price dropped to 94 (-6%), and fast momentum reversed into LONG_PUT
    live_chain = {"CE": {23200.0: 94.0}}
    hub = DummyHub()
    dsp_reversal = {"ss_slope": -0.12, "trigger": "LONG_PUT"}

    guardian.evaluate_active_positions(
        portfolio_mgr=temp_portfolio,
        live_tracker=tracker,
        spot=23180.0,
        dsp_res=dsp_reversal,
        live_chain=live_chain,
        session_window="MORNING_EXPANSION",
        hub=hub
    )

    assert len(temp_portfolio.data["active"]) == 0
    assert len(temp_portfolio.data["history"]) == 1
    closed = temp_portfolio.data["history"][0]
    assert closed["exit_reason"] == "MOMENTUM_INVALIDATED"
    assert closed["realized_pnl"] == (94.0 - 100.0) * 65


def test_dead_zone_freeze_loss_cut(temp_portfolio, guardian, tracker):
    # Deploy CE buy position at 100
    pos = temp_portfolio.deploy(
        strategy_name="Daily Momentum Buyer",
        legs=[{
            "opt_type": "CE",
            "strike": 23200.0,
            "action": "BUY",
            "lots": 1,
            "price": 100.0
        }],
        spot=23200.0,
        sl_premium=80.0,
        target_premiums=[125.0, 155.0]
    )

    # Price at 97 (small loss), but dead zone (11:30-13:00) reached
    live_chain = {"CE": {23200.0: 97.0}}
    hub = DummyHub()

    guardian.evaluate_active_positions(
        portfolio_mgr=temp_portfolio,
        live_tracker=tracker,
        spot=23200.0,
        live_chain=live_chain,
        session_window="DEAD_ZONE_FREEZE",
        hub=hub
    )

    assert len(temp_portfolio.data["active"]) == 0
    assert len(temp_portfolio.data["history"]) == 1
    closed = temp_portfolio.data["history"][0]
    assert closed["exit_reason"] == "DEAD_ZONE_CUT"


def test_dynamic_trailing_sl_on_target1(temp_portfolio, guardian, tracker):
    # Deploy CE buy position at 100, SL at 85, T1 at 122
    pos = temp_portfolio.deploy(
        strategy_name="Daily Momentum Buyer",
        legs=[{
            "opt_type": "CE",
            "strike": 23200.0,
            "action": "BUY",
            "lots": 1,
            "price": 100.0
        }],
        spot=23200.0,
        sl_premium=85.0,
        target_premiums=[122.0, 155.0]
    )
    pos_id = pos["id"]

    # Price surges to 121 (approaching T1 of 122, >= 98% of T1)
    live_chain = {"CE": {23200.0: 121.0}}
    hub = DummyHub()

    guardian.evaluate_active_positions(
        portfolio_mgr=temp_portfolio,
        live_tracker=tracker,
        spot=23240.0,
        dsp_res={"ss_slope": 0.45, "trigger": "LONG_CALL"},
        live_chain=live_chain,
        session_window="MORNING_EXPANSION",
        hub=hub
    )

    # Position should STILL be active, but SL trailed to 102.0 (Breakeven + 2%)
    assert len(temp_portfolio.data["active"]) == 1
    active_pos = temp_portfolio.data["active"][0]
    assert active_pos["sl_premium"] == 102.0
    assert active_pos.get("target_1_hit") is True

    # Verify WebSocket trail broadcast
    trail_msgs = [m for m in hub.broadcasts if m.get("type") == "position_sl_trailed"]
    assert len(trail_msgs) == 1
    assert trail_msgs[0]["payload"]["new_sl"] == 102.0


def test_option_buyer_risk_budget_sizing():
    obe = OptionBuyerEngine(lot_size=65)
    obe.account_capital = 100000.0
    obe.max_risk_pct = 0.015  # 1.5% max risk = 1500 INR

    df_chain = pd.DataFrame([
        {'strike': 23200.0, 'type': 'CE', 'price': 100.0, 'iv': 13.0, 'delta': 0.50, 'gamma': 0.001}
    ])

    confluence = {
        'verdict': 'BULLISH',
        'score': 1.0,
        'confidence': 0.85,
        'dsp_signals': {'ss_slope': 0.35, 'trigger': 'LONG_CALL', 'current_cog': 1.0, 'current_cog_signal': 0.5}
    }

    setup = obe.generate_trade_setup(
        confluence_verdict=confluence,
        spot=23200.0,
        vwap=23190.0,
        df_chain=df_chain,
        session_time="10:15:00",
        enforce_session_window=False,
        ema9=23195.0,
        min_slope_conviction=0.20,
        atr_14=25.0
    )

    assert setup is not None
    assert setup["trade_allowed"] is True
    assert "recommended_lots" in setup
    assert "capital_at_risk" in setup
    assert setup["recommended_lots"] >= 1
    # Risk should not exceed the 1500 budget (or within 1 lot boundary)
    assert setup["capital_at_risk"] <= 2000.0
