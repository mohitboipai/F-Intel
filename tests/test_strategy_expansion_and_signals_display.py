import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from LiveStrategyEngines import AfternoonGammaCoilEngine, OIVelocitySurgeEngine
from SignalMemory import SignalMemory


@pytest.fixture
def mock_option_chain():
    """Builds a realistic Nifty options chain with ATM around 24500."""
    strikes = [24300, 24350, 24400, 24450, 24500, 24550, 24600, 24650, 24700]
    rows = []
    for s in strikes:
        rows.append({
            'strike': s,
            'type': 'CE',
            'opt_type': 'CE',
            'ltp': max(10.0, 180.0 - (s - 24500) * 0.55),
            'price': max(10.0, 180.0 - (s - 24500) * 0.55),
            'iv': 14.2,
            'oi': 120000
        })
        rows.append({
            'strike': s,
            'type': 'PE',
            'opt_type': 'PE',
            'ltp': max(10.0, 175.0 + (s - 24500) * 0.52),
            'price': max(10.0, 175.0 + (s - 24500) * 0.52),
            'iv': 14.8,
            'oi': 115000
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# 1. AFTERNOON GAMMA COIL BREAKOUT ENGINE TESTS
# ═══════════════════════════════════════════════════════════════════════════

def test_afternoon_gamma_coil_timing_window(mock_option_chain):
    engine = AfternoonGammaCoilEngine(lot_size=65)
    coiled_series = [24500.0 + (i % 3) * 4 for i in range(25)]
    spot = 24515.0

    res_early = engine.evaluate(
        spot=spot,
        spot_series=coiled_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": 0.40, "trigger": "LONG_CALL"},
        ema9=24505.0,
        current_time_str="11:30:00"
    )
    assert res_early is None

    res_late = engine.evaluate(
        spot=spot,
        spot_series=coiled_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": 0.40, "trigger": "LONG_CALL"},
        ema9=24505.0,
        current_time_str="14:45:00"
    )
    assert res_late is None


def test_afternoon_gamma_coil_compression_check(mock_option_chain):
    engine = AfternoonGammaCoilEngine(lot_size=65)
    wide_series = [24480.0 + (i * 2) for i in range(25)]
    spot = 24535.0

    res = engine.evaluate(
        spot=spot,
        spot_series=wide_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": 0.40, "trigger": "LONG_CALL"},
        ema9=24500.0,
        current_time_str="13:30:00"
    )
    assert res is None, "Should reject breakout if 20-min range > 30 pts"


def test_afternoon_gamma_coil_bullish_breakout_atm_strike(mock_option_chain):
    engine = AfternoonGammaCoilEngine(lot_size=65)
    coiled_series = [24500.0, 24502.0, 24498.0, 24504.0, 24508.0] * 5
    spot = 24512.0

    res = engine.evaluate(
        spot=spot,
        spot_series=coiled_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": 0.35, "trigger": "LONG_CALL"},
        ema9=24504.0,
        current_time_str="13:45:00"
    )
    assert res is not None
    assert res["strategy_id"] == "AFTERNOON_GAMMA_COIL"
    assert res["trade_type"] == "OPTION_BUY"
    assert res["direction"] == "BULLISH"
    assert res["option_type"] == "CE"
    assert res["strike"] == 24500.0
    assert res["entry_price"] > 0
    assert res["sl_premium"] < res["entry_price"]
    assert res["t1_premium"] > res["entry_price"]
    assert res["t2_premium"] > res["t1_premium"]


def test_afternoon_gamma_coil_bearish_breakdown_atm_strike(mock_option_chain):
    engine = AfternoonGammaCoilEngine(lot_size=65)
    coiled_series = [24500.0, 24498.0, 24504.0, 24501.0, 24496.0] * 5
    spot = 24490.0

    res = engine.evaluate(
        spot=spot,
        spot_series=coiled_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": -0.38, "trigger": "LONG_PUT"},
        ema9=24498.0,
        current_time_str="14:05:00"
    )
    assert res is not None
    assert res["strategy_id"] == "AFTERNOON_GAMMA_COIL"
    assert res["trade_type"] == "OPTION_BUY"
    assert res["direction"] == "BEARISH"
    assert res["option_type"] == "PE"
    assert res["strike"] == 24500.0


# ═══════════════════════════════════════════════════════════════════════════
# 2. INSTITUTIONAL OI VELOCITY SURGE ENGINE TESTS
# ═══════════════════════════════════════════════════════════════════════════

def test_oi_velocity_surge_threshold(mock_option_chain):
    engine = OIVelocitySurgeEngine(lot_size=65)
    slow_series = [24500.0 + i * 0.5 for i in range(25)]
    spot = slow_series[-1]

    res = engine.evaluate(
        spot=spot,
        spot_series=slow_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": 0.15, "trigger": "LONG_CALL"},
        ema9=24500.0,
        current_time_str="10:30:00"
    )
    assert res is None, "Should reject velocity ratio < 1.8x baseline"


def test_oi_velocity_surge_bullish_trigger(mock_option_chain):
    engine = OIVelocitySurgeEngine(lot_size=65)
    base_series = [24480.0 + (i % 2) * 0.5 for i in range(20)]
    surge_series = base_series + [24485.0, 24492.0, 24498.0, 24504.0, 24510.0]
    spot = 24510.0

    res = engine.evaluate(
        spot=spot,
        spot_series=surge_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": 0.45, "trigger": "LONG_CALL"},
        ema9=24495.0,
        current_time_str="11:15:00"
    )
    assert res is not None
    assert res["strategy_id"] == "OI_VELOCITY_SURGE"
    assert res["trade_type"] == "OPTION_BUY"
    assert res["direction"] == "BULLISH"
    assert res["strike"] == 24500.0
    assert res["velocity_ratio"] >= 1.8


def test_oi_velocity_surge_bearish_trigger(mock_option_chain):
    engine = OIVelocitySurgeEngine(lot_size=65)
    base_series = [24520.0 - (i % 2) * 0.5 for i in range(20)]
    surge_series = base_series + [24515.0, 24508.0, 24502.0, 24495.0, 24490.0]
    spot = 24490.0

    res = engine.evaluate(
        spot=spot,
        spot_series=surge_series,
        df_chain=mock_option_chain,
        dsp_signals={"ss_slope": -0.42, "trigger": "LONG_PUT"},
        ema9=24505.0,
        current_time_str="11:45:00"
    )
    assert res is not None
    assert res["strategy_id"] == "OI_VELOCITY_SURGE"
    assert res["trade_type"] == "OPTION_BUY"
    assert res["direction"] == "BEARISH"
    assert res["strike"] == 24500.0


# ═══════════════════════════════════════════════════════════════════════════
# 3. SIGNAL MEMORY PERSISTENCE & OPTION SELLING REGIME TESTS
# ═══════════════════════════════════════════════════════════════════════════

def test_option_seller_signal_persistence_and_decay_pnl(tmp_path):
    mem_file = tmp_path / "test_signal_memory.json"
    sig_file = tmp_path / "test_strategy_signals.json"
    mem = SignalMemory(memory_file=str(mem_file), signals_file=str(sig_file))

    sig_id, ok, msg = mem.log_strategy_signal(
        strategy_id="OPTION_SELLER_REGIME",
        strategy_name="Option Seller Regime",
        action="SELL 24800 CE / 24200 PE (STRANGLE)",
        direction="NEUTRAL",
        strike=24800.0,
        option_type="STRANGLE",
        entry_price=90.0,
        sl_premium=135.0,
        t1_premium=45.0,
        t2_premium=18.0,
        confluence_score=85.0,
        spot=24500.0,
        trade_type="OPTION_SELL"
    )
    assert ok is True
    assert sig_id is not None

    active = mem.get_active_signals()
    assert len(active) == 1
    seller_sig = active[0]
    assert seller_sig["signal"]["trade_type"] == "OPTION_SELL"
    assert seller_sig["timestamp"] is not None

    live_chain = {
        "CE": {24800.0: 25.0},
        "PE": {24200.0: 25.0}
    }
    mem.check_signal_outcomes(spot=24510.0, live_chain=live_chain)

    active_updated = mem.get_active_signals()
    assert len(active_updated) == 1
    up_sig = active_updated[0]["signal"]
    assert up_sig["unrealized_pnl_pts"] > 0
    assert up_sig["unrealized_pnl_pts"] == pytest.approx(40.0, abs=1.0)


def test_option_seller_and_buyer_coexistence_no_conflict(tmp_path):
    mem_file = tmp_path / "test_signal_memory_coexist.json"
    sig_file = tmp_path / "test_strategy_signals_coexist.json"
    mem = SignalMemory(memory_file=str(mem_file), signals_file=str(sig_file))

    mem.log_strategy_signal(
        strategy_id="OPTION_SELLER_REGIME",
        strategy_name="Option Seller Regime",
        action="SELL 24800 CE / 24200 PE (STRANGLE)",
        direction="NEUTRAL",
        strike=24800.0,
        option_type="STRANGLE",
        entry_price=85.0,
        sl_premium=127.5,
        t1_premium=42.5,
        t2_premium=17.0,
        confluence_score=80.0,
        spot=24500.0,
        trade_type="OPTION_SELL"
    )

    sig_id, ok, msg = mem.log_strategy_signal(
        strategy_id="DAILY_MOMENTUM_BUYER",
        strategy_name="Daily Momentum Buyer",
        action="BUY 24500 CE",
        direction="BULLISH",
        strike=24500.0,
        option_type="CE",
        entry_price=120.0,
        sl_premium=96.0,
        t1_premium=156.0,
        t2_premium=216.0,
        confluence_score=85.0,
        spot=24500.0,
        trade_type="OPTION_BUY"
    )
    assert ok is True
    active = mem.get_active_signals()
    assert len(active) == 2


# ═══════════════════════════════════════════════════════════════════════════
# 4. CRITICAL FIX VERIFICATIONS: ROOT CAUSE RESOLUTION & PARAMETER DYNAMICS
# ═══════════════════════════════════════════════════════════════════════════

def test_option_seller_no_false_stop_loss_on_optimal_mismatch(tmp_path):
    """
    CRITICAL REGRESSION TEST:
    Verifies that when a strangle is logged for SAFE strikes (e.g. 24550 CE / 23300 PE, credit=62.25, SL=93.4),
    and metadata contains OPTIMAL strikes (which have ~124.8 combined premium), check_signal_outcomes
    evaluates the ACTUAL logged strikes (24550 CE and 23300 PE) and NEVER falsely triggers Stop Loss!
    """
    mem_file = tmp_path / "test_sig_mem_root_cause.json"
    sig_file = tmp_path / "test_sig_store_root_cause.json"
    mem = SignalMemory(memory_file=str(mem_file), signals_file=str(sig_file))

    # Mock metadata with both safe and optimal strikes
    mock_meta = {
        "strikes": {
            "safe": {"ce_strike": 24550.0, "pe_strike": 23300.0, "total_credit": 62.25},
            "optimal": {"ce_strike": 24400.0, "pe_strike": 23500.0, "total_credit": 124.8}
        }
    }

    sig_id, ok, msg = mem.log_strategy_signal(
        strategy_id="OPTION_SELLER_REGIME",
        strategy_name="Option Seller Regime",
        action="SELL 24550 CE / 23300 PE (STRANGLE)",
        direction="NEUTRAL",
        strike=24550.0,
        option_type="STRANGLE",
        entry_price=62.25,
        sl_premium=93.4, # 1.5x SL
        t1_premium=31.1,
        t2_premium=12.4,
        confluence_score=85.0,
        spot=23925.0,
        metadata=mock_meta,
        trade_type="OPTION_SELL"
    )
    assert ok is True
    assert len(mem.get_active_signals()) == 1

    # Live chain: optimal strikes have high price (124.8), but safe strikes have normal price (61.5)
    live_chain = {
        "CE": {
            24550.0: 31.0, # Safe leg
            24400.0: 62.4  # Optimal leg
        },
        "PE": {
            23300.0: 30.5, # Safe leg (total safe = 61.5)
            23500.0: 62.4  # Optimal leg (total optimal = 124.8)
        }
    }

    # Run outcome evaluation
    mem.check_signal_outcomes(spot=23925.0, live_chain=live_chain)

    # MUST REMAIN ACTIVE! Must not be removed as Stop Loss hit
    active = mem.get_active_signals()
    assert len(active) == 1, "Signal must remain active; must not falsely hit Stop Loss due to optimal strikes!"
    sig = active[0]["signal"]
    assert sig["current_price"] == pytest.approx(61.5, abs=0.2)
    assert sig["unrealized_pnl_pts"] > 0, "Decay from 62.25 to 61.5 must show positive P&L"


def test_option_seller_missing_leg_resilience(tmp_path):
    """
    Verifies that if one leg is temporarily absent from market depth,
    it does NOT use a partial single-leg quote that falsely triggers Target 2 or SL.
    """
    mem_file = tmp_path / "test_sig_mem_missing_leg.json"
    sig_file = tmp_path / "test_sig_store_missing_leg.json"
    mem = SignalMemory(memory_file=str(mem_file), signals_file=str(sig_file))

    mem.log_strategy_signal(
        strategy_id="OPTION_SELLER_REGIME",
        strategy_name="Option Seller Regime",
        action="SELL 24550 CE / 23300 PE (STRANGLE)",
        direction="NEUTRAL",
        strike=24550.0,
        option_type="STRANGLE",
        entry_price=60.0,
        sl_premium=90.0,
        t1_premium=30.0,
        t2_premium=12.0,
        spot=23925.0,
        trade_type="OPTION_SELL"
    )

    # Only CE leg is present in tick; PE leg is missing (0)
    partial_chain = {
        "CE": {24550.0: 10.0},
        "PE": {} # Missing
    }
    mem.check_signal_outcomes(spot=23925.0, live_chain=partial_chain)

    # Must NOT resolve Target 2 (10 <= 12) on bad partial data!
    active = mem.get_active_signals()
    assert len(active) == 1, "Must not resolve trade on partial single leg data"
    assert active[0]["signal"]["current_price"] == 60.0, "Must maintain previous price"


def test_strategy_corridor_rebalance_updates_properly(tmp_path):
    """
    Verifies that when an active strategy rebalances to new strikes/parameters,
    the old signal is archived cleanly with status 'STRATEGY_UPDATED',
    and the new signal starts active with exact generated timestamp.
    """
    mem_file = tmp_path / "test_sig_mem_rebalance.json"
    sig_file = tmp_path / "test_sig_store_rebalance.json"
    mem = SignalMemory(memory_file=str(mem_file), signals_file=str(sig_file))

    # 1. Initial strangle corridor
    sig_id1, ok1, _ = mem.log_strategy_signal(
        strategy_id="OPTION_SELLER_REGIME",
        strategy_name="Option Seller Regime",
        action="SELL 24550 CE / 23300 PE (STRANGLE)",
        direction="NEUTRAL",
        strike=24550.0,
        option_type="STRANGLE",
        entry_price=62.0,
        sl_premium=93.0,
        t1_premium=31.0,
        t2_premium=12.0,
        spot=23925.0,
        trade_type="OPTION_SELL"
    )
    assert ok1 is True

    # 2. Market spot moves: corridor shifts to 24600 CE / 23350 PE
    sig_id2, ok2, _ = mem.log_strategy_signal(
        strategy_id="OPTION_SELLER_REGIME",
        strategy_name="Option Seller Regime",
        action="SELL 24600 CE / 23350 PE (STRANGLE)",
        direction="NEUTRAL",
        strike=24600.0,
        option_type="STRANGLE",
        entry_price=64.0,
        sl_premium=96.0,
        t1_premium=32.0,
        t2_premium=13.0,
        spot=23980.0,
        trade_type="OPTION_SELL"
    )
    assert ok2 is True
    assert sig_id2 != sig_id1

    # Active signals must have exactly the NEW corridor
    active = mem.get_active_signals()
    assert len(active) == 1
    assert active[0]["signal"]["action"] == "SELL 24600 CE / 23350 PE (STRANGLE)"

    # Resolved signals must have the PREVIOUS corridor with status STRATEGY_UPDATED
    resolved = mem.get_resolved_signals()
    assert len(resolved) == 1
    retired = resolved[0]
    assert retired["signal"]["action"] == "SELL 24550 CE / 23300 PE (STRANGLE)"
    assert retired["outcome"]["status"] == "STRATEGY_UPDATED"
    assert retired["outcome"]["generated_at"] is not None


def test_aligned_update_refreshes_all_parameters(tmp_path):
    """
    Verifies that when an existing signal receives an aligned update,
    it refreshes SL, targets, score, and current_price in-place.
    """
    mem_file = tmp_path / "test_sig_mem_aligned.json"
    sig_file = tmp_path / "test_sig_store_aligned.json"
    mem = SignalMemory(memory_file=str(mem_file), signals_file=str(sig_file))

    sig_id, ok, _ = mem.log_strategy_signal(
        strategy_id="DAILY_MOMENTUM_BUYER",
        strategy_name="Daily Momentum Buyer",
        action="BUY 24500 CE",
        direction="BULLISH",
        strike=24500.0,
        option_type="CE",
        entry_price=120.0,
        sl_premium=96.0,
        t1_premium=156.0,
        t2_premium=216.0,
        confluence_score=75.0,
        spot=24500.0,
        trade_type="OPTION_BUY"
    )

    # Engine updates SL tighter (to 105.0) and score increases (to 92.0)
    sig_id_up, ok_up, msg_up = mem.log_strategy_signal(
        strategy_id="DAILY_MOMENTUM_BUYER",
        strategy_name="Daily Momentum Buyer",
        action="BUY 24500 CE",
        direction="BULLISH",
        strike=24500.0,
        option_type="CE",
        entry_price=128.0,
        sl_premium=105.0, # Tighter SL
        t1_premium=165.0,
        t2_premium=225.0,
        confluence_score=92.0,
        spot=24510.0,
        trade_type="OPTION_BUY"
    )
    assert ok_up is True
    assert sig_id_up == sig_id

    active = mem.get_active_signals()
    assert len(active) == 1
    sig = active[0]["signal"]
    assert sig["sl_premium"] == 105.0
    assert sig["score"] == 92.0
    assert sig["current_price"] == 128.0
