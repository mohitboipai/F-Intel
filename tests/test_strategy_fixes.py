"""
test_strategy_fixes.py
=======================
Unit tests for Phase 3 improvements:
1. StrategyManager SQLite schema enhancements:
   - account_id column on strategies and strategy_legs.
   - strategy_accounts fan-out table.
   - ID preservation and query methods.
   - PnL calculations for CREDIT and DEBIT strategies.
2. Strategy UUID stability & HTML card generation:
   - Stable Strategy.id generation and persistence in to_dict().
   - DOM element ID match in build_strategy_card_html.
3. RiskCheck margin estimation & pre-execution affordability:
   - Pure option buyers.
   - Defined-risk spreads (credit spreads, condors).
   - Naked short options with SPAN + Exposure sizing.
"""

import os
import pytest
import sqlite3
from StrategyManager import StrategyManager, NIFTY_LOT
from StrategyEngine import OptionLeg, Strategy, build_strategy_card_html, RiskCheck


@pytest.fixture
def temp_db(tmp_path):
    db_file = str(tmp_path / "test_strategies.db")
    mgr = StrategyManager(db_path=db_file)
    return mgr, db_file


def test_strategy_manager_schema_and_account_id(temp_db):
    mgr, db_file = temp_db

    # Verify tables and columns
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    # Check strategies columns
    cursor.execute("PRAGMA table_info(strategies)")
    cols = [col[1] for col in cursor.fetchall()]
    assert "account_id" in cols
    assert "source" in cols or "status" in cols

    # Check strategy_legs columns
    cursor.execute("PRAGMA table_info(strategy_legs)")
    leg_cols = [col[1] for col in cursor.fetchall()]
    assert "account_id" in leg_cols

    # Check strategy_accounts table
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='strategy_accounts'")
    assert cursor.fetchone() is not None
    conn.close()


def test_strategy_manager_preserves_custom_id_and_tracks_account(temp_db):
    mgr, _ = temp_db
    custom_id = "test_strat_uuid_9999"

    strategy_data = {
        'id': custom_id,
        'name': 'Bull Put Spread Test',
        'type': 'CREDIT',
        'premium': 45.0,
        'score': 85,
        'account_id': 'ACC_PRIMARY_01',
        'legs': [
            {'type': 'PE', 'action': 'SELL', 'strike': 22000, 'price': 120.0, 'iv': 15.0, 'lots': 2},
            {'type': 'PE', 'action': 'BUY',  'strike': 21900, 'price': 75.0,  'iv': 16.0, 'lots': 2},
        ]
    }

    strat_id = mgr.track_strategy(strategy_data, entry_spot=22050.0)
    assert strat_id == custom_id

    strat = mgr.get_strategy(custom_id)
    assert strat is not None
    assert strat['id'] == custom_id
    assert strat['account_id'] == 'ACC_PRIMARY_01'
    assert len(strat['legs']) == 2
    assert strat['legs'][0]['account_id'] == 'ACC_PRIMARY_01'
    assert strat['legs'][1]['account_id'] == 'ACC_PRIMARY_01'

    # Check strategy_accounts fanout
    accounts = mgr.get_strategy_accounts(custom_id)
    assert len(accounts) == 1
    assert accounts[0]['account_id'] == 'ACC_PRIMARY_01'


def test_strategy_manager_multi_account_fanout(temp_db):
    mgr, _ = temp_db
    custom_id = "strat_fanout_1234"

    strategy_data = {
        'id': custom_id,
        'name': 'Iron Condor Multi-Account',
        'type': 'CREDIT',
        'premium': 60.0,
        'score': 90,
        'accounts': [
            {'account_id': 'ACC_A', 'lots': 1, 'order_id': 'ORD_001', 'fill_premium': 60.0, 'status': 'FILLED'},
            {'account_id': 'ACC_B', 'lots': 3, 'order_id': 'ORD_002', 'fill_premium': 59.5, 'status': 'FILLED'},
        ],
        'legs': [
            {'type': 'CE', 'action': 'SELL', 'strike': 22300, 'price': 50.0},
            {'type': 'CE', 'action': 'BUY',  'strike': 22400, 'price': 20.0},
            {'type': 'PE', 'action': 'SELL', 'strike': 21700, 'price': 55.0},
            {'type': 'PE', 'action': 'BUY',  'strike': 21600, 'price': 25.0},
        ]
    }

    mgr.track_strategy(strategy_data, entry_spot=22000.0)
    accounts = mgr.get_strategy_accounts(custom_id)
    assert len(accounts) == 2
    acc_map = {a['account_id']: a for a in accounts}
    assert 'ACC_A' in acc_map and acc_map['ACC_A']['lots'] == 1
    assert 'ACC_B' in acc_map and acc_map['ACC_B']['lots'] == 3


def test_strategy_manager_close_pnl(temp_db):
    mgr, _ = temp_db

    # Test CREDIT strategy PnL: entry=50, exit=20 -> profit of (50-20)*NIFTY_LOT
    credit_data = {
        'id': 'strat_credit_pnl',
        'name': 'Credit Spread',
        'type': 'CREDIT',
        'premium': 50.0,
        'score': 80,
        'legs': []
    }
    mgr.track_strategy(credit_data, entry_spot=22000)
    pnl = mgr.close_strategy('strat_credit_pnl', exit_premium=20.0, exit_spot=22100)
    expected_pnl = (50.0 - 20.0) * NIFTY_LOT
    assert pnl == pytest.approx(expected_pnl)

    # Test DEBIT strategy PnL: entry=100, exit=140 -> profit of (140-100)*NIFTY_LOT
    debit_data = {
        'id': 'strat_debit_pnl',
        'name': 'Debit Spread',
        'type': 'DEBIT',
        'premium': 100.0,
        'score': 75,
        'legs': []
    }
    mgr.track_strategy(debit_data, entry_spot=22000)
    pnl_debit = mgr.close_strategy('strat_debit_pnl', exit_premium=140.0, exit_spot=22200)
    expected_pnl_debit = (140.0 - 100.0) * NIFTY_LOT
    assert pnl_debit == pytest.approx(expected_pnl_debit)


def test_strategy_uuid_and_card_html():
    legs = [
        OptionLeg('CE', 'BUY', 22100, 110.0, 0.15, 1),
        OptionLeg('CE', 'SELL', 22200, 60.0, 0.14, 1)
    ]
    strat = Strategy('Bull Call Spread', legs, 'DEBIT', spot=22000.0)

    # 1. Has non-empty unique string ID
    assert hasattr(strat, 'id')
    assert isinstance(strat.id, str)
    assert len(strat.id) > 6

    # 2. Included in to_dict()
    d = strat.to_dict()
    assert 'id' in d
    assert d['id'] == strat.id

    # 3. HTML card contains the exact ID
    html = build_strategy_card_html(strat, spot=22000.0, T=7/365, sigma=0.15)
    expected_elem_id = f'id="strat-{strat.id}"'
    assert expected_elem_id in html

    # 4. Another strategy gets a distinct ID
    strat2 = Strategy('Bull Call Spread 2', legs, 'DEBIT', spot=22000.0)
    assert strat2.id != strat.id
    html2 = build_strategy_card_html(strat2, spot=22000.0, T=7/365, sigma=0.15)
    assert f'id="strat-{strat2.id}"' in html2


def test_risk_check_pure_buyer():
    legs = [
        OptionLeg('CE', 'BUY', 22000, 150.0, 0.15, 2),
    ]
    strat = Strategy('Long Call', legs, 'DEBIT', spot=22000.0)

    # 2 legs lots * 150 price * NIFTY_LOT (65) * 1 strategy lot = 19,500
    expected_premium = 150.0 * 2 * NIFTY_LOT * 1
    est = RiskCheck.estimate_margin(strat, lots=1)
    assert est['is_estimated'] is False
    assert est['total_margin_required'] == pytest.approx(expected_premium)

    # Affordability check
    can, req, msg = RiskCheck.can_afford(strat, lots=1, capital=25000.0)
    assert can is True
    assert req == pytest.approx(expected_premium)
    assert "Affordable" in msg

    can_no, req_no, msg_no = RiskCheck.can_afford(strat, lots=1, capital=10000.0)
    assert can_no is False
    assert req_no == pytest.approx(expected_premium)
    assert "Insufficient" in msg_no



def test_risk_check_defined_risk_spread():
    # Bull Put Spread: Sell 22000 PE @ 120, Buy 21900 PE @ 70
    # Strike diff = 100, Net credit = 50. Max risk per share = 50.
    # Total risk for 1 lot (NIFTY_LOT = 65) = 50 * 65 = 3250.
    # Buffer 5% = 3250 * 1.05 = 3412.5.
    legs = [
        OptionLeg('PE', 'SELL', 22000, 120.0, 0.15, 1),
        OptionLeg('PE', 'BUY', 21900, 70.0, 0.16, 1),
    ]
    strat = Strategy('Bull Put Spread', legs, 'CREDIT', spot=22050.0)
    est = RiskCheck.estimate_margin(strat, lots=1)

    expected_margin = (100 - 50) * NIFTY_LOT * 1.05
    assert est['total_margin_required'] == pytest.approx(expected_margin)
    assert est['is_estimated'] is True

    can, req, _ = RiskCheck.can_afford(strat, lots=1, capital=5000.0)
    assert can is True
    assert req == pytest.approx(expected_margin)


def test_risk_check_naked_short():
    # Naked short call
    legs = [
        OptionLeg('CE', 'SELL', 22000, 150.0, 0.15, 1),
    ]
    strat = Strategy('Short Call', legs, 'CREDIT', spot=22000.0)

    # Notional = 22000 * 65 = 1,430,000
    # SPAN (~9%) = 128,700
    # Exposure (~3%) = 42,900
    # Total = 171,600
    est = RiskCheck.estimate_margin(strat, lots=1, spot=22000.0)
    expected_notional = 22000.0 * NIFTY_LOT
    expected_margin = expected_notional * 0.12

    assert est['total_margin_required'] == pytest.approx(expected_margin)
    assert est['span_estimate'] == pytest.approx(expected_notional * 0.09)
    assert est['exposure_estimate'] == pytest.approx(expected_notional * 0.03)

    can, req, msg = RiskCheck.can_afford(strat, lots=1, capital=200000.0, spot=22000.0)
    assert can is True

    can_no, req_no, msg_no = RiskCheck.can_afford(strat, lots=1, capital=100000.0, spot=22000.0)
    assert can_no is False
    assert "Deficit" in msg_no
