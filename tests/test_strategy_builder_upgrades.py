"""
tests/test_strategy_builder_upgrades.py
=======================================
Unit and integration tests for the Strategy Builder overhaul:
- Lot-multiplied payoff curves (payoff_at_expiry_lots, payoff_now_bsm_lots, max_profit_lots, max_loss_lots)
- NIFTY lot size multiplier of 65
- DataServer /api/builder/analyze endpoint returning lot-scaled Rupee values
- HTML shell verification for top mode switcher, active strategy list, and embedded backtest studio
"""

import pytest
import numpy as np
import json
import os
import sys

# Ensure root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from StrategyEngine import OptionLeg, Strategy, NIFTY_LOT
from DataServer import app


class TestStrategyBuilderLotMath:
    def test_single_call_payoff_lots(self):
        """Verify that a single long call leg scales by lot_size = 65."""
        leg = OptionLeg(opt_type="CE", action="BUY", strike=24000, entry_price=100.0, iv=0.15, lots=1)
        strat = Strategy(name="Long Call", legs=[leg])

        spots = np.array([23800.0, 24000.0, 24100.0, 24200.0])
        per_unit = strat.payoff_at_expiry(spots)
        lots_payoff = strat.payoff_at_expiry_lots(spots, lot_size=65)

        # Difference must exactly be factor of 65
        np.testing.assert_allclose(lots_payoff, per_unit * 65.0)

        # At spot 24100, profit per unit = (24100 - 24000) - 100 = 0.
        # At spot 24200, profit per unit = (24200 - 24000) - 100 = +100.
        # With 65 lot size: +100 * 65 = +6,500 Rs.
        assert lots_payoff[3] == pytest.approx(6500.0)

    def test_multi_leg_lots_scaling(self):
        """Verify multi-leg Bull Call Spread with custom lots (e.g. 2 lots)."""
        leg1 = OptionLeg(opt_type="CE", action="BUY", strike=24000, entry_price=200.0, iv=0.15, lots=2)
        leg2 = OptionLeg(opt_type="CE", action="SELL", strike=24200, entry_price=80.0, iv=0.14, lots=2)
        strat = Strategy(name="Bull Call Spread 2 Lots", legs=[leg1, leg2])

        spots = np.array([23500.0, 24000.0, 24200.0, 24500.0])
        payoff_lots = strat.payoff_at_expiry_lots(spots, lot_size=65)

        # Net debit per unit = (200 - 80) = 120 points
        # Max loss = -120 * 2 lots * 65 = -15,600 Rs
        # Max profit = (200 spread - 120 debit) * 2 lots * 65 = +80 * 130 = +10,400 Rs
        assert payoff_lots[0] == pytest.approx(-15600.0)
        assert payoff_lots[3] == pytest.approx(10400.0)

        assert strat.max_profit_lots(spots, lot_size=65) == pytest.approx(10400.0)
        assert strat.max_loss_lots(spots, lot_size=65) == pytest.approx(-15600.0)

    def test_payoff_now_bsm_lots(self):
        """Verify T+0 BSM curve scales cleanly by lot size."""
        leg = OptionLeg(opt_type="CE", action="BUY", strike=24000, entry_price=150.0, iv=0.15, lots=1)
        strat = Strategy(name="Long Call BSM", legs=[leg])

        spots = np.array([23900.0, 24000.0, 24100.0])
        bsm_unit = strat.payoff_now_bsm(spots, T=7/365.0)
        bsm_lots = strat.payoff_now_bsm_lots(spots, T=7/365.0, lot_size=65)

        np.testing.assert_allclose(bsm_lots, bsm_unit * 65.0)


class TestBuilderApiEndpoints:
    @pytest.fixture
    def client(self):
        app.config['TESTING'] = True
        with app.test_client() as client:
            yield client

    def test_api_builder_analyze_rupees(self, client):
        """Test /api/builder/analyze returns lot-multiplied chart and summary."""
        payload = {
            "legs": [
                {
                    "action": "BUY",
                    "strike": 24000,
                    "opt_type": "CE",
                    "price": 150.0,
                    "lots": 1,
                    "iv": 14.5
                },
                {
                    "action": "SELL",
                    "strike": 24200,
                    "opt_type": "CE",
                    "price": 60.0,
                    "lots": 1,
                    "iv": 14.0
                }
            ],
            "spot_shift_pct": 0,
            "target_days_offset": 0
        }

        res = client.post('/api/builder/analyze', json=payload)
        assert res.status_code == 200
        data = res.get_json()

        assert data["ok"] is True
        assert "chart_data" in data
        assert "summary" in data

        summary = data["summary"]
        # Net debit = 90 pts. Max loss = -90 * 65 = -5,850 Rs.
        # Max profit = (200 - 90) * 65 = 110 * 65 = 7,150 Rs.
        assert summary["max_loss"] == pytest.approx(-5850.0)
        assert summary["max_profit"] == pytest.approx(7150.0)
        assert "projected_pnl" in data

        # Check chart data
        cdata = data["chart_data"]
        assert len(cdata["spots"]) > 0
        assert len(cdata["pnl_expiry"]) == len(cdata["spots"])
        assert len(cdata["pnl_target"]) == len(cdata["spots"])
        # Check breakeven
        assert len(cdata["breakevens"]) == 1
        assert cdata["breakevens"][0] == pytest.approx(24090.0)

    def test_dashboard_contains_upgraded_shell(self, client):
        """Verify unified dashboard template renders new shell elements."""
        res = client.get('/unified_dashboard.html')
        assert res.status_code == 200
        html = res.data.decode('utf-8')

        # Check top mode switcher
        assert 'id="sb-nav-studio-btn"' in html
        assert 'id="sb-nav-backtest-btn"' in html
        assert 'HISTORICAL BACKTEST ENGINE' in html

        # Check active strategies container on left (no presets / no AI wizard)
        assert 'id="sb-active-positions-container"' in html
        assert 'sb-subtab-ready' not in html  # Presets subtab removed

        # Check Greek waterfall option chain
        assert 'sb-chain-table' in html
        assert 'CALL GREEKS & PRICING' in html
        assert 'PUT PRICING & GREEKS' in html
        assert 'sb-btn-atm-lock' in html

        # Check embedded backtest view
        assert 'id="sb-backtest-view"' in html
        assert 'id="btn-run-backtest"' in html
        assert 'backtest_studio.js' in html
