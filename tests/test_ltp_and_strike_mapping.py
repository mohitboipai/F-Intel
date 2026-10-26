import os
import tempfile
import unittest
from SignalMemory import SignalMemory
from PortfolioManager import PortfolioManager
from DataServer import build_live_chain_map
from LiveTradeTracker import LiveTradeTracker


class TestLtpAndStrikeMapping(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.mem_file = os.path.join(self.temp_dir.name, "test_market_memory.json")
        self.sig_file = os.path.join(self.temp_dir.name, "test_signals_memory.json")
        self.mem = SignalMemory(memory_file=self.mem_file, signals_file=self.sig_file)
        self.mgr = PortfolioManager()
        self.tracker = LiveTradeTracker()

        # Mock options chain containing spot header row (-1) and distinct CE/PE strikes
        self.mock_chain_raw = {
            'optionsChain': [
                {'strike_price': -1.0, 'option_type': '', 'ltp': 22700.0},  # Index header row
                {'strike_price': 22400.0, 'option_type': 'PE', 'ltp': 28.4},
                {'strike_price': 22400.0, 'option_type': 'CE', 'ltp': 577.2},
                {'strike_price': 22600.0, 'option_type': 'PE', 'ltp': 56.9},
                {'strike_price': 22600.0, 'option_type': 'CE', 'ltp': 399.25},
                {'strike_price': 23150.0, 'option_type': 'CE', 'ltp': 83.45},
                {'strike_price': 22300.0, 'option_type': 'PE', 'ltp': 19.95},
            ]
        }
        self.live_chain = build_live_chain_map(self.mock_chain_raw)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_build_live_chain_map_filters_index_and_indexes_all_keys(self):
        # Index row should be filtered out
        self.assertNotIn(-1.0, self.live_chain['PE'])
        self.assertNotIn(-1.0, self.live_chain['CE'])

        # Robust multi-type key lookups
        self.assertEqual(self.live_chain['PE'][22400.0], 28.4)
        self.assertEqual(self.live_chain['PE'][22400], 28.4)
        self.assertEqual(self.live_chain['PE']['22400'], 28.4)
        self.assertEqual(self.live_chain['PUT'][22400], 28.4)

        # Composite tuple lookup
        self.assertEqual(self.live_chain[(22400.0, 'PE')], 28.4)
        self.assertEqual(self.live_chain[(22400, 'PE')], 28.4)
        self.assertEqual(self.live_chain[(23150.0, 'CE')], 83.45)

    def test_signal_memory_single_leg_real_ltp_no_delta_corruption(self):
        sig_id, ok, _ = self.mem.log_strategy_signal(
            strategy_id="TEST_BUYER",
            strategy_name="Test Buyer",
            action="BUY 22400 PE",
            direction="BEARISH",
            strike=22400.0,
            option_type="PE",
            entry_price=28.4,
            sl_premium=20.0,
            t1_premium=40.0,
            t2_premium=60.0,
            confluence_score=85.0,
            spot=22700.0
        )
        self.assertTrue(ok)

        # Check outcomes with live spot moved to 22750 (spot move should NOT fake option price when live_chain is present)
        self.mem.check_signal_outcomes(current_spot=22750.0, live_chain=self.live_chain)

        sig = next(s for s in self.mem.get_active_signals() if s['id'] == sig_id)
        # Price should remain exact exchange LTP 28.4, NOT distorted by synthetic delta approximation
        self.assertEqual(sig['signal']['current_price'], 28.4)
        self.assertEqual(sig['signal']['unrealized_pnl_pts'], 0.0)

        # Clean up
        self.mem.resolve_signal(sig_id, {'status': 'TEST_RESOLVED', 'reason': 'Clean up'})

    def test_signal_memory_strangle_multi_leg_resolution(self):
        # Strangle with 23150 CE (83.45) and 22300 PE (19.95) -> Total entry credit: 103.4
        sig_id, ok, _ = self.mem.log_strategy_signal(
            strategy_id="TEST_SELLER",
            strategy_name="Test Seller",
            action="SELL 23150 CE / 22300 PE (STRANGLE)",
            direction="NEUTRAL",
            strike=23150.0,
            option_type="STRANGLE",
            entry_price=103.4,
            sl_premium=155.0,
            t1_premium=51.7,
            t2_premium=20.0,
            confluence_score=80.0,
            spot=22700.0,
            trade_type="OPTION_SELL",
            metadata={
                "strikes": {
                    "optimal": {
                        "ce_strike": 23150.0,
                        "pe_strike": 22300.0
                    }
                }
            }
        )
        self.assertTrue(ok)

        self.mem.check_signal_outcomes(current_spot=22700.0, live_chain=self.live_chain)

        sig = next(s for s in self.mem.get_active_signals() if s['id'] == sig_id)
        # Sum of CE (83.45) and PE (19.95) should be 103.40
        self.assertEqual(sig['signal']['current_price'], 103.4)
        self.assertEqual(sig['signal']['unrealized_pnl_pts'], 0.0)

        # Clean up
        self.mem.resolve_signal(sig_id, {'status': 'TEST_RESOLVED', 'reason': 'Clean up'})

    def test_portfolio_manager_get_status_live_ltp(self):
        pos = {
            "id": "test-pos-1",
            "name": "Test Strangle",
            "legs": [
                {"action": "SELL", "lots": 1, "strike": 23150, "opt_type": "CALL", "price": 83.45},
                {"action": "SELL", "lots": 1, "strike": 22300, "opt_type": "PUT", "price": 19.95}
            ]
        }
        self.mgr.data["active"] = [pos]
        st = self.mgr.get_status(self.live_chain, spot=22700.0, T_now=2/365, atm_iv=0.15)
        active_pos = st["active"][0]

        # Both legs should have resolved to their distinct real LTPs
        leg_ce = active_pos["legs"][0]
        leg_pe = active_pos["legs"][1]
        self.assertEqual(leg_ce["live_price"], 83.45)
        self.assertEqual(leg_pe["live_price"], 19.95)
        self.assertEqual(active_pos["live_pnl"], 0.0)


if __name__ == '__main__':
    unittest.main()
