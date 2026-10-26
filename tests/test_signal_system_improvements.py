import os
import tempfile
import unittest
from SignalMemory import SignalMemory
from OptionBuyerEngine import OptionBuyerEngine
import pandas as pd

class TestSignalSystemImprovements(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.mem_file = os.path.join(self.temp_dir.name, "test_market_memory.json")
        self.sig_file = os.path.join(self.temp_dir.name, "test_signals_memory.json")
        self.mem = SignalMemory(memory_file=self.mem_file, signals_file=self.sig_file)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_trade_type_and_conflict_shield(self):
        # 1. Log an Option Buyer Signal (BULLISH BUY 23500 CE)
        sig_id_1, ok_1, msg_1 = self.mem.log_strategy_signal(
            strategy_id="TEST_BUYER",
            strategy_name="Test Buyer",
            action="BUY 23500 CE",
            direction="BULLISH",
            strike=23500,
            option_type="CE",
            entry_price=100.0,
            sl_premium=80.0,
            t1_premium=130.0,
            t2_premium=160.0,
            spot=23480.0,
            trade_type="OPTION_BUY"
        )
        self.assertTrue(ok_1)
        self.assertIsNotNone(sig_id_1)

        # 2. Conflicting Buyer Signal (BEARISH BUY 23400 PE) should be BLOCKED
        sig_id_2, ok_2, msg_2 = self.mem.log_strategy_signal(
            strategy_id="TEST_BUYER_2",
            strategy_name="Test Buyer 2",
            action="BUY 23400 PE",
            direction="BEARISH",
            strike=23400,
            option_type="PE",
            entry_price=90.0,
            sl_premium=75.0,
            t1_premium=120.0,
            t2_premium=150.0,
            spot=23480.0,
            trade_type="OPTION_BUY"
        )
        self.assertFalse(ok_2, "Opposite direction Option Buyer must be blocked")
        self.assertIn("Directional Conflict Blocked", msg_2)
        self.assertEqual(len(self.mem.get_conflicts()), 1)

        # 3. Option Seller Signal on different strikes CAN COEXIST (no false conflict)
        sig_id_3, ok_3, msg_3 = self.mem.log_strategy_signal(
            strategy_id="OPTION_SELLER_REGIME",
            strategy_name="Option Seller Regime",
            action="SELL 23800 CE / 23100 PE (STRANGLE)",
            direction="NEUTRAL",
            strike=23800,
            option_type="STRANGLE",
            entry_price=45.0,
            sl_premium=67.5,
            t1_premium=22.5,
            t2_premium=9.0,
            spot=23480.0,
            trade_type="OPTION_SELL"
        )
        self.assertTrue(ok_3, "Option Seller on different strikes must coexist with Option Buyer")

        # 4. Summary counts
        summary = self.mem.get_signal_summary()
        self.assertEqual(summary["active_buyers"], 1)
        self.assertEqual(summary["active_sellers"], 1)
        self.assertEqual(summary["active_count"], 2)

        # 5. Strike collision: Option Buyer trying to BUY strike 23800 that Seller is selling must be blocked!
        sig_id_4, ok_4, msg_4 = self.mem.log_strategy_signal(
            strategy_id="TEST_BUYER_STRIKE_CLASH",
            strategy_name="Test Strike Clash",
            action="BUY 23800 CE",
            direction="BULLISH",
            strike=23800,
            option_type="CE",
            entry_price=30.0,
            sl_premium=20.0,
            t1_premium=45.0,
            t2_premium=60.0,
            spot=23480.0,
            trade_type="OPTION_BUY"
        )
        self.assertFalse(ok_4, "Buying a strike that an active seller is shorting must be blocked")
        self.assertIn("Strike Conflict Blocked", msg_4)

    def test_seller_outcome_tracking(self):
        # Log an Option Seller signal
        sig_id, ok, _ = self.mem.log_strategy_signal(
            strategy_id="SELLER_TEST",
            strategy_name="Seller Test",
            action="SELL 24000 CE",
            direction="NEUTRAL",
            strike=24000,
            option_type="CE",
            entry_price=50.0,
            sl_premium=75.0,
            t1_premium=25.0,
            t2_premium=10.0,
            spot=23500.0,
            trade_type="OPTION_SELL"
        )
        self.assertTrue(ok)

        # If premium decays to 20.0 (below T1 of 25.0), T1 should hit and trail SL
        chain = {'CE': {24000: 20.0}, 'PE': {}}
        self.mem.check_signal_outcomes(current_spot=23500.0, live_chain=chain)
        active = self.mem.get_active_signals()
        self.assertEqual(len(active), 1)
        self.assertIn("TARGET_1_HIT", active[0]["signal"]["status"])
        self.assertEqual(active[0]["signal"]["trailing_sl"], 50.0, "SL should trail down to breakeven (entry)")
        self.assertGreater(active[0]["signal"]["unrealized_pnl_pts"], 0, "Decay must yield positive PnL for seller")

    def test_option_buyer_relaxed_momentum(self):
        engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
        # Fake chain df
        df_chain = pd.DataFrame([
            {'strike': 23500, 'type': 'CE', 'ltp': 110.0, 'oi': 50000, 'iv': 13.0, 'delta': 0.52},
            {'strike': 23550, 'type': 'CE', 'ltp': 85.0, 'oi': 45000, 'iv': 13.0, 'delta': 0.44},
            {'strike': 23450, 'type': 'PE', 'ltp': 90.0, 'oi': 40000, 'iv': 13.0, 'delta': -0.45},
        ])

        # Test slope = 0.15 (below old 0.22, but above new 0.12)
        confluence_verdict = {
            'verdict': 'BULLISH',
            'score': 1.0,
            'confidence': 0.85,
            'dsp_signals': {
                'trigger': 'LONG_CALL',
                'ss_slope': 0.15,
                'cog': 1.0,
                'cog_signal': 0.5
            }
        }
        setup = engine.generate_trade_setup(
            confluence_verdict=confluence_verdict,
            spot=23510.0,
            vwap=23508.0,
            df_chain=df_chain,
            session_time="10:00:00",
            enforce_session_window=False,
            return_veto_payload=True,
            ema9=23507.0,
            min_slope_conviction=0.12
        )
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertTrue(setup.get('trade_allowed'), f"Setup was vetoed: {setup.get('reason')}")
        act_str = str(setup.get('action') or '')
        self.assertIn('BUY', act_str)

if __name__ == '__main__':
    unittest.main()
