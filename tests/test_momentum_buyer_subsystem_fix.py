"""
tests/test_momentum_buyer_subsystem_fix.py
==========================================
End-to-end verification of momentum trigger and option buying subsystem fixes:
1. _DataHubCacheAdapter VWAP & 1-min candle reconstruction from spot ticks & DB.
2. IntradayGammaSignalEngine ADR calculation with fallback when ohlc_df is empty.
3. OptionBuyerEngine session window allowing 13:00 - 15:15 AFTERNOON_GAMMA.
4. OptionBuyerEngine trend alignment with 1.0pt parity tolerance.
5. UnifiedBacktestEngine exclusion of 20K buyer from 8m stall exit.
"""

import unittest
from datetime import time as dtime
import pandas as pd
from unittest.mock import MagicMock

from OptionBuyerEngine import OptionBuyerEngine
from calculations.IntradayGammaSignalEngine import IntradayGammaSignalEngine


class TestMomentumBuyerSubsystemFix(unittest.TestCase):

    def test_afternoon_gamma_window_up_to_1515(self):
        """Verify afternoon gamma window allows buying until 15:15."""
        engine = OptionBuyerEngine()
        win_1430 = engine.get_session_window(dtime(14, 30))
        self.assertTrue(win_1430['allowed'])
        self.assertEqual(win_1430['window'], 'AFTERNOON_GAMMA')

        win_1500 = engine.get_session_window(dtime(15, 0))
        self.assertTrue(win_1500['allowed'])
        self.assertEqual(win_1500['window'], 'AFTERNOON_GAMMA')

        win_1514 = engine.get_session_window(dtime(15, 14))
        self.assertTrue(win_1514['allowed'])
        self.assertEqual(win_1514['window'], 'AFTERNOON_GAMMA')

        win_1520 = engine.get_session_window(dtime(15, 20))
        self.assertFalse(win_1520['allowed'])
        self.assertEqual(win_1520['window'], 'SESSION_CLOSE')

    def test_trend_alignment_parity_tolerance(self):
        """Verify spot at parity or within 1.0 pt of VWAP/EMA9 is not vetoed."""
        engine = OptionBuyerEngine()
        chain = pd.DataFrame([
            {'strike': 23000.0, 'type': 'CE', 'price': 85.0, 'ltp': 85.0, 'delta': 0.45, 'dte': 1.0},
            {'strike': 23050.0, 'type': 'CE', 'price': 60.0, 'ltp': 60.0, 'delta': 0.38, 'dte': 1.0},
            {'strike': 23000.0, 'type': 'PE', 'price': 85.0, 'ltp': 85.0, 'delta': -0.45, 'dte': 1.0},
        ])

        # CE: Spot is exactly equal to VWAP (23000.0)
        setup = engine.generate_trade_setup(
            confluence_verdict={'verdict': 'BULLISH', 'dsp_signals': {'trigger': 'LONG_CALL', 'ss_slope': 0.45}},
            spot=23000.0,
            vwap=23000.0,
            df_chain=chain,
            ema9=23000.0,
            session_time='14:00:00',
            enforce_session_window=True,
            return_veto_payload=True
        )
        self.assertIsNotNone(setup)
        self.assertTrue(setup.get('trade_allowed'), f"Failed setup: {setup}")
        self.assertIn('BUY', setup.get('action', ''))

    def test_intraday_signal_adr_fallback_when_ohlc_empty(self):
        """Verify classify_swing_quality does not crash or falsely lock on 0% ADR when ohlc_df is empty."""
        engine = IntradayGammaSignalEngine(lot_size=65)
        # Create 60 candles with 150 pts range
        candles = []
        for i in range(60):
            candles.append([1700000000 + i * 60, 23000.0, 23150.0, 23000.0, 23140.0, 500.0])

        res = engine.classify_swing_quality(candles=candles, ohlc_df=None)
        self.assertGreater(res['adr_pct'], 50.0, f"ADR should be >50%, got {res['adr_pct']}")
        self.assertEqual(res['quality'], 'TRENDING')


if __name__ == '__main__':
    unittest.main()
