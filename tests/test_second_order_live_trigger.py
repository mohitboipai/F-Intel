"""
tests/test_second_order_live_trigger.py
───────────────────────────────────────
Unit test suite verifying real-time evaluation and trigger alert conditions
for the Second-Order Adaptive Greeks Strategy.
"""

import unittest
import numpy as np
import pandas as pd
from SecondOrderDerivativeEngine import SecondOrderDerivativeEngine


class TestSecondOrderLiveTrigger(unittest.TestCase):

    def setUp(self):
        self.engine = SecondOrderDerivativeEngine(lot_size=65)
        self.spot = 25000.0
        self.vwap = 24980.0
        self.ema9 = 24985.0

        # Construct realistic test options chain
        chain_rows = []
        for strike in range(24600, 25450, 50):
            # CE
            dist_ce = strike - self.spot
            p_ce = max(1.0, 150.0 - dist_ce * 0.45)
            chain_rows.append({
                'strike': float(strike),
                'type': 'CE',
                'price': float(p_ce),
                'ltp': float(p_ce),
                'iv': 13.5,
                'dte': 2.0
            })
            # PE
            dist_pe = self.spot - strike
            p_pe = max(1.0, 150.0 - dist_pe * 0.45)
            chain_rows.append({
                'strike': float(strike),
                'type': 'PE',
                'price': float(p_pe),
                'ltp': float(p_pe),
                'iv': 13.5,
                'dte': 2.0
            })
        self.df_chain = pd.DataFrame(chain_rows)

    def test_neutral_monitoring_when_no_acceleration(self):
        """When spot is flat or slope is near zero, engine should stand aside in monitoring mode."""
        res = self.engine.evaluate_live(
            spot=25000.0,
            prev_spot=25000.0,
            df_chain=self.df_chain,
            vwap=25000.0,
            ema9=25000.0,
            spot_slope_5m=0.05,
            prev_sigma=0.135
        )
        self.assertTrue(res['ok'])
        self.assertFalse(res['trade_allowed'])
        self.assertEqual(res['status'], 'MONITORING')
        self.assertEqual(res['action'], 'STAND_ASIDE')
        self.assertIn('telemetry', res)

    def test_bullish_second_order_trigger(self):
        """When spot accelerates above 9-EMA & VWAP with positive second-order flow, trigger BUY CE."""
        # Spot moved up by +15 pts, slope +1.2, sigma rose slightly from 0.13 to 0.135
        res = self.engine.evaluate_live(
            spot=25015.0,
            prev_spot=25000.0,
            df_chain=self.df_chain,
            vwap=24980.0,
            ema9=24990.0,
            spot_slope_5m=1.2,
            prev_sigma=0.130,
            dte_days=2.0
        )
        self.assertTrue(res['ok'])
        self.assertTrue(res['trade_allowed'])
        self.assertEqual(res['status'], 'ACTIONABLE_TRIGGER')
        self.assertEqual(res['direction'], 'BULLISH')
        self.assertEqual(res['option_type'], 'CE')
        self.assertGreater(res['strike'], 25000.0)  # OTM strike selected
        self.assertGreater(res['entry_price'], 0.0)
        self.assertLess(res['sl_price'], res['entry_price'])
        self.assertGreater(res['t1_price'], res['entry_price'])
        self.assertGreater(res['t2_price'], res['t1_price'])
        self.assertIn("BUY", res['action'])
        self.assertIn("CE", res['action'])

    def test_bearish_second_order_trigger(self):
        """When spot accelerates below 9-EMA & VWAP with negative second-order flow, trigger BUY PE."""
        # Spot moved down by -15 pts, slope -1.2, sigma drop or expansion
        res = self.engine.evaluate_live(
            spot=24985.0,
            prev_spot=25000.0,
            df_chain=self.df_chain,
            vwap=25010.0,
            ema9=25005.0,
            spot_slope_5m=-1.2,
            prev_sigma=0.138,
            dte_days=2.0
        )
        self.assertTrue(res['ok'])
        self.assertTrue(res['trade_allowed'])
        self.assertEqual(res['status'], 'ACTIONABLE_TRIGGER')
        self.assertEqual(res['direction'], 'BEARISH')
        self.assertEqual(res['option_type'], 'PE')
        self.assertLessEqual(res['strike'], 25000.0)  # OTM put strike selected
        self.assertGreater(res['entry_price'], 0.0)
        self.assertLess(res['sl_price'], res['entry_price'])
        self.assertGreater(res['t1_price'], res['entry_price'])
        self.assertGreater(res['t2_price'], res['t1_price'])
        self.assertIn("BUY", res['action'])
        self.assertIn("PE", res['action'])


if __name__ == '__main__':
    unittest.main()
