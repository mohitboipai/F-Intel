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

    def test_second_order_backtest_execution_and_equity_curve(self):
        """Verify SecondOrderDerivativeEngine backtest runs and outputs proper summary, trades, and equity_curve."""
        res = self.engine.run(strategy_name="SECOND_ORDER_GREEKS", days=5, initial_capital=100000.0)
        self.assertTrue(res.get('ok'))
        self.assertIn('summary', res)
        self.assertIn('trades', res)
        self.assertIn('equity_curve', res)
        summary = res['summary']
        self.assertEqual(summary['strategy'], 'SECOND_ORDER_GREEKS')
        self.assertIn('max_drawdown', summary)
        self.assertIn('max_drawdown_pct', summary)
        self.assertIn('win_rate_pct', summary)
        self.assertIn('profit_factor', summary)
        if res['trades']:
            self.assertEqual(len(res['trades']), len(res['equity_curve']))
            trade = res['trades'][0]
            self.assertIn('trade_id', trade)
            self.assertIn('lot_pnl', trade)
            self.assertIn('capital_deployed', trade)

    def test_unified_backtest_engine_second_order_routing(self):
        """Verify UnifiedBacktestEngine seamlessly dispatches SECOND_ORDER_GREEKS."""
        from UnifiedBacktestEngine import UnifiedBacktestEngine
        unified = UnifiedBacktestEngine()
        res = unified.run(strategy_name="SECOND_ORDER_GREEKS", days=3)
        self.assertTrue(res.get('ok'))
        self.assertEqual(res['summary']['strategy'], 'SECOND_ORDER_GREEKS')
        self.assertIn('equity_curve', res)

    def test_api_backtest_run_second_order(self):
        """Verify Flask /api/backtest/run endpoint returns HTTP 200 with second-order results."""
        from DataServer import app
        client = app.test_client()
        resp = client.post('/api/backtest/run', json={'strategy': 'SECOND_ORDER_GREEKS', 'days': 3})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get('ok'))
        self.assertEqual(data['summary']['strategy'], 'SECOND_ORDER_GREEKS')
        self.assertIn('equity_curve', data)


if __name__ == '__main__':
    unittest.main()

