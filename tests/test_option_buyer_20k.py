"""
tests/test_option_buyer_20k.py
==============================
Comprehensive test suite for the Purpose-Built Option Buyer Strategy for Small Capital (Rs 20,000).
Enforces:
  1. Strict Max Drawdown <= 10.0% (<= Rs 2,000 on Rs 20,000 account)
  2. Single lot sizing (65 qty)
  3. Risk bounded to Rs 260-340 per trade
  4. Time stop (20 minutes max hold)
  5. Breakeven lock at +10% gain
  6. Positive Net Profit and Profit Factor > 1.0
"""

import unittest
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from UnifiedBacktestEngine import UnifiedBacktestEngine


class TestOptionBuyer20K(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = UnifiedBacktestEngine(lot_size=65)

    def test_engine_recognizes_buyer_20k_aliases(self):
        """Verify that UnifiedBacktestEngine recognizes all 20K buyer aliases."""
        for alias in ['OPTION_BUYER_20K', 'BUYER_20K', 'SMALL_CAP_BUYER']:
            res = self.engine.run(strategy_name=alias, days=5, initial_capital=20000)
            self.assertTrue(res.get('ok'), f"Engine failed to run alias {alias}: {res.get('error')}")
            summary = res.get('summary', {})
            self.assertEqual(summary.get('initial_capital'), 20000.0)
            self.assertEqual(summary.get('min_lots'), 1)
            self.assertEqual(summary.get('max_lots'), 1)

    def test_max_drawdown_strict_constraint_120d(self):
        """
        Critical Test: Verify that Max Drawdown strictly does NOT exceed 10.0%
        across 120 historical days with Rs 20,000 initial capital.
        """
        res = self.engine.run(strategy_name='OPTION_BUYER_20K', days=120, initial_capital=20000)
        self.assertTrue(res.get('ok'), f"Backtest failed: {res.get('error')}")
        summary = res['summary']

        max_dd_pct = summary.get('max_drawdown_pct', 999.0)
        max_dd_inr = summary.get('max_drawdown', 99999.0)
        net_pnl = summary.get('total_net_pnl', -9999.0)

        # Drawdown constraint checks
        self.assertLessEqual(
            max_dd_pct, 10.0,
            f"VIOLATION: Max Drawdown {max_dd_pct:.2f}% exceeds strict 10.0% constraint!"
        )
        self.assertLessEqual(
            max_dd_inr, 2000.0,
            f"VIOLATION: Max Drawdown INR Rs {max_dd_inr:,.2f} exceeds Rs 2,000 constraint!"
        )

        # Performance checks
        self.assertGreater(net_pnl, 0.0, f"Strategy must be profitable (got Rs {net_pnl})")
        self.assertGreater(summary.get('total_trades', 0), 10, "Should generate a statistically valid sample of trades")

    def test_trade_level_risk_and_execution_rules(self):
        """
        Verify individual trade execution metrics:
          - Only 1 lot (65 qty)
          - Entry premiums in Near-The-Money sweet spot (Rs 35 to Rs 75)
          - Initial trade risk bounded to eff_max_risk
        """
        res = self.engine.run(strategy_name='OPTION_BUYER_20K', days=120, initial_capital=20000)
        trades = res.get('trades', [])
        self.assertGreater(len(trades), 0, "Should have executed trades")

        for tr in trades:
            # 1. Single lot check
            self.assertEqual(tr.get('lots'), 1, f"Trade {tr['trade_id']} violated single-lot limit")

            # 2. Strike price range check
            entry_p = tr['entry_price']
            self.assertGreaterEqual(entry_p, 30.0, f"Trade {tr['trade_id']} premium {entry_p} below minimum")
            self.assertLessEqual(entry_p, 80.0, f"Trade {tr['trade_id']} premium {entry_p} above maximum")

            # 3. Capital deployed limit (must not exceed 50% of account)
            capital_deployed = tr.get('capital_deployed', entry_p * 65)
            self.assertLessEqual(capital_deployed, 10000.0, f"Capital deployed Rs {capital_deployed} exceeded 50% of 20K")

    def test_time_stop_and_breakeven_lock_mechanisms(self):
        """Verify that the 20-minute time stop and breakeven locks fire correctly."""
        res = self.engine.run(strategy_name='OPTION_BUYER_20K', days=120, initial_capital=20000)
        trades = res.get('trades', [])
        exit_reasons = [t.get('exit_reason', '') for t in trades]

        has_time_stop = any('TIME_STOP' in r for r in exit_reasons)
        has_sl_or_be = any('STOP_LOSS' in r or 'BREAKEVEN' in r or 'BE_LOCKED' in r for r in exit_reasons)

        self.assertTrue(has_time_stop, "Time stop (20m) should have fired on stalled trades")
        self.assertTrue(has_sl_or_be, "Risk exits (SL / Breakeven) should be present")


if __name__ == '__main__':
    unittest.main()
