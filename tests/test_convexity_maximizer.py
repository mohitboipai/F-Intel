"""
tests/test_convexity_maximizer.py
==================================
Comprehensive test suite for the High-Convexity Profit Maximizer strategy
and gapless historical data backtesting engine.
"""

import unittest
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from IntradayBacktestEngine import IntradayBacktestEngine
from StrategyBacktestEngine import StrategyBacktestEngine, ConvexityProfitMaximizerStrategy
from HistoricalDataManager import HistoricalDataManager


class TestConvexityMaximizer(unittest.TestCase):

    def setUp(self):
        self.intra_engine = IntradayBacktestEngine()
        self.hdm = HistoricalDataManager()
        self.macro_engine = StrategyBacktestEngine(self.hdm)

    def test_available_dates_filter_no_gaps(self):
        """Test that get_available_dates(only_options=True) filters out spot-only rows with zero gaps."""
        dates = self.intra_engine.get_available_dates(only_options=True)
        self.assertGreater(len(dates), 0, "Should have available option dates")
        # Every date in the filtered list must contain actual option contracts (strike != -1.0)
        import sqlite3
        conn = sqlite3.connect(self.intra_engine.db_path)
        cur = conn.cursor()
        for d in dates:
            cur.execute("SELECT count(*) FROM option_ticks WHERE strike != -1.0 AND timestamp_str LIKE ?", (f"{d}%",))
            cnt = cur.fetchone()[0]
            self.assertGreater(cnt, 0, f"Date {d} should have non-spot option ticks")
        conn.close()

    def test_intraday_convexity_maximizer_run(self):
        """Test intraday backtest execution of CONVEXITY_MAXIMIZER."""
        res = self.intra_engine.run(strategy_name="CONVEXITY_MAXIMIZER")
        self.assertTrue(res.get('ok'), f"Intraday backtest failed: {res.get('error')}")
        summary = res['summary']
        self.assertEqual(summary['strategy'], "CONVEXITY_MAXIMIZER")
        self.assertGreater(summary['total_trades'], 0, "Should take trades")
        self.assertGreater(summary['profit_factor'], 0.0, "Profit factor should be calculated")
        self.assertIn('total_net_pnl', summary, "Summary should report total_net_pnl")
        
        # Verify strike sweet spot: majority of entries should be in the ₹15 - ₹55 sweet spot
        trades = res['trades']
        otm_entries = [t for t in trades if 15.0 <= t['entry_price'] <= 55.0]
        self.assertGreaterEqual(len(otm_entries) / len(trades), 0.70, "At least 70% of entries should be in the sweet spot")

    def test_daily_convexity_maximizer_run(self):
        """Test macro daily Bhavcopy backtest of ConvexityProfitMaximizerStrategy."""
        strat = ConvexityProfitMaximizerStrategy(min_confluence=50.0, align_macro_trend=True)
        res = self.macro_engine.run(strat, days=90)
        self.assertTrue(res.get('ok'), f"Daily backtest failed: {res.get('error')}")
        summary = res['summary']
        self.assertEqual(summary['strategy'], "CONVEXITY_MAXIMIZER")
        self.assertGreater(summary['total_trades'], 0, "Should have trades in 90-day window")
        self.assertGreater(summary['profit_factor'], 1.0, "Profit factor should be profitable")

    def test_breakeven_sl_mechanism(self):
        """Verify that when Target 1 is hit and trailing_sl_mode is BREAKEVEN, stop is moved to entry."""
        res = self.intra_engine.run(
            strategy_name="CONVEXITY_MAXIMIZER",
            trailing_sl_mode="BREAKEVEN"
        )
        self.assertTrue(res.get('ok'))
        trades = res['trades']
        # Check that any trade exiting via BREAKEVEN_SL had points close to 0.0 or positive
        be_trades = [t for t in trades if t['exit_reason'] == 'BREAKEVEN_SL']
        for t in be_trades:
            self.assertGreaterEqual(t['points'], -1.0, "Breakeven SL should not incur a major loss")


    def test_target_mode_t1_only(self):
        """Verify T1_ONLY mode executes 100% exit at Target 1 and takes zero Target 2 exits."""
        res = self.intra_engine.run(
            strategy_name="CONVEXITY_MAXIMIZER",
            target_mode="T1_ONLY",
            t1_pct=0.40,
            sl_pct=0.25
        )
        self.assertTrue(res.get('ok'))
        summary = res['summary']
        self.assertEqual(summary['target_mode'], 'T1_ONLY')
        self.assertEqual(summary['target_2_hits'], 0, "T1_ONLY should never have Target 2 hits")
        self.assertGreater(summary['target_1_hits'], 0, "Should have Target 1 hits in T1_ONLY mode")

    def test_target_mode_t2_only(self):
        """Verify T2_ONLY mode holds exclusively for Target 2 and takes zero Target 1 exits."""
        res = self.intra_engine.run(
            strategy_name="CONVEXITY_MAXIMIZER",
            target_mode="T2_ONLY",
            t2_pct=1.30,
            sl_pct=0.30
        )
        self.assertTrue(res.get('ok'))
        summary = res['summary']
        self.assertEqual(summary['target_mode'], 'T2_ONLY')
        self.assertEqual(summary['target_1_hits'], 0, "T2_ONLY should never have Target 1 hits")
        # Ensure trades were executed
        self.assertGreater(summary['total_trades'], 0)

    def test_custom_numbers_and_booking_half_at_t1(self):
        """Verify custom arbitrary numeric targets, custom SL, and booking 50% (half) at T1."""
        res = self.intra_engine.run(
            strategy_name="CONVEXITY_MAXIMIZER",
            target_mode="BOTH",
            book_pct_t1=0.50,
            custom_t1_pct=0.45,
            custom_t2_pct=1.50,
            custom_sl_pct=0.28,
            trailing_sl_mode="BREAKEVEN"
        )
        self.assertTrue(res.get('ok'))
        summary = res['summary']
        self.assertEqual(summary['book_pct_t1'], 0.50)
        self.assertEqual(summary['t1_pct'], 0.45)
        self.assertEqual(summary['t2_pct'], 1.50)
        self.assertEqual(summary['sl_pct'], 0.28)
        
        # Verify blended trades note 50% Booked in exit reason
        trades = res['trades']
        partial_trades = [t for t in trades if '50% Booked' in t['exit_reason']]
        self.assertGreater(len(partial_trades), 0, "Should have trades with 50% booked at T1")

    def test_strategy_factors_api_catalog(self):
        """Verify the /api/backtest/strategy-factors endpoint returns complete factor breakdowns for all strategies."""
        import DataServer
        with DataServer.app.test_request_context():
            resp = DataServer.api_backtest_strategy_factors()
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertTrue(data.get('ok'))
            strategies = data.get('strategies', [])
            self.assertGreaterEqual(len(strategies), 8, "Must document all terminal strategies")
            
            strat_ids = [s['id'] for s in strategies]
            self.assertIn('CONVEXITY_MAXIMIZER', strat_ids)
            self.assertIn('ROCKET_OTM', strat_ids)
            self.assertIn('INTRADAY_CONVEXITY_ROCKET', strat_ids)
            self.assertIn('RADAR_TREND', strat_ids)
            self.assertIn('RADAR_ATM', strat_ids)
            self.assertIn('SHORT_STRADDLE', strat_ids)
            self.assertIn('GEX_MOVES', strat_ids)

            for s in strategies:
                self.assertIn('name', s)
                self.assertIn('confluence_factors', s)
                self.assertGreater(len(s['confluence_factors']), 0, f"Strategy {s['id']} must have confluence factors")

    def test_dynamic_capital_compounding_max_lots(self):
        """Verify dynamic capital sizing, max affordable lots, trade-by-trade equity compounding, and capital preservation."""
        init_cap = 50_000.0
        res = self.intra_engine.run(
            strategy_name="CONVEXITY_MAXIMIZER",
            initial_capital=init_cap,
            sizing_mode="MAX_CAPITAL"
        )
        self.assertTrue(res.get('ok'), f"Intraday backtest failed: {res.get('error')}")
        summary = res['summary']
        self.assertEqual(summary['initial_capital'], init_cap)
        self.assertEqual(summary['sizing_mode'], 'MAX_CAPITAL')
        self.assertGreater(summary['total_trades'], 0)
        self.assertGreater(summary['final_capital'], 0.0)
        self.assertGreater(summary['max_lots'], 1, "Compounding on ₹50k capital should afford multiple lots on cheap OTM options")
        
        expected_roi = round(((summary['final_capital'] - init_cap) / init_cap) * 100.0, 2)
        self.assertAlmostEqual(summary['total_roi_pct'], expected_roi, places=1)

        trades = res['trades']
        running_equity = init_cap
        for t in trades:
            # Each trade must record capital metrics
            self.assertIn('capital_before', t)
            self.assertIn('capital_deployed', t)
            self.assertIn('capital_after', t)
            self.assertIn('lots', t)

            # Capital deployed must never exceed available capital before the trade
            self.assertLessEqual(t['capital_deployed'], t['capital_before'] + 0.01)
            # Lots must be positive integer
            self.assertGreaterEqual(t['lots'], 1)
            # Capital after trade must equal capital before + lot_pnl
            self.assertAlmostEqual(t['capital_after'], t['capital_before'] + t['lot_pnl'], places=1)
            # Continuity check: capital_before matches running equity from previous trade
            self.assertAlmostEqual(t['capital_before'], running_equity, places=1)
            running_equity = t['capital_after']

        self.assertAlmostEqual(running_equity, summary['final_capital'], places=1)

        # Also verify Daily Macro Engine compounding
        strat = ConvexityProfitMaximizerStrategy(min_confluence=50.0, align_macro_trend=True)
        macro_res = self.macro_engine.run(strat, days=90, initial_capital=100_000.0, sizing_mode="MAX_CAPITAL")
        self.assertTrue(macro_res.get('ok'))
        m_summary = macro_res['summary']
        self.assertEqual(m_summary['initial_capital'], 100_000.0)
        self.assertEqual(m_summary['sizing_mode'], 'MAX_CAPITAL')


if __name__ == '__main__':
    unittest.main()

