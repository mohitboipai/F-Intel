"""
tests/test_live_tracker_and_momentum_bridge.py
─────────────────────────────────────────────
Comprehensive tests for:
1. OptionBuyerEngine metadata and trigger context synthesis.
2. LiveTradeTracker phase classification and contextual guidance.
3. PortfolioManager SL trailing and target tracking.
"""

import unittest
import numpy as np
import pandas as pd
import os
import json

from OptionBuyerEngine import OptionBuyerEngine
from LiveTradeTracker import LiveTradeTracker
from PortfolioManager import PortfolioManager
from ShiftEvaluator import GateResult


class TestLiveTrackerAndMomentumBridge(unittest.TestCase):

    def setUp(self):
        self.spot = 24500.0
        self.buyer_engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
        self.tracker = LiveTradeTracker(lot_size=65)

        # Build mock option chain with CE & PE
        strikes = np.arange(24000, 25000, 50)
        chain_rows = []
        for s in strikes:
            # CE
            dist = s - self.spot
            ce_ltp = max(1.0, 250.0 - dist * 0.4)
            chain_rows.append({
                'strike': float(s),
                'type': 'CE',
                'price': ce_ltp,
                'ltp': ce_ltp,
                'iv': 0.14,
                'delta': 0.52 if s == 24500 else (0.42 if s == 24600 else 0.20),
                'gamma': 0.0012,
                'dte': 2.0,
                'convexity_score': 0.85 if s == 24700 else 0.40
            })
            # PE
            pe_ltp = max(1.0, 250.0 + dist * 0.4)
            chain_rows.append({
                'strike': float(s),
                'type': 'PE',
                'price': pe_ltp,
                'ltp': pe_ltp,
                'iv': 0.14,
                'delta': -0.48 if s == 24500 else -0.38,
                'gamma': 0.0012,
                'dte': 2.0,
                'convexity_score': 0.80 if s == 24300 else 0.35
            })
        self.df_chain = pd.DataFrame(chain_rows)

    def test_option_buyer_engine_metadata_and_trigger_context(self):
        """Verify OptionBuyerEngine produces complete strategy identity and trigger context."""
        confluence_verdict = {
            'verdict': 'BULLISH',
            'score': 0.85,
            'confidence': 0.90,
            'dsp_signals': {
                'trigger': 'LONG_CALL',
                'ss_slope': 0.35,
                'current_cog': 1.25,
                'current_cog_signal': 0.95
            }
        }
        gate_res = GateResult(allow_trade=True, regime="Short Gamma Expansion", reason="Convexity breakout confirmed")

        setup = self.buyer_engine.generate_trade_setup(
            confluence_verdict=confluence_verdict,
            spot=self.spot,
            vwap=self.spot - 10.0,
            df_chain=self.df_chain,
            intraday_regime="Short Gamma Expansion",
            gate_result=gate_res
        )

        self.assertIsNotNone(setup)
        self.assertEqual(setup.get('strategy_id'), 'INTRADAY_MOMENTUM_DSP')
        self.assertEqual(setup.get('companion_strategy_id'), 'CONVEXITY_MAXIMIZER')
        self.assertTrue('trigger_context' in setup)

        ctx = setup['trigger_context']
        self.assertEqual(ctx['strategy_id'], 'INTRADAY_MOMENTUM_DSP')
        self.assertEqual(ctx['dsp_trigger'], 'LONG_CALL')
        self.assertGreater(ctx['dsp_slope'], 0.0)
        self.assertTrue(ctx['cog_cross'])

        # Check rocket contract if selected
        if setup.get('otm_rocket'):
            r = setup['otm_rocket']
            self.assertEqual(r.get('strategy_id'), 'CONVEXITY_MAXIMIZER')
            self.assertGreater(r.get('entry_limit'), 0)
            self.assertGreater(r.get('target_1'), r.get('entry_limit'))
            self.assertLess(r.get('stop_loss'), r.get('entry_limit'))

    def test_live_tracker_trending_and_t1_classification(self):
        """Verify LiveTradeTracker correctly detects TRENDING and T1_HIT phases."""
        pos = {
            'id': 'pos-test-1',
            'name': 'Intraday Momentum DSP: BUY 24500 CE',
            'source': 'MOMENTUM_TRIGGER',
            'entry_spot': 24500.0,
            'sl_premium': 114.0,
            'target_premiums': [192.0, 240.0],
            'legs': [{
                'action': 'BUY',
                'strike': 24500,
                'opt_type': 'CE',
                'price': 142.0,
                'lots': 1
            }]
        }

        # 1. Price is up (+15 pts), DSP slope positive -> TRENDING
        live_chain_trending = {'CE': {24500.0: 165.0}, 'PE': {}}
        dsp_trending = {'ss_slope': 0.28, 'current_cog': 1.5, 'current_cog_signal': 1.0, 'trigger': 'LONG_CALL'}
        gate_open = GateResult(allow_trade=True, regime="Short Gamma Expansion", reason="Open")

        res_trend = self.tracker.evaluate_position(
            position=pos,
            spot=24550.0,
            gate_result=gate_open,
            dsp_signals=dsp_trending,
            live_chain=live_chain_trending
        )

        self.assertEqual(res_trend['phase'], 'TRENDING')
        self.assertEqual(res_trend['status_level'], 'SUCCESS')
        self.assertGreater(res_trend['total_pnl'], 0)
        self.assertTrue(res_trend['dsp']['supports'])

        # 2. Price hits Target 1 (>= 192.0) -> T1_HIT
        live_chain_t1 = {'CE': {24500.0: 195.0}, 'PE': {}}
        res_t1 = self.tracker.evaluate_position(
            position=pos,
            spot=24620.0,
            gate_result=gate_open,
            dsp_signals=dsp_trending,
            live_chain=live_chain_t1
        )
        self.assertEqual(res_t1['phase'], 'T1_HIT')
        self.assertIn("TARGET 1 HIT", res_t1['guidance_text'])

    def test_live_tracker_sl_and_reversal_detection(self):
        """Verify LiveTradeTracker detects stop loss breach and DSP reversal."""
        pos = {
            'id': 'pos-test-2',
            'name': 'Intraday Momentum DSP: BUY 24500 CE',
            'source': 'MOMENTUM_TRIGGER',
            'entry_spot': 24500.0,
            'sl_premium': 114.0,
            'target_premiums': [192.0, 240.0],
            'legs': [{
                'action': 'BUY',
                'strike': 24500,
                'opt_type': 'CE',
                'price': 142.0,
                'lots': 1
            }]
        }

        # 1. Price drops below SL (110.0 <= 114.0) -> SL_BREACHED
        live_chain_sl = {'CE': {24500.0: 110.0}, 'PE': {}}
        gate_open = GateResult(allow_trade=True, regime="Short Gamma Expansion", reason="Open")
        res_sl = self.tracker.evaluate_position(
            position=pos,
            spot=24430.0,
            gate_result=gate_open,
            dsp_signals={'ss_slope': -0.15, 'current_cog': 0.5, 'current_cog_signal': 1.0, 'trigger': 'LONG_PUT'},
            live_chain=live_chain_sl
        )
        self.assertEqual(res_sl['phase'], 'SL_BREACHED')
        self.assertEqual(res_sl['status_level'], 'DANGER')

        # 2. Gate Closed
        gate_blocked = GateResult(allow_trade=False, regime="Positive GEX Pinning", reason="Pinning Chop")
        live_chain_norm = {'CE': {24500.0: 142.0}, 'PE': {}}
        res_gate = self.tracker.evaluate_position(
            position=pos,
            spot=24500.0,
            gate_result=gate_blocked,
            dsp_signals={'ss_slope': 0.05, 'current_cog': 1.0, 'current_cog_signal': 1.0, 'trigger': 'NEUTRAL'},
            live_chain=live_chain_norm
        )
        self.assertEqual(res_gate['phase'], 'GATE_CLOSED')
        self.assertIn("Gate flipped to BLOCKED", res_gate['guidance_text'])

    def test_portfolio_manager_update_sl_and_mark_target(self):
        """Verify PortfolioManager helper methods for trailing SL and marking targets."""
        temp_file = "test_portfolio_temp.json"
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            pm = PortfolioManager(filepath=temp_file)

            legs = [{'action': 'BUY', 'strike': 24500, 'type': 'CE', 'price': 142.0, 'lots': 1}]
            pos = pm.deploy(
                "Test Momentum Strat",
                legs,
                24500.0,
                source='MOMENTUM_TRIGGER',
                sl_premium=114.0,
                target_premiums=[192.0, 240.0],
                trigger_context={'strategy_id': 'INTRADAY_MOMENTUM_DSP'}
            )

            pos_id = pos['id']
            self.assertEqual(pos['sl_premium'], 114.0)
            self.assertEqual(pos['trigger_context']['strategy_id'], 'INTRADAY_MOMENTUM_DSP')

            # Test update_sl
            updated = pm.update_sl(pos_id, 145.0)
            self.assertIsNotNone(updated)
            self.assertEqual(updated['sl_premium'], 145.0)

            # Test mark_target_hit
            updated_tgt = pm.mark_target_hit(pos_id, target_index=1, trail_sl=150.0)
            self.assertIsNotNone(updated_tgt)
            self.assertTrue(updated_tgt['target_1_hit'])
            self.assertEqual(updated_tgt['sl_premium'], 150.0)

        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)


if __name__ == '__main__':
    unittest.main()
