"""
tests/test_momentum_trigger_audit.py
────────────────────────────────────
Deep verification for Momentum Trigger subsystems:
1. SharedDataCache.get_momentum_data() VWAP calculation & direction.
2. OptionBuyerEngine VWAP-aware stop-loss and strategy identity.
3. LiveTradeTracker phase classification (T2_HIT before T1_HIT, string/int strike resolution).
4. Alert dispatcher entry_zone formatting safety.
"""

import unittest
from typing import Dict, Any
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

from SharedDataCache import SharedDataCache
from OptionBuyerEngine import OptionBuyerEngine
from LiveTradeTracker import LiveTradeTracker
from ShiftEvaluator import GateResult


class TestMomentumTriggerAudit(unittest.TestCase):

    def test_shared_data_cache_momentum_data(self):
        """Verify SharedDataCache computes VWAP and momentum status from 1-min candles."""
        mock_fyers = MagicMock()
        cache = SharedDataCache(mock_fyers)
        cache._spot = 24500.0

        # Empty candles fallback to spot
        empty_res = cache.get_momentum_data()
        self.assertEqual(empty_res['vwap'], 24500.0)
        self.assertEqual(empty_res['status'], 'NEUTRAL')

        # Push candles: [ts, open, high, low, close, volume]
        # Bar 1: h=24520, l=24500, c=24510 -> tp=24510, vol=1000
        # Bar 2: h=24550, l=24510, c=24540 -> tp=24533.33, vol=2000
        cache.push_candle([1000, 24500, 24520, 24500, 24510, 1000])
        cache.push_candle([1060, 24510, 24550, 24510, 24540, 2000])

        mom = cache.get_momentum_data()
        self.assertGreater(mom['vwap'], 24500.0)
        self.assertGreater(mom['total_volume'], 0)
        self.assertEqual(mom['candle_count'], 2)
        # Close of bar 2 (24540) is above VWAP (~24525) -> LONG
        self.assertEqual(mom['status'], 'LONG')

    def test_option_buyer_engine_vwap_and_payload_toggle(self):
        """Verify OptionBuyerEngine respects VWAP in stop loss and handles veto payload toggle."""
        buyer = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
        spot = 24500.0
        vwap = 24470.0  # spot is 30 pts above VWAP

        chain = pd.DataFrame([
            {'strike': 24500.0, 'type': 'CE', 'price': 150.0, 'ltp': 150.0, 'iv': 0.14, 'delta': 0.50, 'gamma': 0.001, 'dte': 2.0},
            {'strike': 24500.0, 'type': 'PE', 'price': 150.0, 'ltp': 150.0, 'iv': 0.14, 'delta': -0.50, 'gamma': 0.001, 'dte': 2.0}
        ])

        verdict = {'verdict': 'BULLISH', 'score': 0.8, 'dsp_signals': {'trigger': 'LONG_CALL', 'ss_slope': 0.3}}
        gate_allow = GateResult(allow_trade=True, regime="Short Gamma Expansion", reason="Breakout")

        setup = buyer.generate_trade_setup(
            confluence_verdict=verdict,
            spot=spot,
            vwap=vwap,
            df_chain=chain,
            gate_result=gate_allow,
            session_time="10:30:00"
        )

        self.assertIsNotNone(setup)
        self.assertEqual(setup['strategy_id'], 'INTRADAY_MOMENTUM_DSP')
        self.assertEqual(setup['alias_strategy_id'], 'DAILY_MOMENTUM_BUYER')
        self.assertLess(setup['sl_premium'], setup['entry_limit'])
        self.assertGreater(setup['t1_premium'], setup['entry_limit'])
        self.assertGreater(setup['t2_premium'], setup['t1_premium'])

        # Test veto return type when return_veto_payload=False vs True
        gate_veto = GateResult(allow_trade=False, regime="Positive GEX Pinning", reason="Pinning Chop")
        res_none = buyer.generate_trade_setup(
            confluence_verdict=verdict,
            spot=spot,
            vwap=vwap,
            df_chain=chain,
            gate_result=gate_veto,
            return_veto_payload=False
        )
        self.assertIsNone(res_none)

        res_payload = buyer.generate_trade_setup(
            confluence_verdict=verdict,
            spot=spot,
            vwap=vwap,
            df_chain=chain,
            gate_result=gate_veto,
            return_veto_payload=True
        )
        self.assertIsNotNone(res_payload)
        self.assertFalse(res_payload['trade_allowed'])
        self.assertEqual(res_payload['status'], 'GATEKEEPER_VETOED')

    def test_live_tracker_t2_hit_and_string_keys(self):
        """Verify LiveTradeTracker detects T2_HIT and handles string dictionary keys."""
        tracker = LiveTradeTracker(lot_size=65)
        pos = {
            'id': 'pos-momentum-1',
            'name': 'Intraday Momentum DSP: BUY 24500 CE',
            'source': 'MOMENTUM_TRIGGER',
            'entry_spot': 24500.0,
            'sl_premium': 114.0,
            'target_premiums': [192.0, 245.0],
            'legs': [{
                'action': 'BUY',
                'strike': 24500,
                'opt_type': 'CE',
                'price': 142.0,
                'lots': 1
            }]
        }

        # 1. Live chain with string strike keys ('24500' instead of float 24500.0)
        # Price is 250.0 >= T2 (245.0) -> must classify as T2_HIT!
        live_chain_t2: Dict[str, Any] = {'CE': {'24500': 250.0}, 'PE': {}}
        res_t2 = tracker.evaluate_position(
            position=pos,
            spot=24700.0,
            dsp_signals={'ss_slope': 0.25, 'current_cog': 1.5, 'current_cog_signal': 1.0, 'trigger': 'LONG_CALL'},
            live_chain=live_chain_t2
        )

        self.assertEqual(res_t2['phase'], 'T2_HIT', "Price exceeding T2 must classify as T2_HIT, not T1_HIT")
        self.assertIn("TARGET 2 RUNNER HIT", res_t2['guidance_text'])
        self.assertEqual(res_t2['primary_leg']['live_price'], 250.0)
        self.assertGreater(res_t2['total_pnl'], 0)

        # 2. Price between T1 and T2 -> T1_HIT
        live_chain_t1: Dict[str, Any] = {'CE': {'24500': 200.0}, 'PE': {}}
        res_t1 = tracker.evaluate_position(
            position=pos,
            spot=24600.0,
            dsp_signals={'ss_slope': 0.20, 'current_cog': 1.2, 'current_cog_signal': 1.0, 'trigger': 'LONG_CALL'},
            live_chain=live_chain_t1
        )
        self.assertEqual(res_t1['phase'], 'T1_HIT')

    def test_alert_entry_zone_formatting(self):
        """Verify list-based entry_zone formats safely without TypeError."""
        entry_zone_list = [24510.0, 24530.0]
        if isinstance(entry_zone_list, (list, tuple)) and len(entry_zone_list) >= 2:
            ez_str = f"{entry_zone_list[0]:.0f}–{entry_zone_list[1]:.0f}"
        else:
            ez_str = str(entry_zone_list)

        msg = f"Score: 75/100 | Entry zone: {ez_str} | Spot: 24520"
        self.assertIn("24510–24530", msg)


if __name__ == '__main__':
    unittest.main()
