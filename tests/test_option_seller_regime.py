"""
test_option_seller_regime.py
============================
Comprehensive test suite verifying:
  1. OptionRegimeModel classifies SELLING, BUYING, and NEUTRAL regimes correctly.
  2. OptionSellerStrikeSelector selects Safe (POP ~88%) vs Optimal (POP ~78%) strikes.
  3. OptionSellerEngine integrates regime + strike selection into unified payload.
  4. DataServer /api/option-seller/radar and /api/option-seller/deploy function correctly.
  5. Complete independence: does NOT pollute SignalMemory or conflict with buyer signals.
"""

import os
import sys
import pytest
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from OptionSellerEngine import OptionRegimeModel, OptionSellerStrikeSelector, OptionSellerEngine


class TestOptionSellerRegime(unittest.TestCase):

    def setUp(self):
        self.regime_model = OptionRegimeModel()
        self.strike_selector = OptionSellerStrikeSelector()
        self.engine = OptionSellerEngine()

        # Mock option chain around Spot = 23000
        self.mock_chain = [
            {'strike_price': 22400, 'option_type': 'PE', 'ltp': 18.0, 'oi': 3500000, 'symbol': 'NIFTY26O22400PE'},
            {'strike_price': 22500, 'option_type': 'PE', 'ltp': 25.0, 'oi': 4500000, 'symbol': 'NIFTY26O22500PE'},
            {'strike_price': 22600, 'option_type': 'PE', 'ltp': 35.0, 'oi': 2000000, 'symbol': 'NIFTY26O22600PE'},
            {'strike_price': 22750, 'option_type': 'PE', 'ltp': 50.0, 'oi': 2800000, 'symbol': 'NIFTY26O22750PE'},
            {'strike_price': 23000, 'option_type': 'PE', 'ltp': 130.0, 'oi': 3000000, 'symbol': 'NIFTY26O23000PE'},
            {'strike_price': 23000, 'option_type': 'CE', 'ltp': 90.0, 'oi': 2500000, 'symbol': 'NIFTY26O23000CE'},
            {'strike_price': 23250, 'option_type': 'CE', 'ltp': 22.0, 'oi': 3200000, 'symbol': 'NIFTY26O23250CE'},
            {'strike_price': 23400, 'option_type': 'CE', 'ltp': 12.0, 'oi': 3800000, 'symbol': 'NIFTY26O23400CE'},
            {'strike_price': 23500, 'option_type': 'CE', 'ltp': 8.0, 'oi': 5000000, 'symbol': 'NIFTY26O23500CE'},
            {'strike_price': 23600, 'option_type': 'CE', 'ltp': 4.5, 'oi': 4000000, 'symbol': 'NIFTY26O23600CE'},
        ]

    def test_regime_option_selling_classification(self):
        """Test that high VRP, positive dealer gamma, and corridor containment fire OPTION_SELLING."""
        res = self.regime_model.evaluate(
            spot=23000.0,
            atm_iv=14.5,
            rv_val=10.5,     # VRP = +4.0% (rich options)
            gex_data={'dealer_long_pct': 58.0, 'direction': 'POSITIVE'},
            key_levels={'call_wall': 23500, 'put_wall': 22500, 'pcr': 1.1, 'max_pain': 23000},
            daily_high=23080.0,
            daily_low=22950.0,
            current_time_str="12:00"
        )
        self.assertEqual(res['market_type'], 'OPTION_SELLING')
        self.assertGreaterEqual(res['net_score'], 25.0)
        self.assertGreaterEqual(res['conviction'], 50)
        self.assertIn("OPTION SELLING", res['regime_label'])

    def test_regime_option_buying_classification(self):
        """Test that negative VRP, negative dealer gamma, and breakout fire OPTION_BUYING."""
        res = self.regime_model.evaluate(
            spot=23520.0,    # Testing/breaking Call Wall 23500
            atm_iv=9.0,
            rv_val=13.5,     # VRP = -4.5% (cheap vol vs real move)
            gex_data={'dealer_long_pct': 40.0, 'direction': 'NEGATIVE'},
            key_levels={'call_wall': 23500, 'put_wall': 22500, 'pcr': 0.85, 'max_pain': 23000},
            daily_high=23550.0,
            daily_low=23100.0,
            current_time_str="10:00"
        )
        self.assertEqual(res['market_type'], 'OPTION_BUYING')
        self.assertLessEqual(res['net_score'], -25.0)
        self.assertIn("OPTION BUYING", res['regime_label'])

    def test_regime_neutral_wait_classification(self):
        """Test that balanced/conflicting signals result in NEUTRAL_WAIT."""
        res = self.regime_model.evaluate(
            spot=23000.0,
            atm_iv=11.0,
            rv_val=11.2,     # VRP = -0.2% (fair)
            gex_data={'dealer_long_pct': 50.0, 'direction': 'NEUTRAL'},
            key_levels={'call_wall': 23500, 'put_wall': 22500, 'pcr': 1.0, 'max_pain': 23000},
            daily_high=23120.0,
            daily_low=22920.0,
            current_time_str="10:30"
        )
        self.assertEqual(res['market_type'], 'NEUTRAL_WAIT')
        self.assertGreater(res['net_score'], -25.0)
        self.assertLess(res['net_score'], 25.0)

    def test_strike_selection_safe_vs_optimal(self):
        """Test strike selector calculates Safe (~88% POP) vs Optimal (~78% POP) strikes."""
        strikes = self.strike_selector.select_strikes(
            spot=23000.0,
            options_list=self.mock_chain,
            atm_iv=12.0,
            T=7.0 / 365.0,
            key_levels={'call_wall': 23500, 'put_wall': 22500, 'pcr': 1.1}
        )

        safe = strikes['safe']
        opt = strikes['optimal']

        # Verify Safe strikes are further OTM than Optimal strikes
        self.assertGreaterEqual(safe['ce_strike'], opt['ce_strike'])
        self.assertLessEqual(safe['pe_strike'], opt['pe_strike'])

        # Verify POP relationship: Safe POP > Optimal POP
        self.assertGreater(safe['pop_pct'], opt['pop_pct'])

        # Verify credit: Optimal yields higher credit than Safe
        self.assertGreater(opt['total_credit'], safe['total_credit'])

        # Verify condor wings are present
        self.assertIn('wings', safe)
        self.assertIn('wings', opt)

    def test_engine_unified_evaluation(self):
        """Test unified evaluate_market output format."""
        result = self.engine.evaluate_market(
            spot=23000.0,
            options_list=self.mock_chain,
            gex_data={'dealer_long_pct': 56.0, 'direction': 'POSITIVE'},
            key_levels={'call_wall': 23500, 'put_wall': 22500, 'pcr': 1.15},
            rv_data={'rv_5d': 9.5}
        )

        self.assertTrue(result['ok'])
        self.assertIn('regime', result)
        self.assertIn('strikes', result)
        self.assertIn('recommendation', result)
        self.assertIn('safe', result['strikes'])
        self.assertIn('optimal', result['strikes'])

    def test_signal_memory_independence(self):
        """Verify that running OptionSellerEngine does not alter or pollute SignalMemory active signals."""
        from SignalMemory import SignalMemory
        mem = SignalMemory()
        before_active = len(mem.get_active_signals())

        # Evaluate engine
        self.engine.evaluate_market(
            spot=23000.0,
            options_list=self.mock_chain,
            gex_data={'dealer_long_pct': 58.0, 'direction': 'POSITIVE'},
            key_levels={'call_wall': 23500, 'put_wall': 22500, 'pcr': 1.2},
            rv_data={'rv_5d': 8.0}
        )

        after_active = len(mem.get_active_signals())
        self.assertEqual(before_active, after_active, "OptionSellerEngine must NOT pollute SignalMemory active signals")


    def test_dataserver_radar_and_deploy_endpoints(self):
        """Test Flask client for /api/option-seller/radar and /api/option-seller/deploy."""
        import json
        import DataServer
        client = DataServer.app.test_client()

        # Mock hub latest data
        DataServer.hub.latest_data['spot'] = 23000.0
        DataServer.hub.latest_data['chain'] = {'optionsChain': self.mock_chain}

        # 1. Test radar endpoint
        res = client.get('/api/option-seller/radar')
        self.assertEqual(res.status_code, 200)
        d = json.loads(res.data)
        self.assertTrue(d.get('ok'))
        self.assertIn('regime', d)
        self.assertIn('strikes', d)

        # 2. Test deploy endpoint for Safe Strangle
        deploy_res = client.post('/api/option-seller/deploy', json={'style': 'safe', 'strategy_type': 'STRANGLE', 'lots': 1})
        self.assertEqual(deploy_res.status_code, 200)
        deploy_data = json.loads(deploy_res.data)
        self.assertTrue(deploy_data.get('ok'))
        self.assertEqual(deploy_data.get('style'), 'safe')
        pos = deploy_data.get('position', {})
        self.assertIn('SAFE SHORT STRANGLE', pos.get('name', ''))
        self.assertEqual(len(pos.get('legs', [])), 2)

        # 3. Test deploy endpoint for Optimal Iron Condor
        condor_res = client.post('/api/option-seller/deploy', json={'style': 'optimal', 'strategy_type': 'CONDOR', 'lots': 1})
        self.assertEqual(condor_res.status_code, 200)
        condor_data = json.loads(condor_res.data)
        self.assertTrue(condor_data.get('ok'))
        condor_pos = condor_data.get('position', {})
        self.assertIn('OPTIMAL SHORT CONDOR', condor_pos.get('name', ''))
        self.assertEqual(len(condor_pos.get('legs', [])), 4)

        # 4. Clean up test positions from PortfolioManager
        try:
            mgr = getattr(DataServer, 'portfolio_mgr', None)
            if mgr is not None and hasattr(mgr, 'exit_position'):
                mgr.exit_position(pos.get('id'), live_chain={})
                mgr.exit_position(condor_pos.get('id'), live_chain={})
        except Exception:
            pass


if __name__ == '__main__':
    unittest.main()
