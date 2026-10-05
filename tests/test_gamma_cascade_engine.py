"""
tests/test_gamma_cascade_engine.py
=============================================================================
Comprehensive unit and integration tests for DynamicGammaCascadeEngine & API.
=============================================================================
"""

import unittest
import json
import numpy as np
import pandas as pd

from calculations.DynamicGammaCascadeEngine import DynamicGammaCascadeEngine, _vectorized_greeks
import DataServer


class TestDynamicGammaCascadeEngine(unittest.TestCase):

    def setUp(self):
        self.engine = DynamicGammaCascadeEngine(lot_size=65)
        self.spot = 24500.0

        rows = []
        strikes = np.arange(24200, 24850, 50)
        for K in strikes:
            dist = K - self.spot
            if K == 24650:
                oi_ce = 14_000_000.0
            elif K == 24500:
                oi_ce = 8_000_000.0
            elif K == 24550:
                oi_ce = 6_000_000.0
            else:
                oi_ce = 2_000_000.0

            ltp_ce = max(1.5, (self.spot - K) + 50.0) if K <= self.spot else max(1.5, 45.0 * np.exp(-dist / 80.0))

            rows.append({
                'strike': float(K),
                'type': 'CE',
                'oi': float(oi_ce),
                'price': float(ltp_ce),
                'iv': 0.135,
                'dte': 0.004,
                'delta': 0.50 if K == 24500 else (0.25 if K == 24550 else 0.10),
                'gamma': 0.003
            })

            if K == 24350:
                oi_pe = 12_000_000.0
            elif K == 24500:
                oi_pe = 7_500_000.0
            elif K == 24450:
                oi_pe = 5_000_000.0
            else:
                oi_pe = 2_000_000.0

            ltp_pe = max(1.5, (K - self.spot) + 50.0) if K >= self.spot else max(1.5, 45.0 * np.exp(dist / 80.0))

            rows.append({
                'strike': float(K),
                'type': 'PE',
                'oi': float(oi_pe),
                'price': float(ltp_pe),
                'iv': 0.145,
                'dte': 0.004,
                'delta': -0.50 if K == 24500 else (-0.25 if K == 24450 else -0.10),
                'gamma': 0.003
            })

        self.df_chain = pd.DataFrame(rows)

    def test_vectorized_greeks_math(self):
        strikes = np.array([24500.0, 24500.0])
        types = np.array(['PE', 'CE'])
        ivs = np.array([0.14, 0.14])
        dtes = np.array([0.005, 0.005])

        greeks = _vectorized_greeks(
            S=24500.0,
            K=strikes,
            T=dtes,
            r=0.05,
            q=0.01,
            iv=ivs,
            types=types
        )

        self.assertIn('delta', greeks)
        self.assertIn('gamma', greeks)
        self.assertIn('speed', greeks)
        self.assertIn('vanna', greeks)
        self.assertIn('charm', greeks)

        self.assertAlmostEqual(greeks['delta'][0], -0.50, delta=0.08)
        self.assertAlmostEqual(greeks['delta'][1], 0.50, delta=0.08)
        self.assertTrue(np.all(greeks['gamma'] > 0))

    def test_simulate_grid_structure(self):
        grid_res = self.engine.simulate_grid(self.df_chain, self.spot, grid_range=150.0, step=10.0)
        self.assertTrue(grid_res['ok'])
        self.assertEqual(grid_res['spot'], self.spot)
        self.assertIn('cascade_state', grid_res)
        self.assertIn('criticality_score', grid_res)
        self.assertIn('favored_direction', grid_res)
        self.assertIn('current_hedging_gradient', grid_res)
        self.assertIn('current_hedging_accel', grid_res)
        self.assertIn('tipping_point_up', grid_res)
        self.assertIn('tipping_point_down', grid_res)
        self.assertIn('grid', grid_res)
        self.assertTrue(len(grid_res['grid']) > 0)

    def test_detect_domino_pathway_bullish(self):
        res = self.engine.detect_domino_pathway(self.df_chain, self.spot, direction="BULLISH")
        self.assertIn('dominoes', res)
        dominoes = res['dominoes']
        self.assertIsInstance(dominoes, list)
        self.assertTrue(len(dominoes) >= 2)

        strikes = [d['strike'] for d in dominoes]
        self.assertEqual(strikes, sorted(strikes))
        self.assertEqual(dominoes[0]['sequence'], 1)
        self.assertEqual(dominoes[0]['type'], 'CE')
        self.assertEqual(res['exhaustion_strike'], 24650.0)

    def test_detect_domino_pathway_bearish(self):
        res = self.engine.detect_domino_pathway(self.df_chain, self.spot, direction="BEARISH")
        self.assertIn('dominoes', res)
        dominoes = res['dominoes']
        self.assertIsInstance(dominoes, list)
        self.assertTrue(len(dominoes) >= 2)

        strikes = [d['strike'] for d in dominoes]
        self.assertEqual(strikes, sorted(strikes, reverse=True))
        self.assertEqual(dominoes[0]['type'], 'PE')

    def test_select_asymmetric_rocket_call(self):
        rocket = self.engine.select_asymmetric_rocket(self.df_chain, self.spot, direction="BULLISH")
        self.assertIsNotNone(rocket)
        if rocket:
            self.assertEqual(rocket['type'], 'CE')
            self.assertTrue(rocket['strike'] >= self.spot)
            self.assertTrue(1.0 <= rocket['ltp'] <= 60.0)
            self.assertTrue(rocket['gamma_leverage_score'] > 0)

    def test_select_asymmetric_rocket_put(self):
        rocket = self.engine.select_asymmetric_rocket(self.df_chain, self.spot, direction="BEARISH")
        self.assertIsNotNone(rocket)
        if rocket:
            self.assertEqual(rocket['type'], 'PE')
            self.assertTrue(rocket['strike'] <= self.spot)
            self.assertTrue(1.0 <= rocket['ltp'] <= 60.0)

    def test_evaluate_cascade_complete_payload(self):
        result = self.engine.evaluate_cascade(self.df_chain, self.spot)
        self.assertTrue(result['ok'])
        self.assertEqual(result['spot'], self.spot)
        self.assertIn('status', result)
        self.assertIn('favored_direction', result)
        self.assertTrue(0 <= result['criticality_score'] <= 100)
        self.assertIsInstance(result['domino_pathway'], list)
        self.assertIsInstance(result['action_summary'], str)

    def test_edge_case_empty_chain(self):
        empty_df = pd.DataFrame(columns=['strike', 'type', 'oi', 'price'])
        res = self.engine.evaluate_cascade(empty_df, 24500.0)
        self.assertFalse(res['ok'])
        self.assertEqual(res['status'], 'INSUFFICIENT_DATA')


class TestGammaCascadeAPIIntegration(unittest.TestCase):

    def setUp(self):
        self.client = DataServer.app.test_client()
        engine = DynamicGammaCascadeEngine(lot_size=65)
        df = pd.DataFrame([
            {'strike': 24500.0, 'type': 'CE', 'oi': 5000000.0, 'price': 55.0, 'iv': 0.14, 'dte': 0.005},
            {'strike': 24550.0, 'type': 'CE', 'oi': 7000000.0, 'price': 25.0, 'iv': 0.14, 'dte': 0.005},
            {'strike': 24500.0, 'type': 'PE', 'oi': 5000000.0, 'price': 50.0, 'iv': 0.14, 'dte': 0.005},
            {'strike': 24450.0, 'type': 'PE', 'oi': 6000000.0, 'price': 22.0, 'iv': 0.14, 'dte': 0.005}
        ])
        snapshot = engine.evaluate_cascade(df, 24500.0)
        with DataServer._gamma_cascade_lock:
            DataServer._gamma_cascade_snapshot = snapshot

    def test_api_gamma_cascade_endpoint(self):
        resp = self.client.get('/api/gamma-cascade')
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data.decode('utf-8'))
        self.assertIn('ok', data)
        self.assertTrue(data['ok'])


if __name__ == '__main__':
    unittest.main()
