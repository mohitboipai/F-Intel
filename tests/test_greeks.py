import unittest
import numpy as np
from calculations.GreeksEngine import GreeksEngine

class TestGreeksEngine(unittest.TestCase):
    
    def setUp(self):
        self.engine = GreeksEngine(risk_free_rate=0.07, days_in_year=365.0)

    def test_first_order_greeks(self):
        S = 24500.0
        K = np.array([24500.0, 25000.0]) # ATM, OTM Call
        T_days = np.array([30.0, 30.0])
        iv = np.array([0.15, 0.15])
        option_types = np.array(['CE', 'CE'])
        
        df = self.engine.calculate_all_greeks(S, K, T_days, iv, option_types)
        
        # ATM Delta should be near 0.5 (higher due to forward premium from r=0.07)
        self.assertTrue(0.50 < df.iloc[0]['delta'] < 0.60)
        
        # OTM Delta should be lower than ATM
        self.assertTrue(df.iloc[1]['delta'] < df.iloc[0]['delta'])
        
        # Theta should be negative for buyers
        self.assertTrue(df.iloc[0]['theta'] < 0)
        self.assertTrue(df.iloc[1]['theta'] < 0)
        
        # Vega should be positive
        self.assertTrue(df.iloc[0]['vega'] > 0)
        
    def test_second_order_greeks(self):
        S = 24500.0
        K = np.array([24500.0])
        T_days = np.array([30.0])
        iv = np.array([0.15])
        option_types = np.array(['CE'])
        
        df = self.engine.calculate_all_greeks(S, K, T_days, iv, option_types)
        
        # Gamma should be positive
        self.assertTrue(df.iloc[0]['gamma'] > 0)
        
        # Charm is delta decay. Call Delta decays toward 0 (OTM) or 1 (ITM).
        # Since ATM call is slightly ITM if forward price > K, but let's just check it's populated.
        self.assertTrue(not np.isnan(df.iloc[0]['charm']))
        self.assertTrue(not np.isnan(df.iloc[0]['vanna']))
        self.assertTrue(not np.isnan(df.iloc[0]['vomma']))
        
    def test_put_call_parity_greeks(self):
        S = 24500.0
        K = np.array([24500.0])
        T_days = np.array([30.0])
        iv = np.array([0.15])
        
        ce_df = self.engine.calculate_all_greeks(S, K, T_days, iv, np.array(['CE']))
        pe_df = self.engine.calculate_all_greeks(S, K, T_days, iv, np.array(['PE']))
        
        # Gamma and Vega are identical for calls and puts
        self.assertAlmostEqual(ce_df.iloc[0]['gamma'], pe_df.iloc[0]['gamma'], places=6)
        self.assertAlmostEqual(ce_df.iloc[0]['vega'], pe_df.iloc[0]['vega'], places=6)
        
        # Merton (1973) Put-Call Parity for Delta: Delta_CE - Delta_PE = e^{-qT}
        T = 30.0 / 365.0
        expected_delta_diff = np.exp(-self.engine.q * T)
        self.assertAlmostEqual(ce_df.iloc[0]['delta'] - pe_df.iloc[0]['delta'], expected_delta_diff, places=6)

        # When q=0, standard BSM parity: Delta_CE - Delta_PE = 1.0
        zero_q_engine = GreeksEngine(risk_free_rate=0.07, dividend_yield=0.0, days_in_year=365.0)
        ce_0 = zero_q_engine.calculate_all_greeks(S, K, T_days, iv, np.array(['CE']))
        pe_0 = zero_q_engine.calculate_all_greeks(S, K, T_days, iv, np.array(['PE']))
        self.assertAlmostEqual(ce_0.iloc[0]['delta'] - pe_0.iloc[0]['delta'], 1.0, places=6)

    def test_analytical_vanna_charm_vomma(self):
        """
        Verify OptionAnalytics Vanna, Charm, and Vomma against pure analytical Black-Scholes benchmarks.
        """
        from OptionAnalytics import OptionAnalytics
        from scipy.stats import norm
        
        S = 24500.0
        K = 24600.0
        T = 30.0 / 365.0
        r = 0.051274
        q = 0.0122
        sigma = 0.15
        
        # Analytical formulation
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        eq_T = np.exp(-q * T)
        phi_d1 = norm.pdf(d1)
        
        expected_vanna = -eq_T * phi_d1 * (d2 / sigma)
        
        denom_charm = 2.0 * T * sigma * sqrt_T
        charm_term2 = eq_T * phi_d1 * (2.0 * (r - q) * T - d2 * sigma * sqrt_T) / denom_charm
        expected_charm_ce = (q * eq_T * norm.cdf(d1) - charm_term2) / 365.0
        expected_charm_pe = (-q * eq_T * norm.cdf(-d1) - charm_term2) / 365.0
        
        expected_vomma = S * eq_T * phi_d1 * sqrt_T * (d1 * d2 / sigma)
        
        calc_vanna = OptionAnalytics.calculate_vanna(S, K, T, r, q, sigma)
        calc_charm_ce = OptionAnalytics.calculate_charm(S, K, T, r, q, sigma, option_type='CE')
        calc_charm_pe = OptionAnalytics.calculate_charm(S, K, T, r, q, sigma, option_type='PE')
        calc_vomma = OptionAnalytics.calculate_vomma(S, K, T, r, q, sigma)
        
        self.assertAlmostEqual(calc_vanna, expected_vanna, places=6)
        self.assertAlmostEqual(calc_charm_ce, expected_charm_ce, places=7)
        self.assertAlmostEqual(calc_charm_pe, expected_charm_pe, places=7)
        self.assertAlmostEqual(calc_vomma, expected_vomma, places=4)

    def test_greeks_edge_cases(self):
        """
        Verify mathematical safety under extreme edge cases (T <= 1e-5, sigma <= 1e-4, zero price).
        """
        from OptionAnalytics import OptionAnalytics
        
        # Zero/negative T
        self.assertEqual(OptionAnalytics.calculate_vanna(24500, 24500, 0.0, 0.05, 0.01, 0.15), 0.0)
        self.assertEqual(OptionAnalytics.calculate_charm(24500, 24500, 1e-6, 0.05, 0.01, 0.15), 0.0)
        self.assertEqual(OptionAnalytics.calculate_vomma(24500, 24500, -0.01, 0.05, 0.01, 0.15), 0.0)
        
        # Zero/negative sigma
        self.assertEqual(OptionAnalytics.calculate_vanna(24500, 24500, 0.1, 0.05, 0.01, 0.0), 0.0)
        self.assertEqual(OptionAnalytics.calculate_charm(24500, 24500, 0.1, 0.05, 0.01, 1e-5), 0.0)
        self.assertEqual(OptionAnalytics.calculate_vomma(24500, 24500, 0.1, 0.05, 0.01, -0.1), 0.0)


if __name__ == '__main__':
    unittest.main()

