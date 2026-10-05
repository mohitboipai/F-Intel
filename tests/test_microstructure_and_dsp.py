import unittest
import numpy as np
import pandas as pd

from GEXEngine import GEXEngine
from ShiftEvaluator import evaluate_execution_gate, GateResult
from MasterSignalEngine import MasterSignalEngine, super_smoother_filter, MESA_dominant_cycle, center_of_gravity_oscillator, evaluate_dsp_signals
from OptionBuyerEngine import OptionBuyerEngine
from trade_manager import TradeManager, ActiveTrade, ExecutionBridge


class TestMicrostructureAndDSP(unittest.TestCase):

    def setUp(self):
        self.spot = 24500.0
        self.buyer_engine = OptionBuyerEngine(min_dte=30.0, max_dte=45.0)
        self.trade_manager = TradeManager(min_dte=30.0, max_dte=45.0)

    # ── 1. Phase Delay Test (SuperSmoother vs 20-period SMA) ─────────────────
    def test_supersmoother_zero_phase_lag_relative_to_sma(self):
        """
        Verify SuperSmoother filter output exhibits virtually zero phase lag
        compared to the significant ~9.5 bar lag inherent in a 20-period SMA.
        """
        # Synthesize a cyclical price wave with a sharp crest / reversal
        # Period = 40 bars
        t = np.linspace(0, 4 * np.pi, 120)
        pure_wave = 24000.0 + 300.0 * np.sin(t)
        
        # Calculate 20-period SMA
        series = pd.Series(pure_wave)
        sma20 = np.asarray(series.rolling(window=20).mean())

        # Calculate Ehlers SuperSmoother filter with cutoff period = 8
        ss = super_smoother_filter(pure_wave, period=8)

        # Detect the first peak location in pure wave, SS, and SMA20
        # True peak occurs at t = pi/2 -> index 15
        true_peak_idx = int(np.argmax(pure_wave[:40]))
        ss_peak_idx = int(np.argmax(ss[:40]))
        # Search for SMA peak after warmup
        sma_peak_idx = int(np.argmax(sma20[19:50])) + 19

        ss_lag = abs(ss_peak_idx - true_peak_idx)
        sma_lag = abs(sma_peak_idx - true_peak_idx)

        # SuperSmoother tracks the cycle turn with near-zero phase lag (<= 1-2 bars),
        # whereas SMA20 suffers severe lag (~9 bars). SuperSmoother leads SMA20 by >= 6 bars.
        self.assertLessEqual(ss_lag, 2, f"SuperSmoother lag {ss_lag} should be <= 2 bars")
        self.assertGreaterEqual(sma_lag, 8, f"SMA20 lag {sma_lag} should be >= 8 bars")
        self.assertGreaterEqual(sma_lag - ss_lag, 6, "SuperSmoother must lead SMA20 by at least 6 bars")

    # ── 2. Memory & Stability Test (NaN handling in IIR buffers) ─────────────
    def test_supersmoother_nan_stability_during_price_gaps(self):
        """
        Check that infinite impulse response (IIR) buffers in SuperSmoother
        do not accumulate NaN values during price gaps or corrupted data feeds.
        """
        prices = np.full(100, 24500.0)
        # Introduce multiple NaN and Inf gaps (missing ticks / circuit limits)
        prices[10:15] = np.nan
        prices[30] = np.nan
        prices[50:55] = np.inf
        prices[70:73] = np.nan

        filt = super_smoother_filter(prices, period=10)

        # Filter output must have zero NaNs and zero Infs
        self.assertEqual(len(filt), 100)
        self.assertFalse(np.isnan(filt).any(), "SuperSmoother IIR filter accumulated NaN values!")
        self.assertFalse(np.isinf(filt).any(), "SuperSmoother IIR filter accumulated Inf values!")

    # ── 3. Execution Gatekeeper Verification ─────────────────────────────────
    def test_execution_gatekeeper_rules(self):
        """
        Verify all 4 conditions of the Microstructure Execution Gatekeeper:
          a. Net_GEX > 0 -> VETO (Positive GEX Pinning)
          b. Net_GEX < 0 -> ALLOW (Short Gamma Expansion)
          c. abs(spot - S_flip) / spot < 0.003 -> DISABLE (Buffer Zone)
          d. IV_trend < 0 AND Net_Vanna > 0 -> ALLOW (Volatility Reset)
        """
        spot = 24500.0

        # a. Positive GEX Pinning
        gex_pos = {'net_gex': 150000.0, 's_flip': 24000.0, 'iv_trend': 0.0, 'net_vanna': 0.0}
        res_a = evaluate_execution_gate(spot, gex_pos)
        self.assertFalse(res_a.allow_trade)
        self.assertEqual(res_a.regime, "Positive GEX Pinning")

        # b. Short Gamma Expansion
        gex_neg = {'net_gex': -250000.0, 's_flip': 24800.0, 'iv_trend': 0.0, 'net_vanna': 0.0}
        res_b = evaluate_execution_gate(spot, gex_neg)
        self.assertTrue(res_b.allow_trade)
        self.assertEqual(res_b.regime, "Short Gamma Expansion")

        # c. Zero-Gamma Flip Buffer Zone (spot within 0.3% of S_flip)
        # 24500 vs 24520 is 20 / 24500 = 0.081% (< 0.3%)
        gex_buf = {'net_gex': -250000.0, 's_flip': 24520.0, 'iv_trend': 0.0, 'net_vanna': 0.0}
        res_c = evaluate_execution_gate(spot, gex_buf)
        self.assertFalse(res_c.allow_trade)
        self.assertEqual(res_c.regime, "Buffer Zone")

        # d. Volatility Reset (Falling IV + Positive Net Vanna)
        # Even with positive Net GEX, volatility reset allows long delta grind setup
        gex_vr = {'net_gex': 100000.0, 's_flip': 24000.0, 'iv_trend': -0.05, 'net_vanna': 12000.0}
        res_d = evaluate_execution_gate(spot, gex_vr)
        self.assertTrue(res_d.allow_trade)
        self.assertEqual(res_d.regime, "Volatility Reset")

    # ── 4. GEX Surface Aggregation & S_flip ──────────────────────────────────
    def test_gex_surface_aggregation_and_flip(self):
        """
        Verify Net_GEX, Net_Vanna, Net_Charm aggregation and S_flip calculation in GEXEngine.
        """
        chain = pd.DataFrame({
            'strike': [24300, 24400, 24500, 24600, 24700, 24300, 24400, 24500, 24600, 24700],
            'type':   ['CE', 'CE', 'CE', 'CE', 'CE', 'PE', 'PE', 'PE', 'PE', 'PE'],
            'oi':     [1000, 2500, 5000, 3000, 1500, 3000, 4000, 2000, 1000, 500],
            'iv':     [0.14]*10
        })

        res = GEXEngine.compute_gex(chain, spot=24500.0, T=30.0/365.0)

        self.assertIn('net_gex', res)
        self.assertIn('net_vanna', res)
        self.assertIn('net_charm', res)
        self.assertIn('s_flip', res)
        self.assertIn('profile', res)
        self.assertIn('vanna_profile', res)
        self.assertIn('charm_profile', res)

        # Check that profiles are populated for all 5 strikes
        self.assertEqual(len(res['profile']), 5)
        self.assertEqual(len(res['vanna_profile']), 5)
        self.assertEqual(len(res['charm_profile']), 5)
        self.assertGreater(res['s_flip'], 24000.0)
        self.assertLess(res['s_flip'], 25000.0)

    # ── 5. Option Buyer Routing (Strike, Delta & Tenor) ──────────────────────
    def test_option_buyer_engine_routing(self):
        """
        Verify strike selection and tenor filtering:
          • Short Gamma Expansion -> 25Δ–35Δ OTM options
          • Volatility Reset -> 50Δ–60Δ ATM/ITM options
          • Gatekeeper Veto -> Returns None
          • Tenor filtering -> Selects 30-45 DTE
        """
        # Option chain with multiple strikes and deltas across two expiries (15 DTE and 35 DTE)
        chain = pd.DataFrame({
            'strike': [24300, 24400, 24500, 24600, 24700,
                       24300, 24400, 24500, 24600, 24700],
            'type':   ['CE'] * 10,
            'price':  [260, 190, 120, 65, 30,
                       310, 240, 175, 110, 60],
            'delta':  [0.72, 0.58, 0.50, 0.32, 0.18,
                       0.70, 0.57, 0.50, 0.31, 0.19],
            'gamma':  [0.0003] * 10,
            'dte':    [15.0]*5 + [35.0]*5  # 15 DTE vs 35 DTE
        })

        # Test A: Gatekeeper Veto
        gate_veto = GateResult(allow_trade=False, regime="Positive GEX Pinning", reason="Pinning Chop")
        setup_vetoed = self.buyer_engine.generate_trade_setup(
            confluence_verdict={'verdict': 'BULLISH'},
            spot=24500.0,
            vwap=24490.0,
            df_chain=chain,
            gate_result=gate_veto
        )
        self.assertIsNone(setup_vetoed, "Gated setup must return None")

        # Test B: Short Gamma Expansion -> 25Δ–35Δ OTM option (should pick 24600 CE with ~0.31Δ on 35 DTE)
        gate_sg = GateResult(allow_trade=True, regime="Short Gamma Expansion", reason="Convexity Expansion")
        setup_sg = self.buyer_engine.generate_trade_setup(
            confluence_verdict={'verdict': 'BULLISH'},
            spot=24500.0,
            vwap=24490.0,
            df_chain=chain,
            gate_result=gate_sg
        )
        self.assertIsNotNone(setup_sg)
        assert setup_sg is not None
        self.assertEqual(setup_sg['regime'], "Short Gamma Expansion")
        self.assertEqual(setup_sg['strike'], 24600.0)
        self.assertTrue(0.25 <= setup_sg['delta_exposure'] <= 0.35, f"Delta {setup_sg['delta_exposure']} not in 25Δ-35Δ window")
        self.assertEqual(setup_sg['dte'], 35.0, "Tenor filter must select 35 DTE contract")

        # Test C: Volatility Reset -> 50Δ–60Δ ATM/ITM option (should pick 24400 CE with ~0.57Δ on 35 DTE)
        gate_vr = GateResult(allow_trade=True, regime="Volatility Reset", reason="Delta Grind")
        setup_vr = self.buyer_engine.generate_trade_setup(
            confluence_verdict={'verdict': 'BULLISH'},
            spot=24500.0,
            vwap=24490.0,
            df_chain=chain,
            gate_result=gate_vr
        )
        self.assertIsNotNone(setup_vr)
        assert setup_vr is not None
        self.assertEqual(setup_vr['regime'], "Volatility Reset")
        self.assertEqual(setup_vr['strike'], 24400.0)
        self.assertTrue(0.50 <= setup_vr['delta_exposure'] <= 0.60, f"Delta {setup_vr['delta_exposure']} not in 50Δ-60Δ window")
        self.assertEqual(setup_vr['dte'], 35.0)

    # ── 6. TradeManager Gatekeeper Enforcement ──────────────────────────────
    def test_trade_manager_enforcement(self):
        """
        Verify TradeManager prevents registration of gated trades.
        """
        trade_setup = {
            'action': 'BUY 24600 CE',
            'entry_limit': 110.0,
            'sl_premium': 85.0,
            't1_premium': 150.0,
            'dte': 35.0,
            'regime': 'Short Gamma Expansion',
            'delta_exposure': 0.31
        }

        # Vetoed trade
        veto_gate = GateResult(allow_trade=False, reason="Positive GEX Pinning")
        trade_fail = self.trade_manager.register_trade(trade_setup, lots=2, gate_result=veto_gate)
        self.assertIsNone(trade_fail, "TradeManager must reject gated trade")

        # Allowed trade
        ok_gate = GateResult(allow_trade=True, regime="Short Gamma Expansion")
        trade_ok = self.trade_manager.register_trade(trade_setup, lots=2, gate_result=ok_gate)
        self.assertIsNotNone(trade_ok)
        assert trade_ok is not None
        self.assertEqual(trade_ok.entry_price, 110.0)
        self.assertEqual(trade_ok.regime, 'Short Gamma Expansion')

    # ── 7. ExecutionBridge Bracket Dispatch & GEX Wall Pegging ─────────────
    def test_execution_bridge_bracket_dispatch(self):
        bridge = ExecutionBridge(self.trade_manager)
        trade_setup = {
            'action': 'BUY 24600 CE',
            'strike': 24600.0,
            'option_type': 'CE',
            'entry_limit': 120.0,
            'sl_premium': 90.0,
            't1_premium': 160.0,
            'dte': 35.0,
            'regime': 'Short Gamma Expansion',
            'delta_exposure': 0.32,
            'gamma_exposure': 0.0003,
            'spot': 24500.0
        }

        # 1. Gatekeeper Veto
        veto_gate = GateResult(allow_trade=False, regime="Positive GEX Pinning", reason="Pinning Chop")
        veto_res = bridge.submit_bracket(trade_setup, lots=2, gate_result=veto_gate)
        self.assertFalse(veto_res['ok'])
        self.assertEqual(veto_res['status'], 'VETOED')
        self.assertEqual(veto_res['regime'], 'Positive GEX Pinning')

        # 2. Dynamic GEX Wall Stop-Loss Pegging (Put Wall 1 at 24350, 150 pts below spot)
        ok_gate = GateResult(allow_trade=True, regime="Short Gamma Expansion", reason="Convexity Expansion")
        exec_res = bridge.submit_bracket(
            trade_setup,
            lots=2,
            gate_result=ok_gate,
            structural_gex_wall=24350.0,
            paper_mode=True
        )
        self.assertTrue(exec_res['ok'])
        self.assertEqual(exec_res['status'], 'PAPER_PLACED')
        bo = exec_res['bracket_order']
        self.assertEqual(bo['lots'], 2)
        self.assertEqual(bo['quantity'], 2 * self.trade_manager.lot_size)
        self.assertEqual(bo['structural_gex_wall'], 24350.0)
        # Pegged SL is dynamically calculated and lower than entry price
        self.assertLess(bo['stop_loss'], 120.0)
        self.assertGreater(bo['stop_loss'], 60.0)

    # ── 8. Active Trade Scaling Out & Trailing Stop to Breakeven ───────────
    def test_active_trade_lifecycle_scale_out(self):
        trade_setup = {
            'action': 'BUY 24600 CE',
            'symbol': 'NIFTY24600CE',
            'entry_limit': 100.0,
            'sl_premium': 80.0,
            't1_premium': 130.0,
            'dte': 35.0,
            'regime': 'Short Gamma Expansion',
            'delta_exposure': 0.30
        }
        ok_gate = GateResult(allow_trade=True, regime="Short Gamma Expansion")
        trade = self.trade_manager.register_trade(trade_setup, lots=2, gate_result=ok_gate)
        self.assertIsNotNone(trade)
        assert trade is not None
        self.assertEqual(trade.stop_loss, 80.0)
        self.assertFalse(trade.scaled_out)

        # 1. Price moves up toward target: 115.0 -> HOLD
        self.assertEqual(trade.update_ltp(115.0), 'HOLD')
        self.assertEqual(trade.peak_price, 115.0)
        self.assertFalse(trade.scaled_out)

        # 2. Price hits TP1: 132.0 -> TAKE_PROFIT_1 and moves stop to breakeven (100.0)
        self.assertEqual(trade.update_ltp(132.0), 'TAKE_PROFIT_1')
        self.assertTrue(trade.scaled_out)
        self.assertEqual(trade.stop_loss, 100.0, "Stop loss must move to breakeven after TP1")

        # 3. Price drops back to 98.0 -> STOPPED_OUT (at breakeven)
        self.assertEqual(trade.update_ltp(98.0), 'STOPPED_OUT')
        self.assertFalse(trade.is_active)


if __name__ == '__main__':
    unittest.main()
