"""
OptionBuyerEngine.py
====================
Translates directional bias (from MasterSignalEngine) into actionable option buying setups
with strict execution routing governed by the Microstructure Gatekeeper (ShiftEvaluator).

Key Capabilities:
  1. Microstructure Gatekeeper Verification (rejects Positive GEX pinning or flip buffer breaks).
  2. Regime-Driven Strike Selection:
     - "Short Gamma Expansion" (GEX < 0): 25Δ–35Δ OTM options to maximize Vomma convexity.
     - "Volatility Reset" (Vanna Flow): 50Δ–60Δ ATM/ITM options to capture Delta grind.
  3. Tenor Filter:
     - Enforces expiration window: 30 DTE <= Expiry <= 45 DTE to protect against intraday Charm decay.
  4. Precise Greek Dynamic Premium Targets and VWAP-based Stop Loss.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Any, cast
from OptionAnalytics import OptionAnalytics

logger = logging.getLogger(__name__)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or pd.isna(val):
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


class OptionBuyerEngine:
    def __init__(self, min_dte: float = 0.0, max_dte: float = 7.0):
        self.min_dte = min_dte
        self.max_dte = max_dte
        self.analytics = OptionAnalytics()

    def select_strike_and_contract(self,
                                   sub_chain: pd.DataFrame,
                                   spot: float,
                                   opt_type: str,
                                   regime: str,
                                   T: float = 3.0 / 365.0) -> Optional[pd.Series]:
        """
        Strike Selection Logic aligned with Volatility Convexity & Intraday Responsiveness:
          • Gamma Acceleration / Vacuum: Select 35Δ–45Δ near-ATM/slight OTM options (target ~0.40Δ)
          • Volatility Reset:           Select 50Δ–60Δ ATM/ITM options (target ~0.55Δ)
          • Standard fallback:          Select 50Δ ATM options
        """
        if sub_chain.empty:
            return None

        chain = sub_chain.copy()

        # Compute delta if missing or invalid
        if 'delta' not in chain.columns or bool(chain['delta'].isna().all()):
            deltas = []
            for _, row in chain.iterrows():
                k = _safe_float(row.get('strike'), spot)
                iv = _safe_float(row.get('iv'), 0.15)
                if iv > 2.0: iv = iv / 100.0
                if iv <= 0: iv = 0.15
                greeks = self.analytics.calculate_greeks(spot, k, T, 0.051274, iv, option_type=opt_type)
                deltas.append(abs(greeks['delta']))
            chain['delta'] = deltas
        else:
            chain['delta'] = cast(pd.Series, pd.to_numeric(chain['delta'], errors='coerce')).fillna(0.5).abs()

        # Determine target delta based on regime
        if regime in ("Short Gamma Expansion", "Local Gamma Vacuum", "Call Wall Gamma Squeeze", "Put Wall Gamma Cascade"):
            # 35Δ–45Δ near ATM to maximize explosive Gamma acceleration
            target_delta = 0.40
            candidates = chain[(chain['delta'] >= 0.25) & (chain['delta'] <= 0.55)]
            if candidates.empty:
                candidates = chain
        elif regime == "Volatility Reset":
            # 50Δ–60Δ ATM/ITM to capture Delta grind and avoid Vega crush
            target_delta = 0.55
            candidates = chain[(chain['delta'] >= 0.45) & (chain['delta'] <= 0.65)]
            if candidates.empty:
                candidates = chain
        else:
            # Default ATM delta
            target_delta = 0.50
            candidates = chain

        # Find row closest to target delta
        candidates = candidates.copy()
        candidates['delta_diff'] = (candidates['delta'] - target_delta).abs()
        best_row = candidates.loc[candidates['delta_diff'].idxmin()]
        return cast(pd.Series, best_row)

    def select_convexity_rocket_contract(self,
                                         sub_chain: pd.DataFrame,
                                         spot: float,
                                         opt_type: str,
                                         T: float = 3.0 / 365.0) -> Optional[pd.Series]:
        """
        Screens for cheap, highly convex Out-Of-The-Money (OTM) contracts in the ₹15 to ₹48 sweet spot.
        Ranks by Gamma-Volga Convexity Ratio: (Gamma * max(0.1, Volga)) / Price.
        """
        if sub_chain.empty or spot <= 0:
            return None

        chain = sub_chain.copy()
        # Price column resolution
        if 'price' not in chain.columns and 'ltp' in chain.columns:
            chain['price'] = chain['ltp']
        elif 'price' not in chain.columns and 'close' in chain.columns:
            chain['price'] = chain['close']

        price_series = pd.to_numeric(chain['price'], errors='coerce')
        chain['price'] = price_series.fillna(0.0) if isinstance(price_series, pd.Series) else 0.0

        # Filter OTM strikes strictly in the ₹12 to ₹48 convexity sweet spot
        if opt_type == 'CE':
            otm_candidates = chain[(chain['strike'] > spot) & (chain['price'] >= 12.0) & (chain['price'] <= 48.0)].copy()
        else:
            otm_candidates = chain[(chain['strike'] < spot) & (chain['price'] >= 12.0) & (chain['price'] <= 48.0)].copy()

        if otm_candidates.empty:
            # Fallback to broader range ₹8 to ₹60
            if opt_type == 'CE':
                otm_candidates = chain[(chain['strike'] > spot) & (chain['price'] >= 8.0) & (chain['price'] <= 60.0)].copy()
            else:
                otm_candidates = chain[(chain['strike'] < spot) & (chain['price'] >= 8.0) & (chain['price'] <= 60.0)].copy()

        if otm_candidates.empty:
            return None

        # Compute Greeks & Convexity Score: (Gamma * Volga) / Price
        scores = []
        for _, row in otm_candidates.iterrows():
            k = _safe_float(row.get('strike'), spot)
            p = max(0.5, _safe_float(row.get('price'), 25.0))
            iv = _safe_float(row.get('iv'), 0.15)
            if iv > 2.0: iv = iv / 100.0
            if iv <= 0: iv = 0.15
            g = self.analytics.calculate_greeks(spot, k, T, 0.051274, iv, option_type=opt_type)
            gamma_val = g.get('gamma', 0.001)
            volga_val = abs(g.get('vomma', g.get('volga', 1.0)))
            # Convexity formula: Gamma curvature multiplied by Volga acceleration per Rupee
            score = (gamma_val * max(0.1, volga_val)) / p
            scores.append(score)

        otm_candidates['convexity_score'] = scores
        best_rocket = otm_candidates.loc[otm_candidates['convexity_score'].idxmax()]
        return cast(pd.Series, best_rocket)

    def generate_trade_setup(self,
                             confluence_verdict: dict,
                             spot: float,
                             vwap: float,
                             df_chain: pd.DataFrame,
                             gex_acceleration: float = 0.0,
                             intraday_regime: str = "",
                             gate_result: Optional[Any] = None) -> Optional[Dict]:
        """
        Generates an Option Buying Trade Setup if the verdict is directional AND
        cleared by the Microstructure Gatekeeper.

        :param confluence_verdict: Verdict dict from MasterSignalEngine
        :param spot: Current underlying spot price
        :param vwap: Current intraday VWAP price
        :param df_chain: Option chain DataFrame
        :param gex_acceleration: Rate of change of GEX
        :param intraday_regime: Fallback regime string
        :param gate_result: GateResult instance or dict from ShiftEvaluator.evaluate_execution_gate
        :return: Actionable trade setup dictionary, or None if vetoed/invalid
        """
        if df_chain is None or df_chain.empty or spot <= 0:
            return None

        # ── 1. Gatekeeper Check ──────────────────────────────────────────────
        regime = "Short Gamma Expansion"
        if gate_result is not None:
            if hasattr(gate_result, 'allow_trade'):
                allow_trade = gate_result.allow_trade
                regime = getattr(gate_result, 'regime', regime)
                reason = getattr(gate_result, 'reason', '')
            elif isinstance(gate_result, dict):
                allow_trade = gate_result.get('allow_trade', True)
                regime = gate_result.get('regime', regime)
                reason = gate_result.get('reason', '')
            else:
                allow_trade = True
                reason = ''

            if not allow_trade:
                logger.info(f"🚫 OptionBuyerEngine: Trade VETOED by Gatekeeper. Regime: {regime} | Reason: {reason}")
                return None
        elif intraday_regime:
            regime = intraday_regime

        # ── 2. Directional Bias ──────────────────────────────────────────────
        verdict = confluence_verdict.get('verdict', 'NEUTRAL')
        dsp_trigger = confluence_verdict.get('dsp_signals', {}).get('trigger', 'NEUTRAL')

        if ('BULLISH' in verdict) or (dsp_trigger == 'LONG_CALL'):
            opt_type = 'CE'
        elif ('BEARISH' in verdict) or (dsp_trigger == 'LONG_PUT'):
            opt_type = 'PE'
        else:
            return None  # Neutral / No trade zone

        # ── 3. Tenor Filter (Current Weekly Expiry: 0 <= DTE <= 7) ───────────
        chain = df_chain.copy()
        chain['type'] = chain['type'].astype(str).str.upper()
        chain = chain[chain['type'].isin([opt_type, f"{opt_type}LL"])]
        if chain.empty:
            return None

        selected_dte = 2.0  # default weekly DTE
        if 'dte' in chain.columns:
            chain['dte'] = pd.to_numeric(chain['dte'], errors='coerce')
            valid_tenor = chain[(chain['dte'] >= self.min_dte) & (chain['dte'] <= self.max_dte)]
            if not valid_tenor.empty:
                # Pick the nearest active expiry inside the weekly window
                nearest_w_dte = valid_tenor['dte'].min()
                chain = valid_tenor[valid_tenor['dte'] == nearest_w_dte].copy()
                selected_dte = float(nearest_w_dte)
            else:
                # Fallback: Select nearest positive DTE available
                pos_dtes = chain[chain['dte'] >= 0]['dte']
                best_dte = pos_dtes.min() if not pos_dtes.empty else chain['dte'].abs().min()
                chain = chain[chain['dte'] == best_dte].copy()
                selected_dte = float(best_dte)
                logger.info(f"Tenor Filter: Nearest DTE {selected_dte:.1f} used.")

        T_val = max(selected_dte / 365.0, 1e-4)

        # ── 4. Strike Selection Logic ────────────────────────────────────────
        selected_row = self.select_strike_and_contract(
            sub_chain=cast(pd.DataFrame, chain),
            spot=spot,
            opt_type=opt_type,
            regime=regime,
            T=T_val
        )
        if selected_row is None:
            return None

        strike = _safe_float(selected_row['strike'], spot)
        ltp = _safe_float(selected_row.get('price'), _safe_float(selected_row.get('ltp'), 0.0))
        if ltp <= 0.5:
            return None

        # Resolve sensitivities
        delta = _safe_float(selected_row.get('delta'), 0.5)
        if abs(delta) < 0.05:
            delta = 0.5
        gamma = _safe_float(selected_row.get('gamma'), 0.0)
        iv_val = _safe_float(selected_row.get('iv'), 0.15)
        if iv_val > 2.0: iv_val = iv_val / 100.0
        if iv_val <= 0: iv_val = 0.15

        vomma = _safe_float(selected_row.get('vomma'), 0.0)
        charm = _safe_float(selected_row.get('charm'), 0.0)
        vanna = _safe_float(selected_row.get('vanna'), 0.0)

        if vomma == 0.0 or charm == 0.0 or vanna == 0.0:
            computed_greeks = self.analytics.calculate_greeks(spot, strike, T_val, 0.051274, iv_val, option_type=opt_type)
            vomma = computed_greeks['vomma']
            charm = computed_greeks['charm']
            vanna = computed_greeks['vanna']
            if gamma == 0.0:
                gamma = computed_greeks['gamma']

        # ── 5. Targets via Taylor Expansion ──────────────────────────────────
        spot_move_t1 = spot * 0.005  # 0.5% spot push
        spot_move_t2 = spot * 0.010  # 1.0% spot push

        dP_target1 = abs(delta) * spot_move_t1 + 0.5 * gamma * (spot_move_t1 ** 2)
        dP_target2 = abs(delta) * spot_move_t2 + 0.5 * gamma * (spot_move_t2 ** 2)

        premium_t1 = max(ltp * 1.30, ltp + dP_target1)
        premium_t2 = max(ltp * 1.65, ltp + dP_target2)

        # ── 6. Dynamic Stop-Loss via Greeks (VWAP Violation) ──────────────────
        if opt_type == 'CE':
            spot_dist_to_vwap = spot - vwap
            if spot_dist_to_vwap <= 0:
                spot_dist_to_vwap = spot * 0.0025  # 0.25% buffer
        else:
            spot_dist_to_vwap = vwap - spot
            if spot_dist_to_vwap <= 0:
                spot_dist_to_vwap = spot * 0.0025

        dP_sl = -abs(delta) * spot_dist_to_vwap + 0.5 * gamma * (spot_dist_to_vwap ** 2)
        premium_sl = max(ltp * 0.70, ltp + dP_sl)
        if premium_sl >= ltp:
            premium_sl = ltp * 0.80

        # ── 7. Timing ────────────────────────────────────────────────────────
        timing = "1-2 Hours (Building Momentum)"
        if regime in ("Short Gamma Expansion", "Local Gamma Vacuum", "Call Wall Gamma Squeeze", "Put Wall Gamma Cascade") or abs(gex_acceleration) > 5e9:
            timing = "IMMINENT (0-30 Mins: Fast Gamma Acceleration)"
        elif regime == "Volatility Reset":
            timing = "1-3 Hours (Delta Grind)"

        # ── 8. OTM Convexity Rocket Selection ────────────────────────────────
        rocket_row = self.select_convexity_rocket_contract(
            sub_chain=cast(pd.DataFrame, chain),
            spot=spot,
            opt_type=opt_type,
            T=T_val
        )
        otm_rocket = None
        if rocket_row is not None:
            r_stk = _safe_float(rocket_row['strike'], spot)
            r_ltp = _safe_float(rocket_row.get('price'), _safe_float(rocket_row.get('ltp'), 25.0))
            if r_ltp > 1.0:
                otm_rocket = {
                    'strategy_id': 'CONVEXITY_MAXIMIZER',
                    'strategy_name': 'Convexity Maximizer',
                    'strike': r_stk,
                    'type': opt_type,
                    'current_price': round(r_ltp, 1),
                    'entry_limit': round(r_ltp, 1),
                    'target_1': round(r_ltp * 1.50, 1),
                    'target_2': round(r_ltp * 2.30, 1),
                    'stop_loss': round(max(0.5, r_ltp * 0.70), 1),
                    'action': f"BUY {r_stk:.0f} {opt_type} (ROCKET)",
                    'convexity_score': round(float(rocket_row.get('convexity_score', 0.0)), 6)
                }

        # ── 9. Trigger Context Synthesis ────────────────────────────────────
        dsp_sig = confluence_verdict.get('dsp_signals', {}) if confluence_verdict else {}
        cog_val = _safe_float(dsp_sig.get('current_cog', 0.0), 0.0)
        cog_sig = _safe_float(dsp_sig.get('current_cog_signal', 0.0), 0.0)
        cog_cross = (cog_val > cog_sig) if opt_type == 'CE' else (cog_val < cog_sig)
        
        gate_reason_str = ''
        if gate_result is not None:
            if hasattr(gate_result, 'reason'):
                gate_reason_str = str(getattr(gate_result, 'reason', ''))
            elif isinstance(gate_result, dict):
                gate_reason_str = str(gate_result.get('reason', ''))

        trigger_context = {
            'strategy_id': 'INTRADAY_MOMENTUM_DSP',
            'strategy_name': 'Intraday Momentum DSP',
            'verdict': verdict,
            'verdict_score': _safe_float(confluence_verdict.get('score', 0.0), 0.0) if confluence_verdict else 0.0,
            'confidence': _safe_float(confluence_verdict.get('confidence', 0.0), 0.0) if confluence_verdict else 0.0,
            'dsp_trigger': dsp_trigger,
            'dsp_slope': _safe_float(dsp_sig.get('ss_slope', 0.0), 0.0),
            'current_cog': cog_val,
            'current_cog_signal': cog_sig,
            'cog_cross': cog_cross,
            'gate_regime': regime,
            'gate_reason': gate_reason_str,
            'entry_spot': spot,
            'vwap': round(vwap, 1)
        }

        return {
            'strategy_id': 'INTRADAY_MOMENTUM_DSP',
            'strategy_name': 'Intraday Momentum DSP',
            'companion_strategy_id': 'CONVEXITY_MAXIMIZER',
            'companion_strategy_name': 'Convexity Maximizer',
            'action': f"BUY {strike:.0f} {opt_type}",
            'verdict_base': verdict,
            'regime': regime,
            'strike': strike,
            'option_type': opt_type,
            'dte': selected_dte,
            'entry_limit': round(ltp, 1),
            't1_premium': round(premium_t1, 1),
            't2_premium': round(premium_t2, 1),
            'sl_premium': round(premium_sl, 1),
            'vwap_hard_level': round(vwap, 0),
            'timing': timing,
            'delta_exposure': round(abs(delta), 3),
            'gamma_exposure': round(gamma, 5),
            'vomma_exposure': round(vomma, 4),
            'charm_exposure': round(charm, 5),
            'vanna_exposure': round(vanna, 4),
            'otm_rocket': otm_rocket,
            'trigger_context': trigger_context,
            'trade_allowed': True
        }

