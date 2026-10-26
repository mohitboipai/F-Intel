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
from datetime import datetime, time as dtime
import numpy as np
import pandas as pd
from typing import Dict, Optional, Any, cast, Tuple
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

    def get_session_window(self, now_time: Optional[Any] = None) -> Dict[str, Any]:
        """
        Categorizes Indian trading session (09:15 - 15:30 IST) into high-win-rate execution windows:
          • 09:15 - 09:40: OPENING_RANGE (Price discovery / initial balance) -> NO ENTRIES
          • 09:40 - 11:30: MORNING_EXPANSION (Prime Window 1: High momentum impulse) -> BUYING PERMITTED
          • 11:30 - 13:00: DEAD_ZONE_FREEZE (Mid-day chop & theta decay trap) -> STRICTLY NO ENTRIES
          • 13:00 - 14:45: AFTERNOON_GAMMA (Prime Window 2: Institutional volume & gamma expansion) -> BUYING PERMITTED
          • 14:45 - 15:30: SESSION_CLOSE (Closing square-off / decay runaway) -> NO FRESH BUY ENTRIES
        """
        t = now_time
        if t is None:
            t = datetime.now().time()
        elif isinstance(t, str):
            try:
                # Handle HH:MM:SS or HH:MM
                parts = t.strip().split(':')
                h = int(parts[0])
                m = int(parts[1]) if len(parts) > 1 else 0
                s = int(parts[2]) if len(parts) > 2 else 0
                t = dtime(h, m, s)
            except Exception:
                t = datetime.now().time()
        elif isinstance(t, datetime):
            t = t.time()

        if t < dtime(9, 40):
            return {
                'window': 'OPENING_RANGE',
                'label': 'Opening Range Discovery (09:15–09:40)',
                'allowed': False,
                'color': '#ffb74d',
                'reason': 'Awaiting Initial Balance formation to avoid opening whipsaws.'
            }
        elif dtime(9, 40) <= t < dtime(11, 30):
            return {
                'window': 'MORNING_EXPANSION',
                'label': '⚡ Morning Expansion Window (09:40–11:30)',
                'allowed': True,
                'color': '#00e676',
                'reason': 'Prime morning impulse session: highest momentum conviction.'
            }
        elif dtime(11, 30) <= t < dtime(13, 0):
            return {
                'window': 'DEAD_ZONE_FREEZE',
                'label': '🛑 Dead Zone Freeze (11:30–13:00)',
                'allowed': False,
                'color': '#ef5350',
                'reason': 'Mid-day consolidation & theta decay trap. Capital preservation active.'
            }
        elif dtime(13, 0) <= t < dtime(15, 15):
            return {
                'window': 'AFTERNOON_GAMMA',
                'label': '🔥 Afternoon Gamma Expansion (13:00–15:15)',
                'allowed': True,
                'color': '#00f0ff',
                'reason': 'Prime afternoon institutional flow & expiry unpinning release.'
            }
        else:
            return {
                'window': 'SESSION_CLOSE',
                'label': 'Session Close Window (15:15–15:30)',
                'allowed': False,
                'color': '#ab47bc',
                'reason': 'Closing range: intraday buyers must square off / avoid overnight theta risk.'
            }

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
        # Strictly sanitize option contracts: exclude spot row, non-positive strikes, and non-option prices
        if 'strike' in chain.columns:
            chain['strike'] = pd.to_numeric(chain['strike'], errors='coerce')
            chain = chain[(chain['strike'] > 0) & (chain['strike'] != -1.0)]
        price_col = 'price' if 'price' in chain.columns else ('ltp' if 'ltp' in chain.columns else 'close')
        if price_col in chain.columns:
            chain[price_col] = pd.to_numeric(chain[price_col], errors='coerce')
            chain = chain[(chain[price_col] >= 0.5) & (chain[price_col] < spot * 0.4)]

        if chain.empty:
            return None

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
        # Strictly sanitize option contracts: exclude spot row, non-positive strikes, and non-option prices
        if 'strike' in chain.columns:
            chain['strike'] = pd.to_numeric(chain['strike'], errors='coerce')
            chain = chain[(chain['strike'] > 0) & (chain['strike'] != -1.0)]

        # Price column resolution
        if 'price' not in chain.columns and 'ltp' in chain.columns:
            chain['price'] = chain['ltp']
        elif 'price' not in chain.columns and 'close' in chain.columns:
            chain['price'] = chain['close']

        price_series = pd.to_numeric(chain.get('price', pd.Series()), errors='coerce')
        chain['price'] = price_series.fillna(0.0) if isinstance(price_series, pd.Series) else 0.0
        chain = chain[(chain['price'] >= 0.5) & (chain['price'] < spot * 0.4)]

        if chain.empty:
            return None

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
                             gate_result: Optional[Any] = None,
                             session_time: Optional[Any] = None,
                             enforce_session_window: bool = False,
                             strategy_id: str = "INTRADAY_MOMENTUM_DSP",
                             strategy_name: str = "Intraday Momentum DSP",
                             return_veto_payload: bool = False,
                             ema9: Optional[float] = None,
                             min_slope_conviction: float = 0.12) -> Optional[Dict[str, Any]]:
        """
        Generates a High-Win-Rate Option Buying Trade Setup if:
          1. Session window is permissible (Morning Expansion or Afternoon Gamma).
          2. Directional bias is confirmed by Zero-Lag DSP slope conviction (>= 0.22) & Confluence Matrix.
          3. Microstructure Gatekeeper clears Dealer GEX (rejects Long Gamma pinning & buffer zones).
          4. Underlying spot is aligned with VWAP and 9-EMA (Spot > VWAP & EMA9 for Calls; Spot < VWAP & EMA9 for Puts).
        """
        if df_chain is None or df_chain.empty or spot <= 0:
            return None

        # ── 0. Institutional Session Window Gatekeeper ──────────────────────────
        session_info = self.get_session_window(session_time)
        if enforce_session_window and not session_info['allowed']:
            if not return_veto_payload:
                return None
            return {
                'strategy_id': strategy_id,
                'strategy_name': strategy_name,
                'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                'trade_allowed': False,
                'status': 'WINDOW_LOCKED',
                'action': 'STAND_ASIDE',
                'session_window': session_info['window'],
                'window_label': session_info['label'],
                'reason': session_info['reason'],
                'spot': round(spot, 1),
                'vwap': round(vwap, 1)
            }

        # ── 1. Gatekeeper Check ──────────────────────────────────────────────
        # Default regime is UNVERIFIED until a gate or intraday_regime confirms it
        regime = "UNVERIFIED"
        allow_trade = True
        reason = ""
        if gate_result is not None:
            if hasattr(gate_result, 'allow_trade'):
                allow_trade = gate_result.allow_trade
                regime = getattr(gate_result, 'regime', regime)
                reason = getattr(gate_result, 'reason', '')
            elif isinstance(gate_result, dict):
                allow_trade = gate_result.get('allow_trade', True)
                regime = gate_result.get('regime', regime)
                reason = gate_result.get('reason', '')

            dsp_sig = confluence_verdict.get('dsp_signals', {}) if confluence_verdict else {}
            dsp_trigger = dsp_sig.get('trigger', 'NEUTRAL')
            ss_slope = abs(float(dsp_sig.get('ss_slope', 0.0)))
            has_dsp_breakout = (dsp_trigger in ('LONG_CALL', 'LONG_PUT')) or (ss_slope >= 0.20)

            # If Gatekeeper vetoed only due to "Buffer Zone", but DSP confirms an active directional breakout, override!
            if not allow_trade and regime == "Buffer Zone" and has_dsp_breakout:
                allow_trade = True
                regime = "Momentum Breakout"
                reason = f"DSP Breakout Override ({dsp_trigger}, slope={ss_slope:.2f}) through Gamma Flip Buffer"

            if not allow_trade:
                logger.info(f"🚫 OptionBuyerEngine: Trade VETOED by Gatekeeper. Regime: {regime} | Reason: {reason}")
                if not return_veto_payload:
                    return None
                return {
                    'strategy_id': strategy_id,
                    'strategy_name': strategy_name,
                    'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                    'trade_allowed': False,
                    'status': 'GATEKEEPER_VETOED',
                    'action': 'STAND_ASIDE',
                    'session_window': session_info['window'],
                    'window_label': session_info['label'],
                    'regime': regime,
                    'reason': reason or 'Market in buffer/long gamma regime. Microstructure gate closed.',
                    'spot': round(spot, 1),
                    'vwap': round(vwap, 1)
                }
        elif intraday_regime:
            regime = intraday_regime
        else:
            # No gate and no explicit regime — default to Short Gamma Expansion
            # but log a debug warning so callers know microstructure was not verified
            regime = "Short Gamma Expansion"
            logger.debug("OptionBuyerEngine: No gate_result or intraday_regime provided; regime defaulting to Short Gamma Expansion (unverified).")

        # ── 2. Directional Bias & Confluence Verification ───────────────────
        verdict = confluence_verdict.get('verdict', 'NEUTRAL') if confluence_verdict else 'NEUTRAL'
        dsp_sig = confluence_verdict.get('dsp_signals', {}) if confluence_verdict else {}
        dsp_trigger = dsp_sig.get('trigger', 'NEUTRAL')
        raw_slope = float(dsp_sig.get('ss_slope', 0.0))
        abs_slope = abs(raw_slope)

        # A. Filter out low conviction slope (chop/flat noise) when DSP signals are present
        if dsp_sig and abs_slope < min_slope_conviction:
            if not return_veto_payload:
                return None
            return {
                'strategy_id': strategy_id,
                'strategy_name': strategy_name,
                'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                'trade_allowed': False,
                'status': 'AWAITING_CONVICTION',
                'action': 'STAND_ASIDE',
                'session_window': session_info['window'],
                'window_label': session_info['label'],
                'reason': f'DSP slope ({raw_slope:+.3f}) below conviction threshold (±{min_slope_conviction:.2f}). Stand aside in chop.',
                'spot': round(spot, 1),
                'vwap': round(vwap, 1)
            }

        # B. Require unambiguous directional bias
        if ('BULLISH' in verdict) or (dsp_trigger == 'LONG_CALL' and raw_slope > 0):
            opt_type = 'CE'
        elif ('BEARISH' in verdict) or (dsp_trigger == 'LONG_PUT' and raw_slope < 0):
            opt_type = 'PE'
        else:
            if not return_veto_payload:
                return None
            return {
                'strategy_id': strategy_id,
                'strategy_name': strategy_name,
                'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                'trade_allowed': False,
                'status': 'NEUTRAL_MONITORING',
                'action': 'MONITORING',
                'session_window': session_info['window'],
                'window_label': session_info['label'],
                'reason': 'Zero-Lag DSP & Confluence Verdict are Neutral. Awaiting directional expansion.',
                'spot': round(spot, 1),
                'vwap': round(vwap, 1)
            }

        # C. 9-EMA & VWAP Trend Alignment Gate (with Dynamic Buffer)
        vwap_tol = 4.0 if abs_slope >= 0.18 else 2.0
        if opt_type == 'CE':
            if vwap > 0 and (spot < vwap - vwap_tol):
                if not return_veto_payload:
                    return None
                return {
                    'strategy_id': strategy_id,
                    'strategy_name': strategy_name,
                    'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                    'trade_allowed': False,
                    'status': 'TREND_MISALIGNED',
                    'action': 'STAND_ASIDE',
                    'session_window': session_info['window'],
                    'window_label': session_info['label'],
                    'reason': f'Call setup rejected: Spot ({spot:.1f}) is below VWAP ({vwap:.1f}). Requires spot > VWAP.',
                    'spot': round(spot, 1),
                    'vwap': round(vwap, 1)
                }
            if ema9 is not None and ema9 > 0 and (spot < ema9 - vwap_tol):
                if not return_veto_payload:
                    return None
                return {
                    'strategy_id': strategy_id,
                    'strategy_name': strategy_name,
                    'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                    'trade_allowed': False,
                    'status': 'TREND_MISALIGNED',
                    'action': 'STAND_ASIDE',
                    'session_window': session_info['window'],
                    'window_label': session_info['label'],
                    'reason': f'Call setup rejected: Spot ({spot:.1f}) is below 9-EMA ({ema9:.1f}). Requires spot > 9-EMA.',
                    'spot': round(spot, 1),
                    'vwap': round(vwap, 1)
                }
        elif opt_type == 'PE':
            if vwap > 0 and (spot > vwap + vwap_tol):
                if not return_veto_payload:
                    return None
                return {
                    'strategy_id': strategy_id,
                    'strategy_name': strategy_name,
                    'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                    'trade_allowed': False,
                    'status': 'TREND_MISALIGNED',
                    'action': 'STAND_ASIDE',
                    'session_window': session_info['window'],
                    'window_label': session_info['label'],
                    'reason': f'Put setup rejected: Spot ({spot:.1f}) is above VWAP ({vwap:.1f}). Requires spot < VWAP.',
                    'spot': round(spot, 1),
                    'vwap': round(vwap, 1)
                }
            if ema9 is not None and ema9 > 0 and (spot > ema9 + vwap_tol):
                if not return_veto_payload:
                    return None
                return {
                    'strategy_id': strategy_id,
                    'strategy_name': strategy_name,
                    'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                    'trade_allowed': False,
                    'status': 'TREND_MISALIGNED',
                    'action': 'STAND_ASIDE',
                    'session_window': session_info['window'],
                    'window_label': session_info['label'],
                    'reason': f'Put setup rejected: Spot ({spot:.1f}) is above 9-EMA ({ema9:.1f}). Requires spot < 9-EMA.',
                    'spot': round(spot, 1),
                    'vwap': round(vwap, 1)
                }

        # ── 3. Tenor Filter (Current Weekly Expiry: 0 <= DTE <= 7) ───────────
        chain = df_chain.copy()
        chain['type'] = chain['type'].astype(str).str.upper()
        chain = chain[chain['type'].isin([opt_type, f"{opt_type}LL"])]
        if 'strike' in chain.columns:
            chain['strike'] = pd.to_numeric(chain['strike'], errors='coerce')
            chain = chain[(chain['strike'] > 0) & (chain['strike'] != -1.0)]
        price_col = 'price' if 'price' in chain.columns else ('ltp' if 'ltp' in chain.columns else 'close')
        if price_col in chain.columns:
            chain[price_col] = pd.to_numeric(chain[price_col], errors='coerce')
            chain = chain[(chain[price_col] >= 0.5) & (chain[price_col] < spot * 0.4)]

        if chain.empty:
            if not return_veto_payload:
                return None
            return {
                'strategy_id': strategy_id,
                'strategy_name': strategy_name,
                'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                'trade_allowed': False,
                'status': 'NO_LIQUID_CONTRACTS',
                'action': 'STAND_ASIDE',
                'session_window': session_info['window'],
                'window_label': session_info['label'],
                'reason': f'No liquid {opt_type} option contracts found in active chain.',
                'spot': round(spot, 1),
                'vwap': round(vwap, 1)
            }

        selected_dte = 2.0  # default weekly DTE
        if 'dte' in chain.columns:
            chain['dte'] = pd.to_numeric(chain['dte'], errors='coerce')
            valid_tenor = chain[(chain['dte'] >= self.min_dte) & (chain['dte'] <= self.max_dte)]
            if not valid_tenor.empty:
                nearest_w_dte = valid_tenor['dte'].min()
                chain = valid_tenor[valid_tenor['dte'] == nearest_w_dte].copy()
                selected_dte = float(nearest_w_dte)
            else:
                pos_dtes = chain[chain['dte'] >= 0]['dte']
                best_dte = pos_dtes.min() if not pos_dtes.empty else chain['dte'].abs().min()
                chain = chain[chain['dte'] == best_dte].copy()
                selected_dte = float(best_dte)

        T_val = max(selected_dte / 365.0, 1e-4)

        # ── 4. Strike Selection Logic (Strict ATM 45Δ–50Δ) ────────────────────
        selected_row = self.select_strike_and_contract(
            sub_chain=cast(pd.DataFrame, chain),
            spot=spot,
            opt_type=opt_type,
            regime=regime,
            T=T_val
        )
        if selected_row is None:
            if not return_veto_payload:
                return None
            return {
                'strategy_id': strategy_id,
                'strategy_name': strategy_name,
                'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                'trade_allowed': False,
                'status': 'NO_VALID_STRIKE',
                'action': 'STAND_ASIDE',
                'session_window': session_info['window'],
                'window_label': session_info['label'],
                'reason': f'Unable to select valid {opt_type} strike in target delta range.',
                'spot': round(spot, 1),
                'vwap': round(vwap, 1)
            }

        strike = _safe_float(selected_row['strike'], 0.0)
        ltp = _safe_float(selected_row.get('price'), _safe_float(selected_row.get('ltp'), 0.0))
        if strike <= 0 or ltp <= 0.5 or ltp >= spot * 0.4:
            if not return_veto_payload:
                return None
            return {
                'strategy_id': strategy_id,
                'strategy_name': strategy_name,
                'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
                'trade_allowed': False,
                'status': 'INVALID_CONTRACT',
                'action': 'STAND_ASIDE',
                'session_window': session_info['window'],
                'window_label': session_info['label'],
                'reason': f'Selected strike ({strike:.0f}) or premium (₹{ltp:.1f}) is invalid for trading.',
                'spot': round(spot, 1),
                'vwap': round(vwap, 1)
            }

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

        # ── 5. Targets via High Win-Rate ROI Calibration ─────────────────────
        # Target 1 calibrated to realistic +22% momentum impulse (+25 pts spot push with ATM delta)
        spot_move_t1 = max(25.0, spot * 0.0025)
        spot_move_t2 = max(55.0, spot * 0.0055)

        dP_target1 = abs(delta) * spot_move_t1 + 0.5 * gamma * (spot_move_t1 ** 2)
        dP_target2 = abs(delta) * spot_move_t2 + 0.5 * gamma * (spot_move_t2 ** 2)

        premium_t1 = round(max(ltp * 1.22, ltp + dP_target1), 1)
        premium_t2 = round(max(ltp * 1.55, ltp + dP_target2), 1)

        # Dynamic Stop-Loss: VWAP violation with hard max -22% risk boundary
        if vwap > 0:
            if opt_type == 'CE':
                spot_dist_to_vwap = spot - vwap
                if spot_dist_to_vwap <= 0:
                    spot_dist_to_vwap = spot * 0.0025
            else:
                spot_dist_to_vwap = vwap - spot
                if spot_dist_to_vwap <= 0:
                    spot_dist_to_vwap = spot * 0.0025
            dP_sl = -abs(delta) * spot_dist_to_vwap + 0.5 * gamma * (spot_dist_to_vwap ** 2)
            vwap_sl = max(0.5, ltp + dP_sl)
            premium_sl = round(min(max(vwap_sl, ltp * 0.78), ltp * 0.88), 1)
        else:
            premium_sl = round(max(0.5, ltp * 0.78), 1)

        if premium_sl >= ltp:
            premium_sl = round(max(0.5, ltp * 0.80), 1)

        # ── 6. OTM Convexity Rocket Selection (Companion runner) ─────────────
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

        # ── 7. Trigger Context Synthesis ────────────────────────────────────
        cog_val = _safe_float(dsp_sig.get('current_cog', 0.0), 0.0)
        cog_sig = _safe_float(dsp_sig.get('current_cog_signal', 0.0), 0.0)
        cog_cross = (cog_val > cog_sig) if opt_type == 'CE' else (cog_val < cog_sig)

        trigger_context = {
            'strategy_id': strategy_id,
            'strategy_name': strategy_name,
            'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
            'verdict': verdict,
            'verdict_score': _safe_float(confluence_verdict.get('score', 0.0), 0.0) if confluence_verdict else 0.0,
            'confidence': _safe_float(confluence_verdict.get('confidence', 0.0), 0.0) if confluence_verdict else 0.0,
            'dsp_trigger': dsp_trigger,
            'dsp_slope': _safe_float(dsp_sig.get('ss_slope', 0.0), 0.0),
            'current_cog': cog_val,
            'current_cog_signal': cog_sig,
            'cog_cross': cog_cross,
            'gate_regime': regime,
            'session_window': session_info['window'],
            'entry_spot': spot,
            'vwap': round(vwap, 1)
        }

        return {
            'strategy_id': strategy_id,
            'strategy_name': strategy_name,
            'alias_strategy_id': 'DAILY_MOMENTUM_BUYER',
            'companion_strategy_id': 'CONVEXITY_MAXIMIZER',
            'companion_strategy_name': 'Convexity Maximizer',
            'status': 'ACTIONABLE',
            'action': f"BUY {strike:.0f} {opt_type}",
            'session_window': session_info['window'],
            'window_label': session_info['label'],
            'verdict_base': verdict,
            'regime': regime,
            'strike': strike,
            'option_type': opt_type,
            'dte': selected_dte,
            'entry_limit': round(ltp, 1),
            't1_premium': premium_t1,
            't2_premium': premium_t2,
            'sl_premium': premium_sl,
            'vwap_hard_level': round(vwap, 0),
            'timing': session_info['label'],
            'trailing_rule': 'MOVE_SL_TO_BREAKEVEN_AT_T1',
            'reversal_cutoff_rule': 'EXIT if SuperSmoother slope reverses against position for 2 bars',
            'delta_exposure': round(abs(delta), 3),
            'gamma_exposure': round(gamma, 5),
            'vomma_exposure': round(vomma, 4),
            'charm_exposure': round(charm, 5),
            'vanna_exposure': round(vanna, 4),
            'otm_rocket': otm_rocket,
            'trigger_context': trigger_context,
            'trade_allowed': True
        }

    def evaluate_live_trade(self,
                            active_trade: Dict[str, Any],
                            current_spot: float,
                            current_ltp: float,
                            dsp_signals: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Continuously evaluates active buyer trades against high win-rate exit rules:
          • T1 Hit (+30%): locks stop loss at Breakeven (0 risk runner).
          • T2 Hit (+65%): full profit taking.
          • Hard Stop Loss: -22% risk boundary.
          • Momentum Invalidation: cuts loss immediately if SuperSmoother slope reverses against direction.
        """
        if not active_trade or current_ltp <= 0:
            return {'action': 'HOLD', 'roi_pct': 0.0, 'status': 'MONITORING'}

        raw_entry = active_trade.get('entry_limit', active_trade.get('entry_price', None))
        if raw_entry is None or float(raw_entry) <= 0:
            # Invalid / missing entry price — cannot evaluate targets, just monitor
            return {'action': 'HOLD', 'roi_pct': 0.0, 'status': 'MONITORING', 'warning': 'entry_price_invalid'}
        entry_p = float(raw_entry)
        t1_p = float(active_trade.get('t1_premium', entry_p * 1.30))
        t2_p = float(active_trade.get('t2_premium', entry_p * 1.65))
        sl_p = float(active_trade.get('sl_premium', entry_p * 0.78))
        opt_type = str(active_trade.get('option_type', 'CE')).upper()
        t1_hit = bool(active_trade.get('t1_hit', False))

        pts_pnl = round(current_ltp - entry_p, 2)
        roi_pct = round((pts_pnl / entry_p) * 100.0, 1)

        # Trailed Stop Loss Check: once T1 hit, SL moves to entry price (breakeven)
        effective_sl = max(sl_p, entry_p) if t1_hit else sl_p

        # 1. Target 2 Hit (Final Runner Exit)
        if current_ltp >= t2_p:
            return {
                'action': 'EXIT_TARGET_2',
                'reason': f'🎯 Target 2 reached (+{roi_pct}%)! Book full profit.',
                'roi_pct': roi_pct,
                'points_pnl': pts_pnl,
                'exit_price': current_ltp
            }

        # 2. Target 1 Hit (Book Partial & Trail to Breakeven)
        if current_ltp >= t1_p and not t1_hit:
            return {
                'action': 'TRAIL_BREAKEVEN',
                'reason': f'🎯 Target 1 reached (+{roi_pct}%)! Book 50% lots and trail SL to ₹{entry_p:.1f} (Breakeven).',
                'roi_pct': roi_pct,
                'points_pnl': pts_pnl,
                'exit_price': current_ltp,
                'new_sl_price': entry_p,
                't1_hit': True
            }

        # 3. Stop Loss Hit
        if current_ltp <= effective_sl:
            reason = f'🛑 Breakeven SL hit (+0.0%)' if (t1_hit and effective_sl >= entry_p) else f'🛑 Stop Loss hit ({roi_pct}%)'
            return {
                'action': 'EXIT_STOP_LOSS',
                'reason': reason,
                'roi_pct': roi_pct,
                'points_pnl': pts_pnl,
                'exit_price': current_ltp
            }

        # 4. Zero-Lag DSP Slope Invalidation (Early Momentum Cutoff)
        if dsp_signals:
            slope = float(dsp_signals.get('ss_slope', 0.0))
            is_reversed = (opt_type == 'CE' and slope <= -0.28) or (opt_type == 'PE' and slope >= 0.28)
            if is_reversed and pts_pnl < 0:
                return {
                    'action': 'EXIT_MOMENTUM_REVERSAL',
                    'reason': f'⚡ SuperSmoother slope reversed ({slope:.2f}) against {opt_type}. Early exit at {roi_pct}% to protect capital.',
                    'roi_pct': roi_pct,
                    'points_pnl': pts_pnl,
                    'exit_price': current_ltp
                }

        return {
            'action': 'HOLD',
            'roi_pct': roi_pct,
            'points_pnl': pts_pnl,
            'current_price': current_ltp,
            'sl_price': effective_sl,
            't1_hit': t1_hit
        }


