"""
OptionSellerEngine.py — Independent Option Selling & Market Regime Decision Engine
==================================================================================
Provides quantitative classification of market regimes (Option Selling vs Option Buying)
and mathematically optimal strike selection (Safe vs Optimal strikes) based on:
  1. Volatility Risk Premium (VRP = ATM IV - Realized Volatility)
  2. Dealer Gamma Exposure (Net GEX & Gamma Flip)
  3. Support/Resistance OI Walls & Pinning Buffer
  4. Intraday Range Compression vs Momentum Expansion
  5. Session Decay & Execution Windows

100% independent architecture: does not modify or clash with existing buyer signals.
"""

import math
import logging
from datetime import datetime, time as dtime
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)

# Constants
DEFAULT_LOT_SIZE = 65
DEFAULT_R = 0.051274
DEFAULT_Q = 0.0122
DEFAULT_MARGIN_STRANGLE = 120_000.0   # Approx margin for 1 lot naked strangle in NIFTY
DEFAULT_MARGIN_CONDOR = 45_000.0      # Approx margin for 1 lot defined-risk Iron Condor


def _round50(val: float) -> float:
    """Rounds to nearest 50 strike (NIFTY standard strike interval)."""
    return round(float(val) / 50.0) * 50.0


# ══════════════════════════════════════════════════════════════════════════════
# 1. OPTION REGIME MODEL (MARKET TYPE CLASSIFIER: SELLING vs BUYING)
# ══════════════════════════════════════════════════════════════════════════════

class OptionRegimeModel:
    """
    Evaluates 5 quantitative pillars to determine whether market conditions
    statistically favor Option Selling (Theta Decay / Range Pinning)
    versus Option Buying (Gamma Convexity / Momentum Thrust).
    """

    def evaluate(
        self,
        spot: float,
        atm_iv: float,
        rv_val: float,
        gex_data: Optional[Dict[str, Any]] = None,
        key_levels: Optional[Dict[str, Any]] = None,
        daily_high: float = 0.0,
        daily_low: float = 0.0,
        current_time_str: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Unified quantitative evaluation.
        Returns score from -100 (Strong Buying) to +100 (Strong Selling).
        """
        if spot <= 0:
            return self._fallback_response()

        gex = gex_data or {}
        levels = key_levels or {}

        # ── Pillar 1: Volatility Risk Premium (VRP = IV - RV) [Weight: 30 pts] ──
        # VRP measures overpricing in options. High IV vs low RV is the lifeblood of selling.
        vrp = round(atm_iv - rv_val, 2)
        vrp_score = 0.0
        vrp_desc = ""

        if vrp >= 2.5:
            vrp_score = 30.0
            vrp_desc = f"Heavy VRP Edge (+{vrp:.1f}%): Options substantially richer than realized movement."
            vrp_verdict = "RICH"
        elif vrp >= 1.0:
            vrp_score = 20.0
            vrp_desc = f"Solid VRP Edge (+{vrp:.1f}%): Implied vol trades at a statistical premium."
            vrp_verdict = "ELEVATED"
        elif vrp >= 0.0:
            vrp_score = 5.0
            vrp_desc = f"Fair Value VRP ({vrp:+.1f}%): Option premiums roughly in line with asset movement."
            vrp_verdict = "FAIR"
        elif vrp >= -1.0:
            vrp_score = -10.0
            vrp_desc = f"Mild Negative VRP ({vrp:.1f}%): Premiums slightly discounted."
            vrp_verdict = "SLIGHTLY_DISCOUNTED"
        elif vrp >= -2.5:
            vrp_score = -20.0
            vrp_desc = f"Negative VRP ({vrp:.1f}%): Realized move outpaces implied premium. Buying favored."
            vrp_verdict = "UNDERPRICED"
        else:
            vrp_score = -30.0
            vrp_desc = f"Severe Negative VRP ({vrp:.1f}%): Volatility is heavily underpriced. High gamma risk for sellers."
            vrp_verdict = "CHEAP"

        # ── Pillar 2: Dealer Gamma Exposure (Net GEX) [Weight: 25 pts] ─────────
        # Positive Dealer Gamma = market makers buy dips/sell rips (pinned/dampened).
        # Negative Dealer Gamma = market makers sell drops/buy rips (cascading volatility).
        gex_score = 0.0
        dealer_long_pct = float(gex.get('dealer_long_pct', 50.0) or 50.0)
        direction_gex = str(gex.get('direction', 'NEUTRAL')).upper()
        gamma_flip = float(gex.get('call_wall_2', 0.0) or levels.get('max_pain', 0.0) or 0.0)
        gex_desc = ""
        gex_verdict = "NEUTRAL"

        if direction_gex == 'POSITIVE' or dealer_long_pct >= 54.0:
            if spot >= gamma_flip:
                gex_score = 25.0
                gex_desc = f"Positive Dealer Gamma ({dealer_long_pct:.1f}% Long): Market makers act as volatility absorbers."
                gex_verdict = "POSITIVE_PINNED"
            else:
                gex_score = 15.0
                gex_desc = f"Mild Positive Gamma ({dealer_long_pct:.1f}% Long): Volatility dampening expected."
                gex_verdict = "MODERATE_PINNED"
        elif direction_gex == 'NEGATIVE' or dealer_long_pct <= 46.0:
            if spot < gamma_flip:
                gex_score = -25.0
                gex_desc = f"Negative Dealer Gamma ({100 - dealer_long_pct:.1f}% Short): Dealer hedging accelerates price runs."
                gex_verdict = "NEGATIVE_EXPANSION"
            else:
                gex_score = -15.0
                gex_desc = f"Mild Negative Gamma: Downside acceleration hazard present."
                gex_verdict = "NEGATIVE_LEAN"
        else:
            gex_score = 5.0
            gex_desc = "Neutral Dealer Gamma: Balance between long and short inventory."
            gex_verdict = "BALANCED"

        # ── Pillar 3: OI Corridor & Wall Pinning [Weight: 20 pts] ──────────────
        call_wall = float(levels.get('call_wall', 0.0) or 0.0)
        put_wall = float(levels.get('put_wall', 0.0) or 0.0)
        pcr = float(levels.get('pcr', 1.0) or 1.0)
        max_pain = float(levels.get('max_pain', 0.0) or 0.0)

        oi_score = 0.0
        oi_desc = ""
        oi_verdict = "CONTAINED"

        if call_wall > 0 and put_wall > 0:
            dist_to_cw = call_wall - spot
            dist_to_pw = spot - put_wall
            corridor_width = call_wall - put_wall

            if dist_to_cw >= 120 and dist_to_pw >= 120:
                oi_score = 20.0
                oi_desc = f"Deep in Pinning Corridor [{put_wall:.0f} - {call_wall:.0f}]: Safe cushion from both walls."
                oi_verdict = "DEEP_CORRIDOR"
            elif dist_to_cw >= 60 and dist_to_pw >= 60:
                oi_score = 10.0
                oi_desc = f"Inside Range [{put_wall:.0f} - {call_wall:.0f}]: Standard corridor containment."
                oi_verdict = "INSIDE_CORRIDOR"
            elif dist_to_cw < 50:
                oi_score = -18.0
                oi_desc = f"Testing Call Wall ({call_wall:.0f}): Breakout pressure to upside. Short Call risk elevated."
                oi_verdict = "TESTING_CALL_WALL"
            elif dist_to_pw < 50:
                oi_score = -18.0
                oi_desc = f"Testing Put Wall ({put_wall:.0f}): Breakdown pressure to downside. Short Put risk elevated."
                oi_verdict = "TESTING_PUT_WALL"
        else:
            oi_score = 5.0
            oi_desc = "OI Walls building. General range bound bias."
            oi_verdict = "BUILDING"

        # ── Pillar 4: Intraday Range Compression vs Expansion [Weight: 15 pts] ─
        comp_score = 0.0
        comp_desc = ""
        comp_verdict = "NORMAL"

        if daily_high > 0 and daily_low > 0 and daily_high >= daily_low:
            daily_range = daily_high - daily_low
            range_pct = (daily_range / spot) * 100.0
            if range_pct < 0.55:
                comp_score = 15.0
                comp_desc = f"Compressed Daily Range ({range_pct:.2f}%): Tight consolidation. Prime theta burn environment."
                comp_verdict = "TIGHT_COMPRESSION"
            elif range_pct < 0.90:
                comp_score = 8.0
                comp_desc = f"Normal Range ({range_pct:.2f}%): Controlled intraday movement."
                comp_verdict = "NORMAL_RANGE"
            elif range_pct > 1.40:
                comp_score = -15.0
                comp_desc = f"Wide Expanding Range ({range_pct:.2f}%): High momentum impulse in progress."
                comp_verdict = "WIDE_EXPANSION"
            else:
                comp_score = -5.0
                comp_desc = f"Moderate Volatility ({range_pct:.2f}%): Movement active."
                comp_verdict = "MODERATE_RANGE"
        else:
            comp_score = 5.0
            comp_desc = "Range within normal boundaries."

        # ── Pillar 5: Session Window Filter [Weight: 10 pts] ──────────────────
        time_score = 0.0
        time_desc = ""
        now_time = datetime.now().time()
        if current_time_str:
            try:
                parts = current_time_str.split(':')
                now_time = dtime(int(parts[0]), int(parts[1]))
            except Exception:
                pass

        if dtime(9, 15) <= now_time < dtime(9, 40):
            time_score = -10.0
            time_desc = "Opening Price Discovery (09:15-09:40): High noise and wide spreads. Await stabilization."
        elif dtime(9, 40) <= now_time < dtime(11, 30):
            time_score = 0.0
            time_desc = "Morning Active Session (09:40-11:30): Momentum trends establish."
        elif dtime(11, 30) <= now_time < dtime(13, 30):
            time_score = 10.0
            time_desc = "Mid-Day Decay Window (11:30-13:30): Institutional lunchtime lull. Peak theta decay harvest."
        elif dtime(13, 30) <= now_time < dtime(14, 45):
            time_score = -5.0
            time_desc = "Afternoon Unpinning Flow (13:30-14:45): Potential delta hedging surges."
        else:
            time_score = -10.0
            time_desc = "Session Close (14:45-15:30): Intraday square-offs dominant."

        # ── Total Net Quantitative Score ──────────────────────────────────────
        net_score = round(vrp_score + gex_score + oi_score + comp_score + time_score, 1)

        # Classify Market Type
        if net_score >= 25.0 and vrp >= 0.0:
            market_type = "OPTION_SELLING"
            regime_label = "OPTION SELLING REGIME"
            conviction = min(98, max(52, int(abs(net_score))))
            sub_type = "NEUTRAL_STRANGLE" if 0.85 <= pcr <= 1.25 else ("BULL_PUT_SKEW" if pcr > 1.25 else "BEAR_CALL_SKEW")
            badge_color = "#00e676"
            summary_text = "Market structure favors Option Selling (Theta Decay Harvest). Pinned volatility and positive VRP."
        elif net_score <= -25.0:
            market_type = "OPTION_BUYING"
            regime_label = "OPTION BUYING REGIME"
            conviction = min(98, max(52, int(abs(net_score))))
            sub_type = "LONG_CE_MOMENTUM" if pcr >= 1.0 else "LONG_PE_BREAKDOWN"
            badge_color = "#00e5ff"
            summary_text = "Market structure favors Option Buying (Directional Convexity). Underpriced vol & gamma expansion."
        else:
            market_type = "NEUTRAL_WAIT"
            regime_label = "NEUTRAL / TRANSITION"
            conviction = int(abs(net_score))
            sub_type = "CAPITAL_PRESERVATION"
            badge_color = "#ffd54f"
            summary_text = "Conflicting market forces or boundary testing. Capital preservation active; await clearer edge."

        # Key Bullet Reasons
        reasons = [
            f"VRP: {vrp_desc}",
            f"GEX: {gex_desc}",
            f"OI Corridor: {oi_desc}",
            f"Range: {comp_desc}"
        ]

        return {
            "market_type": market_type,
            "regime_label": regime_label,
            "conviction": conviction,
            "net_score": net_score,
            "sub_type": sub_type,
            "badge_color": badge_color,
            "summary_text": summary_text,
            "reasons": reasons,
            "pillars": {
                "vrp": {
                    "score": vrp_score,
                    "vrp": vrp,
                    "iv": round(atm_iv, 2),
                    "rv": round(rv_val, 2),
                    "verdict": vrp_verdict,
                    "desc": vrp_desc
                },
                "gex": {
                    "score": gex_score,
                    "dealer_long_pct": dealer_long_pct,
                    "gamma_flip": gamma_flip,
                    "verdict": gex_verdict,
                    "desc": gex_desc
                },
                "oi": {
                    "score": oi_score,
                    "call_wall": call_wall,
                    "put_wall": put_wall,
                    "max_pain": max_pain,
                    "pcr": pcr,
                    "verdict": oi_verdict,
                    "desc": oi_desc
                },
                "compression": {
                    "score": comp_score,
                    "verdict": comp_verdict,
                    "desc": comp_desc
                },
                "session": {
                    "score": time_score,
                    "desc": time_desc
                }
            }
        }

    def _fallback_response(self) -> Dict[str, Any]:
        return {
            "market_type": "NEUTRAL_WAIT",
            "regime_label": "AWAITING MARKET DATA",
            "conviction": 0,
            "net_score": 0.0,
            "sub_type": "STANDBY",
            "badge_color": "#94a3b8",
            "summary_text": "Connecting to real-time option feed...",
            "reasons": ["Awaiting live tick data"],
            "pillars": {}
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. STRIKE SELECTION ENGINE (SAFE vs OPTIMAL STRIKES)
# ══════════════════════════════════════════════════════════════════════════════

class OptionSellerStrikeSelector:
    """
    Computes mathematical Safe vs Optimal strikes for option selling strategies:
      • Safe Strike: Conservative, 85-90% POP, Delta ~0.09-0.12, outside 1.6x EM & OI Walls.
      • Optimal Strike: Peak Theta/Risk Yield, 75-80% POP, Delta ~0.18-0.22, at 1.05x EM.
      • Buying Strike: High-probability convexity strike when regime switches to Buying.
    """

    def select_strikes(
        self,
        spot: float,
        options_list: List[Dict[str, Any]],
        atm_iv: float = 12.0,
        T: float = 7.0 / 365.0,
        key_levels: Optional[Dict[str, Any]] = None,
        r: float = DEFAULT_R,
        q: float = DEFAULT_Q,
        dsp_signals: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if spot <= 0 or not options_list:
            return self._empty_strikes()

        levels = key_levels or {}
        call_wall = float(levels.get('call_wall', 0.0) or 0.0)
        put_wall = float(levels.get('put_wall', 0.0) or 0.0)
        pcr = float(levels.get('pcr', 1.0) or 1.0)

        # Parse chain into fast lookup dictionaries: chain_ce[strike] = ltp, chain_pe[strike] = ltp
        chain_ce = {}
        chain_pe = {}
        chain_sym_ce = {}
        chain_sym_pe = {}

        for o in options_list:
            try:
                k = float(o.get('strike_price', 0))
                if k <= 0:
                    continue
                t = str(o.get('option_type', '')).upper()
                ltp = float(o.get('ltp', 0.0) or 0.0)
                sym = str(o.get('symbol', ''))
                if t in ('CE', 'CALL'):
                    chain_ce[k] = ltp
                    chain_sym_ce[k] = sym
                elif t in ('PE', 'PUT'):
                    chain_pe[k] = ltp
                    chain_sym_pe[k] = sym
            except Exception:
                continue

        # Find closest ATM strike
        all_strikes = sorted(set(list(chain_ce.keys()) + list(chain_pe.keys())))
        if not all_strikes:
            return self._empty_strikes()

        atm_strike = min(all_strikes, key=lambda x: abs(x - spot))
        ce_atm_ltp = chain_ce.get(atm_strike, 0.0)
        pe_atm_ltp = chain_pe.get(atm_strike, 0.0)
        straddle_price = ce_atm_ltp + pe_atm_ltp

        # Expected Move (EM): use market straddle price if available, else BSM 1-SD
        if straddle_price > 10.0:
            em = straddle_price
        else:
            sigma_dec = max(atm_iv, 5.0) / 100.0
            em = spot * sigma_dec * math.sqrt(max(T, 1e-4)) * 0.85

        # ── 1. SAFE STRIKES (POP ~ 85 - 90%) ──────────────────────────────────
        # Formula: CE strike >= max(spot + 1.6 * EM, call_wall)
        #          PE strike <= min(spot - 1.6 * EM, put_wall)
        target_safe_ce = spot + (1.6 * em)
        if call_wall > spot:
            target_safe_ce = max(target_safe_ce, call_wall)
        safe_ce_strike = _round50(target_safe_ce)

        target_safe_pe = spot - (1.6 * em)
        if put_wall > 0 and put_wall < spot:
            target_safe_pe = min(target_safe_pe, put_wall)
        safe_pe_strike = _round50(target_safe_pe)

        safe_ce_ltp = chain_ce.get(safe_ce_strike, 0.0)
        safe_pe_ltp = chain_pe.get(safe_pe_strike, 0.0)
        safe_total_credit = round(safe_ce_ltp + safe_pe_ltp, 2)

        # Greeks and POP for Safe Strikes
        safe_ce_greeks = self._calc_greeks(spot, safe_ce_strike, T, atm_iv, 'CE', r, q)
        safe_pe_greeks = self._calc_greeks(spot, safe_pe_strike, T, atm_iv, 'PE', r, q)
        safe_pop = round((1.0 - (abs(safe_ce_greeks['delta']) + abs(safe_pe_greeks['delta'])) * 0.5) * 100.0, 1)
        safe_pop = min(96.0, max(82.0, safe_pop))

        # ── 2. OPTIMAL STRIKES (POP ~ 75 - 82%) ────────────────────────────────
        # Formula: CE strike ≈ spot + 1.05 * EM
        #          PE strike ≈ spot - 1.05 * EM
        opt_ce_strike = _round50(spot + (1.05 * em))
        opt_pe_strike = _round50(spot - (1.05 * em))

        opt_ce_ltp = chain_ce.get(opt_ce_strike, 0.0)
        opt_pe_ltp = chain_pe.get(opt_pe_strike, 0.0)
        opt_total_credit = round(opt_ce_ltp + opt_pe_ltp, 2)

        opt_ce_greeks = self._calc_greeks(spot, opt_ce_strike, T, atm_iv, 'CE', r, q)
        opt_pe_greeks = self._calc_greeks(spot, opt_pe_strike, T, atm_iv, 'PE', r, q)
        opt_pop = round((1.0 - (abs(opt_ce_greeks['delta']) + abs(opt_pe_greeks['delta'])) * 0.5) * 100.0, 1)
        opt_pop = min(88.0, max(72.0, opt_pop))

        # ── 3. DEFINED-RISK WINGS (For Iron Condor Hedging) ───────────────────
        # Wings 100 points further OTM
        safe_ce_wing = safe_ce_strike + 100.0
        safe_pe_wing = safe_pe_strike - 100.0
        safe_wing_credit = safe_total_credit - (chain_ce.get(safe_ce_wing, 0.0) + chain_pe.get(safe_pe_wing, 0.0))

        opt_ce_wing = opt_ce_strike + 100.0
        opt_pe_wing = opt_pe_strike - 100.0
        opt_wing_credit = opt_total_credit - (chain_ce.get(opt_ce_wing, 0.0) + chain_pe.get(opt_pe_wing, 0.0))

        # ── 4. BUYING OPTION SETUP (When Regime = OPTION_BUYING) ──────────────
        # Directional selection: Prioritize Zero-Lag DSP slope & momentum trigger, falling back to PCR / Max Pain
        if dsp_signals:
            dsp_slope = float(dsp_signals.get('ss_slope', 0.0) or 0.0)
            dsp_trig = str(dsp_signals.get('trigger', dsp_signals.get('dsp_trigger', 'NEUTRAL'))).upper()
            if dsp_trig == 'LONG_CALL' or dsp_slope >= 0.08:
                is_bullish = True
            elif dsp_trig == 'LONG_PUT' or dsp_slope <= -0.08:
                is_bullish = False
            else:
                is_bullish = pcr >= 1.05 or spot >= levels.get('max_pain', spot)
        else:
            is_bullish = pcr >= 1.05 or spot >= levels.get('max_pain', spot)
        if is_bullish:
            buy_strike = _round50(spot)   # Strict ATM Call
            buy_type = "CE"
            buy_ltp = chain_ce.get(buy_strike, 0.0)
            buy_sym = chain_sym_ce.get(buy_strike, "")
        else:
            buy_strike = _round50(spot)   # Strict ATM Put
            buy_type = "PE"
            buy_ltp = chain_pe.get(buy_strike, 0.0)
            buy_sym = chain_sym_pe.get(buy_strike, "")

        buy_greeks = self._calc_greeks(spot, buy_strike, T, atm_iv, buy_type, r, q)

        return {
            "spot": spot,
            "atm_strike": atm_strike,
            "straddle_price": round(straddle_price, 2),
            "expected_move": round(em, 1),
            "atm_iv": round(atm_iv, 2),
            "safe": {
                "label": "SAFE SELL (CONSERVATIVE)",
                "target_pop": f"{safe_pop:.0f}%",
                "pop_pct": safe_pop,
                "strategy": "SHORT_STRANGLE",
                "ce_strike": safe_ce_strike,
                "ce_symbol": chain_sym_ce.get(safe_ce_strike, ""),
                "ce_ltp": safe_ce_ltp,
                "ce_delta": safe_ce_greeks['delta'],
                "pe_strike": safe_pe_strike,
                "pe_symbol": chain_sym_pe.get(safe_pe_strike, ""),
                "pe_ltp": safe_pe_ltp,
                "pe_delta": safe_pe_greeks['delta'],
                "total_credit": safe_total_credit,
                "credit_inr": round(safe_total_credit * DEFAULT_LOT_SIZE, 0),
                "sl_mult": 2.0,
                "sl_points": round(safe_total_credit * 2.0, 1),
                "target_decay_pct": 70,
                "target_profit_points": round(safe_total_credit * 0.70, 1),
                "margin_estimate": DEFAULT_MARGIN_STRANGLE,
                "wings": {
                    "ce_long_wing": safe_ce_wing,
                    "pe_long_wing": safe_pe_wing,
                    "net_credit_condor": max(0.0, round(safe_wing_credit, 2)),
                    "condor_margin": DEFAULT_MARGIN_CONDOR
                }
            },
            "optimal": {
                "label": "OPTIMAL SELL (MAX THETA YIELD)",
                "target_pop": f"{opt_pop:.0f}%",
                "pop_pct": opt_pop,
                "strategy": "SHORT_STRANGLE",
                "ce_strike": opt_ce_strike,
                "ce_symbol": chain_sym_ce.get(opt_ce_strike, ""),
                "ce_ltp": opt_ce_ltp,
                "ce_delta": opt_ce_greeks['delta'],
                "pe_strike": opt_pe_strike,
                "pe_symbol": chain_sym_pe.get(opt_pe_strike, ""),
                "pe_ltp": opt_pe_ltp,
                "pe_delta": opt_pe_greeks['delta'],
                "total_credit": opt_total_credit,
                "credit_inr": round(opt_total_credit * DEFAULT_LOT_SIZE, 0),
                "sl_mult": 1.5,
                "sl_points": round(opt_total_credit * 1.5, 1),
                "target_decay_pct": 65,
                "target_profit_points": round(opt_total_credit * 0.65, 1),
                "margin_estimate": DEFAULT_MARGIN_STRANGLE,
                "wings": {
                    "ce_long_wing": opt_ce_wing,
                    "pe_long_wing": opt_pe_wing,
                    "net_credit_condor": max(0.0, round(opt_wing_credit, 2)),
                    "condor_margin": DEFAULT_MARGIN_CONDOR
                }
            },
            "buying": {
                "label": "DIRECTIONAL MOMENTUM OPTION",
                "action": f"BUY {int(buy_strike)} {buy_type}",
                "strike": buy_strike,
                "type": buy_type,
                "symbol": buy_sym,
                "ltp": buy_ltp,
                "delta": buy_greeks['delta'],
                "sl_premium": round(buy_ltp * 0.75, 1),
                "t1_premium": round(buy_ltp * 1.45, 1),
                "t2_premium": round(buy_ltp * 1.85, 1),
                "risk_inr": round(buy_ltp * 0.25 * DEFAULT_LOT_SIZE, 0)
            }
        }

    def _calc_greeks(self, S: float, K: float, T: float, iv: float, opt_type: str, r: float, q: float) -> Dict[str, float]:
        """Calculates Delta and Theta via Black-Scholes-Merton."""
        try:
            if S <= 0 or K <= 0 or T <= 1e-5 or iv <= 1e-4:
                return {'delta': 0.0, 'theta': 0.0}
            sigma = iv / 100.0
            sqrt_T = math.sqrt(T)
            d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
            d2 = d1 - sigma * sqrt_T
            if opt_type == 'CE':
                delta = math.exp(-q * T) * norm.cdf(d1)
                theta = (-S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2.0 * sqrt_T) - r * K * math.exp(-r * T) * norm.cdf(d2) + q * S * math.exp(-q * T) * norm.cdf(d1)) / 365.0
            else:
                delta = math.exp(-q * T) * (norm.cdf(d1) - 1.0)
                theta = (-S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2.0 * sqrt_T) + r * K * math.exp(-r * T) * norm.cdf(-d2) - q * S * math.exp(-q * T) * norm.cdf(-d1)) / 365.0
            return {'delta': round(delta, 3), 'theta': round(theta, 2)}
        except Exception:
            return {'delta': 0.0, 'theta': 0.0}

    def _empty_strikes(self) -> Dict[str, Any]:
        return {
            "spot": 0.0,
            "atm_strike": 0,
            "straddle_price": 0.0,
            "expected_move": 0.0,
            "safe": {},
            "optimal": {},
            "buying": {}
        }


# ══════════════════════════════════════════════════════════════════════════════
# 3. UNIFIED OPTION SELLER ENGINE WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

class OptionSellerEngine:
    """
    Main Orchestrator:
    Combines the OptionRegimeModel and OptionSellerStrikeSelector into a single
    independent evaluation loop.
    """

    def __init__(self):
        self.regime_model = OptionRegimeModel()
        self.strike_selector = OptionSellerStrikeSelector()

    def evaluate_market(
        self,
        spot: float,
        options_list: List[Dict[str, Any]],
        gex_data: Optional[Dict[str, Any]] = None,
        key_levels: Optional[Dict[str, Any]] = None,
        rv_data: Optional[Dict[str, Any]] = None,
        daily_high: float = 0.0,
        daily_low: float = 0.0,
        current_time_str: Optional[str] = None,
        T: float = 7.0 / 365.0,
        dsp_signals: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Runs complete quantitative evaluation and returns full regime + strike selection model.
        """
        if spot <= 0:
            return {
                "ok": False,
                "error": "Invalid spot price",
                "timestamp": datetime.now().strftime("%H:%M:%S")
            }

        # 1. Determine ATM IV from options_list
        atm_iv = 12.0
        rv_val = 10.0
        if rv_data:
            rv_val = float(rv_data.get('rv_5d', 0.0) or rv_data.get('rv_20d', 0.0) or 10.0)

        if options_list:
            try:
                # Find ATM strike
                valid_opts = [o for o in options_list if float(o.get('strike_price', 0)) > 0]
                if valid_opts:
                    dists = [abs(float(o['strike_price']) - spot) for o in valid_opts]
                    min_idx = dists.index(min(dists))
                    atm_k = float(valid_opts[min_idx]['strike_price'])

                    # Check if 'iv' is populated
                    ce_atm = [o for o in valid_opts if float(o['strike_price']) == atm_k and o.get('option_type') == 'CE']
                    pe_atm = [o for o in valid_opts if float(o['strike_price']) == atm_k and o.get('option_type') == 'PE']

                    iv_list = []
                    for leg in (ce_atm + pe_atm):
                        iv_candidate = float(leg.get('iv', 0.0) or 0.0)
                        if iv_candidate > 2.0:
                            iv_list.append(iv_candidate)

                    if iv_list:
                        atm_iv = sum(iv_list) / len(iv_list)
                    else:
                        # Fallback: calculate BSM IV from ATM straddle price
                        ce_ltp = float(ce_atm[0].get('ltp', 0.0) or 0.0) if ce_atm else 0.0
                        pe_ltp = float(pe_atm[0].get('ltp', 0.0) or 0.0) if pe_atm else 0.0
                        straddle_p = ce_ltp + pe_ltp
                        if straddle_p > 5.0 and T > 0:
                            # Brenner-Subrahmanyam approximation: IV ≈ (Straddle / Spot) / (0.8 * sqrt(T))
                            atm_iv = (straddle_p / spot) / (0.8 * math.sqrt(T)) * 100.0
                            atm_iv = min(50.0, max(6.0, atm_iv))
            except Exception as e:
                logger.warning(f"Error computing ATM IV in OptionSellerEngine: {e}")

        # 2. Evaluate Market Regime
        regime_result = self.regime_model.evaluate(
            spot=spot,
            atm_iv=atm_iv,
            rv_val=rv_val,
            gex_data=gex_data,
            key_levels=key_levels,
            daily_high=daily_high,
            daily_low=daily_low,
            current_time_str=current_time_str
        )

        # 3. Select Safe vs Optimal Strikes
        strikes_result = self.strike_selector.select_strikes(
            spot=spot,
            options_list=options_list,
            atm_iv=atm_iv,
            T=T,
            key_levels=key_levels,
            dsp_signals=dsp_signals
        )

        # 4. Formulate Actionable Trade Recommendation
        recommendation = self._formulate_recommendation(regime_result, strikes_result)

        return {
            "ok": True,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "spot": spot,
            "regime": regime_result,
            "strikes": strikes_result,
            "recommendation": recommendation
        }

    def _formulate_recommendation(
        self,
        regime: Dict[str, Any],
        strikes: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Builds a clear, human-readable execution prescription."""
        m_type = regime.get('market_type', 'NEUTRAL_WAIT')
        safe = strikes.get('safe', {})
        opt = strikes.get('optimal', {})
        buy = strikes.get('buying', {})

        if m_type == 'OPTION_SELLING':
            action = "SELL STRANGLE / CONDOR"
            setup = (
                f"Safe: Sell {safe.get('pe_strike', 0):.0f} PE & {safe.get('ce_strike', 0):.0f} CE "
                f"(₹{safe.get('total_credit', 0):.1f} credit, POP {safe.get('target_pop')}) | "
                f"Optimal: Sell {opt.get('pe_strike', 0):.0f} PE & {opt.get('ce_strike', 0):.0f} CE "
                f"(₹{opt.get('total_credit', 0):.1f} credit, POP {opt.get('target_pop')})"
            )
            rule = (
                f"Stop Loss: Exit individual leg if premium doubles ({safe.get('sl_mult', 2.0)}x entry). "
                f"Target: Harvest {safe.get('target_decay_pct', 70)}% premium decay."
            )
        elif m_type == 'OPTION_BUYING':
            action = buy.get('action', 'BUY MOMENTUM OPTION')
            setup = f"{action} @ ₹{buy.get('ltp', 0):.1f} | Delta: {buy.get('delta', 0):.2f}"
            rule = f"Stop Loss: ₹{buy.get('sl_premium', 0):.1f} | T1: ₹{buy.get('t1_premium', 0):.1f} | T2: ₹{buy.get('t2_premium', 0):.1f}"
        else:
            action = "CAPITAL PRESERVATION / WAIT"
            setup = "Zero edge condition. Avoid writing or buying until range or VRP clarifies."
            rule = "Wait for market score to exceed ±25 conviction boundary."

        return {
            "action": action,
            "setup": setup,
            "rule": rule,
            "market_type": m_type,
            "conviction": regime.get('conviction', 0)
        }
