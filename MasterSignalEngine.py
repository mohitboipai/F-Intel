"""
MasterSignalEngine.py
=====================
The supreme overarching decision logic for the F-Intel platform.
Combines a factual Options Microstructure Decision Matrix (Gamma, Vanna/Charm, Regime VRP)
with a Zero-Lag Digital Signal Processing (DSP) Signal Core (Ehlers 2-Pole SuperSmoother,
MESA Dominant Cycle, and Center of Gravity Oscillator).
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any, Union


# ── Zero-Lag DSP Core Functions ──────────────────────────────────────────────

def MESA_dominant_cycle(price_series: Union[pd.Series, np.ndarray, list],
                        min_period: int = 10,
                        max_period: int = 50) -> int:
    """
    Ehlers Maximum Entropy Spectral Analysis (MESA) / Autocorrelation Dominant Cycle.
    Estimates the real-time dominant market cycle period P_dom within [min_period, max_period].

    :param price_series: Historical price sequence (closes)
    :param min_period: Minimum cycle search period (default: 10)
    :param max_period: Maximum cycle search period (default: 50)
    :return: Estimated dominant cycle period P_dom (int)
    """
    if isinstance(price_series, (pd.Series, pd.DataFrame)):
        vals = price_series.to_numpy(dtype=float).flatten()
    else:
        vals = np.asarray(price_series, dtype=float)

    n = len(vals)
    if n < min_period + 2:
        return min_period

    # Clean NaNs
    cleaned = np.copy(vals)
    nan_mask = np.isnan(cleaned) | np.isinf(cleaned)
    if np.any(nan_mask):
        first_valid = 0.0
        for v in vals:
            if not np.isnan(v) and not np.isinf(v):
                first_valid = v
                break
        last_val = first_valid
        for i in range(n):
            if not nan_mask[i]:
                last_val = cleaned[i]
            else:
                cleaned[i] = last_val

    # Detrend using high-pass / difference to isolate cyclical component
    # Detrended series: x_t = P_t - SMA_period(P_t)
    detrend_win = min(n, max_period * 2)
    chunk = cleaned[-detrend_win:]
    
    # Simple zero-mean detrend
    mean_val = np.mean(chunk)
    x = chunk - mean_val
    L = len(x)

    best_period = min_period
    max_power = -1.0

    # Evaluate spectral power across candidate periods
    for p in range(min_period, min(max_period + 1, L)):
        # Discrete Fourier / Correlation evaluation over period p
        window_len = min(L, 2 * p)
        sub_x = x[-window_len:]
        time_steps = np.arange(window_len)

        cos_term = np.cos(2.0 * np.pi * time_steps / float(p))
        sin_term = np.sin(2.0 * np.pi * time_steps / float(p))

        re = np.sum(sub_x * cos_term)
        im = np.sum(sub_x * sin_term)
        power = (re ** 2 + im ** 2) / float(p)

        if power > max_power:
            max_power = power
            best_period = p

    return int(np.clip(best_period, min_period, max_period))


def super_smoother_filter(price_series: Union[pd.Series, np.ndarray, list],
                          period: Optional[int] = None) -> np.ndarray:
    """
    Ehlers 2-Pole SuperSmoother Filter.
    Zero-lag IIR filter eliminating high-frequency aliasing noise without phase lag.

    Mathematical Formulation:
      gamma = sqrt(2) * pi / P
      a1    = exp(-gamma)
      b1    = 2 * a1 * cos(gamma)
      c2    = b1
      c3    = -a1^2
      c1    = 1 - c2 - c3
      Filt_t = c1 * ((Input_t + Input_{t-1}) / 2) + c2 * Filt_{t-1} + c3 * Filt_{t-2}

    Guarantees no NaN accumulation during price gaps.
    """
    if isinstance(price_series, (pd.Series, pd.DataFrame)):
        vals = price_series.to_numpy(dtype=float).flatten()
    else:
        vals = np.asarray(price_series, dtype=float)

    n = len(vals)
    if n == 0:
        return np.array([], dtype=float)

    # Clean NaNs in inputs to prevent IIR instability during price gaps
    cleaned = np.copy(vals)
    nan_mask = np.isnan(cleaned) | np.isinf(cleaned)
    if np.any(nan_mask):
        first_valid = 0.0
        for v in vals:
            if not np.isnan(v) and not np.isinf(v):
                first_valid = v
                break
        last_val = first_valid
        for i in range(n):
            if not nan_mask[i]:
                last_val = cleaned[i]
            else:
                cleaned[i] = last_val

    # Set period = max(5, P_dom // 2) dynamically if period is None
    if period is None:
        p_dom = MESA_dominant_cycle(cleaned)
        p = max(5, p_dom // 2)
    else:
        p = max(5, period)

    gamma = (np.sqrt(2.0) * np.pi) / float(p)
    a1 = np.exp(-gamma)
    b1 = 2.0 * a1 * np.cos(gamma)
    c2 = b1
    c3 = -(a1 ** 2)
    c1 = 1.0 - c2 - c3

    filt = np.zeros(n, dtype=float)
    if n > 0:
        filt[0] = cleaned[0]
    if n > 1:
        filt[1] = c1 * (cleaned[1] + cleaned[0]) * 0.5 + (c2 + c3) * filt[0]

    for t in range(2, n):
        f_val = c1 * (cleaned[t] + cleaned[t - 1]) * 0.5 + c2 * filt[t - 1] + c3 * filt[t - 2]
        if np.isnan(f_val) or np.isinf(f_val):
            filt[t] = filt[t - 1]
        else:
            filt[t] = f_val

    return filt


def center_of_gravity_oscillator(price_series: Union[pd.Series, np.ndarray, list],
                                 lookback: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ehlers Center of Gravity (COG) Oscillator.
    Evaluates weighted center of mass across lookback N.

    Mathematical Formulation:
      COG_t = - [ sum_{i=0}^{N-1} P_{t-i} * (i + 1) ] / [ sum_{i=0}^{N-1} P_{t-i} ]
    Signal Line:
      3-bar moving average of COG_t.
    """
    if isinstance(price_series, (pd.Series, pd.DataFrame)):
        vals = price_series.to_numpy(dtype=float).flatten()
    else:
        vals = np.asarray(price_series, dtype=float)

    n = len(vals)
    if n == 0:
        return np.array([]), np.array([])

    N = max(2, lookback)
    cog = np.zeros(n, dtype=float)
    weights = np.arange(1, N + 1, dtype=float)

    for t in range(n):
        if t == 0:
            cog[t] = -1.0
            continue

        window_len = min(t + 1, N)
        # Reverse slice so i=0 is P_t, i=1 is P_{t-1}, ...
        p_slice = vals[t - window_len + 1 : t + 1][::-1]
        w_slice = weights[:window_len]

        denom = np.sum(p_slice)
        if denom == 0 or np.isnan(denom):
            cog[t] = cog[t - 1] if t > 0 else 0.0
        else:
            num = np.sum(p_slice * w_slice)
            cog[t] = -float(num / denom)

    # 3-bar signal line
    cog_signal = np.zeros(n, dtype=float)
    for t in range(n):
        if t == 0:
            cog_signal[t] = cog[t]
        elif t == 1:
            cog_signal[t] = (cog[0] + cog[1]) / 2.0
        else:
            cog_signal[t] = (cog[t] + cog[t - 1] + cog[t - 2]) / 3.0

    return cog, cog_signal


def evaluate_dsp_signals(price_series: Union[pd.Series, np.ndarray, list],
                         min_period: int = 10,
                         max_period: int = 50,
                         cog_lookback: int = 10) -> Dict[str, Any]:
    """
    Evaluates the complete Zero-Lag DSP Signal Pipeline:
      1. MESA dominant cycle estimation -> P_dom
      2. SuperSmoother filter with cutoff period = max(5, P_dom // 2)
      3. Center of Gravity (COG) oscillator with 3-bar signal line
      4. Signal Condition Rules:
         - Long Call Trigger: SuperSmoother slope > 0 AND COG > COG_signal
         - Long Put Trigger:  SuperSmoother slope < 0 AND COG < COG_signal
    """
    if isinstance(price_series, (pd.Series, pd.DataFrame)):
        vals = price_series.to_numpy(dtype=float).flatten()
    else:
        vals = np.asarray(price_series, dtype=float)

    if len(vals) < 3:
        return {
            'dominant_cycle': 20,
            'cutoff_period': 10,
            'supersmoother': np.array([]),
            'ss_slope': 0.0,
            'cog': np.array([]),
            'cog_signal': np.array([]),
            'trigger': 'NEUTRAL',
            'call_trigger': False,
            'put_trigger': False
        }

    # 1. MESA cycle
    p_dom = MESA_dominant_cycle(vals, min_period=min_period, max_period=max_period)
    cutoff = max(5, p_dom // 2)

    # 2. SuperSmoother
    filt = super_smoother_filter(vals, period=cutoff)
    ss_slope = float(filt[-1] - filt[-2]) if len(filt) >= 2 else 0.0
    slope_accel = float(filt[-1] - 2 * filt[-2] + filt[-3]) if len(filt) >= 3 else 0.0

    # 3. Center of Gravity
    cog, cog_signal = center_of_gravity_oscillator(vals, lookback=cog_lookback)
    current_cog = float(cog[-1]) if len(cog) > 0 else 0.0
    current_signal = float(cog_signal[-1]) if len(cog_signal) > 0 else 0.0

    # 4. Trigger conditions & Invalidation Diagnostics
    call_trigger = (ss_slope > 0) and (current_cog > current_signal)
    put_trigger = (ss_slope < 0) and (current_cog < current_signal)

    # Invalidation: Early warning when momentum structure has broken against the trade
    call_invalidation = (ss_slope <= -0.06) or (ss_slope < 0.08 and current_cog < current_signal - 0.2)
    put_invalidation = (ss_slope >= 0.06) or (ss_slope > -0.08 and current_cog > current_signal + 0.2)

    # Exhaustion: When slope decelerates sharply or COG crosses opposite while slope is still nominally positive
    call_exhaustion = (ss_slope > 0) and (slope_accel < -0.05 or current_cog < current_signal)
    put_exhaustion = (ss_slope < 0) and (slope_accel > 0.05 or current_cog > current_signal)

    if call_trigger and not put_trigger:
        trigger = 'LONG_CALL'
    elif put_trigger and not call_trigger:
        trigger = 'LONG_PUT'
    else:
        trigger = 'NEUTRAL'

    if ss_slope >= 0.20:
        momentum_state = 'IGNITING_BULLISH' if slope_accel > 0 else 'SUSTAINING_BULLISH'
    elif ss_slope <= -0.20:
        momentum_state = 'IGNITING_BEARISH' if slope_accel < 0 else 'SUSTAINING_BEARISH'
    elif call_invalidation:
        momentum_state = 'BEARISH_INVALIDATED'
    elif put_invalidation:
        momentum_state = 'BULLISH_INVALIDATED'
    elif call_exhaustion or put_exhaustion:
        momentum_state = 'EXHAUSTING'
    else:
        momentum_state = 'NEUTRAL'

    return {
        'dominant_cycle': p_dom,
        'cutoff_period': cutoff,
        'supersmoother': filt,
        'ss_slope': round(ss_slope, 4),
        'slope_accel': round(slope_accel, 4),
        'cog': cog,
        'cog_signal': cog_signal,
        'current_cog': round(current_cog, 4),
        'current_cog_signal': round(current_signal, 4),
        'trigger': trigger,
        'call_trigger': call_trigger,
        'put_trigger': put_trigger,
        'call_invalidation': call_invalidation,
        'put_invalidation': put_invalidation,
        'call_exhaustion': call_exhaustion,
        'put_exhaustion': put_exhaustion,
        'momentum_state': momentum_state
    }


# ── Master Signal Engine Class ────────────────────────────────────────────────

class MasterSignalEngine:
    """
    The supreme overarching decision logic for the F-Intel platform.
    Synthesizes Options Market Microstructure with the Zero-Lag DSP Signal Core.
    """

    MESA_dominant_cycle = staticmethod(MESA_dominant_cycle)
    super_smoother_filter = staticmethod(super_smoother_filter)
    center_of_gravity_oscillator = staticmethod(center_of_gravity_oscillator)
    evaluate_dsp_signals = staticmethod(evaluate_dsp_signals)

    def __init__(self):
        pass

    def evaluate(self, memory=None, price_series: Optional[Union[pd.Series, np.ndarray, list]] = None) -> dict:
        """
        Generates the absolute final verdict using the Decision Matrix.
        Pulls all required data directly from SignalMemory context or passed parameters.
        Also evaluates real-time Zero-Lag DSP signals (SuperSmoother, MESA, COG).
        """
        context = memory.get_context() if memory else {}
        if not context and price_series is None:
            return {'verdict': 'NEUTRAL', 'score': 0.0, 'confidence': 0.0, 'rationale': ['Insufficient Data for Synthesis']}

        rationale = []

        # 1. Extract Core Telemetry
        # -------------------------
        regime_name = context.get('regime', 'UNKNOWN')
        vrp_iv_rv   = context.get('vrp', 0.0)

        # Gamma & Flows
        net_gex   = float(context.get('net_gex', 0.0) or 0.0)
        net_vanna = float(context.get('net_vanna', 0.0) or 0.0)
        net_charm = float(context.get('net_charm', 0.0) or 0.0)

        # Momentum
        m_stat = context.get('momentum_status', context.get('intraday_momentum', 'NEUTRAL'))

        # Intraday signal context
        intraday_ctx    = context.get('intraday_signal', {})
        swing_quality   = intraday_ctx.get('swing_quality', {}).get('quality', 'UNKNOWN')
        session_phase   = intraday_ctx.get('swing_quality', {}).get('session_phase', 'UNKNOWN')
        intraday_score  = float(intraday_ctx.get('score', 0.0) or 0.0)

        # Check for price series in context if not explicitly passed
        if price_series is None:
            price_series = context.get('price_series', context.get('close_series', context.get('prices', None)))

        # 2. Swing Quality Gate
        # ---------------------
        if swing_quality == 'CHOPPY':
            rationale.append('⚠️ CHOPPY DAY — conviction capped. Avoid directional trades.')
            return {
                'verdict':    'AVOID',
                'score':      0.0,
                'confidence': 0.0,
                'rationale':  rationale
            }

        # 3. Structural Analysis Matrix
        # -----------------------------
        is_long_gamma  = net_gex > 0
        is_short_gamma = net_gex < 0

        is_vrp_expanding = vrp_iv_rv < -1.0  # IV cheap, expanding
        is_vrp_crushing  = vrp_iv_rv > 2.0   # IV expensive, crushing

        bullish_flows = (net_vanna > 0 and net_charm > 0)
        bearish_flows = (net_vanna < 0 and net_charm < 0)

        score = 0.0

        # --- A. GAMMA vs MOMENTUM CORRELATION ---
        local_net_gex = float(context.get('local_net_gex', net_gex) or 0.0)
        is_local_short = local_net_gex < 0

        if is_short_gamma or is_local_short:
            rationale.append("Short Gamma / Local Vacuum: Dealers accelerating momentum.")
            if m_stat == 'LONG':
                rationale.append("🔥 SYNCHRONIZED: Bullish momentum supported by Gamma hedging.")
                score += 0.8
            elif m_stat == 'SHORT':
                rationale.append("🔥 SYNCHRONIZED: Bearish momentum supported by Gamma hedging.")
                score -= 0.8
        elif is_long_gamma:
            if m_stat == 'LONG':
                rationale.append("Bullish momentum expansion against macro dealer gamma.")
                score += 0.5
            elif m_stat == 'SHORT':
                rationale.append("Bearish momentum breakdown against macro dealer gamma.")
                score -= 0.5
            else:
                rationale.append("Long Gamma Regime: Mean reversion expected in absence of momentum.")

        # --- B. REGIME vs GREEK FLOWS CORRELATION ---
        if is_vrp_crushing and bullish_flows:
            rationale.append("STRUCTURAL BUY: Expensive Gamma (crushing IV) triggers positive Vanna buying.")
            score += 0.6
        elif is_vrp_expanding and bearish_flows:
            rationale.append("STRUCTURAL SELL: Expanding IV triggers negative Vanna selling.")
            score -= 0.6

        # --- C. OPTION ANALYTICS (OI) FILTER ---
        oi_p = context.get('oi_pressure', 'NEUTRAL')
        if oi_p == 'BULLISH' and score >= 0:
            rationale.append("Retail OI Put Writing aligns with bullish bias.")
            score += 0.3
        elif oi_p == 'BEARISH' and score <= 0:
            rationale.append("Retail OI Call Writing aligns with bearish bias.")
            score -= 0.3

        # --- D. INTRADAY FUSION SIGNAL BOOST ---
        if intraday_score >= 65.0:
            boost = 0.2 if score >= 0 else -0.2
            score += boost
            rationale.append(f"Intraday signal score {intraday_score:.0f} — conviction {'boosted' if boost > 0 else 'confirmed bearish'}.")

        # --- E. ZERO-LAG DSP SIGNAL EVALUATION ---
        dsp_results = {}
        if price_series is not None and len(price_series) >= 5:
            dsp_results = evaluate_dsp_signals(price_series)
            ss_slope = dsp_results.get('ss_slope', 0.0)
            slope_accel = dsp_results.get('slope_accel', 0.0)
            call_exhaustion = dsp_results.get('call_exhaustion', False)
            put_exhaustion = dsp_results.get('put_exhaustion', False)

            if dsp_results['call_trigger']:
                # Scale DSP boost by slope magnitude (not binary)
                _slope_boost = min(0.8, max(0.3, abs(ss_slope) * 1.5))
                # Reduce boost if momentum is exhausting
                if call_exhaustion:
                    _slope_boost *= 0.3
                    rationale.append(
                        f"⚠️ DSP EXHAUSTION: Call trigger active but COG exhaustion detected "
                        f"(slope={ss_slope:.3f}). Momentum weakening — reduced boost."
                    )
                else:
                    rationale.append(
                        f"⚡ DSP TRIGGER: SuperSmoother slope={ss_slope:+.3f} "
                        f"& COG ({dsp_results['current_cog']:.2f}) > Signal "
                        f"({dsp_results['current_cog_signal']:.2f}) "
                        f"[P_dom={dsp_results['dominant_cycle']}]."
                    )
                score += _slope_boost

            elif dsp_results['put_trigger']:
                _slope_boost = min(0.8, max(0.3, abs(ss_slope) * 1.5))
                if put_exhaustion:
                    _slope_boost *= 0.3
                    rationale.append(
                        f"⚠️ DSP EXHAUSTION: Put trigger active but COG exhaustion detected "
                        f"(slope={ss_slope:.3f}). Momentum weakening — reduced boost."
                    )
                else:
                    rationale.append(
                        f"⚡ DSP TRIGGER: SuperSmoother slope={ss_slope:+.3f} "
                        f"& COG ({dsp_results['current_cog']:.2f}) < Signal "
                        f"({dsp_results['current_cog_signal']:.2f}) "
                        f"[P_dom={dsp_results['dominant_cycle']}]."
                    )
                score -= _slope_boost

            # Invalidation penalty: penalize score if signal is dying
            if dsp_results.get('call_invalidation') and score > 0:
                score *= 0.5
                rationale.append(
                    f"🚫 DSP INVALIDATION: Bullish momentum structure breaking "
                    f"(slope={ss_slope:.3f}). Score halved."
                )
            if dsp_results.get('put_invalidation') and score < 0:
                score *= 0.5
                rationale.append(
                    f"🚫 DSP INVALIDATION: Bearish momentum structure breaking "
                    f"(slope={ss_slope:.3f}). Score halved."
                )

        # --- F. SESSION PHASE MODIFIER ---
        if session_phase == 'MID_TREND':
            rationale.append("Mid-trend session (11:00–14:00): highest reliability window.")
        elif session_phase == 'OPENING_RANGE':
            score *= 0.8
            rationale.append("Opening range caution: score reduced 20%.")

        # 4. Final Verdict Mapping
        # ------------------------
        # Thresholds raised: score of 0.3 was too easy to reach on thin evidence.
        # Now requires meaningful multi-pillar confluence for a directional verdict.
        if score >= 1.3:      verdict = "STRONG BULLISH"
        elif score >= 0.7:    verdict = "BULLISH"
        elif score <= -1.3:   verdict = "STRONG BEARISH"
        elif score <= -0.7:   verdict = "BEARISH"
        else:                 verdict = "NEUTRAL / RANGEBOUND"

        if is_long_gamma and not is_local_short and abs(score) < 0.8:
            rationale.append("Conviction tempered due to Macro Long Gamma pinning.")
            confidence = min(abs(score), 0.7)
        else:
            confidence = min(abs(score), 1.0)

        if session_phase == 'MID_TREND':
            confidence = min(confidence * 1.10, 1.0)

        # Classify DSP slope conviction tier for downstream consumers
        _abs_slope = abs(dsp_results.get('ss_slope', 0.0)) if dsp_results else 0.0
        if _abs_slope >= 0.70:
            _slope_conviction = 'EXPLOSIVE'
        elif _abs_slope >= 0.50:
            _slope_conviction = 'STRONG'
        elif _abs_slope >= 0.35:
            _slope_conviction = 'MODERATE'
        elif _abs_slope >= 0.20:
            _slope_conviction = 'WEAK'
        else:
            _slope_conviction = 'NONE'

        result = {
            'verdict':          verdict,
            'score':            round(score, 2),
            'confidence':       round(confidence, 2),
            'rationale':        rationale,
            'dsp_signals':      dsp_results,
            'slope_conviction': _slope_conviction,
        }

        # Write verdict back into SignalMemory
        if memory:
            memory.update_context({'confluence_verdict': result})

        return result
