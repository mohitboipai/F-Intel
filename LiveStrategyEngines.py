"""
LiveStrategyEngines.py
======================
Live execution adapters for proven backtested quantitative option strategies:
  1. AfternoonGammaCoilEngine:
     - Active during 13:15 to 14:25 IST.
     - Identifies coiled consolidation (20-min spot range <= 30 pts) followed by
       an explosive gamma breakout aligned with Ehlers SuperSmoother slope and 9-EMA.
  2. OIVelocitySurgeEngine:
     - Active across 09:30 to 14:45 IST.
     - Measures 5-minute directional spot velocity against a 20-minute baseline.
     - Triggers when institutional velocity surges >= 1.8x baseline with aligned momentum.
"""

import logging
from datetime import datetime
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd

logger = logging.getLogger("LiveStrategyEngines")


class AfternoonGammaCoilEngine:
    """
    Afternoon Gamma Compression Breakout Strategy.
    Detects when Nifty price coils in a narrow consolidation band (<= 30 pts)
    between 13:15 and 14:25 IST, then generates explosive directional breakout buys.
    """

    def __init__(self, lot_size: int = 65):
        self.lot_size = lot_size

    def evaluate(
        self,
        spot: float,
        spot_series: List[float],
        df_chain: pd.DataFrame,
        dsp_signals: Optional[Dict[str, Any]] = None,
        ema9: float = 0.0,
        current_time_str: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluates current 20-minute coil and breakout conditions.
        """
        if spot <= 0 or len(spot_series) < 20 or df_chain is None or df_chain.empty:
            return None

        time_part = current_time_str or datetime.now().strftime("%H:%M:%S")

        # 1. Institutional Timing Window: 13:15:00 to 14:25:00 IST
        if not ("13:15:00" <= time_part <= "14:25:00"):
            return None

        # 2. Compression Check: 20-minute range <= 30 points
        past_20 = spot_series[-20:]
        range_20 = float(np.max(past_20) - np.min(past_20))
        if range_20 > 30.0:
            return None

        # 3. DSP and EMA9 alignment
        dsp = dsp_signals or {}
        slope = float(dsp.get("ss_slope", 0.0) or 0.0)
        trig = str(dsp.get("trigger", "NEUTRAL"))
        ema9_val = ema9 if ema9 > 0 else spot

        prev_19_max = float(np.max(past_20[:-1]))
        prev_19_min = float(np.min(past_20[:-1]))

        signal_dir = None
        if (spot >= prev_19_max) and (spot > ema9_val) and (slope >= 0.25) and (trig == "LONG_CALL"):
            signal_dir = "CE"
        elif (spot <= prev_19_min) and (spot < ema9_val) and (slope <= -0.25) and (trig == "LONG_PUT"):
            signal_dir = "PE"

        if not signal_dir:
            return None

        # 4. Strict ATM Strike Selection
        atm_strike = round(spot / 50.0) * 50.0
        chain = df_chain.copy()
        if 'type' not in chain.columns and 'opt_type' in chain.columns:
            chain['type'] = chain['opt_type']
        chain['type'] = chain['type'].astype(str).str.upper()

        cand = chain[(chain['type'] == signal_dir) & (chain['strike'] == atm_strike)]
        if cand.empty:
            cand = chain[chain['type'] == signal_dir]
            if cand.empty:
                return None
            cand = cand.iloc[(cand['strike'] - atm_strike).abs().argsort()[:1]]

        row = cand.iloc[0]
        strike = float(row['strike'])
        price_col = 'price' if 'price' in row else ('ltp' if 'ltp' in row else 'close')
        entry_price = float(row.get(price_col, 0.0) or 0.0)
        if entry_price <= 1.0:
            return None

        sl = round(entry_price * 0.82, 1)    # -18% risk
        t1 = round(entry_price * 1.30, 1)    # +30% Target 1
        t2 = round(entry_price * 1.80, 1)    # +80% Target 2 runner

        return {
            "strategy_id": "AFTERNOON_GAMMA_COIL",
            "strategy_name": "Afternoon Gamma Coil Breakout",
            "action": f"BUY {int(strike)} {signal_dir}",
            "direction": "BULLISH" if signal_dir == "CE" else "BEARISH",
            "strike": strike,
            "option_type": signal_dir,
            "entry_price": entry_price,
            "sl_premium": sl,
            "t1_premium": t1,
            "t2_premium": t2,
            "confluence_score": min(95.0, 70.0 + abs(slope) * 50.0),
            "spot": spot,
            "range_20": round(range_20, 1),
            "timestamp": time_part,
            "trade_type": "OPTION_BUY",
            "reason": f"Coiled compression breakout ({range_20:.1f} pt 20m range) with slope {slope:+.2f}"
        }


class OIVelocitySurgeEngine:
    """
    Multi-Timeframe Institutional Velocity Surge Strategy.
    Detects extreme order flow acceleration (> 1.8x baseline velocity) with aligned
    SuperSmoother slope and 9-EMA trend.
    """

    def __init__(self, lot_size: int = 65):
        self.lot_size = lot_size

    def evaluate(
        self,
        spot: float,
        spot_series: List[float],
        df_chain: pd.DataFrame,
        dsp_signals: Optional[Dict[str, Any]] = None,
        ema9: float = 0.0,
        current_time_str: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluates 5-minute velocity surge against 20-minute baseline.
        """
        if spot <= 0 or len(spot_series) < 21 or df_chain is None or df_chain.empty:
            return None

        time_part = current_time_str or datetime.now().strftime("%H:%M:%S")

        # Trading window: 09:30 to 14:45 IST
        if not ("09:30:00" <= time_part <= "14:45:00"):
            return None

        # 5-minute spot velocity
        vel_5m = (spot_series[-1] - spot_series[-5]) / 5.0
        vel_abs_5m = abs(vel_5m)

        # Baseline velocity: mean absolute 1-minute delta over past 20 minutes
        past_20_vel = np.abs(np.diff(spot_series[-21:]))
        baseline_vel = float(np.mean(past_20_vel)) if len(past_20_vel) > 0 else 1.0
        baseline_vel = max(0.40, baseline_vel)
        vel_surge_ratio = vel_abs_5m / baseline_vel

        # Extreme flow acceleration requirement: >= 1.8x baseline
        if vel_surge_ratio < 1.8:
            return None

        dsp = dsp_signals or {}
        slope = float(dsp.get("ss_slope", 0.0) or 0.0)
        trig = str(dsp.get("trigger", "NEUTRAL"))
        ema9_val = ema9 if ema9 > 0 else spot

        signal_dir = None
        if vel_5m > 0 and (spot > ema9_val) and (slope >= 0.20) and (trig == "LONG_CALL"):
            signal_dir = "CE"
        elif vel_5m < 0 and (spot < ema9_val) and (slope <= -0.20) and (trig == "LONG_PUT"):
            signal_dir = "PE"

        if not signal_dir:
            return None

        # Strict ATM Strike Selection
        atm_strike = round(spot / 50.0) * 50.0
        chain = df_chain.copy()
        if 'type' not in chain.columns and 'opt_type' in chain.columns:
            chain['type'] = chain['opt_type']
        chain['type'] = chain['type'].astype(str).str.upper()

        cand = chain[(chain['type'] == signal_dir) & (chain['strike'] == atm_strike)]
        if cand.empty:
            cand = chain[chain['type'] == signal_dir]
            if cand.empty:
                return None
            cand = cand.iloc[(cand['strike'] - atm_strike).abs().argsort()[:1]]

        row = cand.iloc[0]
        strike = float(row['strike'])
        price_col = 'price' if 'price' in row else ('ltp' if 'ltp' in row else 'close')
        entry_price = float(row.get(price_col, 0.0) or 0.0)
        if entry_price <= 1.0:
            return None

        sl = round(entry_price * 0.84, 1)    # -16% risk
        t1 = round(entry_price * 1.25, 1)    # +25% Target 1
        t2 = round(entry_price * 1.65, 1)    # +65% Target 2 runner

        return {
            "strategy_id": "OI_VELOCITY_SURGE",
            "strategy_name": "Institutional Velocity Surge",
            "action": f"BUY {int(strike)} {signal_dir}",
            "direction": "BULLISH" if signal_dir == "CE" else "BEARISH",
            "strike": strike,
            "option_type": signal_dir,
            "entry_price": entry_price,
            "sl_premium": sl,
            "t1_premium": t1,
            "t2_premium": t2,
            "confluence_score": min(95.0, 75.0 + vel_surge_ratio * 5.0),
            "spot": spot,
            "velocity_ratio": round(vel_surge_ratio, 2),
            "timestamp": time_part,
            "trade_type": "OPTION_BUY",
            "reason": f"Institutional flow surge ({vel_surge_ratio:.1f}x baseline velocity) with slope {slope:+.2f}"
        }
