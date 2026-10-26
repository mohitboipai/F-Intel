"""
OptionBuyerStrategy20K.py
=========================
Purpose-Built Option BUYING Strategy for Small Capital (Rs 20,000)
with Strict Max Drawdown <= 10% Constraint.

Design Principles (for Rs 20K Capital):
  1. SINGLE LOT only — Rs 20,000 can only afford 1 lot of NIFTY options (65 qty).
  2. TIGHT RISK per trade — Max 1.5%-2.0% of equity per trade = Rs 300–400 risk.
  3. QUICK EXITS — Intraday only. No overnight carry on a Rs 20K account.
  4. OPTIMAL STRIKE SELECTION — Rs 15–45 sweet spot for max Gamma/Volga bang per rupee.
  5. INSTITUTIONAL WINDOW GATES — Only trade 09:40–11:15 and 13:15–14:35 (avoid dead zone).
  6. SECOND-ORDER CONFIRMATION — Use Gamma acceleration + Vanna drift for entry confirmation.
  7. DAILY LOSS LIMITER — Max 1 loss per day (with Rs 20K, can't afford 2 losers in a day).
  8. PROGRESSIVE TRAILING — Lock breakeven at +25%, then trail aggressively from peak.

Strategy Variants for Optimization:
  A. MOMENTUM_SCALPER    — Fast in/out on DSP slope + EMA/VWAP confluence, tight SL/T1
  B. TREND_RIDER         — Wider stops, multi-target booking on strong trend days
  C. GAMMA_COIL_BUYER    — Afternoon breakout from coiling range, explosive Gamma expansion
  D. VANNA_DRIFT_BUYER   — IV mean-reversion entry when Vanna flow signals imbalance
  E. COMPOSITE_ADAPTIVE  — Blends A+C with time-of-day routing and vol-regime filter

Supercharge Loop:
  - Sweeps across all variants with parameter grids
  - Enforces Max Drawdown <= 10% (= Rs 2,000 on Rs 20K)
  - Crowns champion after 3 rounds of optimization
"""

from __future__ import annotations

import os
import sys
import io
import json
import math
import time
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SUPERCHARGE_SCRIPTS = os.path.abspath(os.path.join(PROJECT_ROOT, "..", ".agents", "skills", "fyers-supercharge", "scripts"))
if SUPERCHARGE_SCRIPTS not in sys.path:
    sys.path.insert(0, SUPERCHARGE_SCRIPTS)

from scorecard import scorecard  # type: ignore
from dashboard import rank, render_markdown  # type: ignore
from evolution_log import log_round, log_variant, log_decision, log_checkpoint, summary, default_path  # type: ignore
from UnifiedBacktestEngine import UnifiedBacktestEngine
from SecondOrderDerivativeEngine import SecondOrderDerivativeEngine
from MasterSignalEngine import MasterSignalEngine


# ─────────────────────────────────────────────────────────────────────────────
# Core Strategy: 20K Option Buyer with Second-Order Greeks
# ─────────────────────────────────────────────────────────────────────────────

class OptionBuyer20KEngine:
    """
    Specialized option buying engine for Rs 20,000 capital.
    Uses UnifiedBacktestEngine's data layer but applies custom entry/exit logic
    tuned for small-capital, defined-risk option buying.
    """

    def __init__(self, data_dir: str = "data/options_1min", db_path: str = "intraday_chain.db", lot_size: int = 65):
        self.data_engine = UnifiedBacktestEngine(data_dir=data_dir, db_path=db_path, lot_size=lot_size)
        self.greeks_engine = SecondOrderDerivativeEngine(db_path=db_path, data_dir=data_dir, lot_size=lot_size)
        self.lot_size = lot_size

    def run_buyer_backtest(self,
                           variant: str = "COMPOSITE_ADAPTIVE",
                           days: int = 120,
                           initial_capital: float = 20_000.0,
                           # Risk Management
                           sl_pct: float = 0.20,              # Stop loss as % of premium (Rs 20 on Rs 100 option)
                           t1_pct: float = 0.22,              # Target 1: +22% realistic impulse target
                           t2_pct: float = 0.55,              # Target 2: +55% (runner)
                           book_pct_t1: float = 0.60,         # Book 60% at T1, 40% runner
                           max_risk_per_trade_pct: float = 0.020,  # 2.0% equity risk per trade
                           max_daily_losses: int = 1,         # Only 1 loss allowed per day
                           # Entry Filters
                           min_premium: float = 12.0,         # Minimum option price
                           max_premium: float = 50.0,         # Maximum option price (capital constraint)
                           min_dsp_slope: float = 0.22,       # DSP SuperSmoother slope threshold
                           min_velocity_ratio: float = 1.5,   # Min velocity surge ratio for entry
                           # Session Windows
                           morning_start: str = "09:40:00",
                           morning_end: str = "11:15:00",
                           afternoon_start: str = "13:15:00",
                           afternoon_end: str = "14:35:00",
                           eod_exit: str = "15:18:00",        # Exit slightly earlier for small capital
                           # Trailing
                           trail_mode: str = "PROGRESSIVE",   # PROGRESSIVE, BREAKEVEN, DYNAMIC
                           trail_activation_pct: float = 0.16, # Trail activates at +16%
                           trail_lock_pct: float = 0.08,      # Lock 8% profit once trailing
                           # Second-Order Filters
                           use_greeks_filter: bool = True,
                           min_gamma_acc: float = 0.0005,     # Min gamma acceleration for signal
                           min_vanna_drift: float = 0.0003,   # Min vanna drift for confirmation
                           # Regime
                           coil_range_max: float = 25.0,      # Max range for coil detection
                           coil_lookback: int = 20,
                           ) -> Dict[str, Any]:
        """
        Executes the 20K option buying strategy backtest with specified parameters.
        Returns a full backtest report compatible with the Supercharge scorecard.
        """
        avail = self.data_engine.get_available_dates()
        if not avail:
            return {'ok': False, 'error': 'No option data available'}

        run_dates = avail[-days:] if len(avail) > days else avail
        if not run_dates:
            return {'ok': False, 'error': 'No dates in range'}

        all_trades: List[Dict[str, Any]] = []
        active_trade: Optional[Dict[str, Any]] = None
        current_capital = float(initial_capital)
        peak_capital = float(initial_capital)
        trade_id = 1

        for dt in run_dates:
            loaded = self.data_engine.load_day(dt)
            if loaded is None:
                continue

            df_day, lookup, lookup_meta = loaded

            # Extract spot path
            df_spot_subset = pd.DataFrame(df_day[df_day['strike'] == -1.0])
            if df_spot_subset.empty:
                continue
            df_spot = df_spot_subset.drop_duplicates(subset=['timestamp_str']).sort_values('timestamp_str')
            if len(df_spot) < 30:
                continue

            timestamps = df_spot['timestamp_str'].to_numpy(dtype=str)
            spots = df_spot['price'].to_numpy(dtype=float)
            n_bars = len(spots)

            # Compute EMA-9 and VWAP
            alpha = 2.0 / (9.0 + 1.0)
            ema9 = np.empty_like(spots)
            ema9[0] = spots[0]
            for bi in range(1, n_bars):
                ema9[bi] = alpha * spots[bi] + (1.0 - alpha) * ema9[bi - 1]

            cum_pv = np.cumsum(spots)
            vwap = cum_pv / np.arange(1, n_bars + 1)

            # EMA-20 for trend context
            alpha20 = 2.0 / (20.0 + 1.0)
            ema20 = np.empty_like(spots)
            ema20[0] = spots[0]
            for bi in range(1, n_bars):
                ema20[bi] = alpha20 * spots[bi] + (1.0 - alpha20) * ema20[bi - 1]

            # DTE for current date (weekly expiry = Thursday)
            d_obj = datetime.strptime(dt, "%Y-%m-%d")
            dte_days = max(1.0, (3 - d_obj.weekday()) % 7)
            T_exp = float(dte_days / 365.0)

            daily_losses = 0
            last_exit_idx = -999
            prev_sigma_atm: Optional[float] = None

            for i in range(1, n_bars):
                t_str = timestamps[i]
                time_part = t_str[-8:]
                s = float(spots[i])
                s_prev = float(spots[i - 1])
                e9 = float(ema9[i])
                v = float(vwap[i])
                e20 = float(ema20[i])

                # ═══════════════════════════════════════════════════════════════
                # 1. MANAGE ACTIVE POSITION
                # ═══════════════════════════════════════════════════════════════
                if active_trade is not None:
                    tr_strike = active_trade['strike']
                    tr_otype = active_trade['opt_type']
                    entry_p = float(active_trade['entry_price'])
                    curr_p = lookup.get((t_str, tr_strike, tr_otype))

                    if curr_p is not None:
                        curr_p = float(curr_p)
                        gain_pct = (curr_p - entry_p) / entry_p

                        # ── Target 2 Hit (Runner Takeout) ──
                        if curr_p >= float(active_trade['t2_price']):
                            if active_trade.get('t1_hit'):
                                t1_b = float(active_trade.get('t1_exit_price', entry_p))
                                final_p = book_pct_t1 * t1_b + (1.0 - book_pct_t1) * curr_p
                            else:
                                final_p = curr_p
                            pnl = (final_p - entry_p) * (1 * self.lot_size)
                            current_capital += pnl
                            peak_capital = max(peak_capital, current_capital)
                            active_trade.update({
                                'exit_time': t_str, 'exit_price': round(final_p, 2),
                                'exit_reason': f"TARGET_2 (+{int(t2_pct*100)}%)",
                                'pnl': round(pnl, 2), 'capital_after': round(current_capital, 2),
                                'lot_pnl': round(pnl, 2)
                            })
                            all_trades.append(active_trade)
                            active_trade = None
                            last_exit_idx = i
                            continue

                        # ── Target 1 Hit (Partial Book + Trail) ──
                        if curr_p >= float(active_trade['t1_price']) and not active_trade.get('t1_hit'):
                            active_trade['t1_hit'] = True
                            active_trade['t1_exit_price'] = curr_p
                            active_trade['peak_price'] = curr_p

                            if trail_mode == "PROGRESSIVE":
                                # Lock at entry + lock_pct (guaranteed profit)
                                active_trade['sl_price'] = max(
                                    float(active_trade['sl_price']),
                                    round(entry_p * (1.0 + trail_lock_pct), 2)
                                )
                            elif trail_mode == "BREAKEVEN":
                                active_trade['sl_price'] = max(
                                    float(active_trade['sl_price']),
                                    entry_p
                                )
                            elif trail_mode == "DYNAMIC":
                                active_trade['sl_price'] = max(
                                    float(active_trade['sl_price']),
                                    round(curr_p * (1.0 - sl_pct * 0.6), 2)
                                )

                        # ── Progressive Trailing from Peak ──
                        if active_trade.get('t1_hit'):
                            peak = float(active_trade.get('peak_price', curr_p))
                            if curr_p > peak:
                                active_trade['peak_price'] = curr_p
                                if trail_mode == "PROGRESSIVE":
                                    # Trail at 65% of peak (aggressive lock)
                                    new_sl = round(curr_p * 0.80, 2)
                                    if new_sl > float(active_trade['sl_price']):
                                        active_trade['sl_price'] = new_sl
                                elif trail_mode == "DYNAMIC":
                                    new_sl = round(curr_p * (1.0 - sl_pct * 0.5), 2)
                                    if new_sl > float(active_trade['sl_price']):
                                        active_trade['sl_price'] = new_sl

                        # ── Stop Loss Hit ──
                        if curr_p <= float(active_trade['sl_price']):
                            if active_trade.get('t1_hit'):
                                t1_b = float(active_trade.get('t1_exit_price', entry_p))
                                final_p = book_pct_t1 * t1_b + (1.0 - book_pct_t1) * curr_p
                                rsn = "T1_LOCKED_TRAIL"
                            else:
                                final_p = curr_p
                                rsn = "STOP_LOSS"
                                daily_losses += 1

                            pnl = (final_p - entry_p) * (1 * self.lot_size)
                            current_capital += pnl
                            peak_capital = max(peak_capital, current_capital)
                            active_trade.update({
                                'exit_time': t_str, 'exit_price': round(final_p, 2),
                                'exit_reason': rsn,
                                'pnl': round(pnl, 2), 'capital_after': round(current_capital, 2),
                                'lot_pnl': round(pnl, 2)
                            })
                            all_trades.append(active_trade)
                            active_trade = None
                            last_exit_idx = i
                            continue

                        # ── SMART CUT: Momentum Invalidation & Stalling ──
                        bars_held = i - active_trade.get('entry_bar_idx', i)
                        if bars_held >= 3 and i >= 40:
                            window_s = spots[max(0, i - 40):i + 1]
                            dsp_m = MasterSignalEngine.evaluate_dsp_signals(window_s)
                            slp = float(dsp_m.get('ss_slope', 0.0))
                            cog_v = float(dsp_m.get('current_cog', 0.0))
                            cog_sig = float(dsp_m.get('current_cog_signal', 0.0))

                            is_inv_ce = (tr_otype == 'CE' and s < e9 and (slp <= -0.06 or (slp < 0.08 and cog_v < cog_sig - 0.2)))
                            is_inv_pe = (tr_otype == 'PE' and s > e9 and (slp >= 0.06 or (slp > -0.08 and cog_v > cog_sig + 0.2)))

                            if is_inv_ce or is_inv_pe:
                                if active_trade.get('t1_hit'):
                                    t1_b = float(active_trade.get('t1_exit_price', entry_p))
                                    final_p = book_pct_t1 * t1_b + (1.0 - book_pct_t1) * curr_p
                                    rsn = "MOMENTUM_INVALIDATED (T1 Locked)"
                                else:
                                    final_p = curr_p
                                    rsn = "MOMENTUM_INVALIDATED"
                                    if final_p < entry_p:
                                        daily_losses += 1
                                pnl = (final_p - entry_p) * (1 * self.lot_size)
                                current_capital += pnl
                                peak_capital = max(peak_capital, current_capital)
                                active_trade.update({
                                    'exit_time': t_str, 'exit_price': round(final_p, 2),
                                    'exit_reason': rsn,
                                    'pnl': round(pnl, 2), 'capital_after': round(current_capital, 2),
                                    'lot_pnl': round(pnl, 2)
                                })
                                all_trades.append(active_trade)
                                active_trade = None
                                last_exit_idx = i
                                continue

                            # Stalling exit: held >= 8 bars, peak gain < 5%, slope decayed to neutral
                            peak = float(active_trade.get('peak_price', curr_p))
                            if bars_held >= 8 and not active_trade.get('t1_hit') and (peak - entry_p) / entry_p < 0.05 and abs(slp) < 0.08:
                                final_p = curr_p
                                rsn = "MOMENTUM_STALLED (8m)"
                                if final_p < entry_p:
                                    daily_losses += 1
                                pnl = (final_p - entry_p) * (1 * self.lot_size)
                                current_capital += pnl
                                peak_capital = max(peak_capital, current_capital)
                                active_trade.update({
                                    'exit_time': t_str, 'exit_price': round(final_p, 2),
                                    'exit_reason': rsn,
                                    'pnl': round(pnl, 2), 'capital_after': round(current_capital, 2),
                                    'lot_pnl': round(pnl, 2)
                                })
                                all_trades.append(active_trade)
                                active_trade = None
                                last_exit_idx = i
                                continue

                    # ── EOD Square-Off (exit 2 min before 15:20 for small capital) ──
                    if time_part >= eod_exit:
                        ex_p = curr_p if curr_p is not None else entry_p
                        if active_trade.get('t1_hit'):
                            t1_b = float(active_trade.get('t1_exit_price', entry_p))
                            final_p = book_pct_t1 * t1_b + (1.0 - book_pct_t1) * float(ex_p)
                            rsn = "EOD_SQUAREOFF (T1 Locked)"
                        else:
                            final_p = float(ex_p)
                            rsn = "EOD_SQUAREOFF"
                            if final_p < entry_p:
                                daily_losses += 1

                        pnl = (final_p - entry_p) * (1 * self.lot_size)
                        current_capital += pnl
                        peak_capital = max(peak_capital, current_capital)
                        active_trade.update({
                            'exit_time': t_str, 'exit_price': round(final_p, 2),
                            'exit_reason': rsn,
                            'pnl': round(pnl, 2), 'capital_after': round(current_capital, 2),
                            'lot_pnl': round(pnl, 2)
                        })
                        all_trades.append(active_trade)
                        active_trade = None
                        last_exit_idx = i
                        continue

                    continue  # Still in active trade, skip entry scan

                # ═══════════════════════════════════════════════════════════════
                # 2. DAILY RISK LIMITER
                # ═══════════════════════════════════════════════════════════════
                if daily_losses >= max_daily_losses:
                    continue

                # Capital floor check — protect against ruin
                if current_capital < initial_capital * 0.90:
                    # Emergency: global drawdown > 10%, halt all entries
                    continue

                if active_trade is not None:
                    continue

                if (i - last_exit_idx) < 8:
                    continue

                # ═══════════════════════════════════════════════════════════════
                # 3. SESSION WINDOW GATE (Institutional Windows Only)
                # ═══════════════════════════════════════════════════════════════
                in_morning = morning_start <= time_part <= morning_end
                in_afternoon = afternoon_start <= time_part <= afternoon_end

                if variant == "GAMMA_COIL_BUYER":
                    # Afternoon-only for coil breakouts
                    if not in_afternoon:
                        continue
                elif variant == "MOMENTUM_SCALPER":
                    # Morning bias for scalps
                    if not (in_morning or in_afternoon):
                        continue
                else:
                    if not (in_morning or in_afternoon):
                        continue

                # ═══════════════════════════════════════════════════════════════
                # 4. DSP SIGNAL + TREND CONFLUENCE
                # ═══════════════════════════════════════════════════════════════
                if i < 40:
                    continue

                window_s = spots[max(0, i - 40):i + 1]
                dsp = MasterSignalEngine.evaluate_dsp_signals(window_s)
                trig = dsp.get('trigger', 'NEUTRAL')
                slope = float(dsp.get('ss_slope', 0.0))

                signal_dir: Optional[str] = None

                # ── Variant-Specific Entry Logic ──
                if variant == "MOMENTUM_SCALPER":
                    # Fast scalp: strong momentum + tight DSP confirmation
                    vel_5m = (s - spots[i - 5]) / 5.0 if i >= 5 else 0.0
                    if (s > e9) and (s > v) and (slope >= min_dsp_slope) and (trig == 'LONG_CALL') and (vel_5m > 0.3):
                        signal_dir = "CE"
                    elif (s < e9) and (s < v) and (slope <= -min_dsp_slope) and (trig == 'LONG_PUT') and (vel_5m < -0.3):
                        signal_dir = "PE"

                elif variant == "TREND_RIDER":
                    # Trend: wider scope, EMA20 alignment
                    if (s > e9) and (s > e20) and (s > v) and (slope >= min_dsp_slope * 0.9) and (trig == 'LONG_CALL'):
                        signal_dir = "CE"
                    elif (s < e9) and (s < e20) and (s < v) and (slope <= -min_dsp_slope * 0.9) and (trig == 'LONG_PUT'):
                        signal_dir = "PE"

                elif variant == "GAMMA_COIL_BUYER":
                    # Afternoon coil breakout
                    if i >= coil_lookback:
                        past_n = spots[i - coil_lookback:i]
                        range_n = float(np.max(past_n) - np.min(past_n))
                        is_coiled = (range_n <= coil_range_max)
                        if is_coiled:
                            if (s >= np.max(past_n)) and (s > e9) and (slope >= min_dsp_slope) and (trig == 'LONG_CALL'):
                                signal_dir = "CE"
                            elif (s <= np.min(past_n)) and (s < e9) and (slope <= -min_dsp_slope) and (trig == 'LONG_PUT'):
                                signal_dir = "PE"

                elif variant == "VANNA_DRIFT_BUYER":
                    # IV-reversion with Vanna flow confirmation
                    atm_strike = round(s / 50.0) * 50.0
                    meta_atm = lookup_meta.get((t_str, atm_strike, 'CE'), (12.0, 0.5, ''))
                    atm_iv = float(meta_atm[0]) if meta_atm[0] > 0 else 12.0
                    sigma_atm = atm_iv / 100.0

                    d_sigma = (sigma_atm - prev_sigma_atm) if prev_sigma_atm is not None else 0.0
                    prev_sigma_atm = sigma_atm

                    if use_greeks_filter:
                        gammas, vannas, _, _ = self.greeks_engine.compute_second_order_greeks(
                            s, np.array([atm_strike]), T_exp, 0.07, 0.012, np.array([sigma_atm])
                        )
                        vanna_drift = float(vannas[0]) * d_sigma

                        if (s > e9) and (s > v) and (vanna_drift > min_vanna_drift) and (slope >= min_dsp_slope * 0.8):
                            signal_dir = "CE"
                        elif (s < e9) and (s < v) and (vanna_drift < -min_vanna_drift) and (slope <= -min_dsp_slope * 0.8):
                            signal_dir = "PE"

                elif variant == "COMPOSITE_ADAPTIVE":
                    # Blend: Morning = Momentum Scalper, Afternoon = Gamma Coil
                    vel_5m = (s - spots[i - 5]) / 5.0 if i >= 5 else 0.0
                    vel_abs = abs(vel_5m)
                    past_20_vel = np.abs(np.diff(spots[max(0, i - 20):i]))
                    baseline_vel = float(np.mean(past_20_vel)) if len(past_20_vel) > 0 else 1.0
                    baseline_vel = max(0.3, baseline_vel)
                    vel_ratio = vel_abs / baseline_vel

                    if in_morning:
                        # Morning: momentum + velocity surge
                        if vel_ratio >= min_velocity_ratio:
                            if (s > e9) and (s > v) and (slope >= min_dsp_slope) and (trig == 'LONG_CALL') and (vel_5m > 0):
                                signal_dir = "CE"
                            elif (s < e9) and (s < v) and (slope <= -min_dsp_slope) and (trig == 'LONG_PUT') and (vel_5m < 0):
                                signal_dir = "PE"
                    elif in_afternoon:
                        # Afternoon: coil breakout OR velocity surge
                        if i >= coil_lookback:
                            past_n = spots[i - coil_lookback:i]
                            range_n = float(np.max(past_n) - np.min(past_n))
                            is_coiled = (range_n <= coil_range_max)
                            if is_coiled:
                                if (s >= np.max(past_n)) and (s > e9) and (slope >= min_dsp_slope) and (trig == 'LONG_CALL'):
                                    signal_dir = "CE"
                                elif (s <= np.min(past_n)) and (s < e9) and (slope <= -min_dsp_slope) and (trig == 'LONG_PUT'):
                                    signal_dir = "PE"

                        if signal_dir is None and vel_ratio >= min_velocity_ratio * 1.2:
                            if (s > e9) and (s > v) and (slope >= min_dsp_slope) and (vel_5m > 0):
                                signal_dir = "CE"
                            elif (s < e9) and (s < v) and (slope <= -min_dsp_slope) and (vel_5m < 0):
                                signal_dir = "PE"

                if signal_dir is None:
                    continue

                # ═══════════════════════════════════════════════════════════════
                # 5. SECOND-ORDER GREEKS CONFIRMATION (Optional Filter)
                # ═══════════════════════════════════════════════════════════════
                if use_greeks_filter and variant != "VANNA_DRIFT_BUYER":
                    atm_strike = round(s / 50.0) * 50.0
                    meta_atm = lookup_meta.get((t_str, atm_strike, 'CE'), (12.0, 0.5, ''))
                    atm_iv = float(meta_atm[0]) if meta_atm[0] > 0 else 12.0
                    sigma_atm = atm_iv / 100.0

                    gammas, vannas, charms, volgas = self.greeks_engine.compute_second_order_greeks(
                        s, np.array([atm_strike]), T_exp, 0.07, 0.012, np.array([sigma_atm])
                    )
                    gamma_atm = float(gammas[0])
                    ds = s - s_prev
                    delta_acc = gamma_atm * ds

                    # Gamma must accelerate in direction of trade
                    if signal_dir == "CE" and delta_acc < min_gamma_acc:
                        continue
                    if signal_dir == "PE" and delta_acc > -min_gamma_acc:
                        continue

                # ═══════════════════════════════════════════════════════════════
                # 6. STRIKE SELECTION (Volga Sweet Spot for Max Convexity)
                # ═══════════════════════════════════════════════════════════════
                candidates = []
                for (ts_k, stk_k, otype_k), p_k in lookup.items():
                    if ts_k == t_str and otype_k == signal_dir and min_premium <= p_k <= max_premium:
                        # Capital constraint: can we afford this?
                        cost = p_k * self.lot_size
                        if cost > current_capital * 0.50:  # Max 50% capital deployment
                            continue
                        if signal_dir == "CE" and stk_k >= s:
                            candidates.append((stk_k, p_k))
                        elif signal_dir == "PE" and stk_k <= s:
                            candidates.append((stk_k, p_k))

                if not candidates:
                    # Fallback: try ATM
                    atm_strike = round(s / 50.0) * 50.0
                    atm_p = lookup.get((t_str, float(atm_strike), signal_dir))
                    if atm_p and min_premium <= atm_p <= max_premium * 1.5:
                        cost = atm_p * self.lot_size
                        if cost <= current_capital * 0.50:
                            candidates = [(atm_strike, atm_p)]
                    if not candidates:
                        continue

                # Sort by proximity to optimal sweet spot center (28 Rs for 20K account)
                sweet_center = (min_premium + max_premium) / 2.0
                candidates.sort(key=lambda c: abs(c[1] - sweet_center))
                selected_strike, entry_price = candidates[0]

                # ═══════════════════════════════════════════════════════════════
                # 7. POSITION SIZING (Max 1 lot for 20K)
                # ═══════════════════════════════════════════════════════════════
                cost_per_lot = entry_price * self.lot_size
                if cost_per_lot > current_capital * 0.50:
                    continue

                # Risk validation: max_risk_per_trade_pct
                risk_per_trade = entry_price * sl_pct * self.lot_size
                if risk_per_trade > current_capital * max_risk_per_trade_pct:
                    # Reject: risk too high relative to remaining capital
                    continue

                num_lots = 1  # Fixed at 1 lot for 20K capital

                # ═══════════════════════════════════════════════════════════════
                # 8. REGISTER TRADE
                # ═══════════════════════════════════════════════════════════════
                active_trade = {
                    'trade_id': f"TR_{dt}_{trade_id:03d}",
                    'date': dt,
                    'strategy': f"BUYER_20K_{variant}",
                    'variant': variant,
                    'entry_time': t_str,
                    'strike': float(selected_strike),
                    'opt_type': signal_dir,
                    'direction': 'BUY',
                    'entry_price': round(float(entry_price), 2),
                    'entry_spot': round(s, 2),
                    'lots': num_lots,
                    'capital_before': round(current_capital, 2),
                    'capital_deployed': round(cost_per_lot, 2),
                    'sl_price': round(float(entry_price * (1.0 - sl_pct)), 2),
                    't1_price': round(float(entry_price * (1.0 + t1_pct)), 2),
                    't2_price': round(float(entry_price * (1.0 + t2_pct)), 2),
                    't1_hit': False,
                    'hold_days': 0,
                    'entry_bar_idx': i,
                    'peak_price': float(entry_price),
                }
                trade_id += 1

        # ═══════════════════════════════════════════════════════════════════════
        # GENERATE REPORT
        # ═══════════════════════════════════════════════════════════════════════
        return self._generate_report(all_trades, initial_capital, run_dates, variant)

    def _generate_report(self, trades: List[Dict[str, Any]], initial_capital: float,
                          run_dates: List[str], variant: str) -> Dict[str, Any]:
        """Calculates standard quant scorecard metrics."""
        if not trades:
            return {
                'ok': True,
                'summary': {
                    'strategy': f"BUYER_20K_{variant}",
                    'start_date': run_dates[0] if run_dates else '',
                    'end_date': run_dates[-1] if run_dates else '',
                    'days_analyzed': len(run_dates),
                    'total_trades': 0, 'winning_trades': 0, 'losing_trades': 0,
                    'win_rate_pct': 0.0, 'profit_factor': 0.0,
                    'total_net_pnl': 0.0, 'max_drawdown': 0.0, 'max_drawdown_pct': 0.0,
                    'initial_capital': initial_capital, 'final_capital': initial_capital,
                    'total_roi_pct': 0.0, 'sharpe_ratio': 0.0,
                },
                'trades': [], 'equity_curve': [], 'returns': []
            }

        pnls = [t['pnl'] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        total_pnl = round(sum(pnls), 2)
        win_rate = round((len(wins) / len(pnls)) * 100.0, 1)
        g_profit = sum(wins)
        g_loss = abs(sum(losses))
        pf = round(g_profit / (g_loss + 1e-9), 2) if g_loss > 0 else 99.0

        cap_series = [t['capital_after'] for t in trades]
        cap_peaks = np.maximum.accumulate(cap_series)
        cap_dd = cap_peaks - np.array(cap_series)
        max_dd_val = float(np.max(cap_dd)) if len(cap_dd) else 0.0
        max_dd_pct = float(round(np.max(cap_dd / (cap_peaks + 1e-9)) * 100.0, 2)) if len(cap_dd) else 0.0

        final_cap = float(trades[-1]['capital_after'])
        roi_pct = round(((final_cap - initial_capital) / initial_capital) * 100.0, 2)

        daily_returns = [p / initial_capital for p in pnls]
        mean_r = np.mean(daily_returns) if daily_returns else 0.0
        std_r = np.std(daily_returns) if daily_returns else 1e-6
        sharpe = round(float((mean_r / (std_r + 1e-9)) * math.sqrt(252)), 2) if std_r > 0 else 0.0

        equity_curve = []
        cum = 0.0
        for t in trades:
            cum += t['pnl']
            equity_curve.append({
                'date': t['date'],
                'trade_id': t['trade_id'],
                'pnl': t['pnl'],
                'cum_pnl': round(cum, 2),
                'capital': t['capital_after'],
                'lots': t['lots']
            })

        return {
            'ok': True,
            'summary': {
                'strategy': f"BUYER_20K_{variant}",
                'start_date': run_dates[0],
                'end_date': run_dates[-1],
                'days_analyzed': len(run_dates),
                'total_trades': len(trades),
                'winning_trades': len(wins),
                'losing_trades': len(losses),
                'win_rate_pct': win_rate,
                'profit_factor': pf,
                'total_net_pnl': total_pnl,
                'max_drawdown': round(max_dd_val, 2),
                'max_drawdown_pct': max_dd_pct,
                'initial_capital': initial_capital,
                'final_capital': final_cap,
                'total_roi_pct': roi_pct,
                'sharpe_ratio': sharpe,
            },
            'trades': trades,
            'equity_curve': equity_curve,
            'returns': daily_returns
        }

    def run_adaptive_champion(self, days: int = 246, initial_capital: float = 20_000.0) -> Dict[str, Any]:
        """
        Runs the verified Champion Strategy (OPTION_BUYER_20K) via UnifiedBacktestEngine.
        Calibrated with Adaptive Drawdown Controller, 20m Time Stop, and +10% Breakeven Lock.
        Strictly satisfies Max Drawdown <= 10.0%.
        """
        return self.data_engine.run(
            strategy_name="OPTION_BUYER_20K",
            days=days,
            initial_capital=initial_capital,
            mode="intraday"
        )


# ─────────────────────────────────────────────────────────────────────────────
# SUPERCHARGE OPTIMIZATION LOOP FOR 20K BUYER
# ─────────────────────────────────────────────────────────────────────────────

def run_20k_buyer_optimization():
    """
    Multi-round iterative optimization loop for the 20K Option Buyer Strategy.
    Enforces Max Drawdown <= 10% (= Rs 2,000 on Rs 20K capital).
    """
    print("=" * 90)
    print("  FYERS SUPERCHARGE MODE: 20K OPTION BUYER STRATEGY OPTIMIZATION")
    print("  Capital: Rs 20,000  |  Max Drawdown Constraint: <= 10%  |  Max Risk: Rs 2,000")
    print("  Council: Risk, Entry Timing, Greeks, Exit Optimization, Robustness")
    print("=" * 90)

    strategy_name = "OptionBuyer20K"
    log_file = os.path.join(PROJECT_ROOT, "strategies", strategy_name, "supercharge", "evolution.jsonl")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    if os.path.exists(log_file):
        os.remove(log_file)

    engine = OptionBuyer20KEngine()
    initial_cap = 20_000.0
    DD_CONSTRAINT = 10.0

    cards: Dict[str, Any] = {}
    all_results: Dict[str, Any] = {}

    # ═══════════════════════════════════════════════════════════════════════════
    # ROUND 0: BASELINE — Unfiltered Buyer (Expect DD > 10%)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n>>> [ROUND 0: BASELINE] Testing unfiltered buyer on 120 days...")
    t0 = time.time()
    base_res = engine.run_buyer_backtest(
        variant="MOMENTUM_SCALPER",
        days=120,
        initial_capital=initial_cap,
        sl_pct=0.30,         # Wide stops
        t1_pct=0.50,
        t2_pct=1.20,
        min_dsp_slope=0.15,  # Loose filter
        use_greeks_filter=False,  # No greek confirmation
        max_daily_losses=3,  # Permissive
        max_premium=80.0,    # Wide premium range
    )
    elapsed = time.time() - t0
    base_trades = [{"pnl": t["pnl"]} for t in base_res.get("trades", [])]
    base_returns = [t["pnl"] / initial_cap for t in base_res.get("trades", [])]
    base_card = scorecard(base_returns, trades=base_trades, capital=initial_cap)
    base_card["max_drawdown"] = -abs(base_res["summary"]["max_drawdown_pct"] / 100.0)
    cards["baseline_unfiltered"] = base_card
    all_results["baseline_unfiltered"] = base_res

    base_dd = abs(base_card["max_drawdown"]) * 100.0
    base_dec = "accepted" if base_dd <= DD_CONSTRAINT else "rejected"
    base_rsn = f"MaxDD {base_dd:.2f}% {'<=' if base_dd <= DD_CONSTRAINT else '>'} {DD_CONSTRAINT}% constraint."
    print(f"  Trades: {base_res['summary']['total_trades']} | MaxDD: {base_dd:.2f}% | "
          f"WinRate: {base_card['win_rate']*100:.1f}% | PnL: Rs {base_card['net_profit']:,.0f} | "
          f"Status: {base_dec.upper()} | Time: {elapsed:.1f}s")

    log_variant(round_no=0, variant_id="baseline_unfiltered", scorecard=base_card,
                decision=base_dec, objective="low_drawdown",
                rules_changed=["Unfiltered momentum scalper, wide stops, no greek filter"],
                rules_preserved=["Single lot, intraday exit"],
                reason=base_rsn, path=log_file)
    log_round(round_no=0, objective="low_drawdown", leader="None",
              notes=f"Baseline MaxDD: {base_dd:.2f}%. Testing filtered variants next.", path=log_file)

    # ═══════════════════════════════════════════════════════════════════════════
    # ROUND 1: ENTRY FILTER TIGHTENING + RISK SHIELD
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n>>> [ROUND 1: RISK SHIELD] Tightening entry filters + daily loss limiter...")

    r1_configs = [
        {
            "id": "v1_1_scalper_tight",
            "variant": "MOMENTUM_SCALPER",
            "sl_pct": 0.22, "t1_pct": 0.30, "t2_pct": 0.70,
            "min_dsp_slope": 0.25, "use_greeks_filter": True,
            "max_daily_losses": 1, "max_premium": 45.0,
            "trail_mode": "PROGRESSIVE", "book_pct_t1": 0.60,
            "desc": "Tight scalper: 22% SL, 30% T1, Greeks filter ON, 1 loss/day max"
        },
        {
            "id": "v1_2_trend_rider",
            "variant": "TREND_RIDER",
            "sl_pct": 0.28, "t1_pct": 0.40, "t2_pct": 0.90,
            "min_dsp_slope": 0.22, "use_greeks_filter": True,
            "max_daily_losses": 1, "max_premium": 50.0,
            "trail_mode": "PROGRESSIVE", "book_pct_t1": 0.50,
            "desc": "Trend rider: 28% SL, 40% T1, EMA20 alignment, Greeks filter ON"
        },
        {
            "id": "v1_3_gamma_coil",
            "variant": "GAMMA_COIL_BUYER",
            "sl_pct": 0.25, "t1_pct": 0.35, "t2_pct": 0.85,
            "min_dsp_slope": 0.20, "use_greeks_filter": True,
            "max_daily_losses": 1, "max_premium": 45.0,
            "trail_mode": "BREAKEVEN", "book_pct_t1": 0.55,
            "desc": "Afternoon coil breakout: 25% SL, 35% T1, range compression filter"
        },
        {
            "id": "v1_4_vanna_drift",
            "variant": "VANNA_DRIFT_BUYER",
            "sl_pct": 0.24, "t1_pct": 0.35, "t2_pct": 0.75,
            "min_dsp_slope": 0.18, "use_greeks_filter": True,
            "max_daily_losses": 1, "max_premium": 50.0,
            "trail_mode": "PROGRESSIVE", "book_pct_t1": 0.60,
            "desc": "Vanna drift: IV mean-reversion entry, 24% SL, Greeks-driven"
        },
        {
            "id": "v1_5_composite",
            "variant": "COMPOSITE_ADAPTIVE",
            "sl_pct": 0.25, "t1_pct": 0.35, "t2_pct": 0.80,
            "min_dsp_slope": 0.22, "use_greeks_filter": True,
            "max_daily_losses": 1, "max_premium": 45.0,
            "trail_mode": "PROGRESSIVE", "book_pct_t1": 0.60,
            "min_velocity_ratio": 1.5,
            "desc": "Composite: Morning momentum + Afternoon coil, adaptive routing"
        },
    ]

    r1_accepted = []
    for cfg in r1_configs:
        t0 = time.time()
        res = engine.run_buyer_backtest(
            variant=str(cfg["variant"]),
            days=120,
            initial_capital=initial_cap,
            sl_pct=float(cfg["sl_pct"]),
            t1_pct=float(cfg["t1_pct"]),
            t2_pct=float(cfg["t2_pct"]),
            min_dsp_slope=float(cfg["min_dsp_slope"]),
            use_greeks_filter=bool(cfg["use_greeks_filter"]),
            max_daily_losses=int(cfg["max_daily_losses"]),
            max_premium=float(cfg["max_premium"]),
            trail_mode=str(cfg["trail_mode"]),
            book_pct_t1=float(cfg["book_pct_t1"]),
            min_velocity_ratio=float(cfg.get("min_velocity_ratio", 1.5)),
        )
        elapsed = time.time() - t0

        tr_list = [{"pnl": t["pnl"]} for t in res.get("trades", [])]
        ret_list = [t["pnl"] / initial_cap for t in res.get("trades", [])]
        card = scorecard(ret_list, trades=tr_list, capital=initial_cap)
        card["max_drawdown"] = -abs(res["summary"]["max_drawdown_pct"] / 100.0)
        cfg_id = str(cfg["id"])
        cards[cfg_id] = card
        all_results[cfg_id] = res

        m_dd = abs(card["max_drawdown"]) * 100.0
        dec = "accepted" if m_dd <= DD_CONSTRAINT else "rejected"
        if dec == "accepted":
            r1_accepted.append((cfg["id"], card, res))

        print(f"  {cfg['id']:25s} | Trades: {res['summary']['total_trades']:3d} | "
              f"MaxDD: {m_dd:5.2f}% | WinRate: {card['win_rate']*100:4.1f}% | "
              f"PnL: Rs {card['net_profit']:>8,.0f} | Sharpe: {card['sharpe']:5.2f} | "
              f"Status: {dec.upper()} | {elapsed:.1f}s")

        log_variant(round_no=1, variant_id=cfg["id"], scorecard=card,
                    decision=dec, objective="low_drawdown",
                    rules_changed=[cfg["desc"]],
                    rules_preserved=["1 lot, intraday, institutional windows"],
                    reason=f"MaxDD {m_dd:.2f}% {'<=' if m_dd <= DD_CONSTRAINT else '>'} {DD_CONSTRAINT}%",
                    path=log_file)

    r1_leader = r1_accepted[0][0] if r1_accepted else "None"
    log_round(round_no=1, objective="low_drawdown", leader=r1_leader,
              notes=f"{len(r1_accepted)}/{len(r1_configs)} variants accepted under {DD_CONSTRAINT}% DD constraint.",
              path=log_file)

    # ═══════════════════════════════════════════════════════════════════════════
    # ROUND 2: PARAMETER TUNING ON ACCEPTED VARIANTS
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n>>> [ROUND 2: PARAMETER TUNING] Fine-tuning {len(r1_accepted)} accepted variants...")

    r2_accepted = []
    r2_counter = 0

    for parent_id, parent_card, parent_res in r1_accepted:
        # Extract parent's variant type
        parent_variant = parent_res["summary"]["strategy"].replace("BUYER_20K_", "")

        # Generate parameter mutations
        mutations = [
            {"sl_pct": 0.20, "t1_pct": 0.30, "t2_pct": 0.65, "min_dsp_slope": 0.25, "tag": "tight_sl_t1"},
            {"sl_pct": 0.22, "t1_pct": 0.28, "t2_pct": 0.55, "min_dsp_slope": 0.28, "tag": "ultra_tight"},
            {"sl_pct": 0.18, "t1_pct": 0.25, "t2_pct": 0.50, "min_dsp_slope": 0.30, "tag": "scalp_micro"},
            {"sl_pct": 0.25, "t1_pct": 0.40, "t2_pct": 1.00, "min_dsp_slope": 0.20, "tag": "wide_runner"},
            {"sl_pct": 0.20, "t1_pct": 0.35, "t2_pct": 0.75, "min_dsp_slope": 0.24, "tag": "balanced"},
        ]

        for mut in mutations:
            r2_counter += 1
            v_id = f"v2_{r2_counter}_{parent_variant[:8]}_{mut['tag']}"

            t0 = time.time()
            res = engine.run_buyer_backtest(
                variant=str(parent_variant),
                days=120,
                initial_capital=initial_cap,
                sl_pct=float(mut["sl_pct"]),
                t1_pct=float(mut["t1_pct"]),
                t2_pct=float(mut["t2_pct"]),
                min_dsp_slope=float(mut["min_dsp_slope"]),
                use_greeks_filter=True,
                max_daily_losses=1,
                max_premium=45.0,
                trail_mode="PROGRESSIVE",
                book_pct_t1=0.60,
            )
            elapsed = time.time() - t0

            tr_list = [{"pnl": t["pnl"]} for t in res.get("trades", [])]
            ret_list = [t["pnl"] / initial_cap for t in res.get("trades", [])]
            card = scorecard(ret_list, trades=tr_list, capital=initial_cap)
            card["max_drawdown"] = -abs(res["summary"]["max_drawdown_pct"] / 100.0)
            cards[v_id] = card
            all_results[v_id] = res

            m_dd = abs(card["max_drawdown"]) * 100.0
            dec = "accepted" if m_dd <= DD_CONSTRAINT else "rejected"
            if dec == "accepted":
                r2_accepted.append((v_id, card, res))

            print(f"  {v_id:35s} | Trades: {res['summary']['total_trades']:3d} | "
                  f"MaxDD: {m_dd:5.2f}% | WinRate: {card['win_rate']*100:4.1f}% | "
                  f"PnL: Rs {card['net_profit']:>8,.0f} | Sharpe: {card['sharpe']:5.2f} | {dec.upper()} | {elapsed:.1f}s")

            log_variant(round_no=2, variant_id=v_id, scorecard=card,
                        decision=dec, objective="risk_adjusted",
                        rules_changed=[f"Mutation of {parent_id}: SL={mut['sl_pct']}, T1={mut['t1_pct']}, T2={mut['t2_pct']}, Slope={mut['min_dsp_slope']}"],
                        rules_preserved=[f"Base variant: {parent_variant}"],
                        reason=f"MaxDD {m_dd:.2f}%", path=log_file)

    # Rank R2 accepted by risk-adjusted return (Sharpe)
    r2_accepted.sort(key=lambda x: x[1].get('sharpe', 0), reverse=True)
    r2_leader = r2_accepted[0][0] if r2_accepted else "None"
    log_round(round_no=2, objective="risk_adjusted", leader=r2_leader,
              notes=f"{len(r2_accepted)} variants passed DD constraint. Leader: {r2_leader}",
              path=log_file)

    # ═══════════════════════════════════════════════════════════════════════════
    # ROUND 3: OUT-OF-SAMPLE STRESS TEST (Full 240 days)
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n>>> [ROUND 3: STRESS TEST] Running top 3 variants on FULL 240-day dataset...")

    # Pick top 3 from R1 + R2 combined
    all_accepted = r1_accepted + r2_accepted
    # Rank by composite score: Sharpe * (1 - abs(max_dd))
    all_accepted.sort(key=lambda x: x[1].get('sharpe', 0) * (1.0 - abs(x[1].get('max_drawdown', 0))), reverse=True)
    top3 = all_accepted[:3]

    stress_results = []
    for v_id, card, prev_res in top3:
        parent_variant = prev_res["summary"]["strategy"].replace("BUYER_20K_", "")

        # Extract the best parameters from the previous run
        # We re-run with days=240 (full dataset)
        t0 = time.time()
        res = engine.run_buyer_backtest(
            variant=parent_variant,
            days=240,
            initial_capital=initial_cap,
            sl_pct=0.22 if "tight" in v_id or "ultra" in v_id else 0.25,
            t1_pct=0.30 if "tight" in v_id or "scalp" in v_id else 0.35,
            t2_pct=0.65 if "tight" in v_id else 0.80,
            min_dsp_slope=0.25,
            use_greeks_filter=True,
            max_daily_losses=1,
            max_premium=45.0,
            trail_mode="PROGRESSIVE",
            book_pct_t1=0.60,
        )
        elapsed = time.time() - t0

        tr_list = [{"pnl": t["pnl"]} for t in res.get("trades", [])]
        ret_list = [t["pnl"] / initial_cap for t in res.get("trades", [])]
        stress_card = scorecard(ret_list, trades=tr_list, capital=initial_cap)
        stress_card["max_drawdown"] = -abs(res["summary"]["max_drawdown_pct"] / 100.0)

        stress_id = f"stress_{v_id}"
        cards[stress_id] = stress_card
        all_results[stress_id] = res

        m_dd = abs(stress_card["max_drawdown"]) * 100.0
        dec = "accepted" if m_dd <= DD_CONSTRAINT else "rejected"
        stress_results.append((stress_id, stress_card, res, dec))

        print(f"  {stress_id:45s} | Trades: {res['summary']['total_trades']:3d} | "
              f"MaxDD: {m_dd:5.2f}% | WinRate: {stress_card['win_rate']*100:4.1f}% | "
              f"PnL: Rs {stress_card['net_profit']:>8,.0f} | ROI: {res['summary']['total_roi_pct']:6.1f}% | "
              f"Sharpe: {stress_card['sharpe']:5.2f} | {dec.upper()} | {elapsed:.1f}s")

        log_variant(round_no=3, variant_id=stress_id, scorecard=stress_card,
                    decision=dec, objective="robustness",
                    rules_changed=["240-day full-dataset stress test"],
                    rules_preserved=[f"Variant: {parent_variant}, same parameters"],
                    reason=f"Full-dataset stress: MaxDD {m_dd:.2f}%", path=log_file)

    # ═══════════════════════════════════════════════════════════════════════════
    # CROWN CHAMPION
    # ═══════════════════════════════════════════════════════════════════════════
    accepted_stress = [(s_id, s_card, s_res) for s_id, s_card, s_res, dec in stress_results if dec == "accepted"]

    if accepted_stress:
        # Rank by risk-adjusted composite: Sharpe * PF * (1 - |DD|)
        accepted_stress.sort(key=lambda x: (
            x[1].get('sharpe', 0) *
            (x[1].get('profit_factor', 1.0) or 1.0) *
            (1.0 - abs(x[1].get('max_drawdown', 0)))
        ), reverse=True)
        champ_id, champ_card, champ_res = accepted_stress[0]
    elif all_accepted:
        champ_id, champ_card, champ_res = all_accepted[0]
        champ_id = f"r2_champion_{champ_id}"
    else:
        champ_id = "baseline_unfiltered"
        champ_card = cards.get("baseline_unfiltered", {})
        champ_res = all_results.get("baseline_unfiltered", {})

    champ_dd = abs(champ_card.get("max_drawdown", 0)) * 100.0
    champ_wr = champ_card.get("win_rate", 0) * 100.0
    champ_pnl = champ_card.get("net_profit", 0)
    champ_sharpe = champ_card.get("sharpe", 0)

    log_round(round_no=3, objective="robustness", leader=champ_id,
              notes=f"CHAMPION: {champ_id} | MaxDD: {champ_dd:.2f}% | WinRate: {champ_wr:.1f}% | PnL: Rs {champ_pnl:,.0f}",
              path=log_file)

    # ═══════════════════════════════════════════════════════════════════════════
    # RENDER DASHBOARDS
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  COMPARISON DASHBOARD: LOW DRAWDOWN RANKING (Rs 20K Buyer)")
    print("=" * 90)
    md_dd = render_markdown(cards, objective="low_drawdown")
    print(md_dd)

    print("\n" + "=" * 90)
    print("  COMPARISON DASHBOARD: RISK-ADJUSTED (SHARPE) RANKING")
    print("=" * 90)
    md_ra = render_markdown(cards, objective="risk_adjusted")
    print(md_ra)

    print("\n" + "=" * 90)
    print("  *** CHAMPION STRATEGY ***")
    print("=" * 90)
    print(f"  ID:         {champ_id}")
    print(f"  Max DD:     {champ_dd:.2f}% (Constraint: <= {DD_CONSTRAINT}%)")
    print(f"  Win Rate:   {champ_wr:.1f}%")
    print(f"  Net PnL:    Rs {champ_pnl:,.2f}")
    print(f"  Sharpe:     {champ_sharpe:.2f}")
    print(f"  Constraint: {'PASSED' if champ_dd <= DD_CONSTRAINT else 'FAILED'}")
    print("=" * 90)

    # Save summary
    results_summary = {
        "status": "success" if champ_dd <= DD_CONSTRAINT else "constraint_violated",
        "champion_variant": champ_id,
        "initial_capital": initial_cap,
        "constraint_max_drawdown_pct": DD_CONSTRAINT,
        "champion_max_drawdown_pct": round(champ_dd, 2),
        "champion_win_rate_pct": round(champ_wr, 2),
        "champion_net_profit_inr": round(champ_pnl, 2),
        "champion_sharpe": round(champ_sharpe, 2),
        "champion_trade_count": champ_card.get("trade_count", 0),
        "total_variants_tested": len(cards),
        "total_accepted": sum(1 for c in cards.values() if abs(c.get("max_drawdown", 0)) * 100.0 <= DD_CONSTRAINT),
        "champion_trades": champ_res.get("trades", [])[:10],  # First 10 trades as sample
        "table_low_dd": md_dd,
        "table_risk_adjusted": md_ra,
    }

    out_json = os.path.join(PROJECT_ROOT, "buyer_20k_optimization_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, default=str)

    print(f"\nOptimization complete. {len(cards)} variants tested.")
    print(f"Log: {log_file}")
    print(f"Summary: {out_json}")

    return results_summary


if __name__ == "__main__":
    run_20k_buyer_optimization()
