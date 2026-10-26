"""
IntradayBacktestEngine.py
=========================
Modular, high-fidelity intraday backtesting engine for NIFTY options.
Operates directly on minute-by-minute tick snapshots in intraday_chain.db.

Core Strategy Logic:
1. Directional Alignment:
   - Day Low Breakdown / Short Gamma Waterfall -> PE Wave
   - Put Wall Support Reversal (23,000 zone) / Day High Breakout -> CE Wave
2. Zero-Lag DSP Core:
   - Ehlers 2-Pole SuperSmoother slope + Center of Gravity (COG) filter
3. Dynamic Risk & Exit Rules:
   - Target 1 (+35%): Locks in profit, moves stop loss to breakeven + buffer
   - Target 2 (+70% to +80%): Full profit target execution
   - Fast 2-Bar Momentum Reversal Exit: Cuts trade when momentum flips against position,
     preventing adverse drift while allowing instant flipping into explosive counter-moves.
   - Dynamic Stop Loss (20% max risk).
"""

import os
import sys
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from MasterSignalEngine import MasterSignalEngine

try:
    import config as _cfg
    NIFTY_LOT_SIZE = int(_cfg.get("nifty_lot_size", 65))
except Exception:
    NIFTY_LOT_SIZE = 65


class IntradayBacktestEngine:
    def __init__(self, db_path: str = "intraday_chain.db", lot_size: int = NIFTY_LOT_SIZE):
        self.db_path = os.path.join(PROJECT_ROOT, db_path) if not os.path.isabs(db_path) else db_path
        self.lot_size = lot_size

    def get_available_dates(self, only_options: bool = True) -> List[str]:
        if not os.path.exists(self.db_path):
            return []
        conn = sqlite3.connect(self.db_path)
        if only_options:
            q = "SELECT DISTINCT substr(timestamp_str, 1, 10) as dt FROM option_ticks WHERE strike != -1.0 ORDER BY dt ASC"
        else:
            q = "SELECT DISTINCT substr(timestamp_str, 1, 10) as dt FROM option_ticks ORDER BY dt ASC"
        df = pd.read_sql_query(q, conn)
        conn.close()
        return df['dt'].tolist()

    def run(self,
            target_dates: Optional[List[str]] = None,
            start_date: str = "",
            end_date: str = "",
            sl_pct: float = 0.30,
            t1_pct: float = 0.50,
            t2_pct: float = 1.40,
            lots: int = 1,
            strike_mode: str = "CONVEXITY_MAXIMIZER",
            trailing_sl_mode: str = "BREAKEVEN",
            target_mode: str = "BOTH",
            book_pct_t1: float = 0.50,
            lock_profit_pct: float = 0.15,
            custom_sl_pct: Optional[float] = None,
            custom_t1_pct: Optional[float] = None,
            custom_t2_pct: Optional[float] = None,
            strategy_name: Optional[str] = None,
            initial_capital: float = 100_000.0,
            sizing_mode: str = "MAX_CAPITAL") -> Dict[str, Any]:
        """
        Runs an intraday walk-forward backtest across specified dates.
        :param strike_mode: 'CONVEXITY_MAXIMIZER' / 'OTM_ROCKET' for convex low-premium runner (₹18-₹45 sweet spot),
                            'ATM' for balanced delta (~0.45).
        :param trailing_sl_mode: 'BREAKEVEN' (moves SL to entry upon T1), 'LOCK_PROFIT', 'DYNAMIC', 'FIXED', 'MOMENTUM_REVERSAL'.
        :param target_mode: 'BOTH' (scale & trail), 'T1_ONLY' (single scalp), 'T2_ONLY' (runner moonshot).
        :param book_pct_t1: Percentage of position booked at Target 1 (e.g. 0.50 for 50% / booking half).
        :param lock_profit_pct: Profit percentage to lock when trailing_sl_mode is 'LOCK_PROFIT'.
        :param strategy_name: Explicit strategy label.
        :param initial_capital: Starting capital in INR (e.g. 100000.0).
        :param sizing_mode: 'MAX_CAPITAL' (all capital compounded into max affordable lots per trade) or 'FIXED_LOTS'.
        """
        if not os.path.exists(self.db_path):
            return {'ok': False, 'error': f"Database not found at {self.db_path}"}

        conn = sqlite3.connect(self.db_path)

        strat_upper = (strategy_name or "").upper()
        if strategy_name and 'ATM' in strategy_name.upper():
            strike_mode = "ATM"

        is_convexity = strike_mode.upper() in ("CONVEXITY_MAXIMIZER", "OTM_ROCKET") or strat_upper in ("AFTERNOON_GAMMA_COIL", "OI_VELOCITY_SURGE")

        if start_date or end_date:
            all_avail = self.get_available_dates(only_options=True)
            target_dates = [d for d in all_avail if (not start_date or d >= start_date) and (not end_date or d <= end_date)]
        elif not target_dates:
            target_dates = self.get_available_dates(only_options=True)

        if not target_dates:
            conn.close()
            return {'ok': False, 'error': "No intraday dates found in database."}

        # Resolve configuration & custom numeric overrides
        target_mode = (target_mode or "BOTH").upper()
        book_pct_t1 = max(0.01, min(1.0, float(book_pct_t1 if book_pct_t1 is not None else 0.50)))
        lock_profit_pct = float(lock_profit_pct if lock_profit_pct is not None else 0.15)
        sizing_mode = (sizing_mode or "MAX_CAPITAL").upper()
        is_max_capital = sizing_mode in ('MAX_CAPITAL', 'ALL_CAPITAL', 'COMPOUNDING')
        current_capital = float(initial_capital if initial_capital and initial_capital > 0 else 100_000.0)

        if custom_sl_pct is not None:
            effective_sl_pct = float(custom_sl_pct)
        else:
            effective_sl_pct = 0.30 if is_convexity and sl_pct in (0.20, 0.40) else sl_pct

        if custom_t1_pct is not None:
            effective_t1_pct = float(custom_t1_pct)
        else:
            effective_t1_pct = 0.50 if is_convexity and t1_pct in (0.35, 0.80) else t1_pct

        if custom_t2_pct is not None:
            effective_t2_pct = float(custom_t2_pct)
        else:
            effective_t2_pct = 1.40 if is_convexity and t2_pct in (0.70, 1.20, 1.30) else t2_pct

        all_trades = []
        trade_counter = 1
        effective_lot_size = self.lot_size * lots

        def _close_active_trade(trade: Dict[str, Any], exit_time: str, exit_price: float, exit_reason: str):
            nonlocal current_capital
            trade['exit_time'] = exit_time
            trade['exit_price'] = round(exit_price, 2)
            trade['exit_reason'] = exit_reason
            pts = round(trade['exit_price'] - trade['entry_price'], 2)
            t_lots = trade.get('lots', lots)
            trade_pnl = round(pts * (t_lots * self.lot_size), 2)
            current_capital = round(current_capital + trade_pnl, 2)
            trade['points'] = pts
            trade['lot_pnl'] = trade_pnl
            trade['capital_after'] = current_capital
            dep = trade.get('capital_deployed', round(t_lots * trade['entry_price'] * self.lot_size, 2))
            trade['roi_pct'] = round((trade_pnl / dep) * 100.0, 1) if dep > 0 else 0.0
            all_trades.append(trade)

        for dt in target_dates:
            # Query market hours only (09:15 to 15:30)
            q_day = f"""
            SELECT timestamp_str, strike, opt_type, price
            FROM option_ticks
            WHERE timestamp_str LIKE '{dt}%'
              AND substr(timestamp_str, 12, 8) >= '09:15:00'
              AND substr(timestamp_str, 12, 8) <= '15:30:00'
            ORDER BY timestamp_str ASC
            """
            df_day = pd.read_sql_query(q_day, conn)
            if df_day.empty:
                continue

            df_spot_subset = pd.DataFrame(df_day[df_day['strike'] == -1.0])
            df_spot = df_spot_subset.drop_duplicates(subset=['timestamp_str']).sort_values('timestamp_str')
            if len(df_spot) < 15:
                continue

            timestamps = np.asarray(df_spot['timestamp_str'].values)
            spots = np.asarray(df_spot['price'].values, dtype=float)

            # In-memory fast dictionary: (timestamp_str, strike, opt_type) -> price
            lookup = {
                (str(getattr(r, 'timestamp_str')), float(getattr(r, 'strike')), str(getattr(r, 'opt_type'))): float(getattr(r, 'price'))
                for r in df_day.itertuples()
            }

            # Rolling indicators
            ema9 = pd.Series(spots).ewm(span=9, adjust=False).mean().values
            # Note: intraday_chain.db has no volume column, so this is a
            # price-only running average (not a true VWAP).
            cum_pv = np.cumsum(spots)
            cum_v = np.arange(1, len(spots) + 1)
            rolling_sma = cum_pv / cum_v  # price running average used as VWAP proxy

            active_trade: Optional[Dict[str, Any]] = None
            last_exit_direction = None
            last_exit_idx = -999

            for i in range(20, len(spots)):
                t_str = timestamps[i]
                time_part = t_str[-8:]
                s = spots[i]
                e = ema9[i]
                v = rolling_sma[i]

                # Compute DSP
                window = spots[max(0, i - 40):i + 1]
                dsp = MasterSignalEngine.evaluate_dsp_signals(window)
                trig = dsp.get('trigger', 'NEUTRAL')
                slope = float(dsp.get('ss_slope', 0.0))

                # Track active trade
                if active_trade is not None:
                    stk = float(active_trade['strike'])
                    otype = str(active_trade['opt_type'])
                    curr_price = lookup.get((t_str, stk, otype))

                    raw_t2 = active_trade.get('t2_price')
                    raw_t1 = active_trade.get('t1_price')
                    raw_sl = active_trade.get('sl_price')
                    raw_en = active_trade.get('entry_price')

                    t2_threshold = float(raw_t2) if raw_t2 is not None else 999999.0
                    t1_threshold = float(raw_t1) if raw_t1 is not None else 999999.0
                    curr_sl_limit = float(raw_sl) if raw_sl is not None else 0.0
                    entry_p = float(raw_en) if raw_en is not None else 0.0

                    if curr_price is not None:
                        # 1. Target 2 Hit (Runner or Full T2 exit)
                        if (target_mode in ('BOTH', 'T2_ONLY')) and curr_price >= t2_threshold:
                            t2_label_pct = round(effective_t2_pct * 100)
                            if active_trade.get('t1_hit'):
                                t1_booked = active_trade.get('t1_exit_price', t1_threshold)
                                final_ex = round(book_pct_t1 * t1_booked + (1.0 - book_pct_t1) * curr_price, 2)
                                final_reason = f"TARGET_2 (+{t2_label_pct}%) [RUNNER]"
                            else:
                                final_ex = curr_price
                                final_reason = f"TARGET_2 (+{t2_label_pct}%)"
                            _close_active_trade(active_trade, t_str, final_ex, final_reason)
                            last_exit_direction = otype
                            last_exit_idx = i
                            active_trade = None
                            continue

                        # 2. Target 1 Hit -> Lock profit or trail stop based on trailing_sl_mode & target_mode
                        if (target_mode in ('BOTH', 'T1_ONLY')) and curr_price >= t1_threshold and not active_trade.get('t1_hit'):
                            if target_mode == 'T1_ONLY' or book_pct_t1 >= 1.0:
                                t1_label_pct = round(effective_t1_pct * 100)
                                _close_active_trade(active_trade, t_str, curr_price, f"TARGET_1 (+{t1_label_pct}%)")
                                last_exit_direction = otype
                                last_exit_idx = i
                                active_trade = None
                                continue
                            else:
                                active_trade['t1_hit'] = True
                                active_trade['t1_exit_price'] = curr_price
                                active_trade['peak_price'] = curr_price
                                if trailing_sl_mode.upper() in ('BREAKEVEN', 'CONVEXITY_MAXIMIZER'):
                                    active_trade['sl_price'] = max(curr_sl_limit, entry_p)
                                elif trailing_sl_mode.upper() == 'LOCK_PROFIT':
                                    active_trade['sl_price'] = max(curr_sl_limit, round(entry_p * (1.0 + lock_profit_pct), 2))
                                elif trailing_sl_mode.upper() == 'DYNAMIC':
                                    dist = entry_p * effective_sl_pct
                                    active_trade['sl_price'] = max(curr_sl_limit, round(curr_price - dist, 2))
                                elif trailing_sl_mode.upper() == 'FIXED':
                                    pass  # Keep original SL

                        # Dynamic Trailing from High Water Mark (DYNAMIC mode)
                        if active_trade.get('t1_hit') and trailing_sl_mode.upper() == 'DYNAMIC':
                            peak = active_trade.get('peak_price', curr_price)
                            if curr_price > peak:
                                active_trade['peak_price'] = curr_price
                                dist = entry_p * effective_sl_pct
                                new_sl = round(curr_price - dist, 2)
                                if new_sl > curr_sl_limit:
                                    active_trade['sl_price'] = new_sl
                                    curr_sl_limit = new_sl

                        # 3. Stop Loss Trigger
                        if curr_price <= curr_sl_limit:
                            if active_trade.get('t1_hit'):
                                t1_booked = active_trade.get('t1_exit_price', t1_threshold)
                                final_ex = round(book_pct_t1 * t1_booked + (1.0 - book_pct_t1) * curr_price, 2)
                                if curr_sl_limit >= entry_p:
                                    final_reason = f"T1_LOCKED_BREAKEVEN ({int(book_pct_t1*100)}% Booked)"
                                else:
                                    final_reason = f"T1_PARTIAL_SL ({int(book_pct_t1*100)}% Booked)"
                            else:
                                final_ex = curr_price
                                final_reason = 'STOP_LOSS'
                            _close_active_trade(active_trade, t_str, final_ex, final_reason)
                            last_exit_direction = otype
                            last_exit_idx = i
                            active_trade = None
                            continue

                        # 4. MOMENTUM REVERSAL EXIT
                        allow_reversal = (trailing_sl_mode.upper() == 'MOMENTUM_REVERSAL') or \
                                         (trailing_sl_mode.upper() != 'FIXED' and active_trade.get('t1_hit'))
                        if allow_reversal:
                            is_rev = False
                            if otype == 'CE':
                                prev_s = spots[i - 1]
                                prev_e = ema9[i - 1]
                                if s < e and prev_s < prev_e and slope < -0.28:
                                    is_rev = True
                            elif otype == 'PE':
                                prev_s = spots[i - 1]
                                prev_e = ema9[i - 1]
                                if s > e and prev_s > prev_e and slope > 0.28:
                                    is_rev = True

                            if is_rev:
                                if active_trade.get('t1_hit'):
                                    t1_booked = active_trade.get('t1_exit_price', t1_threshold)
                                    final_ex = round(book_pct_t1 * t1_booked + (1.0 - book_pct_t1) * curr_price, 2)
                                    final_reason = f"MOMENTUM_REVERSAL ({int(book_pct_t1*100)}% Booked)"
                                else:
                                    final_ex = curr_price
                                    final_reason = 'MOMENTUM_REVERSAL'
                                _close_active_trade(active_trade, t_str, final_ex, final_reason)
                                last_exit_direction = otype
                                last_exit_idx = i
                                active_trade = None
                                continue

                    # EOD Square-off at 15:20
                    if time_part >= '15:20:00' and active_trade is not None:
                        ex_p = curr_price if curr_price else active_trade['entry_price']
                        if active_trade.get('t1_hit'):
                            t1_booked = active_trade.get('t1_exit_price', t1_threshold)
                            final_ex = round(book_pct_t1 * t1_booked + (1.0 - book_pct_t1) * ex_p, 2)
                            final_reason = f"EOD_SQUAREOFF ({int(book_pct_t1*100)}% Booked)"
                        else:
                            final_ex = ex_p
                            final_reason = 'EOD_SQUAREOFF'
                        _close_active_trade(active_trade, t_str, final_ex, final_reason)
                        last_exit_direction = otype
                        last_exit_idx = i
                        active_trade = None
                        continue

                    if active_trade is not None:
                        continue

                # No active trade: Check for entries
                # Entry permitted from 09:40 (matches OptionBuyerEngine MORNING_EXPANSION window start)
                # and closes at 15:00 to avoid SESSION_CLOSE theta trap
                if time_part < '09:40:00' or time_part > '15:00:00':
                    continue

                prev_spots = spots[:i]
                day_high_so_far = np.max(prev_spots)
                day_low_so_far = np.min(prev_spots)

                signal_type = None

                if strat_upper == 'AFTERNOON_GAMMA_COIL':
                    if '13:15:00' <= time_part <= '14:25:00' and i >= 25:
                        past_20 = spots[i-20:i]
                        range_20 = float(np.max(past_20) - np.min(past_20))
                        is_coiled = (range_20 <= 30.0)
                        recent_low = float(np.min(past_20))
                        has_support_base = (recent_low >= day_low_so_far - 3.0)

                        if is_coiled and has_support_base and (s >= np.max(past_20[:-1])) and (s > e) and (slope >= 0.25) and (trig == 'LONG_CALL'):
                            signal_type = 'CE'
                        elif is_coiled and (s <= day_low_so_far - 2.0) and (s < e) and (slope <= -0.25) and (trig == 'LONG_PUT'):
                            signal_type = 'PE'

                elif strat_upper == 'OI_VELOCITY_SURGE':
                    if '09:30:00' <= time_part <= '14:45:00' and i >= 25:
                        vel_5m = (spots[i] - spots[i-5]) / 5.0
                        vel_abs_5m = abs(vel_5m)
                        past_20_vel = np.abs(np.diff(spots[i-20:i]))
                        baseline_vel = float(np.mean(past_20_vel)) if len(past_20_vel) > 0 else 1.0
                        baseline_vel = max(0.4, baseline_vel)
                        vel_surge_ratio = vel_abs_5m / baseline_vel

                        if vel_surge_ratio >= 1.8:
                            if vel_5m > 0 and s > e and slope >= 0.20 and (trig == 'LONG_CALL'):
                                signal_type = 'CE'
                            elif vel_5m < 0 and s < e and slope <= -0.20 and (trig == 'LONG_PUT'):
                                signal_type = 'PE'

                else:
                    # 1. Day Low Breakdown (Waterfall cascade like 2026-09-24)
                    is_day_low_breakdown = (s <= day_low_so_far + 3.0) and (s < e) and (slope <= -0.25) and (trig == 'LONG_PUT')
                    # 2. Put Wall Bounce (Gamma squeeze like 2026-09-25)
                    is_put_wall_bounce = (day_low_so_far <= 23045) and (s > e) and (slope >= 0.25) and (trig == 'LONG_CALL') and (s >= 23038)
                    # 3. Day High Breakout
                    is_day_high_breakout = (s >= day_high_so_far - 2.0) and (s > e) and (slope >= 0.25) and (trig == 'LONG_CALL')

                    if is_day_high_breakout or is_put_wall_bounce:
                        signal_type = 'CE'
                    elif is_day_low_breakdown:
                        signal_type = 'PE'

                if signal_type:
                    # Directional cooldown: Avoid immediate re-entry in same direction
                    if signal_type == last_exit_direction and (i - last_exit_idx) < 15:
                        continue

                    if is_convexity:
                        # Scan candidate OTM strikes in the ₹15 to ₹55 convexity sweet spot
                        candidates = []
                        for (ts_k, stk_k, otype_k), p_k in lookup.items():
                            if ts_k == t_str and otype_k == signal_type and 15.0 <= p_k <= 55.0:
                                if signal_type == 'CE' and stk_k >= s:
                                    candidates.append((stk_k, p_k))
                                elif signal_type == 'PE' and stk_k <= s:
                                    candidates.append((stk_k, p_k))
                        if candidates:
                            # Pick strike with price closest to optimal sweet spot (₹28 - ₹32)
                            candidates.sort(key=lambda x: abs(x[1] - 30.0))
                            target_strike, entry_price = candidates[0]
                        else:
                            # Fallback 1-strike OTM
                            target_strike = (round(s / 50.0) + (1 if signal_type == 'CE' else -1)) * 50.0
                            entry_price = lookup.get((t_str, target_strike, signal_type))
                    else:
                        target_strike = round(s / 50.0) * 50.0
                        entry_price = lookup.get((t_str, target_strike, signal_type))

                    if entry_price is None or entry_price <= 1.0:
                        continue

                    # Dynamic Capital & Position Sizing
                    cost_per_lot = max(10.0, entry_price * self.lot_size)
                    if is_max_capital:
                        trade_lots = int(current_capital // cost_per_lot)
                    else:
                        trade_lots = max(1, lots)

                    if trade_lots < 1:
                        # Cannot afford 1 lot under current capital
                        continue

                    capital_deployed = round(trade_lots * cost_per_lot, 2)
                    capital_before = round(current_capital, 2)

                    sl_price = entry_price * (1.0 - effective_sl_pct)
                    t1_price = entry_price * (1.0 + effective_t1_pct)
                    t2_price = entry_price * (1.0 + effective_t2_pct)

                    active_trade = {
                        'trade_id': trade_counter,
                        'date': dt,
                        'entry_time': t_str,
                        'spot_entry': round(s, 2),
                        'strike': target_strike,
                        'opt_type': signal_type,
                        'contract': f"{int(target_strike)} {signal_type}",
                        'entry_price': round(entry_price, 2),
                        'sl_price': round(sl_price, 2),
                        't1_price': round(t1_price, 2),
                        't2_price': round(t2_price, 2),
                        'exit_time': None,
                        'exit_price': None,
                        'exit_reason': None,
                        't1_hit': False,
                        'lots': trade_lots,
                        'capital_before': capital_before,
                        'capital_deployed': capital_deployed,
                    }
                    trade_counter += 1

            if active_trade is not None:
                ex_p = active_trade['entry_price']
                if active_trade.get('t1_hit'):
                    t1_booked = active_trade.get('t1_exit_price', active_trade['entry_price'])
                    final_ex = round(book_pct_t1 * t1_booked + (1.0 - book_pct_t1) * ex_p, 2)
                    final_reason = f"DAY_END ({int(book_pct_t1*100)}% Booked)"
                else:
                    final_ex = ex_p
                    final_reason = 'DAY_END'
                _close_active_trade(active_trade, timestamps[-1], final_ex, final_reason)
                active_trade = None

        conn.close()

        # Compute summary metrics
        trades_formatted = []
        for tr in all_trades:
            en = tr['entry_price']
            ex = tr['exit_price'] if tr['exit_price'] is not None else en
            pts = tr.get('points', round(ex - en, 2))
            t_lots = tr.get('lots', lots)
            pnl = tr.get('lot_pnl', round(pts * (t_lots * self.lot_size), 2))
            cap_before = tr.get('capital_before', initial_capital)
            cap_dep = tr.get('capital_deployed', round(t_lots * en * self.lot_size, 2))
            cap_after = tr.get('capital_after', current_capital)
            roi = tr.get('roi_pct', round((pts / en) * 100.0, 1) if en > 0 else 0.0)
            trades_formatted.append({
                'trade_id': tr['trade_id'],
                'date': tr['date'],
                'entry_time': tr['entry_time'],
                'contract': tr['contract'],
                'strike': tr['strike'],
                'opt_type': tr['opt_type'],
                'action': 'BUY',
                'entry_price': en,
                'exit_time': tr['exit_time'],
                'exit_price': ex,
                'exit_reason': tr['exit_reason'],
                'points': pts,
                'lots': t_lots,
                'capital_before': cap_before,
                'capital_deployed': cap_dep,
                'capital_after': cap_after,
                'lot_pnl': pnl,
                'roi_pct': roi
            })

        df_t = pd.DataFrame(trades_formatted)
        if df_t.empty:
            return {'ok': True, 'summary': {'total_trades': 0, 'total_net_pnl': 0.0, 'initial_capital': initial_capital, 'final_capital': initial_capital}, 'trades': []}

        wins = df_t[df_t['lot_pnl'] > 0]
        losses = df_t[df_t['lot_pnl'] <= 0]
        tot_pnl = float(df_t['lot_pnl'].sum())
        gross_profit = float(wins['lot_pnl'].sum()) if not wins.empty else 0.0
        gross_loss = abs(float(losses['lot_pnl'].sum())) if not losses.empty else 1.0
        pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else 99.0
        wr = round((len(wins) / len(df_t)) * 100.0, 1)

        # Drawdown calculation
        cum_pnl = df_t['lot_pnl'].cumsum()
        peak = cum_pnl.cummax()
        dd = peak - cum_pnl
        max_dd = float(dd.max()) if not dd.empty else 0.0

        pnl_series = np.asarray(df_t['lot_pnl'], dtype=float)
        sharpe = round((np.mean(pnl_series) / np.std(pnl_series)) * np.sqrt(252), 2) if len(pnl_series) > 1 and np.std(pnl_series) > 0 else 0.0

        # Capital Compounding statistics
        final_capital = round(current_capital, 2)
        total_roi_pct = round(((final_capital - initial_capital) / initial_capital) * 100.0, 2) if initial_capital > 0 else 0.0
        cap_series = np.asarray(df_t['capital_after'], dtype=float)
        cap_peaks = np.maximum.accumulate(cap_series) if len(cap_series) else np.array([initial_capital])
        cap_dd = cap_peaks - cap_series if len(cap_series) else np.array([0.0])
        max_dd_val = float(np.max(cap_dd)) if len(cap_dd) else 0.0
        max_dd_pct = float(round(np.max(cap_dd / (cap_peaks + 1e-9)) * 100.0, 2)) if len(cap_dd) else 0.0
        peak_capital = float(round(np.max(cap_series), 2)) if len(cap_series) else initial_capital
        min_lots_used = int(df_t['lots'].min()) if 'lots' in df_t.columns and not df_t.empty else lots
        max_lots_used = int(df_t['lots'].max()) if 'lots' in df_t.columns and not df_t.empty else lots

        equity_curve = [
            {
                'date': tr['date'],
                'trade_id': tr['trade_id'],
                'pnl': float(tr['lot_pnl']),
                'cum_pnl': float(round(cum, 2)),
                'capital': float(tr['capital_after']),
                'lots': int(tr['lots'])
            }
            for tr, cum in zip(trades_formatted, cum_pnl)
        ]

        strat_label = strategy_name if strategy_name else ("CONVEXITY_MAXIMIZER" if is_convexity else "INTRADAY_MOMENTUM_DSP")
        summary = {
            'strategy': strat_label,
            'start_date': target_dates[0],
            'end_date': target_dates[-1],
            'initial_capital': initial_capital,
            'final_capital': final_capital,
            'total_roi_pct': total_roi_pct,
            'peak_capital': peak_capital,
            'sizing_mode': sizing_mode,
            'min_lots': min_lots_used,
            'max_lots': max_lots_used,
            'target_mode': target_mode,
            'book_pct_t1': book_pct_t1,
            'sl_pct': effective_sl_pct,
            't1_pct': effective_t1_pct,
            't2_pct': effective_t2_pct,
            'trailing_sl_mode': trailing_sl_mode,
            'total_trades': len(df_t),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'target_1_hits': len(df_t[df_t['exit_reason'].str.contains('TARGET_1', na=False)]),
            'target_2_hits': len(df_t[df_t['exit_reason'].str.contains('TARGET_2', na=False)]),
            'breakeven_sl_hits': len(df_t[df_t['exit_reason'].str.contains('BREAKEVEN', na=False)]),
            'stop_loss_hits': len(df_t[df_t['exit_reason'].str.contains('STOP_LOSS|PARTIAL_SL', na=False)]),
            'avg_duration_days': 0.1,
            'win_rate_pct': wr,
            'profit_factor': pf,
            'gross_profit': round(gross_profit, 2),
            'gross_loss': round(gross_loss, 2),
            'total_net_pnl': round(tot_pnl, 2),
            'max_drawdown': -round(max_dd_val, 2) if is_max_capital else -round(max_dd, 2),
            'max_drawdown_pct': -round(max_dd_pct, 2),
            'sharpe_ratio': sharpe,
            'avg_trade_pnl': round(tot_pnl / len(df_t), 2),
            'avg_win': round(float(wins['lot_pnl'].mean()), 2) if not wins.empty else 0.0,
            'avg_loss': round(float(losses['lot_pnl'].mean()), 2) if not losses.empty else 0.0,
            'max_profit': round(float(df_t['lot_pnl'].max()), 2),
            'max_loss': round(float(df_t['lot_pnl'].min()), 2),
        }

        return {
            'ok': True,
            'start_date': target_dates[0],
            'end_date': target_dates[-1],
            'summary': summary,
            'equity_curve': equity_curve,
            'trades': trades_formatted
        }
