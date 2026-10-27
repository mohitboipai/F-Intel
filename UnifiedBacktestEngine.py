"""
UnifiedBacktestEngine.py
========================
High-Performance Unified Multi-Mode Backtesting Engine for Indian F&O (NIFTY).
Operates on the common, gapless 1-minute option dataset across +/-5% strikes either side of spot.

Replaces the dual-engine split (StrategyBacktestEngine macro vs IntradayBacktestEngine intraday)
with a single, authoritative execution engine supporting:
  1. Execution Modes:
       - 'intraday': All positions squared off at 15:20 IST daily.
       - 'macro' / 'swing': Allows multi-day holding (up to max_hold_days) with overnight gap simulation.
  2. Supported Strategies:
       - 'CONVEXITY_MAXIMIZER' / 'ROCKET_OTM': Convex runner in ₹15-₹55 sweet spot with high Volga/Gamma convexity.
       - 'RADAR_ATM': High-delta ATM buyer (~0.50 delta).
       - 'RADAR_OTM': 1-2 strikes OTM buyer (~0.35 delta).
       - 'RADAR_TREND': ATM buyer with macro SMA20/50 trend alignment.
       - 'SHORT_STRADDLE': Simultaneous ATM CE + PE seller with theta capture and dynamic trailing stop.
       - 'MOMENTUM_DSP': Digital signal processing cycle momentum trigger.
  3. Dynamic Capital Compounding (MAX_CAPITAL vs FIXED_LOTS):
       - Automatically deploys all available capital into max affordable lots per trade.
       - Updates equity trade-by-trade with capital continuity guarantees.
  4. Ultra-Fast Data Access:
       - Loads pre-compiled daily Parquet files (data/options_1min/options_YYYYMMDD.parquet) in ~2ms.
       - Seamless fallback to SQLite (intraday_chain.db).
"""

import os
import sys
import glob
import time
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Set

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from MasterSignalEngine import MasterSignalEngine


class UnifiedBacktestEngine:
    def __init__(self, data_dir: str = "data/options_1min", db_path: str = "intraday_chain.db", lot_size: int = 65):
        self.data_dir = os.path.join(PROJECT_ROOT, data_dir) if not os.path.isabs(data_dir) else data_dir
        self.db_path = os.path.join(PROJECT_ROOT, db_path) if not os.path.isabs(db_path) else db_path
        self.lot_size = lot_size
        self._day_cache: Dict[str, Tuple[pd.DataFrame, Dict[Tuple[str, float, str], float], Dict[Tuple[str, float, str], Tuple[float, float, str]]]] = {}

    def get_available_dates(self) -> List[str]:
        """Discovers all available dates with option ticks, prioritized by Parquet cache then SQLite."""
        pq_files = glob.glob(os.path.join(self.data_dir, "options_*.parquet"))
        if pq_files:
            dates = []
            for f in pq_files:
                base = os.path.basename(f)
                d_compact = base.replace("options_", "").replace(".parquet", "")
                if len(d_compact) == 8:
                    dates.append(f"{d_compact[:4]}-{d_compact[4:6]}-{d_compact[6:]}")
            return sorted(dates)

        if os.path.exists(self.db_path):
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("SELECT DISTINCT substr(timestamp_str, 1, 10) FROM option_ticks WHERE strike != -1.0 ORDER BY 1 ASC;")
            dates = [r[0] for r in cur.fetchall()]
            conn.close()
            return dates

        return []

    def load_day(self, date_str: str) -> Optional[Tuple[pd.DataFrame, Dict[Tuple[str, float, str], float], Dict[Tuple[str, float, str], Tuple[float, float, str]]]]:
        """
        Loads 1-min options dataset for a given trading day.
        Returns: (df_day, lookup_dict) where lookup_dict[(timestamp_str, strike, opt_type)] -> price
        """
        if date_str in self._day_cache:
            return self._day_cache[date_str]

        compact_d = date_str.replace("-", "")
        pq_path = os.path.join(self.data_dir, f"options_{compact_d}.parquet")

        df = None
        if os.path.exists(pq_path):
            try:
                df = pd.read_parquet(pq_path)
            except Exception:
                df = None

        if df is None or df.empty:
            if not os.path.exists(self.db_path):
                return None
            conn = sqlite3.connect(self.db_path)
            q = f"""
            SELECT timestamp_str, symbol, strike, opt_type, price, iv, delta
            FROM option_ticks
            WHERE timestamp_str LIKE '{date_str}%'
              AND substr(timestamp_str, 12, 8) >= '09:15:00'
              AND substr(timestamp_str, 12, 8) <= '15:30:00'
            ORDER BY timestamp_str ASC;
            """
            try:
                df = pd.read_sql_query(q, conn)
            except Exception:
                df = None
            finally:
                conn.close()

        if df is None or df.empty:
            return None

        # Fast lookup mapping: (timestamp_str, strike, opt_type) -> price
        lookup: Dict[Tuple[str, float, str], float] = {}
        lookup_meta: Dict[Tuple[str, float, str], Tuple[float, float, str]] = {}
        for r in df.itertuples():
            k = (str(getattr(r, 'timestamp_str')), float(getattr(r, 'strike')), str(getattr(r, 'opt_type')))
            lookup[k] = float(getattr(r, 'price'))
            lookup_meta[k] = (
                float(getattr(r, 'iv', 0.0) or 0.0),
                float(getattr(r, 'delta', 0.0) or 0.0),
                str(getattr(r, 'symbol', '') or '')
            )

        # Cache in memory (evicting if cache grows > 15 days)
        if len(self._day_cache) >= 15:
            self._day_cache.pop(next(iter(self._day_cache)))
        self._day_cache[date_str] = (df, lookup, lookup_meta)

        return df, lookup, lookup_meta

    def run(self,
            strategy_name: str = "CONVEXITY_MAXIMIZER",
            mode: str = "intraday",
            start_date: str = "",
            end_date: str = "",
            target_dates: Optional[List[str]] = None,
            days: int = 365,
            sl_pct: float = 0.30,
            t1_pct: float = 0.50,
            t2_pct: float = 1.40,
            lots: int = 1,
            initial_capital: float = 100_000.0,
            sizing_mode: str = "MAX_CAPITAL",
            trailing_sl_mode: str = "BREAKEVEN",
            target_mode: str = "BOTH",
            book_pct_t1: float = 0.50,
            lock_profit_pct: float = 0.15,
            custom_sl_pct: Optional[float] = None,
            custom_t1_pct: Optional[float] = None,
            custom_t2_pct: Optional[float] = None,
            max_hold_days: int = 3,
            min_confluence: float = 50.0,
            align_macro_trend: bool = False,
            use_gatekeeper: bool = True) -> Dict[str, Any]:
        """
        Unified Backtest Execution:
        Simulates both intraday scalps/runners and multi-day macro swing holds across common 1-minute option curves.
        """
        strat_upper = strategy_name.upper()
        mode_lower = mode.lower()
        is_intraday_mode = (mode_lower == 'intraday')
        is_convexity = strat_upper in ("CONVEXITY_MAXIMIZER", "ROCKET_OTM", "INTRADAY_CONVEXITY_ROCKET", "OTM_ROCKET", "AFTERNOON_GAMMA_COIL", "OI_VELOCITY_SURGE")
        is_straddle = any(k in strat_upper for k in ("STRADDLE", "STRANGLE", "CONDOR", "SPREAD"))

        # Resolve dates
        avail_dates = self.get_available_dates()
        if not avail_dates:
            return {'ok': False, 'error': 'No 1-minute option dates available. Run IntradayOptionReconstructor first.'}

        if start_date or end_date:
            run_dates = [d for d in avail_dates if (not start_date or d >= start_date) and (not end_date or d <= end_date)]
        elif target_dates:
            run_dates = [d for d in avail_dates if d in target_dates]
        elif days and days > 0:
            run_dates = avail_dates[-days:] if len(avail_dates) > days else avail_dates
        else:
            run_dates = avail_dates

        if not run_dates:
            return {'ok': False, 'error': f'No dates found matching range: {start_date} to {end_date}'}

        # Resolve numerical targets & trailing modes
        eff_sl = float(custom_sl_pct) if custom_sl_pct is not None else sl_pct
        eff_t1 = float(custom_t1_pct) if custom_t1_pct is not None else t1_pct
        eff_t2 = float(custom_t2_pct) if custom_t2_pct is not None else t2_pct

        is_second_order = strat_upper in ('SECOND_ORDER_GREEKS', 'SECOND_ORDER', 'VANNA_VOLGA', 'SECOND_ORDER_DERIVATIVES')
        if is_second_order:
            from SecondOrderDerivativeEngine import SecondOrderDerivativeEngine
            sode = SecondOrderDerivativeEngine(db_path=self.db_path, data_dir=self.data_dir, lot_size=self.lot_size)
            return sode.run(
                strategy_name=strategy_name,
                mode=mode,
                start_date=start_date,
                end_date=end_date,
                target_dates=target_dates,
                days=days,
                sl_pct=eff_sl if custom_sl_pct is not None else 0.28,
                t1_pct=eff_t1 if custom_t1_pct is not None else 0.40,
                t2_pct=eff_t2 if custom_t2_pct is not None else 1.30,
                lots=lots,
                initial_capital=initial_capital,
                sizing_mode=sizing_mode,
                trailing_sl_mode=trailing_sl_mode,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                custom_sl_pct=custom_sl_pct,
                custom_t1_pct=custom_t1_pct,
                custom_t2_pct=custom_t2_pct
            )

        is_buyer_20k = strat_upper in ('OPTION_BUYER_20K', 'BUYER_20K', 'SMALL_CAP_BUYER', 'OPTION_BUYER_SMALL_CAP')
        if is_buyer_20k:
            if custom_sl_pct is None and sl_pct == 0.30:
                eff_sl = 0.10
            if custom_t1_pct is None and t1_pct == 0.50:
                eff_t1 = 0.22
            if custom_t2_pct is None and t2_pct == 1.40:
                eff_t2 = 0.55
            book_pct_t1 = 0.60
            if initial_capital == 100_000.0:
                initial_capital = 20_000.0
            current_capital = float(initial_capital)
            lots = 1
            sizing_mode = "FIXED_LOTS"
        elif strat_upper in ('DAILY_MOMENTUM_BUYER', 'INTRADAY_MOMENTUM_DSP', 'MOMENTUM_DSP'):
            if custom_sl_pct is None and sl_pct == 0.30:
                eff_sl = 0.15
            if custom_t1_pct is None and t1_pct == 0.50:
                eff_t1 = 0.25
            if custom_t2_pct is None and t2_pct == 1.40:
                eff_t2 = 0.60

        sizing_mode_upper = (sizing_mode or "MAX_CAPITAL").upper()
        is_max_capital = sizing_mode_upper in ('MAX_CAPITAL', 'ALL_CAPITAL', 'COMPOUNDING')
        current_capital = float(initial_capital if initial_capital and initial_capital > 0 else 100_000.0)
        peak_capital = float(current_capital)

        book_pct = max(0.01, min(1.0, float(book_pct_t1 if book_pct_t1 is not None else 0.50)))
        lock_pct = float(lock_profit_pct if lock_profit_pct is not None else 0.15)
        tgt_mode = (target_mode or "BOTH").upper()
        trail_mode = (trailing_sl_mode or "BREAKEVEN").upper()

        all_trades: List[Dict[str, Any]] = []
        trade_id_counter = 1

        active_trade: Optional[Dict[str, Any]] = None
        active_straddle: Optional[Dict[str, Any]] = None

        def _close_trade(tr: Dict[str, Any], exit_time: str, exit_price: float, exit_reason: str):
            nonlocal current_capital, peak_capital
            tr['exit_time'] = exit_time
            tr['exit_price'] = round(exit_price, 2)
            tr['exit_reason'] = exit_reason
            is_sell = (tr.get('direction') == 'SELL')
            pts = round(tr['entry_price'] - tr['exit_price'], 2) if is_sell else round(tr['exit_price'] - tr['entry_price'], 2)
            t_lots = tr.get('lots', lots)
            trade_pnl = round(pts * (t_lots * self.lot_size), 2)
            current_capital = round(current_capital + trade_pnl, 2)
            peak_capital = max(peak_capital, current_capital)
            tr['points'] = pts
            tr['lot_pnl'] = trade_pnl
            tr['capital_after'] = current_capital
            dep = tr.get('capital_deployed', round(t_lots * tr['entry_price'] * self.lot_size, 2))
            tr['roi_pct'] = round((trade_pnl / dep) * 100.0, 1) if dep > 0 else 0.0
            all_trades.append(tr)

        last_exit_dir = None
        last_exit_idx = -999
        lookup: Dict[Tuple[str, float, str], float] = {}
        lookup_meta: Dict[Tuple[str, float, str], Tuple[float, float, str]] = {}
        timestamps: np.ndarray = np.array([])

        for day_idx, dt in enumerate(run_dates):
            daily_losses = 0
            last_exit_dir = None
            last_exit_idx = -999
            loaded = self.load_day(dt)
            if loaded is None:
                continue
            df_day, lookup, lookup_meta = loaded

            # Extract spot path
            df_spot_subset = pd.DataFrame(df_day[df_day['strike'] == -1.0])
            if df_spot_subset.empty:
                continue
            df_spot = df_spot_subset.drop_duplicates(subset=['timestamp_str']).sort_values('timestamp_str')
            if len(df_spot) < 20:
                continue

            timestamps = np.asarray(df_spot['timestamp_str'].values)
            spots = np.asarray(df_spot['price'].values, dtype=float)
            n_bars = len(spots)

            # Rolling indicators for intraday triggers
            ema9 = pd.Series(spots).ewm(span=9, adjust=False).mean().values
            cum_pv = np.cumsum(spots)
            cum_v = np.arange(1, len(spots) + 1)
            vwap = cum_pv / cum_v

            # If multi-day swing position is carried over from previous day
            if not is_intraday_mode and active_trade is not None:
                active_trade['hold_days'] = active_trade.get('hold_days', 0) + 1
                # Check overnight expiration
                if active_trade['hold_days'] > max_hold_days:
                    stk = float(active_trade['strike'])
                    otype = str(active_trade['opt_type'])
                    is_seller_multileg = (otype in ('STRADDLE', 'STRANGLE', 'IRON_CONDOR', 'SPREAD', 'BULL_PUT_SPREAD', 'BEAR_CALL_SPREAD'))
                    if is_seller_multileg:
                        ce_stk = active_trade.get('ce_strike')
                        pe_stk = active_trade.get('pe_strike')
                        ce_l_stk = active_trade.get('ce_long_strike')
                        pe_l_stk = active_trade.get('pe_long_strike')
                        ce_p = lookup.get((timestamps[0], ce_stk, 'CE'), 0.0) if ce_stk is not None else 0.0
                        pe_p = lookup.get((timestamps[0], pe_stk, 'PE'), 0.0) if pe_stk is not None else 0.0
                        ce_l_p = lookup.get((timestamps[0], ce_l_stk, 'CE'), 0.0) if ce_l_stk is not None else 0.0
                        pe_l_p = lookup.get((timestamps[0], pe_l_stk, 'PE'), 0.0) if pe_l_stk is not None else 0.0
                        open_p = round((ce_p + pe_p) - (ce_l_p + pe_l_p), 2)
                    else:
                        open_p = lookup.get((timestamps[0], stk, otype), active_trade['entry_price'])
                    _close_trade(active_trade, timestamps[0], open_p, f"MAX_HOLD_{max_hold_days}D_EXIT")
                    active_trade = None

            for i in range(0, n_bars):
                t_str = timestamps[i]
                time_part = t_str[-8:]
                s = spots[i]
                e = ema9[i]
                v = vwap[i]

                # 1. Manage Active Trade (Evaluated immediately from 09:15)
                if active_trade is not None:
                    stk = float(active_trade['strike'])
                    otype = str(active_trade['opt_type'])
                    is_straddle_trade = (otype in ('STRADDLE', 'STRANGLE', 'IRON_CONDOR', 'SPREAD', 'BULL_PUT_SPREAD', 'BEAR_CALL_SPREAD'))

                    # 1A. Manage Short Straddle / Multi-leg Seller Trade
                    if is_straddle_trade:
                        ce_stk = active_trade.get('ce_strike')
                        pe_stk = active_trade.get('pe_strike')
                        ce_l_stk = active_trade.get('ce_long_strike')
                        pe_l_stk = active_trade.get('pe_long_strike')

                        p_ce = lookup.get((t_str, ce_stk, 'CE'), 0.0) if ce_stk is not None else 0.0
                        p_pe = lookup.get((t_str, pe_stk, 'PE'), 0.0) if pe_stk is not None else 0.0
                        p_ce_long = lookup.get((t_str, ce_l_stk, 'CE'), 0.0) if ce_l_stk is not None else 0.0
                        p_pe_long = lookup.get((t_str, pe_l_stk, 'PE'), 0.0) if pe_l_stk is not None else 0.0

                        # Ensure active legs are present in the lookup table
                        legs_ok = True
                        if ce_stk is not None and (t_str, ce_stk, 'CE') not in lookup:
                            legs_ok = False
                        if pe_stk is not None and (t_str, pe_stk, 'PE') not in lookup:
                            legs_ok = False

                        curr_comb = round(((p_ce or 0.0) + (p_pe or 0.0)) - ((p_ce_long or 0.0) + (p_pe_long or 0.0)), 2) if legs_ok else None

                        if curr_comb is not None:
                            sl_thresh = float(active_trade.get('sl_price', 999999.0))
                            t1_thresh = float(active_trade.get('t1_price', 0.0))

                            # Target Profit Hit (Theta Decay)
                            if curr_comb <= t1_thresh:
                                t1_lbl = round(eff_t1 * 100)
                                _close_trade(active_trade, t_str, curr_comb, f"TARGET_1 (+{t1_lbl}% Theta Decay)")
                                active_trade = None
                                continue

                            # Stop Loss Hit (Premium Spike)
                            if curr_comb >= sl_thresh:
                                sl_lbl = round(eff_sl * 100)
                                _close_trade(active_trade, t_str, curr_comb, f"STOP_LOSS (-{sl_lbl}% Premium Spike)")
                                active_trade = None
                                continue

                        # End-of-Day Square Off for Intraday mode
                        if is_intraday_mode and time_part >= '15:20:00':
                            ex_p = curr_comb if curr_comb is not None else active_trade['entry_price']
                            _close_trade(active_trade, t_str, ex_p, 'EOD_SQUAREOFF')
                            active_trade = None
                            continue

                        continue

                    # 1B. Manage Directional Buyer Trade
                    curr_p = lookup.get((t_str, stk, otype))
                    t2_thresh = float(active_trade.get('t2_price', 999999.0))
                    t1_thresh = float(active_trade.get('t1_price', 999999.0))
                    curr_sl = float(active_trade.get('sl_price', 0.0))
                    entry_p = float(active_trade.get('entry_price', 0.0))

                    if curr_p is not None:
                        # Track peak price
                        peak_p = float(active_trade.get('peak_price', entry_p))
                        if curr_p > peak_p:
                            peak_p = curr_p
                            active_trade['peak_price'] = peak_p

                        # Breakeven lock for 20K Small Capital Strategy (+10% gain -> SL = Entry + 1%)
                        if is_buyer_20k and not active_trade.get('be_locked') and curr_p >= entry_p * 1.10:
                            active_trade['be_locked'] = True
                            active_trade['sl_price'] = max(curr_sl, round(entry_p * 1.01, 2))
                            curr_sl = active_trade['sl_price']

                        # High-Water Mark Trailing (Once reached +16%, protect 88% of peak)
                        if is_buyer_20k and peak_p >= entry_p * 1.16:
                            trail_floor = max(round(entry_p * 1.08, 2), round(peak_p * 0.88, 2))
                            if trail_floor > curr_sl:
                                active_trade['sl_price'] = trail_floor
                                curr_sl = trail_floor

                        # Target 2 Hit
                        if (tgt_mode in ('BOTH', 'T2_ONLY')) and curr_p >= t2_thresh:
                            t2_lbl = round(eff_t2 * 100)
                            if active_trade.get('t1_hit'):
                                t1_b = active_trade.get('t1_exit_price', t1_thresh)
                                f_ex = round(book_pct * t1_b + (1.0 - book_pct) * curr_p, 2)
                                f_rsn = f"TARGET_2 (+{t2_lbl}%) [RUNNER]"
                            else:
                                f_ex = curr_p
                                f_rsn = f"TARGET_2 (+{t2_lbl}%)"
                            _close_trade(active_trade, t_str, f_ex, f_rsn)
                            last_exit_dir = otype
                            last_exit_idx = i
                            active_trade = None
                            continue

                        # Target 1 Hit
                        if (tgt_mode in ('BOTH', 'T1_ONLY')) and curr_p >= t1_thresh and not active_trade.get('t1_hit'):
                            if tgt_mode == 'T1_ONLY' or book_pct >= 1.0:
                                t1_lbl = round(eff_t1 * 100)
                                _close_trade(active_trade, t_str, curr_p, f"TARGET_1 (+{t1_lbl}%)")
                                last_exit_dir = otype
                                last_exit_idx = i
                                active_trade = None
                                continue
                            else:
                                active_trade['t1_hit'] = True
                                active_trade['t1_exit_price'] = curr_p
                                active_trade['peak_price'] = max(peak_p, curr_p)
                                if is_buyer_20k:
                                    active_trade['sl_price'] = max(curr_sl, round(entry_p * 1.10, 2))
                                    curr_sl = active_trade['sl_price']
                                elif trail_mode in ('BREAKEVEN', 'CONVEXITY_MAXIMIZER'):
                                    active_trade['sl_price'] = max(curr_sl, entry_p)
                                elif trail_mode == 'LOCK_PROFIT':
                                    active_trade['sl_price'] = max(curr_sl, round(entry_p * (1.0 + lock_pct), 2))
                                elif trail_mode == 'DYNAMIC':
                                    dist = entry_p * eff_sl
                                    active_trade['sl_price'] = max(curr_sl, round(curr_p - dist, 2))

                        # Dynamic Trailing from Peak
                        if active_trade.get('t1_hit'):
                            if is_buyer_20k or trail_mode == 'DYNAMIC':
                                n_sl = round(peak_p * 0.90, 2)
                                if n_sl > curr_sl:
                                    active_trade['sl_price'] = n_sl
                                    curr_sl = n_sl

                        # Stop Loss / Trailing Stop Trigger
                        if curr_p <= curr_sl:
                            if active_trade.get('t1_hit'):
                                t1_b = active_trade.get('t1_exit_price', t1_thresh)
                                f_ex = round(book_pct * t1_b + (1.0 - book_pct) * curr_p, 2)
                                f_rsn = f"T1_LOCKED_TRAIL ({int(book_pct*100)}% Booked)" if curr_sl >= entry_p else f"T1_PARTIAL_SL ({int(book_pct*100)}% Booked)"
                            elif is_buyer_20k and active_trade.get('be_locked'):
                                f_ex = curr_p
                                f_rsn = 'BE_LOCKED_EXIT' if curr_sl >= entry_p else 'TRAIL_EXIT'
                            else:
                                f_ex = curr_p
                                f_rsn = 'STOP_LOSS'
                                daily_losses += 1
                            _close_trade(active_trade, t_str, f_ex, f_rsn)
                            last_exit_dir = otype
                            last_exit_idx = i
                            active_trade = None
                            continue

                        # ── SMART CUT: Momentum Invalidation & Stalling ──
                        bars_held = i - active_trade.get('entry_bar_idx', i)
                        is_mom_buyer = is_buyer_20k or strat_upper in ('DAILY_MOMENTUM_BUYER', 'INTRADAY_MOMENTUM_DSP', 'MOMENTUM_DSP')
                        if is_mom_buyer and bars_held >= 3 and i >= 40:
                            window_s = spots[max(0, i - 40):i + 1]
                            dsp_m = MasterSignalEngine.evaluate_dsp_signals(window_s)
                            slp = float(dsp_m.get('ss_slope', 0.0))
                            cog_v = float(dsp_m.get('current_cog', 0.0))
                            cog_sig = float(dsp_m.get('current_cog_signal', 0.0))

                            is_inv_ce = (otype == 'CE' and s < e and (slp <= -0.06 or (slp < 0.08 and cog_v < cog_sig - 0.2)))
                            is_inv_pe = (otype == 'PE' and s > e and (slp >= 0.06 or (slp > -0.08 and cog_v > cog_sig + 0.2)))

                            if is_inv_ce or is_inv_pe:
                                ex_p = curr_p
                                if active_trade.get('t1_hit'):
                                    t1_b = active_trade.get('t1_exit_price', t1_thresh)
                                    f_ex = round(book_pct * t1_b + (1.0 - book_pct) * ex_p, 2)
                                    f_rsn = "MOMENTUM_INVALIDATED (T1 Locked)"
                                else:
                                    f_ex = ex_p
                                    f_rsn = "MOMENTUM_INVALIDATED"
                                    if f_ex < entry_p:
                                        daily_losses += 1
                                _close_trade(active_trade, t_str, f_ex, f_rsn)
                                last_exit_dir = otype
                                last_exit_idx = i
                                active_trade = None
                                continue

                            # Stalling exit: held >= 8 bars, peak gain < 5%, slope decayed to neutral (exclude 20k buyer which has 20m time stop)
                            if not is_buyer_20k and bars_held >= 8 and not active_trade.get('be_locked') and peak_p < entry_p * 1.05 and abs(slp) < 0.08:
                                ex_p = curr_p
                                if ex_p < entry_p:
                                    daily_losses += 1
                                _close_trade(active_trade, t_str, ex_p, "MOMENTUM_STALLED (8m)")
                                last_exit_dir = otype
                                last_exit_idx = i
                                active_trade = None
                                continue

                        # Time Stop for 20K Small Capital Strategy (20 mins maximum hold)
                        if is_buyer_20k:
                            if bars_held >= 20 and not active_trade.get('t1_hit'):
                                ex_p = curr_p if curr_p is not None else entry_p
                                if ex_p < entry_p:
                                    daily_losses += 1
                                _close_trade(active_trade, t_str, ex_p, 'TIME_STOP (20m)')
                                last_exit_dir = otype
                                last_exit_idx = i
                                active_trade = None
                                continue

                        # Momentum Reversal (Macro / Swing / Other Strategies)
                        if not is_mom_buyer and (trail_mode in ('MOMENTUM_REVERSAL',) or (trail_mode != 'FIXED' and active_trade.get('t1_hit'))) and i >= 40:
                            window_s = spots[max(0, i - 40):i + 1]
                            dsp_m = MasterSignalEngine.evaluate_dsp_signals(window_s)
                            slp = float(dsp_m.get('ss_slope', 0.0))
                            is_rev = (otype == 'CE' and s < e and slp < -0.28) or (otype == 'PE' and s > e and slp > 0.28)
                            if is_rev:
                                if active_trade.get('t1_hit'):
                                    t1_b = active_trade.get('t1_exit_price', t1_thresh)
                                    f_ex = round(book_pct * t1_b + (1.0 - book_pct) * curr_p, 2)
                                    f_rsn = f"MOMENTUM_REVERSAL ({int(book_pct*100)}% Booked)"
                                else:
                                    f_ex = curr_p
                                    f_rsn = 'MOMENTUM_REVERSAL'
                                _close_trade(active_trade, t_str, f_ex, f_rsn)
                                last_exit_dir = otype
                                last_exit_idx = i
                                active_trade = None
                                continue

                    # End-of-Day Square Off for Intraday mode
                    eod_cutoff = '15:18:00' if is_buyer_20k else '15:20:00'
                    if is_intraday_mode and time_part >= eod_cutoff:
                        ex_p = curr_p if curr_p else active_trade['entry_price']
                        if active_trade.get('t1_hit'):
                            t1_b = active_trade.get('t1_exit_price', t1_thresh)
                            f_ex = round(book_pct * t1_b + (1.0 - book_pct) * ex_p, 2)
                            f_rsn = f"EOD_SQUAREOFF ({int(book_pct*100)}% Booked)"
                        else:
                            f_ex = ex_p
                            f_rsn = 'EOD_SQUAREOFF'
                            if f_ex < entry_p:
                                daily_losses += 1
                        _close_trade(active_trade, t_str, f_ex, f_rsn)
                        last_exit_dir = otype
                        last_exit_idx = i
                        active_trade = None
                        continue

                    continue

                # 2. Check for New Entries
                if is_straddle:
                    # Multi-leg Option Seller Entry Condition
                    can_enter_straddle = False
                    if is_intraday_mode and time_part == '09:20:00':
                        can_enter_straddle = True
                    elif not is_intraday_mode:
                        d_obj = datetime.strptime(dt, "%Y-%m-%d")
                        if (d_obj.weekday() == 0 and time_part == '09:20:00') or (day_idx == 0 and time_part == '09:20:00'):
                            can_enter_straddle = True

                    if can_enter_straddle:
                        atm_strike = round(s / 50.0) * 50.0
                        if "STRANGLE" in strat_upper:
                            ce_strike = round((s * 1.015) / 50.0) * 50.0
                            pe_strike = round((s * 0.985) / 50.0) * 50.0
                            ce_long_strike = None
                            pe_long_strike = None
                            contract_lbl = f"{int(pe_strike)} PE / {int(ce_strike)} CE STRANGLE"
                            cost_per_lot = 50_000.0
                            opt_type_lbl = 'STRANGLE'
                        elif "CONDOR" in strat_upper:
                            ce_strike = round((s * 1.015) / 50.0) * 50.0
                            pe_strike = round((s * 0.985) / 50.0) * 50.0
                            ce_long_strike = ce_strike + 100.0
                            pe_long_strike = pe_strike - 100.0
                            contract_lbl = f"{int(pe_strike)}/{int(ce_strike)} IRON CONDOR"
                            cost_per_lot = 35_000.0
                            opt_type_lbl = 'IRON_CONDOR'
                        elif "BULL_PUT" in strat_upper or ("PUT" in strat_upper and "SPREAD" in strat_upper):
                            ce_strike = None
                            pe_strike = round((s * 0.99) / 50.0) * 50.0
                            ce_long_strike = None
                            pe_long_strike = pe_strike - 100.0
                            contract_lbl = f"{int(pe_strike)}/{int(pe_long_strike)} BULL PUT SPREAD"
                            cost_per_lot = 30_000.0
                            opt_type_lbl = 'BULL_PUT_SPREAD'
                        elif "BEAR_CALL" in strat_upper or ("CALL" in strat_upper and "SPREAD" in strat_upper):
                            ce_strike = round((s * 1.01) / 50.0) * 50.0
                            pe_strike = None
                            ce_long_strike = ce_strike + 100.0
                            pe_long_strike = None
                            contract_lbl = f"{int(ce_strike)}/{int(ce_long_strike)} BEAR CALL SPREAD"
                            cost_per_lot = 30_000.0
                            opt_type_lbl = 'BEAR_CALL_SPREAD'
                        else:  # Default STRADDLE
                            ce_strike = atm_strike
                            pe_strike = atm_strike
                            ce_long_strike = None
                            pe_long_strike = None
                            contract_lbl = f"{int(atm_strike)} STRADDLE"
                            cost_per_lot = 60_000.0
                            opt_type_lbl = 'STRADDLE'

                        ce_p = lookup.get((t_str, ce_strike, 'CE')) if ce_strike is not None else 0.0
                        pe_p = lookup.get((t_str, pe_strike, 'PE')) if pe_strike is not None else 0.0
                        ce_l_p = lookup.get((t_str, ce_long_strike, 'CE'), 0.0) if ce_long_strike is not None else 0.0
                        pe_l_p = lookup.get((t_str, pe_long_strike, 'PE'), 0.0) if pe_long_strike is not None else 0.0

                        valid_entry = True
                        if ce_strike is not None and (ce_p is None or ce_p <= 0.5):
                            valid_entry = False
                        if pe_strike is not None and (pe_p is None or pe_p <= 0.5):
                            valid_entry = False

                        if valid_entry:
                            short_premium = (ce_p or 0.0) + (pe_p or 0.0)
                            long_premium = (ce_l_p or 0.0) + (pe_l_p or 0.0)
                            entry_comb = round(short_premium - long_premium, 2)

                            if entry_comb > 1.0:
                                if is_max_capital:
                                    trade_lots = max(1, int(current_capital // cost_per_lot)) if current_capital >= 30_000 else 0
                                else:
                                    trade_lots = max(1, lots)

                                if trade_lots >= 1:
                                    capital_before = current_capital
                                    capital_deployed = round(float(trade_lots * cost_per_lot), 2)
                                    m_ce = lookup_meta.get((t_str, ce_strike, 'CE'), (0.0, 0.0, '')) if ce_strike is not None else (0.0, 0.0, '')
                                    m_pe = lookup_meta.get((t_str, pe_strike, 'PE'), (0.0, 0.0, '')) if pe_strike is not None else (0.0, 0.0, '')
                                    ivs = [x for x in (m_ce[0], m_pe[0]) if x > 0]
                                    avg_iv = round(sum(ivs) / len(ivs), 1) if ivs else 0.0
                                    straddle_bhav = f"NIFTY {contract_lbl}"
                                    active_trade = {
                                        'trade_id': f"TR_{dt}_{trade_id_counter:03d}",
                                        'date': dt,
                                        'strategy': strategy_name,
                                        'mode': mode,
                                        'entry_time': t_str,
                                        'contract': contract_lbl,
                                        'symbol': f"NIFTY {contract_lbl}",
                                        'bhavcopy_symbol': straddle_bhav,
                                        'strike': float(atm_strike),
                                        'ce_strike': ce_strike,
                                        'pe_strike': pe_strike,
                                        'ce_long_strike': ce_long_strike,
                                        'pe_long_strike': pe_long_strike,
                                        'opt_type': opt_type_lbl,
                                        'action': 'SELL',
                                        'direction': 'SELL',
                                        'entry_spot': round(float(s), 2),
                                        'entry_price': round(float(entry_comb), 2),
                                        'iv': avg_iv,
                                        'delta': 0.0,
                                        'sl_price': round(float(entry_comb * (1.0 + eff_sl)), 2),
                                        't1_price': round(float(entry_comb * (1.0 - eff_t1)), 2),
                                        't2_price': 0.0,
                                        'lots': trade_lots,
                                        'capital_before': round(float(capital_before), 2),
                                        'capital_deployed': round(float(capital_deployed), 2),
                                        't1_hit': False,
                                        'hold_days': 1
                                    }
                                    trade_id_counter += 1
                                    continue
                    continue

                # Directional Buyer Entries
                if i < 15 or time_part < '09:25:00' or time_part > '15:00:00':
                    continue

                prev_spots = spots[:i]
                day_high_so_far = np.max(prev_spots)
                day_low_so_far = np.min(prev_spots)

                window_s = spots[max(0, i - 40):i + 1]
                dsp = MasterSignalEngine.evaluate_dsp_signals(window_s)
                trig = dsp.get('trigger', 'NEUTRAL')
                slope = float(dsp.get('ss_slope', 0.0))

                signal_type = None
                target_strike: Optional[float] = None
                entry_price: Optional[float] = None

                if strat_upper == 'AFTERNOON_GAMMA_COIL':
                    # Strict afternoon timing window: 13:15 to 14:25 IST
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
                    # Multi-Timeframe Institutional Flow & Velocity Surge
                    if '09:30:00' <= time_part <= '14:45:00' and i >= 25:
                        vel_5m = (spots[i] - spots[i-5]) / 5.0
                        vel_abs_5m = abs(vel_5m)
                        past_20_vel = np.abs(np.diff(spots[i-20:i]))
                        baseline_vel = float(np.mean(past_20_vel)) if len(past_20_vel) > 0 else 1.0
                        baseline_vel = max(0.4, baseline_vel)
                        vel_surge_ratio = vel_abs_5m / baseline_vel

                        # Extreme flow acceleration (> 1.8x baseline velocity)
                        if vel_surge_ratio >= 1.8:
                            if vel_5m > 0 and s > e and slope >= 0.20 and (trig == 'LONG_CALL'):
                                signal_type = 'CE'
                            elif vel_5m < 0 and s < e and slope <= -0.20 and (trig == 'LONG_PUT'):
                                signal_type = 'PE'

                elif is_buyer_20k:
                    # Specialized 20K Small Capital Option Buyer Strategy
                    # 1. Daily risk check
                    if daily_losses >= 1:
                        continue
                    if (i - last_exit_idx) < 15:
                        continue

                    # 2. Institutional Trading Window Gate: 09:40-11:15 & 13:15-14:35
                    is_in_window = ('09:40:00' <= time_part <= '11:15:00') or ('13:15:00' <= time_part <= '14:35:00')
                    if not is_in_window or i < 40:
                        continue

                    # 3. Adaptive Drawdown Controller
                    dd_from_peak = (peak_capital - current_capital) / peak_capital if peak_capital > 0 else 0.0
                    if dd_from_peak >= 0.05:
                        eff_slope = 0.28
                        eff_max_risk = 260.0
                    else:
                        eff_slope = 0.22
                        eff_max_risk = 340.0

                    # 4. Range Breakout + EMA-9/VWAP Confluence
                    past_15 = spots[i - 15:i]
                    p15_max = np.max(past_15)
                    p15_min = np.min(past_15)

                    if s > p15_max and s > e and s > v and slope >= eff_slope and trig == 'LONG_CALL':
                        signal_type = 'CE'
                    elif s < p15_min and s < e and s < v and slope <= -eff_slope and trig == 'LONG_PUT':
                        signal_type = 'PE'
                    else:
                        continue

                    # 5. Strike Selection & Risk Sizing
                    atm_base = round(s / 50.0) * 50.0
                    cand_strikes = [atm_base + k * 50.0 for k in range(-4, 5)]
                    cand = []
                    for stk_k in cand_strikes:
                        p_k = lookup.get((t_str, stk_k, signal_type))
                        if p_k is not None and 35.0 <= p_k <= 75.0:
                            cand.append((stk_k, p_k))
                    if not cand:
                        continue
                    cand.sort(key=lambda x: abs(x[1] - 52.0))
                    target_strike, entry_price = cand[0]
                    if entry_price is None:
                        continue

                    # Risk limit check (Rs 280-360 risk per trade)
                    trade_risk = entry_price * eff_sl * self.lot_size
                    if trade_risk > eff_max_risk or (entry_price * self.lot_size > current_capital * 0.45):
                        continue

                elif strat_upper in ('DAILY_MOMENTUM_BUYER', 'DAILY_BUYER'):
                    # Institutional Trading Window Gate: 09:40-11:15 & 13:15-14:35 (Avoid Dead Zone)
                    is_in_window = ('09:40:00' <= time_part <= '11:15:00') or ('13:15:00' <= time_part <= '14:35:00')
                    if is_in_window:
                        is_ce = (s > v) and (s > e) and (slope >= 0.25) and (trig == 'LONG_CALL')
                        is_pe = (s < v) and (s < e) and (slope <= -0.25) and (trig == 'LONG_PUT')
                        if is_ce:
                            signal_type = 'CE'
                        elif is_pe:
                            signal_type = 'PE'

                else:
                    # Triggers: High Breakout, Low Breakdown, Support Bounce, Resistance Rejection
                    is_breakout = (s >= day_high_so_far - 2.0) and (s > e) and (slope >= 0.25) and (trig == 'LONG_CALL')
                    is_breakdown = (s <= day_low_so_far + 3.0) and (s < e) and (slope <= -0.25) and (trig == 'LONG_PUT')
                    # Generalized Support Bounce: spot near session low, reclaims 9-EMA with positive DSP slope
                    is_bounce = (s <= day_low_so_far + 15.0) and (s > e) and (slope >= 0.25) and (trig == 'LONG_CALL')
                    # Generalized Resistance Rejection: spot near session high, rejects 9-EMA with negative DSP slope
                    is_rejection = (s >= day_high_so_far - 15.0) and (s < e) and (slope <= -0.25) and (trig == 'LONG_PUT')

                    if is_breakout or is_bounce:
                        signal_type = 'CE'
                    elif is_breakdown or is_rejection:
                        signal_type = 'PE'

                # Macro Trend Filter Alignment
                if (align_macro_trend or strat_upper == 'RADAR_TREND') and signal_type:
                    if signal_type == 'CE' and s < v:
                        signal_type = None
                    elif signal_type == 'PE' and s > v:
                        signal_type = None

                if signal_type:
                    # Directional Cooldown: Avoid repeated whipsaws in same direction
                    if signal_type == last_exit_dir and (i - last_exit_idx) < 15:
                        continue

                    # Strike Selection
                    if not is_buyer_20k:
                        target_strike = None
                        entry_price = None

                        if is_convexity:
                            # Full range OTM scan in sweet spot ₹15 to ₹55
                            candidates = []
                            for (ts_k, stk_k, otype_k), p_k in lookup.items():
                                if ts_k == t_str and otype_k == signal_type and 15.0 <= p_k <= 55.0:
                                    if signal_type == 'CE' and stk_k >= s:
                                        candidates.append((stk_k, p_k))
                                    elif signal_type == 'PE' and stk_k <= s:
                                        candidates.append((stk_k, p_k))
                            if candidates:
                                candidates.sort(key=lambda x: abs(x[1] - 30.0))
                                target_strike, entry_price = candidates[0]

                        if entry_price is None:
                            if is_convexity or 'OTM' in strat_upper:
                                strike_val: float = float((round(s / 50.0) + (1 if signal_type == 'CE' else -1)) * 50.0)
                            else:
                                strike_val: float = float(round(s / 50.0) * 50.0)
                            target_strike = strike_val
                            entry_price = lookup.get((t_str, strike_val, signal_type))

                    if target_strike is None or entry_price is None or entry_price <= 1.0:
                        continue

                    # Position Sizing: MAX_CAPITAL dynamic compounding or FIXED_LOTS
                    cost_per_lot = max(10.0, entry_price * self.lot_size)
                    if is_max_capital:
                        trade_lots = int(current_capital // cost_per_lot)
                    else:
                        trade_lots = max(1, lots)

                    if trade_lots < 1:
                        continue

                    capital_deployed = round(trade_lots * cost_per_lot, 2)
                    capital_before = current_capital

                    # Build Trade Record
                    contract_lbl = f"{int(target_strike)} {signal_type}"
                    m_tuple = lookup_meta.get((t_str, target_strike, signal_type), (0.0, 0.0, ''))
                    nse_symbol = m_tuple[2] if (len(m_tuple) > 2 and m_tuple[2] and m_tuple[2] != 'NSE:NIFTY50-INDEX') else f"NIFTY {contract_lbl}"
                    active_trade = {
                        'trade_id': f"TR_{dt}_{trade_id_counter:03d}",
                        'date': dt,
                        'strategy': strategy_name,
                        'mode': mode,
                        'entry_time': t_str,
                        'contract': contract_lbl,
                        'symbol': nse_symbol,
                        'bhavcopy_symbol': nse_symbol,
                        'strike': float(target_strike),
                        'opt_type': signal_type,
                        'action': 'BUY',
                        'direction': 'BUY',
                        'entry_spot': round(float(s), 2),
                        'entry_price': round(float(entry_price), 2),
                        'iv': round(float(m_tuple[0]), 1),
                        'delta': round(float(m_tuple[1]), 2),
                        'sl_price': round(float(entry_price * (1.0 - eff_sl)), 2),
                        't1_price': round(float(entry_price * (1.0 + eff_t1)), 2),
                        't2_price': round(float(entry_price * (1.0 + eff_t2)), 2),
                        'lots': 1 if is_buyer_20k else trade_lots,
                        'capital_before': round(float(capital_before), 2),
                        'capital_deployed': round(float(capital_deployed), 2),
                        't1_hit': False,
                        'hold_days': 1,
                        'entry_bar_idx': i,
                        'be_locked': False,
                        'peak_price': float(entry_price)
                    }
                    trade_id_counter += 1

        # Mark-to-market close any trade remaining open at end of backtest period
        if active_trade is not None:
            last_dt = run_dates[-1]
            last_ts = f"{last_dt} 15:30:00"
            stk = float(active_trade['strike'])
            otype = str(active_trade['opt_type'])
            if otype in ('STRADDLE', 'STRANGLE', 'IRON_CONDOR', 'SPREAD', 'BULL_PUT_SPREAD', 'BEAR_CALL_SPREAD'):
                last_p = active_trade['entry_price']
                ce_stk = active_trade.get('ce_strike')
                pe_stk = active_trade.get('pe_strike')
                ce_l_stk = active_trade.get('ce_long_strike')
                pe_l_stk = active_trade.get('pe_long_strike')
                if len(timestamps) > 0 and lookup:
                    for back_i in range(len(timestamps)-1, -1, -1):
                        chk_ts = str(timestamps[back_i])
                        ce_p = lookup.get((chk_ts, ce_stk, 'CE'), 0.0) if ce_stk is not None else 0.0
                        pe_p = lookup.get((chk_ts, pe_stk, 'PE'), 0.0) if pe_stk is not None else 0.0
                        ce_l_p = lookup.get((chk_ts, ce_l_stk, 'CE'), 0.0) if ce_l_stk is not None else 0.0
                        pe_l_p = lookup.get((chk_ts, pe_l_stk, 'PE'), 0.0) if pe_l_stk is not None else 0.0
                        comb_p = round(((ce_p or 0.0) + (pe_p or 0.0)) - ((ce_l_p or 0.0) + (pe_l_p or 0.0)), 2)
                        if comb_p > 0:
                            last_p = comb_p
                            last_ts = chk_ts
                            break
            else:
                last_p = active_trade['entry_price']
                if len(timestamps) > 0 and lookup:
                    for back_i in range(len(timestamps)-1, -1, -1):
                        chk_ts = str(timestamps[back_i])
                        p_val = lookup.get((chk_ts, stk, otype))
                        if p_val is not None:
                            last_p = p_val
                            last_ts = chk_ts
                            break
            _close_trade(active_trade, last_ts, last_p, "END_OF_PERIOD")
            active_trade = None

        # Calculate backtest summary metrics
        if not all_trades:
            return {
                'ok': True,
                'summary': {
                    'strategy': strategy_name,
                    'mode': mode,
                    'start_date': run_dates[0],
                    'end_date': run_dates[-1],
                    'days_analyzed': len(run_dates),
                    'total_trades': 0,
                    'winning_trades': 0,
                    'losing_trades': 0,
                    'win_rate_pct': 0.0,
                    'profit_factor': 0.0,
                    'total_net_pnl': 0.0,
                    'max_drawdown': 0.0,
                    'max_drawdown_pct': 0.0,
                    'initial_capital': initial_capital,
                    'final_capital': initial_capital,
                    'total_roi_pct': 0.0,
                    'min_lots': 0,
                    'max_lots': 0
                },
                'trades': [],
                'equity_curve': []
            }

        pnls = [t['lot_pnl'] for t in all_trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        total_net_pnl = round(sum(pnls), 2)
        win_rate = round((len(wins) / len(pnls)) * 100.0, 1)
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else 99.0

        cum_pnl = np.cumsum(pnls)
        peaks = np.maximum.accumulate(cum_pnl)
        drawdowns = peaks - cum_pnl
        max_dd = round(float(np.max(drawdowns)), 2) if len(drawdowns) else 0.0

        # Capital equity curve
        cap_series = [t['capital_after'] for t in all_trades]
        cap_peaks = np.maximum.accumulate(cap_series)
        cap_dd = cap_peaks - np.array(cap_series)
        max_dd_val = float(np.max(cap_dd)) if len(cap_dd) else 0.0
        max_dd_pct = float(round(np.max(cap_dd / (cap_peaks + 1e-9)) * 100.0, 2)) if len(cap_dd) else 0.0
        final_capital = float(all_trades[-1]['capital_after'])
        total_roi_pct = round(((final_capital - initial_capital) / initial_capital) * 100.0, 2)

        min_lots = min(t['lots'] for t in all_trades)
        max_lots = max(t['lots'] for t in all_trades)

        t1_hits = sum(1 for t in all_trades if 'TARGET_1' in t['exit_reason'] or 'T1_' in t['exit_reason'])
        t2_hits = sum(1 for t in all_trades if 'TARGET_2' in t['exit_reason'])
        sl_hits = sum(1 for t in all_trades if 'STOP_LOSS' in t['exit_reason'] or 'PARTIAL_SL' in t['exit_reason'])
        be_hits = sum(1 for t in all_trades if 'BREAKEVEN' in t['exit_reason'])

        equity_curve = [
            {
                'date': t['date'],
                'trade_id': t['trade_id'],
                'pnl': t['lot_pnl'],
                'cum_pnl': round(float(cum), 2),
                'capital': t['capital_after'],
                'lots': t['lots']
            }
            for t, cum in zip(all_trades, cum_pnl)
        ]

        summary = {
            'strategy': strategy_name,
            'mode': mode,
            'start_date': run_dates[0],
            'end_date': run_dates[-1],
            'days_analyzed': len(run_dates),
            'total_trades': len(all_trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate_pct': win_rate,
            'profit_factor': profit_factor,
            'total_net_pnl': total_net_pnl,
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd_pct,
            'initial_capital': initial_capital,
            'final_capital': final_capital,
            'total_roi_pct': total_roi_pct,
            'min_lots': min_lots,
            'max_lots': max_lots,
            'target_1_hits': t1_hits,
            'target_2_hits': t2_hits,
            'stop_loss_hits': sl_hits,
            'breakeven_hits': be_hits,
            'target_mode': tgt_mode,
            'trailing_sl_mode': trail_mode,
            'book_pct_t1': book_pct,
            'sl_pct': eff_sl,
            't1_pct': eff_t1,
            't2_pct': eff_t2
        }

        return {
            'ok': True,
            'start_date': run_dates[0],
            'end_date': run_dates[-1],
            'summary': summary,
            'trades': all_trades,
            'equity_curve': equity_curve
        }
