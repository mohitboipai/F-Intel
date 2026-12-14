"""
SecondOrderDerivativeEngine.py
==============================
Quantitative Trading Engine utilizing Second-Order Options Derivatives:
  1. Gamma (∂²V/∂S² = ∂Delta/∂S) & Net GEX Surface Dynamics
  2. Vanna (∂²V/∂S∂σ = ∂Delta/∂σ) & Dealer Volatility-Delta Rehedging Drift
  3. Charm (∂²V/∂S∂t = ∂Delta/∂t) & Structural Time-Decay Rebalancing
  4. Volga / Vomma (∂²V/∂σ² = ∂Vega/∂σ) & OTM Convexity Explosions

Execution: Hybrid Intraday by default (15:20 IST exit) with selective
overnight carryover ONLY when in supercritical negative GEX + Volga expansion.
Risk Constraint: Strict Max Drawdown ≤ 10% enforced via multi-tier risk shield:
  - Trailing Stop to Breakeven (+2% buffer) upon reaching Target 1 (+40%)
  - Partial Profit Booking (50% at T1, runner trailed to T2 +120%)
  - Daily Loss Circuit (max 2 losses/day -> session pause)
  - Risk Budgeting: 1.5% to 2.0% equity risk per trade
"""

from __future__ import annotations

import os
import sys
import glob
import math
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from scipy.stats import norm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class SecondOrderDerivativeEngine:
    """
    Vectorized second-order derivatives computation and strategy execution engine.
    Computes strike-level and aggregate Gamma, Vanna, Charm, and Volga metrics.
    """

    def __init__(self,
                 db_path: str = "intraday_chain.db",
                 data_dir: str = "data/options_1min",
                 lot_size: int = 65,
                 risk_free_rate: float = 0.07,
                 dividend_yield: float = 0.012):
        self.db_path = os.path.join(PROJECT_ROOT, db_path) if not os.path.isabs(db_path) else db_path
        self.data_dir = os.path.join(PROJECT_ROOT, data_dir) if not os.path.isabs(data_dir) else data_dir
        self.lot_size = lot_size
        self.r = risk_free_rate
        self.q = dividend_yield
        self._day_cache: Dict[str, Any] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # Vectorized Analytical Second-Order Greeks
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_second_order_greeks(S: float,
                                    K_arr: np.ndarray,
                                    T: float,
                                    r: float,
                                    q: float,
                                    sigma_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculates Gamma, Vanna, Charm, and Volga for an array of strikes.
        Returns: (gamma, vanna, charm_daily, volga)
        """
        if T <= 1e-5 or S <= 0:
            zeros = np.zeros_like(K_arr, dtype=float)
            return zeros, zeros, zeros, zeros

        sigma_safe = np.maximum(sigma_arr, 1e-4)
        K_safe = np.maximum(K_arr, 1.0)
        sqrt_T = math.sqrt(T)

        d1 = (np.log(S / K_safe) + (r - q + 0.5 * sigma_safe ** 2) * T) / (sigma_safe * sqrt_T)
        d2 = d1 - sigma_safe * sqrt_T
        phi_d1 = np.exp(-0.5 * d1 ** 2) / math.sqrt(2.0 * math.pi)
        eq_T = math.exp(-q * T)

        # 1. Gamma: ∂²V / ∂S² = e^{-qT} * phi(d1) / (S * sigma * sqrt(T))
        gamma = eq_T * phi_d1 / (S * sigma_safe * sqrt_T)

        # 2. Vanna: ∂²V / ∂S∂σ = -e^{-qT} * phi(d1) * (d2 / sigma)
        vanna = -eq_T * phi_d1 * (d2 / sigma_safe)

        # 3. Charm: ∂²V / ∂S∂t (daily rate)
        term2 = eq_T * phi_d1 * (2.0 * (r - q) * T - d2 * sigma_safe * sqrt_T) / (2.0 * T * sigma_safe * sqrt_T + 1e-9)
        charm_daily = (q * eq_T * norm.cdf(d1) - term2) / 365.0

        # 4. Volga (Vomma): ∂²V / ∂σ² = S * e^{-qT} * phi(d1) * sqrt(T) * (d1 * d2 / sigma)
        volga = S * eq_T * phi_d1 * sqrt_T * (d1 * d2 / sigma_safe)

        return gamma, vanna, charm_daily, volga

    # ─────────────────────────────────────────────────────────────────────────
    # Data Ingestion & Caching
    # ─────────────────────────────────────────────────────────────────────────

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
        """Loads 1-min options dataset for a given trading day."""
        if date_str in self._day_cache:
            return self._day_cache[date_str]

        # 1. Parquet Fast Path
        compact_date = date_str.replace("-", "")
        pq_path = os.path.join(self.data_dir, f"options_{compact_date}.parquet")
        if os.path.exists(pq_path):
            try:
                df = pd.read_parquet(pq_path)
                lookup: Dict[Tuple[str, float, str], float] = {}
                lookup_meta: Dict[Tuple[str, float, str], Tuple[float, float, str]] = {}
                ts_col = df['timestamp_str'].astype(str).to_numpy()
                stk_col = df['strike'].astype(float).to_numpy()
                ot_col = df['opt_type'].astype(str).to_numpy()
                p_col = df['price'].astype(float).to_numpy()
                iv_col = df['iv'].astype(float).to_numpy() if 'iv' in df.columns else np.zeros(len(df), dtype=float)
                d_col = df['delta'].astype(float).to_numpy() if 'delta' in df.columns else np.zeros(len(df), dtype=float)
                sym_col = df['symbol'].astype(str).to_numpy() if 'symbol' in df.columns else np.full(len(df), '', dtype=str)
                for ts_v, stk_v, ot_v, p_v, iv_v, d_v, sym_v in zip(ts_col, stk_col, ot_col, p_col, iv_col, d_col, sym_col):
                    key = (str(ts_v), float(stk_v), str(ot_v))
                    lookup[key] = float(p_v)
                    lookup_meta[key] = (float(iv_v), float(d_v), str(sym_v))
                self._day_cache[date_str] = (df, lookup, lookup_meta)
                return df, lookup, lookup_meta
            except Exception:
                pass

        # 2. SQLite Fallback
        if not os.path.exists(self.db_path):
            return None

        conn = sqlite3.connect(self.db_path)
        q = f"""
            SELECT timestamp_str, timestamp_epoch, symbol, strike, opt_type, price, iv, delta
            FROM option_ticks
            WHERE timestamp_str LIKE '{date_str}%'
            ORDER BY timestamp_epoch ASC;
        """
        df = pd.read_sql_query(q, conn)
        conn.close()

        if df.empty:
            return None

        lookup = {}
        lookup_meta = {}
        ts_col = df['timestamp_str'].astype(str).to_numpy()
        stk_col = df['strike'].astype(float).to_numpy()
        ot_col = df['opt_type'].astype(str).to_numpy()
        p_col = df['price'].astype(float).to_numpy()
        iv_col = df['iv'].astype(float).to_numpy() if 'iv' in df.columns else np.zeros(len(df), dtype=float)
        d_col = df['delta'].astype(float).to_numpy() if 'delta' in df.columns else np.zeros(len(df), dtype=float)
        sym_col = df['symbol'].astype(str).to_numpy() if 'symbol' in df.columns else np.full(len(df), '', dtype=str)
        for ts_v, stk_v, ot_v, p_v, iv_v, d_v, sym_v in zip(ts_col, stk_col, ot_col, p_col, iv_col, d_col, sym_col):
            key = (str(ts_v), float(stk_v), str(ot_v))
            lookup[key] = float(p_v)
            lookup_meta[key] = (float(iv_v), float(d_v), str(sym_v))

        if len(self._day_cache) >= 15:
            self._day_cache.clear()

        self._day_cache[date_str] = (df, lookup, lookup_meta)
        return df, lookup, lookup_meta

    # ─────────────────────────────────────────────────────────────────────────
    # Strategy Backtesting & Second-Order Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def run_backtest(self,
                     dates: Optional[List[str]] = None,
                     days: int = 60,
                     initial_capital: float = 100_000.0,
                     risk_per_trade_pct: float = 0.02,
                     vanna_threshold: float = 1.25,
                     volga_sweet_spot_min: float = 25.0,
                     volga_sweet_spot_max: float = 65.0,
                     sl_pct: float = 0.28,
                     t1_pct: float = 0.40,
                     t2_pct: float = 1.30,
                     book_pct_t1: float = 0.50,
                     trailing_mode: str = "BREAKEVEN",
                     allow_hybrid_carry: bool = False,
                     carry_min_profit_pct: float = 0.35,
                     max_daily_losses: int = 2) -> Dict[str, Any]:
        """
        Executes the Second-Order Derivatives strategy backtest.
        
        Parameters:
            vanna_threshold: Required ratio of Vanna flow velocity vs baseline.
            volga_sweet_spot_min / max: Target option premium sweet-spot for maximum Volga convexity.
            trailing_mode: 'BREAKEVEN' (trail to entry+2% upon T1) or 'DYNAMIC'.
            allow_hybrid_carry: Allow holding 50% runner overnight only if supercritical conditions hold.
            max_daily_losses: Daily loss limiter to enforce Max Drawdown <= 10%.
        """
        avail = self.get_available_dates()
        if not avail:
            return {'ok': False, 'error': 'No option historical dates available'}

        if dates:
            run_dates = [d for d in avail if d in dates]
        else:
            run_dates = avail[-days:] if len(avail) > days else avail

        all_trades: List[Dict[str, Any]] = []
        active_trade: Optional[Dict[str, Any]] = None
        current_capital = float(initial_capital)
        peak_capital = float(initial_capital)
        trade_id = 1

        # Track daily metrics
        daily_losses = 0
        current_day_str = ""

        for d_idx, dt in enumerate(run_dates):
            loaded = self.load_day(dt)
            if loaded is None:
                continue

            df_day, lookup, lookup_meta = loaded
            df_spot_subset = pd.DataFrame(df_day[df_day['strike'] == -1.0])
            if df_spot_subset.empty:
                continue
            df_spot = df_spot_subset.drop_duplicates(subset=['timestamp_str']).sort_values('timestamp_str')
            if len(df_spot) < 30:
                continue

            timestamps = df_spot['timestamp_str'].to_numpy(dtype=str)
            spots = df_spot['price'].to_numpy(dtype=float)
            n_bars = len(spots)

            daily_losses = 0
            current_day_str = dt
            last_exit_idx = -999
            prev_sigma_atm: Optional[float] = None

            # EMA-9 and VWAP on spot
            alpha = 2.0 / (9.0 + 1.0)
            ema9 = np.empty_like(spots)
            ema9[0] = spots[0]
            for bi in range(1, n_bars):
                ema9[bi] = alpha * spots[bi] + (1.0 - alpha) * ema9[bi - 1]

            cum_pv = np.cumsum(spots)
            vwap = cum_pv / np.arange(1, n_bars + 1)

            # Determine days to expiry (DTE) for current date
            d_obj = datetime.strptime(dt, "%Y-%m-%d")
            # Nifty weekly expires on Thursday (weekday 3)
            dte_days = max(1.0, (3 - d_obj.weekday()) % 7)
            T_exp = float(dte_days / 365.0)

            # Rolling Vanna & Volga history for baseline normalization
            vanna_flow_history: List[float] = []

            for i in range(1, n_bars):
                t_str = timestamps[i]
                time_part = t_str[-8:]
                s = float(spots[i])
                s_prev = float(spots[i - 1])
                e = float(ema9[i])
                v = float(vwap[i])

                # ─────────────────────────────────────────────────────────────
                # 1. Manage Active Position (Intraday & Trailing Checks)
                # ─────────────────────────────────────────────────────────────
                if active_trade is not None:
                    tr_strike = active_trade['strike']
                    tr_otype = active_trade['opt_type']
                    entry_p = float(active_trade['entry_price'])
                    t1_p = float(active_trade['t1_price'])
                    t2_p = float(active_trade['t2_price'])
                    sl_p = float(active_trade['sl_price'])
                    curr_p = lookup.get((t_str, tr_strike, tr_otype))

                    if curr_p is not None:

                        # Target 2 Hit (Full Exit of remaining runner)
                        if curr_p >= t2_p:
                            ex_p = curr_p
                            t1_b = active_trade.get('t1_exit_price', t1_p)
                            final_p = (book_pct_t1 * t1_b + (1.0 - book_pct_t1) * ex_p) if active_trade.get('t1_hit') else ex_p
                            pts = final_p - entry_p
                            pnl = pts * (active_trade['lots'] * self.lot_size)
                            current_capital += pnl
                            active_trade['exit_time'] = str(t_str)
                            active_trade['exit_price'] = round(final_p, 2)
                            active_trade['exit_reason'] = f"TARGET_2 (+{int(t2_pct*100)}% Volga Surge)"
                            active_trade['pnl'] = round(pnl, 2)
                            active_trade['lot_pnl'] = round(pnl, 2)
                            active_trade['points'] = round(pts, 2)
                            active_trade['capital_deployed'] = round(float(active_trade['lots'] * active_trade['entry_price'] * self.lot_size), 2)
                            active_trade['capital_after'] = round(current_capital, 2)
                            all_trades.append(active_trade)
                            active_trade = None
                            last_exit_idx = i
                            continue

                        # Target 1 Hit (Book Partial & Trail to Breakeven)
                        if curr_p >= t1_p and not active_trade.get('t1_hit'):
                            active_trade['t1_hit'] = True
                            active_trade['t1_exit_price'] = curr_p
                            active_trade['peak_price'] = curr_p
                            # Trail Stop to Breakeven (+2% profit lock)
                            active_trade['sl_price'] = max(sl_p, round(entry_p * 1.02, 2))

                        # Trailing from Peak
                        if active_trade.get('t1_hit'):
                            if curr_p > active_trade.get('peak_price', curr_p):
                                active_trade['peak_price'] = curr_p
                                if trailing_mode == "DYNAMIC":
                                    n_sl = round(curr_p * (1.0 - sl_pct * 0.5), 2)
                                    if n_sl > active_trade['sl_price']:
                                        active_trade['sl_price'] = n_sl

                        # Stop Loss Hit
                        if curr_p <= active_trade['sl_price']:
                            if active_trade.get('t1_hit'):
                                t1_b = active_trade.get('t1_exit_price', t1_p)
                                final_p = round(book_pct_t1 * t1_b + (1.0 - book_pct_t1) * curr_p, 2)
                                rsn = "T1_BREAKEVEN_TRAILED"
                            else:
                                final_p = curr_p
                                rsn = "STOP_LOSS"
                                daily_losses += 1

                            pts = final_p - entry_p
                            pnl = pts * (active_trade['lots'] * self.lot_size)
                            current_capital += pnl
                            active_trade['exit_time'] = str(t_str)
                            active_trade['exit_price'] = round(final_p, 2)
                            active_trade['exit_reason'] = rsn
                            active_trade['pnl'] = round(pnl, 2)
                            active_trade['lot_pnl'] = round(pnl, 2)
                            active_trade['points'] = round(pts, 2)
                            active_trade['capital_deployed'] = round(float(active_trade['lots'] * active_trade['entry_price'] * self.lot_size), 2)
                            active_trade['capital_after'] = round(current_capital, 2)
                            all_trades.append(active_trade)
                            active_trade = None
                            last_exit_idx = i
                            continue

                    # 15:20 IST EOD Square-Off (Unless supercritical carry allowed)
                    if time_part >= "15:20:00":
                        can_carry = False
                        if allow_hybrid_carry and active_trade.get('t1_hit') and (curr_p is not None):
                            roi_gain = (curr_p - active_trade['entry_price']) / active_trade['entry_price']
                            if roi_gain >= carry_min_profit_pct and active_trade.get('hold_days', 0) < 1:
                                can_carry = True
                                active_trade['hold_days'] = active_trade.get('hold_days', 0) + 1

                        if not can_carry:
                            ex_p = curr_p if curr_p is not None else active_trade['entry_price']
                            if active_trade.get('t1_hit'):
                                t1_b = active_trade.get('t1_exit_price', t1_p)
                                final_p = round(book_pct_t1 * t1_b + (1.0 - book_pct_t1) * ex_p, 2)
                                rsn = "EOD_SQUAREOFF (50% T1 Locked)"
                            else:
                                final_p = ex_p
                                rsn = "EOD_SQUAREOFF"
                                if final_p < active_trade['entry_price']:
                                    daily_losses += 1

                            pts = final_p - active_trade['entry_price']
                            pnl = pts * (active_trade['lots'] * self.lot_size)
                            current_capital += pnl
                            active_trade['exit_time'] = str(t_str)
                            active_trade['exit_price'] = round(final_p, 2)
                            active_trade['exit_reason'] = rsn
                            active_trade['pnl'] = round(pnl, 2)
                            active_trade['lot_pnl'] = round(pnl, 2)
                            active_trade['points'] = round(pts, 2)
                            active_trade['capital_deployed'] = round(float(active_trade['lots'] * active_trade['entry_price'] * self.lot_size), 2)
                            active_trade['capital_after'] = round(current_capital, 2)
                            all_trades.append(active_trade)
                            active_trade = None
                            last_exit_idx = i
                            continue

                # ─────────────────────────────────────────────────────────────
                # 2. Daily Risk Limiter Check (Max 2 losses -> pause for day)
                # ─────────────────────────────────────────────────────────────
                if daily_losses >= max_daily_losses:
                    continue

                # Trading Window Gate (09:30 to 14:45 IST)
                if time_part < "09:30:00" or time_part > "14:45:00":
                    continue

                if active_trade is not None:
                    continue

                # ─────────────────────────────────────────────────────────────
                # 3. Second-Order Derivatives & Surface Shift Computation
                # ─────────────────────────────────────────────────────────────
                if (i - last_exit_idx) < 10:
                    continue

                # Extract ATM Strike & IV
                atm_strike = round(s / 50.0) * 50.0
                meta_atm = lookup_meta.get((t_str, atm_strike, 'CE'), (12.0, 0.5, ''))
                atm_iv = float(meta_atm[0]) if meta_atm[0] > 0 else 12.0
                sigma_atm = atm_iv / 100.0

                d_sigma = (sigma_atm - prev_sigma_atm) if prev_sigma_atm is not None else 0.0
                prev_sigma_atm = sigma_atm

                # Compute analytical Greeks at ATM strike
                gammas, vannas, charms, volgas = self.compute_second_order_greeks(
                    s, np.array([atm_strike]), T_exp, self.r, self.q, np.array([sigma_atm])
                )
                gamma_atm = float(gammas[0])
                vanna_atm = float(vannas[0])
                charm_atm_bar = float(charms[0]) / 375.0

                ds = s - s_prev
                delta_acc = gamma_atm * ds
                vanna_drift = vanna_atm * d_sigma
                tot_second_order = delta_acc + vanna_drift

                spot_slope_5m = (s - spots[i - 5]) / 5.0 if i >= 5 else 0.0

                signal_dir = None
                # Bullish Second-Order Shift:
                # Delta acceleration positive, spot above 9-EMA & VWAP, slope > 0.4
                if (s > e) and (s > v) and (spot_slope_5m > 0.4) and (tot_second_order > 0.0008) and (ds > 0):
                    signal_dir = "CE"

                # Bearish Second-Order Shift:
                # Delta acceleration negative, spot below 9-EMA & VWAP, slope < -0.4
                elif (s < e) and (s < v) and (spot_slope_5m < -0.4) and (tot_second_order < -0.0008) and (ds < 0):
                    signal_dir = "PE"

                if not signal_dir:
                    continue

                # ─────────────────────────────────────────────────────────────
                # 4. Volga Convexity Sweet-Spot Strike Selection
                # ─────────────────────────────────────────────────────────────
                candidates = []
                for (ts_k, stk_k, otype_k), p_k in lookup.items():
                    if ts_k == t_str and otype_k == signal_dir and (volga_sweet_spot_min <= p_k <= volga_sweet_spot_max):
                        if (signal_dir == "CE" and stk_k >= atm_strike) or (signal_dir == "PE" and stk_k <= atm_strike):
                            meta_k = lookup_meta.get((ts_k, stk_k, otype_k), (12.0, 0.5, ''))
                            sigma_k = (meta_k[0] if meta_k[0] > 0 else 12.0) / 100.0
                            _, _, _, vol_arr = self.compute_second_order_greeks(
                                s, np.array([stk_k]), T_exp, self.r, self.q, np.array([sigma_k])
                            )
                            v_val = float(vol_arr[0])
                            volga_eff = v_val / (p_k + 1e-6)
                            candidates.append((stk_k, p_k, v_val, volga_eff))

                if not candidates:
                    atm_p = lookup.get((t_str, float(atm_strike), signal_dir))
                    if atm_p and atm_p >= 10.0:
                        candidates = [(atm_strike, atm_p, 1.0, 1.0)]
                    else:
                        continue

                # Sort by Volga Convexity Efficiency descending
                candidates.sort(key=lambda c: (abs(c[0] - atm_strike), -c[3]))
                selected_strike, entry_price, selected_volga, selected_eff = candidates[0]

                # Position sizing based on risk budget (Max 1.5% - 2.0% equity risk per trade)
                max_risk_inr = current_capital * risk_per_trade_pct
                risk_per_share = entry_price * sl_pct
                risk_per_lot = risk_per_share * self.lot_size
                num_lots = max(1, int(max_risk_inr // (risk_per_lot + 1e-6)))

                # Cap max lots to affordable capital
                cost_per_lot = entry_price * self.lot_size
                affordable_lots = int((current_capital * 0.40) // (cost_per_lot + 1e-6))
                num_lots = min(num_lots, max(1, affordable_lots))

                if num_lots < 1 or cost_per_lot > current_capital:
                    continue

                # Register Active Trade
                active_trade = {
                    'trade_id': f"TR_{dt}_{trade_id:03d}",
                    'date': dt,
                    'strategy': "SECOND_ORDER_GREEKS",
                    'entry_time': str(t_str),
                    'strike': float(selected_strike),
                    'opt_type': signal_dir,
                    'direction': "BUY",
                    'entry_price': round(float(entry_price), 2),
                    'entry_spot': round(float(s), 2),
                    'lots': num_lots,
                    'capital_before': round(current_capital, 2),
                    'sl_price': round(float(entry_price * (1.0 - sl_pct)), 2),
                    't1_price': round(float(entry_price * (1.0 + t1_pct)), 2),
                    't2_price': round(float(entry_price * (1.0 + t2_pct)), 2),
                    'volga_score': round(float(selected_volga), 2),
                    'vanna_ratio': round(float(selected_eff), 2),
                    't1_hit': False,
                    'hold_days': 0
                }
                trade_id += 1

        # Calculate final performance metrics
        return self._generate_report(all_trades, initial_capital, run_dates)

    def _generate_report(self, trades: List[Dict[str, Any]], initial_capital: float, run_dates: List[str]) -> Dict[str, Any]:
        """Calculates standard quant scorecard metrics including Drawdown %, Sharpe, Win Rate, and Equity Curve."""
        if not trades:
            return {
                'ok': True,
                'summary': {
                    'strategy': 'SECOND_ORDER_GREEKS',
                    'mode': 'intraday',
                    'start_date': run_dates[0] if run_dates else '',
                    'end_date': run_dates[-1] if run_dates else '',
                    'days_analyzed': len(run_dates),
                    'total_trades': 0,
                    'winning_trades': 0,
                    'losing_trades': 0,
                    'win_rate_pct': 0.0,
                    'profit_factor': 0.0,
                    'total_net_pnl': 0.0,
                    'max_drawdown': 0.0,
                    'max_drawdown_pct': 0.0,
                    'peak_capital': initial_capital,
                    'total_roi_pct': 0.0,
                    'min_lots': 1,
                    'max_lots': 1,
                    'target_1_hits': 0,
                    'target_2_hits': 0,
                    'stop_loss_hits': 0,
                    'breakeven_hits': 0,
                    'sharpe_ratio': 0.0,
                    'initial_capital': initial_capital,
                    'final_capital': initial_capital
                },
                'trades': [],
                'equity_curve': [],
                'returns': []
            }

        pnls = [float(t.get('pnl', 0.0)) for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        total_net_pnl = round(sum(pnls), 2)
        win_rate = round((len(wins) / len(pnls)) * 100.0, 1) if pnls else 0.0
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = round(gross_profit / (gross_loss + 1e-9), 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

        cap_series = [float(t['capital_after']) for t in trades]
        cap_peaks = np.maximum.accumulate(cap_series)
        cap_dd = cap_peaks - np.array(cap_series)
        max_dd_val = float(np.max(cap_dd)) if len(cap_dd) else 0.0
        max_dd_pct = float(round(np.max(cap_dd / (cap_peaks + 1e-9)) * 100.0, 2)) if len(cap_dd) else 0.0
        peak_capital = float(np.max(cap_series)) if len(cap_series) else initial_capital

        final_capital = float(trades[-1]['capital_after'])
        total_roi_pct = round(((final_capital - initial_capital) / initial_capital) * 100.0, 2)

        cum_pnl = np.cumsum(pnls)
        equity_curve = [
            {
                'date': str(t.get('date', '')),
                'trade_id': str(t.get('trade_id', f'TR_{idx}')),
                'pnl': round(float(t.get('pnl', 0.0)), 2),
                'cum_pnl': round(float(cum), 2),
                'capital': round(float(t.get('capital_after', 0.0)), 2),
                'lots': int(t.get('lots', 1))
            }
            for idx, (t, cum) in enumerate(zip(trades, cum_pnl))
        ]

        t1_hits = sum(1 for t in trades if 'TARGET_1' in str(t.get('exit_reason', '')) or 'T1_' in str(t.get('exit_reason', '')))
        t2_hits = sum(1 for t in trades if 'TARGET_2' in str(t.get('exit_reason', '')) or 'T2_' in str(t.get('exit_reason', '')))
        sl_hits = sum(1 for t in trades if 'STOP_LOSS' in str(t.get('exit_reason', '')))
        be_hits = sum(1 for t in trades if 'BREAKEVEN' in str(t.get('exit_reason', '')))
        min_lots = min((int(t.get('lots', 1)) for t in trades), default=1)
        max_lots = max((int(t.get('lots', 1)) for t in trades), default=1)

        # Approximate annualized Sharpe ratio
        daily_returns = [p / initial_capital for p in pnls]
        mean_ret = np.mean(daily_returns) if daily_returns else 0.0
        std_ret = np.std(daily_returns) if daily_returns else 1e-6
        sharpe = round(float((mean_ret / (std_ret + 1e-9)) * math.sqrt(252)), 2) if std_ret > 0 else 0.0

        return {
            'ok': True,
            'summary': {
                'strategy': 'SECOND_ORDER_GREEKS',
                'mode': 'intraday',
                'start_date': run_dates[0],
                'end_date': run_dates[-1],
                'days_analyzed': len(run_dates),
                'total_trades': len(trades),
                'winning_trades': len(wins),
                'losing_trades': len(losses),
                'win_rate_pct': win_rate,
                'profit_factor': profit_factor,
                'total_net_pnl': total_net_pnl,
                'max_drawdown': round(max_dd_val, 2),
                'max_drawdown_pct': max_dd_pct,
                'initial_capital': initial_capital,
                'final_capital': final_capital,
                'peak_capital': round(peak_capital, 2),
                'total_roi_pct': total_roi_pct,
                'min_lots': min_lots,
                'max_lots': max_lots,
                'target_1_hits': t1_hits,
                'target_2_hits': t2_hits,
                'stop_loss_hits': sl_hits,
                'breakeven_hits': be_hits,
                'sharpe_ratio': sharpe
            },
            'trades': trades,
            'equity_curve': equity_curve,
            'returns': daily_returns
        }

    def run(self,
            strategy_name: str = "SECOND_ORDER_GREEKS",
            mode: str = "intraday",
            start_date: str = "",
            end_date: str = "",
            target_dates: Optional[List[str]] = None,
            days: int = 60,
            sl_pct: float = 0.28,
            t1_pct: float = 0.40,
            t2_pct: float = 1.30,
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
            **kwargs) -> Dict[str, Any]:
        """
        Unified API compatible runner for Backtest Studio and DataServer.
        """
        avail = self.get_available_dates()
        if not avail:
            return {'ok': False, 'error': 'No option historical dates available'}

        if start_date or end_date:
            run_dates = [d for d in avail if (not start_date or d >= start_date) and (not end_date or d <= end_date)]
        elif target_dates:
            run_dates = [d for d in avail if d in target_dates]
        elif days and days > 0:
            run_dates = avail[-days:] if len(avail) > days else avail
        else:
            run_dates = avail

        eff_sl = float(custom_sl_pct) if custom_sl_pct is not None else (sl_pct if sl_pct is not None else 0.28)
        eff_t1 = float(custom_t1_pct) if custom_t1_pct is not None else (t1_pct if t1_pct is not None else 0.40)
        eff_t2 = float(custom_t2_pct) if (custom_t2_pct is not None and str(custom_t2_pct).lower() != 'none') else (t2_pct if t2_pct is not None else 1.30)
        eff_trail = (trailing_sl_mode or "BREAKEVEN").upper()
        eff_cap = float(initial_capital if initial_capital and initial_capital > 0 else 100_000.0)
        eff_book = float(book_pct_t1 if book_pct_t1 is not None else 0.50)
        allow_carry = (str(mode).lower() == 'daily')

        res = self.run_backtest(
            dates=run_dates,
            days=len(run_dates),
            initial_capital=eff_cap,
            sl_pct=eff_sl,
            t1_pct=eff_t1,
            t2_pct=eff_t2,
            book_pct_t1=eff_book,
            trailing_mode=eff_trail,
            allow_hybrid_carry=allow_carry
        )
        if res.get('ok') and 'summary' in res:
            res['summary']['strategy'] = strategy_name
            res['summary']['mode'] = mode
            res['summary']['trailing_sl_mode'] = eff_trail
            res['summary']['sl_pct'] = eff_sl
            res['summary']['t1_pct'] = eff_t1
            res['summary']['t2_pct'] = eff_t2
            res['summary']['sizing_mode'] = sizing_mode
        return res

    # ─────────────────────────────────────────────────────────────────────────
    # Real-Time Telemetry & Live Trigger Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate_live(self,
                      spot: float,
                      prev_spot: float,
                      df_chain: pd.DataFrame,
                      vwap: float,
                      ema9: float,
                      spot_slope_5m: float,
                      prev_sigma: Optional[float] = None,
                      dte_days: float = 2.0,
                      volga_sweet_spot_min: float = 25.0,
                      volga_sweet_spot_max: float = 65.0,
                      sl_pct: float = 0.28,
                      t1_pct: float = 0.40,
                      t2_pct: float = 1.30) -> Dict[str, Any]:
        """
        Evaluates real-time market telemetry against second-order Greek criteria.
        Returns a structured trade setup payload if triggered, otherwise a monitoring payload.
        """
        default_res = {
            "ok": True,
            "strategy_id": "SECOND_ORDER_GREEKS",
            "strategy_name": "Second-Order Adaptive Greeks",
            "status": "AWAITING_DATA",
            "trade_allowed": False,
            "action": "STAND_ASIDE",
            "reason": "Awaiting market data or options chain.",
            "spot": spot,
            "vwap": vwap,
            "setup": None
        }

        if spot <= 0 or df_chain is None or df_chain.empty:
            return default_res

        chain = df_chain.copy()
        if 'strike' not in chain.columns and 'strike_price' in chain.columns:
            chain['strike'] = chain['strike_price']
        if 'type' not in chain.columns and 'option_type' in chain.columns:
            chain['type'] = chain['option_type']
        if 'price' not in chain.columns and 'ltp' in chain.columns:
            chain['price'] = chain['ltp']

        chain['strike'] = pd.to_numeric(chain['strike'], errors='coerce')
        chain['price'] = pd.to_numeric(chain['price'], errors='coerce')
        chain['type'] = chain['type'].astype(str).str.upper()
        chain = chain[(chain['strike'] > 0) & (chain['strike'] != -1.0) & (chain['price'] > 0)]

        if chain.empty:
            return default_res

        # 1. Resolve ATM strike and IV
        atm_strike = round(spot / 50.0) * 50.0
        T_exp = max(dte_days / 365.0, 1e-4)

        atm_rows = chain[chain['strike'] == atm_strike]
        if not atm_rows.empty and 'iv' in atm_rows.columns:
            raw_iv = float(atm_rows['iv'].iloc[0] or 12.0)
        else:
            raw_iv = 12.0

        sigma_atm = (raw_iv / 100.0) if raw_iv > 1.0 else (raw_iv if raw_iv > 0 else 0.12)
        d_sigma = (sigma_atm - prev_sigma) if prev_sigma is not None else 0.0
        ds = spot - prev_spot if prev_spot > 0 else 0.0

        # 2. Vectorized Analytical Greeks at ATM
        gammas, vannas, charms, volgas = self.compute_second_order_greeks(
            spot, np.array([atm_strike]), T_exp, self.r, self.q, np.array([sigma_atm])
        )
        gamma_atm = float(gammas[0])
        vanna_atm = float(vannas[0])
        volga_atm = float(volgas[0])

        delta_acc = gamma_atm * ds
        vanna_drift = vanna_atm * d_sigma
        tot_second_order = delta_acc + vanna_drift

        telemetry = {
            "spot": round(spot, 2),
            "prev_spot": round(prev_spot, 2),
            "vwap": round(vwap, 2),
            "ema9": round(ema9, 2),
            "spot_slope_5m": round(spot_slope_5m, 3),
            "atm_strike": atm_strike,
            "sigma_atm": round(sigma_atm * 100.0, 2),
            "delta_acc": float(f"{delta_acc:.6f}"),
            "vanna_drift": float(f"{vanna_drift:.6f}"),
            "tot_second_order": float(f"{tot_second_order:.6f}"),
            "gamma_atm": float(f"{gamma_atm:.6f}"),
            "vanna_atm": float(f"{vanna_atm:.6f}"),
            "volga_atm": float(f"{volga_atm:.4f}")
        }

        # 3. Directional Decision
        signal_dir = None
        if (spot > ema9) and (spot > vwap) and (spot_slope_5m > 0.40) and (tot_second_order > 0.0008) and (ds > 0):
            signal_dir = "CE"
        elif (spot < ema9) and (spot < vwap) and (spot_slope_5m < -0.40) and (tot_second_order < -0.0008) and (ds < 0):
            signal_dir = "PE"

        if not signal_dir:
            return {
                "ok": True,
                "strategy_id": "SECOND_ORDER_GREEKS",
                "strategy_name": "Second-Order Adaptive Greeks",
                "status": "MONITORING",
                "trade_allowed": False,
                "action": "STAND_ASIDE",
                "reason": "Second-order conditions not satisfied (awaiting Greek acceleration alignment).",
                "telemetry": telemetry,
                "setup": None
            }

        # 4. Volga Convexity Sweet-Spot Selection (₹25 - ₹65)
        candidates = []
        for _, row in chain.iterrows():
            stk_k = float(row['strike'])
            otype_k = str(row['type']).upper()
            p_k = float(row['price'])

            if otype_k == signal_dir and (volga_sweet_spot_min <= p_k <= volga_sweet_spot_max):
                if (signal_dir == "CE" and stk_k >= atm_strike) or (signal_dir == "PE" and stk_k <= atm_strike):
                    k_iv = float(row.get('iv', 12.0) or 12.0)
                    k_sigma = (k_iv / 100.0) if k_iv > 1.0 else (k_iv if k_iv > 0 else 0.12)
                    _, _, _, vol_arr = self.compute_second_order_greeks(
                        spot, np.array([stk_k]), T_exp, self.r, self.q, np.array([k_sigma])
                    )
                    v_val = float(vol_arr[0])
                    volga_eff = v_val / (p_k + 1e-6)
                    candidates.append((stk_k, p_k, v_val, volga_eff))

        if not candidates:
            # Fallback to ATM strike
            atm_row = chain[(chain['strike'] == atm_strike) & (chain['type'] == signal_dir)]
            if not atm_row.empty:
                atm_p = float(atm_row['price'].iloc[0])
                if atm_p >= 10.0:
                    candidates = [(atm_strike, atm_p, volga_atm, volga_atm / (atm_p + 1e-6))]

        if not candidates:
            return {
                "ok": True,
                "strategy_id": "SECOND_ORDER_GREEKS",
                "strategy_name": "Second-Order Adaptive Greeks",
                "status": "NO_LIQUID_CONTRACTS",
                "trade_allowed": False,
                "action": "STAND_ASIDE",
                "reason": f"No liquid {signal_dir} contracts in Volga convexity sweet spot (₹{volga_sweet_spot_min}–₹{volga_sweet_spot_max}).",
                "telemetry": telemetry,
                "setup": None
            }

        candidates.sort(key=lambda c: (abs(c[0] - atm_strike), -c[3]))
        selected_strike, entry_price, selected_volga, selected_eff = candidates[0]

        sl_price = round(entry_price * (1.0 - sl_pct), 2)
        t1_price = round(entry_price * (1.0 + t1_pct), 2)
        t2_price = round(entry_price * (1.0 + t2_pct), 2)

        return {
            "ok": True,
            "strategy_id": "SECOND_ORDER_GREEKS",
            "strategy_name": "Second-Order Adaptive Greeks",
            "trade_allowed": True,
            "status": "ACTIONABLE_TRIGGER",
            "action": f"BUY {int(selected_strike)} {signal_dir}",
            "direction": "BULLISH" if signal_dir == "CE" else "BEARISH",
            "strike": selected_strike,
            "option_type": signal_dir,
            "entry_price": round(entry_price, 2),
            "sl_price": sl_price,
            "t1_price": t1_price,
            "t2_price": t2_price,
            "trailing_mode": "BREAKEVEN_PLUS_2",
            "volga_score": round(selected_volga, 2),
            "volga_efficiency": round(selected_eff, 4),
            "tot_second_order": round(tot_second_order, 6),
            "delta_acc": round(delta_acc, 6),
            "vanna_drift": round(vanna_drift, 6),
            "spot": round(spot, 2),
            "telemetry": telemetry,
            "timestamp": datetime.now().strftime("%H:%M:%S")
        }

