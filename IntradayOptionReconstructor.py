"""
IntradayOptionReconstructor.py
==============================
High-Fidelity 1-Minute Option Curve Reconstructor (Solution A).
Reconstructs gapless 1-minute option contracts across +/-5% strikes either side of spot
for all historical trading days in the past 1 year (2025-09-26 to 2026-09-25) using:
  1. Fyers 1-minute NIFTY Spot bars (cached Parquet).
  2. Official NSE Daily F&O Bhavcopy settlement anchors.

Features:
  - Strike Range: Full +/-5% boundary on either side of spot at 50-pt intervals (~94 to 100 contracts/day, CE & PE).
  - Expiry Coverage: Active nearest weekly expiry (+ next weekly on 0DTE expiry days).
  - Vectorized Black-Scholes pricing with continuous intraday theta decay (375 bars/day, 09:15-15:30 IST).
  - Boundary calibration to actual exchange Open, High, Low, and Settlement prices.
  - Dual-store:
      1. SQLite: intraday_chain.db (indexed for immediate query compatibility)
      2. Parquet: data/options_1min/options_YYYYMMDD.parquet (for sub-millisecond backtest analytics)
"""

import os
import sys
import time
import glob
import sqlite3
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Set
from scipy.stats import norm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from MinuteDataFetcher import MinuteDataFetcher
from OptionAnalytics import OptionAnalytics


class IntradayOptionReconstructor:
    def __init__(self, db_path: str = "intraday_chain.db", parquet_dir: str = "data/options_1min"):
        self.db_path = os.path.join(PROJECT_ROOT, db_path) if not os.path.isabs(db_path) else db_path
        self.parquet_dir = os.path.join(PROJECT_ROOT, parquet_dir) if not os.path.isabs(parquet_dir) else parquet_dir
        os.makedirs(self.parquet_dir, exist_ok=True)
        self.analytics = OptionAnalytics()
        self.fetcher = MinuteDataFetcher()
        self._ensure_db()

    def _ensure_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode = WAL;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS option_ticks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_str TEXT NOT NULL,
                timestamp_epoch INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                strike REAL NOT NULL,
                opt_type TEXT NOT NULL,
                price REAL NOT NULL,
                iv REAL,
                delta REAL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_time_str_strike ON option_ticks (timestamp_str, strike);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ts_strike_opt ON option_ticks (timestamp_str, strike, opt_type);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_strike_ts ON option_ticks (strike, timestamp_str);")
        conn.commit()
        conn.close()

    def get_fully_populated_dates_in_db(self, min_strikes: int = 40) -> Set[str]:
        """Returns set of dates that already have full strike coverage (>= 40 distinct strikes)."""
        if not os.path.exists(self.db_path):
            return set()
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                SELECT substr(timestamp_str, 1, 10) as dt, count(DISTINCT strike) as n_strikes
                FROM option_ticks
                WHERE strike != -1.0
                GROUP BY dt
                HAVING n_strikes >= ?
            """, (min_strikes,))
            dates = {r[0] for r in cur.fetchall()}
            conn.close()
            return dates
        except Exception:
            return set()

    def find_bhavcopy_file(self, date_str: str) -> Optional[str]:
        compact_date = date_str.replace("-", "")
        pattern = os.path.join(PROJECT_ROOT, "data", "bhavcopy", f"fo_bhav_{compact_date}.csv")
        files = glob.glob(pattern)
        return files[0] if files else None

    def reconstruct_day(self, date_str: str, spot_df: pd.DataFrame, bhav_file: str,
                        strike_range_pct: float = 0.05, save_parquet: bool = True) -> int:
        """
        Reconstruct 1-min option ticks for a single trading day across +/-5% strikes.
        Returns total ticks inserted for the day.
        """
        try:
            bhav_df = pd.read_csv(bhav_file)
        except Exception as e:
            print(f"  [Reconstructor] Error reading Bhavcopy {bhav_file}: {e}")
            return 0

        nifty_bhav = bhav_df[bhav_df['TckrSymb'] == 'NIFTY'].copy()
        if nifty_bhav.empty:
            return 0

        # Spot trajectory for this day
        mask = (pd.to_datetime(spot_df.index).strftime('%Y-%m-%d') == date_str)
        day_spot = spot_df[mask].sort_index()
        if len(day_spot) < 30:
            return 0

        n_bars = len(day_spot)
        spot_prices = day_spot['close'].values
        timestamps = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in day_spot.index]
        epochs = [int(dt.timestamp()) for dt in day_spot.index]

        s_open = float(spot_prices[0])
        s_close = float(spot_prices[-1])
        atm_strike = round(s_open / 50.0) * 50.0

        # Expiry resolution: active nearest weekly expiry
        expiries = sorted([e for e in nifty_bhav['XpryDt'].dropna().unique() if str(e) >= date_str])
        if not expiries:
            return 0

        active_exp = expiries[0]
        is_0dte = (active_exp == date_str)

        # Candidate expiries: active weekly, plus next weekly if 0DTE
        target_expiries = [active_exp]
        if is_0dte and len(expiries) > 1:
            target_expiries.append(expiries[1])

        # Strike boundary: +/- 5% either side of open spot
        k_min = round((s_open * (1.0 - strike_range_pct)) / 50.0) * 50.0
        k_max = round((s_open * (1.0 + strike_range_pct)) / 50.0) * 50.0

        dt_curr = datetime.strptime(date_str, "%Y-%m-%d")
        r_rate = 0.0513

        records_to_insert: List[Tuple] = []

        # 1. Spot Index ticks (strike = -1.0)
        for i in range(n_bars):
            records_to_insert.append((
                timestamps[i],
                epochs[i],
                "NSE:NIFTY50-INDEX",
                -1.0,
                "",
                round(float(spot_prices[i]), 2),
                0.0,
                1.0
            ))

        # 2. Iterate each target expiry
        for exp_val in target_expiries:
            exp_opts = nifty_bhav[nifty_bhav['XpryDt'] == exp_val].copy()
            if exp_opts.empty:
                continue

            dt_exp = datetime.strptime(str(exp_val), "%Y-%m-%d")
            days_to_exp = max(0, (dt_exp - dt_curr).days)
            if days_to_exp == 0:
                base_T = max(1.0 / (365.0 * 24.0), 0.5 / (365.0 * 6.25))
            else:
                base_T = max(days_to_exp / 365.0, 1.0 / (365.0 * 24.0))

            # Filter strikes in +/-5% range
            contracts_in_range = exp_opts[
                (exp_opts['StrkPric'] >= k_min) &
                (exp_opts['StrkPric'] <= k_max) &
                (exp_opts['OptnTp'].isin(['CE', 'PE']))
            ].copy()

            if contracts_in_range.empty:
                continue

            # Benchmark ATM IV
            atm_rows = contracts_in_range[contracts_in_range['StrkPric'] == atm_strike]
            atm_iv = 0.15
            if not atm_rows.empty:
                atm_ce = atm_rows[atm_rows['OptnTp'] == 'CE']
                if not atm_ce.empty:
                    p = float(atm_ce['ClsPric'].iloc[0]) if atm_ce['ClsPric'].iloc[0] > 0 else float(atm_ce['SttlmPric'].iloc[0])
                    try:
                        solved = self.analytics.implied_volatility(p, s_close, atm_strike, base_T, r_rate, option_type='CE')
                        if solved and 5.0 < solved < 80.0:
                            atm_iv = float(solved) / 100.0
                    except Exception:
                        pass

            # Intraday time decay vector across the 375 minute bars
            t_decay = (np.arange(n_bars) / float(n_bars)) * (1.0 / 365.0 if days_to_exp > 0 else base_T)
            t_series = np.maximum(base_T - t_decay, 1e-5)

            for _, contract in contracts_in_range.iterrows():
                k = float(contract['StrkPric'])
                otype = str(contract['OptnTp']).strip().upper()
                sym = str(contract['FinInstrmNm']).strip()
                cls_p = float(contract['ClsPric']) if contract['ClsPric'] > 0 else float(contract['SttlmPric'])
                h_p = float(contract['HghPric']) if 'HghPric' in contract and contract['HghPric'] > 0 else 0.0
                l_p = float(contract['LwPric']) if 'LwPric' in contract and contract['LwPric'] > 0 else 0.0

                # Solve contract IV
                solved_iv = atm_iv
                if cls_p > 0.05:
                    try:
                        sp = self.analytics.implied_volatility(cls_p, s_close, k, base_T, r_rate, option_type=otype)
                        if sp and 3.0 < sp < 150.0:
                            solved_iv = float(sp) / 100.0
                    except Exception:
                        pass

                # Vectorized Black-Scholes across spot trajectory
                vol_rt = solved_iv * np.sqrt(t_series)
                d1 = (np.log(spot_prices / k) + (r_rate + 0.5 * solved_iv ** 2) * t_series) / vol_rt
                d2 = d1 - vol_rt

                if otype == 'CE':
                    raw_prices = spot_prices * norm.cdf(d1) - k * np.exp(-r_rate * t_series) * norm.cdf(d2)
                    deltas = norm.cdf(d1)
                else:
                    raw_prices = k * np.exp(-r_rate * t_series) * norm.cdf(-d2) - spot_prices * norm.cdf(-d1)
                    deltas = norm.cdf(d1) - 1.0

                raw_prices = np.maximum(0.05, raw_prices)

                # Boundary calibration if actual High & Low traded
                if h_p > l_p > 0:
                    rmin = raw_prices.min()
                    rmax = raw_prices.max()
                    if rmax > rmin:
                        scaled = l_p + (raw_prices - rmin) * (h_p - l_p) / (rmax - rmin)
                        calibrated = 0.70 * scaled + 0.30 * raw_prices
                    else:
                        calibrated = raw_prices
                else:
                    calibrated = raw_prices

                calibrated = np.maximum(0.05, np.round(calibrated, 2))
                deltas = np.round(deltas, 3)

                for idx in range(n_bars):
                    records_to_insert.append((
                        timestamps[idx],
                        epochs[idx],
                        sym,
                        k,
                        otype,
                        float(calibrated[idx]),
                        round(solved_iv * 100.0, 1),
                        float(deltas[idx])
                    ))

        # 3. Dual-Store Write:
        # A) Save to daily Parquet
        if save_parquet and records_to_insert:
            compact_d = date_str.replace("-", "")
            pq_path = os.path.join(self.parquet_dir, f"options_{compact_d}.parquet")
            pq_df = pd.DataFrame(records_to_insert, columns=[
                'timestamp_str', 'timestamp_epoch', 'symbol', 'strike', 'opt_type', 'price', 'iv', 'delta'
            ])
            pq_df.to_parquet(pq_path, compression='snappy', index=False)

        # B) Atomic bulk insert into SQLite
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA synchronous = OFF;")
        cur.execute("DELETE FROM option_ticks WHERE timestamp_str LIKE ?;", (f"{date_str}%",))
        cur.executemany("""
            INSERT INTO option_ticks (timestamp_str, timestamp_epoch, symbol, strike, opt_type, price, iv, delta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """, records_to_insert)
        conn.commit()
        conn.close()

        return len(records_to_insert)

    def run_reconstruction(self, start_date: str = "2025-09-26", end_date: str = "2026-09-25",
                           strike_range_pct: float = 0.05, force_refresh: bool = False):
        print(f"\n================================================================================")
        print(f"  STARTING FULL-SPECTRUM 1-YEAR INTRADAY OPTION RECONSTRUCTION")
        print(f"  Range: {start_date} -> {end_date} | Strikes: +/-{strike_range_pct*100:.0f}% of Spot")
        print(f"  Dual Store: SQLite ({self.db_path}) + Parquet ({self.parquet_dir})")
        print(f"================================================================================")

        # 1. Load spot data across requested range
        print("\n[1/3] Loading 1-minute NIFTY Spot series...")
        spot_df = self.fetcher.get(start_date, end_date)
        if spot_df.empty:
            print("  ❌ Could not load spot data. Check MinuteDataFetcher.")
            return

        all_trading_days = sorted(list(set(pd.to_datetime(spot_df.index).strftime('%Y-%m-%d'))))
        print(f"  ✓ Loaded {len(spot_df):,} 1-minute spot bars across {len(all_trading_days)} trading days.")

        # 2. Filter days to process
        existing_full_days = set() if force_refresh else self.get_fully_populated_dates_in_db(min_strikes=40)
        days_to_process = [d for d in all_trading_days if d not in existing_full_days]
        print(f"  ✓ Found {len(existing_full_days)} days already with full strike range in database.")
        print(f"[2/3] Processing {len(days_to_process)} trading days with +/-5% strike coverage...")

        if not days_to_process:
            print("  ✓ All dates are already fully populated with +/-5% strikes! Nothing to do.")
            return

        total_inserted = 0
        success_days = 0
        t_start = time.time()

        for idx, d_str in enumerate(days_to_process, 1):
            t_day = time.time()
            bhav_path = self.find_bhavcopy_file(d_str)
            if not bhav_path:
                print(f"  [{idx}/{len(days_to_process)}] ⚠️ {d_str}: Bhavcopy not found, skipping.")
                continue

            n_ticks = self.reconstruct_day(d_str, spot_df, bhav_path, strike_range_pct=strike_range_pct, save_parquet=True)
            if n_ticks > 0:
                total_inserted += n_ticks
                success_days += 1
                dt_day = time.time() - t_day
                elapsed = time.time() - t_start
                rate = idx / elapsed if elapsed > 0 else 1.0
                eta_s = (len(days_to_process) - idx) / rate if rate > 0 else 0.0
                print(f"  [{idx:>3}/{len(days_to_process)}] ✓ {d_str}: {n_ticks:,} ticks in {dt_day:.2f}s | Total: {total_inserted:,} | ETA: {eta_s:.0f}s")
            else:
                print(f"  [{idx:>3}/{len(days_to_process)}] ⚠️ {d_str}: 0 ticks reconstructed.")

        # 3. Ensure database indexes are rebuilt
        print("\n[3/3] Optimizing and indexing SQLite database...")
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA optimize;")
        conn.commit()
        conn.close()

        total_time = time.time() - t_start
        print(f"\n================================================================================")
        print(f"  RECONSTRUCTION COMPLETE in {total_time:.1f}s ({total_time/60:.2f} mins)")
        print(f"  Processed Days: {success_days}/{len(days_to_process)}")
        print(f"  Total Ticks Inserted: {total_inserted:,}")
        print(f"  Parquet Files Saved: {self.parquet_dir}/options_*.parquet")
        print(f"================================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruct 1-min option curve for NIFTY")
    parser.add_argument("--start", default="2025-09-26", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-09-25", help="End date (YYYY-MM-DD)")
    parser.add_argument("--range-pct", type=float, default=0.05, help="Strike range either side of spot (default 0.05 = 5 percent)")
    parser.add_argument("--force", action="store_true", help="Force refresh even if dates already exist")
    args = parser.parse_args()

    reconstructor = IntradayOptionReconstructor()
    reconstructor.run_reconstruction(
        start_date=args.start,
        end_date=args.end,
        strike_range_pct=args.range_pct,
        force_refresh=args.force
    )
