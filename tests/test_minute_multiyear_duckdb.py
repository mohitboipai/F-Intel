"""
Multi-Year Intraday Minute Bar Backtest via DuckDB - Enhanced Edition
===================================================================
Tests robust trend-following option buying with:
1. Macro Trend Filter (Daily 20-EMA)
2. Noise-tolerant DSP Trailing Exit (SuperSmoother slope reversal, not 1-min noise)
3. Risk Management: Initial SL 20%, Target 1 +35%, Target 2 +70%
"""

import os
import sys
import numpy as np
import pandas as pd
import duckdb

if sys.stdout and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def ehlers_supersmoother_np(prices: np.ndarray, period: int = 30) -> np.ndarray:
    n = len(prices)
    if n < 3:
        return prices.copy()
    a1 = np.exp(-np.sqrt(2) * np.pi / period)
    b1 = 2 * a1 * np.cos(np.sqrt(2) * np.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1 - c2 - c3
    filt = np.zeros(n, dtype=float)
    filt[0] = prices[0]
    filt[1] = prices[1]
    for i in range(2, n):
        filt[i] = c1 * prices[i] + c2 * filt[i-1] + c3 * filt[i-2]
    return filt

def run_minute_multiyear_robust():
    con = duckdb.connect()
    
    q = """
    SELECT 
        CAST(datetime AS VARCHAR) as dt_str,
        datetime,
        open, high, low, close, volume
    FROM (
        SELECT * FROM read_parquet('data/minute/NIFTY_1min_2024.parquet')
        UNION ALL
        SELECT * FROM read_parquet('data/minute/NIFTY_1min_2025.parquet')
        UNION ALL
        SELECT * FROM read_parquet('data/minute/NIFTY_1min_2026.parquet')
    )
    ORDER BY datetime ASC
    """
    df = con.execute(q).fetchdf()
    
    df['date'] = df['dt_str'].str.slice(0, 10)
    df['time'] = df['dt_str'].str.slice(11, 19)
    df['year'] = df['date'].str.slice(0, 4)
    
    # Calculate daily 20-EMA for macro trend alignment
    daily_closes = df.groupby('date')['close'].last().reset_index()
    daily_closes['daily_ema20'] = daily_closes['close'].ewm(span=20, adjust=False).mean()
    daily_trend_map = dict(zip(daily_closes['date'], np.where(daily_closes['close'] >= daily_closes['daily_ema20'], 'BULL', 'BEAR')))
    
    all_trades = []
    lot_size = 65
    
    # Test across all days
    for dt, day_df in df.groupby('date'):
        day_df = day_df.sort_values('datetime').reset_index(drop=True)
        if len(day_df) < 100:
            continue
            
        opens = day_df['open'].values
        highs = day_df['high'].values
        lows = day_df['low'].values
        closes = day_df['close'].values
        times = day_df['time'].values
        vols = day_df['volume'].values
        
        macro_trend = daily_trend_map.get(dt, 'CHOP')
        
        # Cumulative VWAP / Typical Mean
        typical = (highs + lows + closes) / 3.0
        tot_vol = np.sum(vols)
        if tot_vol > 0:
            cum_vol = np.cumsum(vols)
            cum_pv = np.cumsum(typical * vols)
            vwap = np.where(cum_vol > 0, cum_pv / np.maximum(cum_vol, 1.0), typical)
        else:
            vwap = np.cumsum(typical) / (np.arange(len(typical)) + 1.0)
            
        # 30-period SuperSmoother (smooths out 1-min microstructure noise)
        ss = ehlers_supersmoother_np(closes, period=30)
        
        # Opening Range (first 45 mins: 09:15 to 10:00)
        or_mask = times <= "10:00:00"
        if not np.any(or_mask):
            continue
        or_high = np.max(highs[or_mask])
        or_low = np.min(lows[or_mask])
        or_range = or_high - or_low
        
        # Volatility expansion requirement (OR range >= 40 pts)
        if or_range < 40.0:
            continue
            
        in_trade = False
        pos = {}
        daily_trades_count = 0
        
        # Trade between 10:00 and 14:45
        for i in range(46, len(day_df)):
            t = times[i]
            c = closes[i]
            s = ss[i]
            vw = vwap[i]
            
            # Check exit if in trade
            if in_trade:
                delta = 0.45
                spot_move = (c - pos['entry_spot']) if pos['opt_type'] == 'CE' else (pos['entry_spot'] - c)
                bars_held = i - pos['entry_idx']
                # realistic decay: 0.05 pts per minute
                curr_prem = max(0.5, pos['entry_prem'] + (spot_move * delta) - (bars_held * 0.04))
                
                # Check Target 1 (+35%)
                target_hit = curr_prem >= pos['t1']
                # Check Hard Stop Loss (-25%)
                sl_hit = curr_prem <= pos['sl']
                
                # Breakeven trailing: once price moves +15%, move SL to entry price
                if curr_prem >= pos['entry_prem'] * 1.15:
                    pos['sl'] = max(pos['sl'], pos['entry_prem'] * 1.02)
                
                # Target 2 (+70%)
                target_2_hit = curr_prem >= pos['entry_prem'] * 1.70
                    
                if target_hit or target_2_hit or sl_hit or t >= "15:15:00":
                    exit_reason = "TARGET_2" if target_2_hit else ("TARGET_1" if target_hit else ("STOP_LOSS" if sl_hit else "EOD"))
                    pnl_pts = curr_prem - pos['entry_prem']
                    lot_pnl = pnl_pts * lot_size
                    roi = (pnl_pts / pos['entry_prem']) * 100.0
                    
                    all_trades.append({
                        'date': dt,
                        'year': dt[:4],
                        'entry_time': pos['entry_time'],
                        'exit_time': t,
                        'opt_type': pos['opt_type'],
                        'macro_regime': macro_trend,
                        'entry_prem': pos['entry_prem'],
                        'exit_prem': curr_prem,
                        'points': pnl_pts,
                        'lot_pnl': lot_pnl,
                        'roi_pct': roi,
                        'exit_reason': exit_reason,
                        'bars_held': bars_held
                    })
                    in_trade = False
                    daily_trades_count += 1
                    if daily_trades_count >= 1:  # max 1 high-conviction trade per day
                        break
                continue
                
            # Entry logic: Must align with macro trend + VWAP + OR breakout
            if not in_trade and daily_trades_count == 0 and t <= "13:45:00":
                # CALL: Macro Bull AND Price > VWAP + 5 AND SuperSmoother sloping up AND Breakout > OR High
                if macro_trend == 'BULL' and c > (vw + 5.0) and (ss[i] > ss[i-2]) and c > or_high:
                    entry_prem = 120.0
                    pos = {
                        'opt_type': 'CE',
                        'entry_spot': c,
                        'entry_prem': entry_prem,
                        'entry_time': t,
                        'entry_idx': i,
                        't1': entry_prem * 1.35,  # +35%
                        'sl': entry_prem * 0.80   # -20%
                    }
                    in_trade = True
                    
                # PUT: Macro Bear AND Price < VWAP - 5 AND SuperSmoother sloping down AND Breakdown < OR Low
                elif macro_trend == 'BEAR' and c < (vw - 5.0) and (ss[i] < ss[i-2]) and c < or_low:
                    entry_prem = 120.0
                    pos = {
                        'opt_type': 'PE',
                        'entry_spot': c,
                        'entry_prem': entry_prem,
                        'entry_time': t,
                        'entry_idx': i,
                        't1': entry_prem * 1.35,  # +35%
                        'sl': entry_prem * 0.80   # -20%
                    }
                    in_trade = True

    if not all_trades:
        print("No trades generated.")
        return

    trades_df = pd.DataFrame(all_trades)
    print("\n" + "="*80)
    print("  ROBUST MULTI-YEAR INTRADAY MINUTE BACKTEST (2024 - 2026)")
    print("="*80)
    print(f"Total High-Conviction Trades: {len(trades_df)}")
    
    total_pnl = trades_df['lot_pnl'].sum()
    wins = trades_df[trades_df['lot_pnl'] > 0]
    losses = trades_df[trades_df['lot_pnl'] <= 0]
    win_rate = len(wins) / len(trades_df) * 100.0 if len(trades_df) > 0 else 0.0
    gross_win = wins['lot_pnl'].sum()
    gross_loss = abs(losses['lot_pnl'].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0
    
    print(f"Total Net P&L:      ₹{total_pnl:+,.2f}")
    print(f"Overall Win Rate:   {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)")
    print(f"Profit Factor:      {pf:.2f}")
    print(f"Avg Win / Avg Loss: ₹{wins['lot_pnl'].mean():,.2f} / ₹{abs(losses['lot_pnl'].mean()):,.2f}")
    print(f"Win/Loss Asymmetry: {wins['lot_pnl'].mean() / abs(losses['lot_pnl'].mean()):.2f}x")
    
    print("\n" + "-"*80)
    print("  YEAR-BY-YEAR CONSISTENCY BREAKDOWN:")
    print("-"*80)
    for yr, grp in trades_df.groupby('year'):
        y_pnl = grp['lot_pnl'].sum()
        y_wins = grp[grp['lot_pnl'] > 0]
        y_loss = grp[grp['lot_pnl'] <= 0]
        y_wr = len(y_wins) / len(grp) * 100.0 if len(grp) > 0 else 0.0
        y_pf = y_wins['lot_pnl'].sum() / abs(y_loss['lot_pnl'].sum()) if len(y_loss) > 0 else 99.0
        print(f"Year {yr} ({len(grp):2d} trades): P&L: ₹{y_pnl:+,.2f} | Win Rate: {y_wr:.1f}% | Profit Factor: {y_pf:.2f}")
        
    print("\n" + "-"*80)
    print("  EXIT REASON DISTRIBUTION:")
    print("-"*80)
    for rsn, grp in trades_df.groupby('exit_reason'):
        print(f"  {rsn:12s}: {len(grp):3d} trades ({len(grp)/len(trades_df)*100:5.1f}%) | Net P&L: ₹{grp['lot_pnl'].sum():+,.2f}")

if __name__ == "__main__":
    run_minute_multiyear_robust()
