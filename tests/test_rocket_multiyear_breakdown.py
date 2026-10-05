"""
Multi-Year Stress Test for OTM Convexity Rocket Strategy
========================================================
Runs ROCKET_OTM across all 310 historical trading days in nifty_fo_historical.db (2024 - 2026).
Breaks down performance by:
- Annual Consistency (2024, 2025, 2026)
- Market Regime (Bull, Bear, Rangebound Chop)
- Win/Loss Asymmetry and Payoff Ratios
"""

import os
import sys
import numpy as np
import pandas as pd

if sys.stdout and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    _reconf = getattr(sys.stdout, 'reconfigure', None)
    if callable(_reconf):
        try:
            _reconf(encoding='utf-8')
        except Exception:
            pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HistoricalDataManager import HistoricalDataManager
from StrategyBacktestEngine import StrategyBacktestEngine, OTMConvexityRocketStrategy

def run_stress_test():
    hdm = HistoricalDataManager()
    engine = StrategyBacktestEngine(hdm)
    strat = OTMConvexityRocketStrategy(stop_loss_pct=0.30, target_pct=0.50, target_2_pct=1.30, align_macro_trend=True)
    
    res = engine.run(strat, days=500)
    if not res.get('ok'):
        print(f"Error: {res.get('error')}")
        return
        
    trades = pd.DataFrame(res['trades'])
    print(f"\nTotal ROCKET_OTM Trades: {len(trades)}")
    
    trades['year'] = trades['entry_date'].apply(lambda d: d.split('-')[0])
    
    # Classify market regime using 20 EMA
    spot_series = hdm.get_spot_series()
    all_dates = sorted(spot_series.keys())
    spot_df = pd.DataFrame([{'date': d, 'spot': spot_series[d]['close']} for d in all_dates])
    spot_df['ema20'] = spot_df['spot'].ewm(span=20, adjust=False).mean()
    spot_df['regime'] = np.where(spot_df['spot'] > spot_df['ema20'] * 1.002, 'BULL',
                        np.where(spot_df['spot'] < spot_df['ema20'] * 0.998, 'BEAR', 'CHOP'))
    date_regime = dict(zip(spot_df['date'], spot_df['regime']))
    trades['regime'] = trades['entry_date'].map(date_regime).fillna('CHOP')
    
    print("=" * 85)
    print("  MULTI-YEAR CONVEXITY ROCKET PERFORMANCE BY YEAR (2024 - 2026)")
    print("=" * 85)
    
    for yr, grp in trades.groupby('year'):
        pnl = grp['lot_pnl'].sum()
        wins = grp[grp['lot_pnl'] > 0]
        losses = grp[grp['lot_pnl'] <= 0]
        wr = len(wins) / len(grp) * 100.0 if len(grp) > 0 else 0.0
        g_win = wins['lot_pnl'].sum()
        g_loss = abs(losses['lot_pnl'].sum())
        pf = g_win / g_loss if g_loss > 0 else 99.0
        avg_w = wins['lot_pnl'].mean() if len(wins) > 0 else 0.0
        avg_l = abs(losses['lot_pnl'].mean()) if len(losses) > 0 else 0.0
        asym = avg_w / avg_l if avg_l > 0 else 99.0
        print(f"Year {yr} ({len(grp):2d} trades): Net P&L: ₹{pnl:+10,.2f} | Win Rate: {wr:4.1f}% | Profit Factor: {pf:4.2f} | Avg Win: ₹{avg_w:7,.2f} | Avg Loss: ₹{avg_l:6,.2f} | Asymmetry: {asym:4.2f}x")
        
    print("\n" + "=" * 85)
    print("  PERFORMANCE ACROSS MARKET CONDITIONS (BULL, BEAR, CHOP)")
    print("=" * 85)
    
    for reg in ['BULL', 'BEAR', 'CHOP']:
        grp = trades[trades['regime'] == reg]
        if grp.empty:
            continue
        pnl = grp['lot_pnl'].sum()
        wins = grp[grp['lot_pnl'] > 0]
        losses = grp[grp['lot_pnl'] <= 0]
        wr = len(wins) / len(grp) * 100.0 if len(grp) > 0 else 0.0
        g_win = wins['lot_pnl'].sum()
        g_loss = abs(losses['lot_pnl'].sum())
        pf = g_win / g_loss if g_loss > 0 else 99.0
        print(f"Regime {reg:4s} ({len(grp):2d} trades): Net P&L: ₹{pnl:+10,.2f} | Win Rate: {wr:4.1f}% | Profit Factor: {pf:4.2f} | CE P&L: ₹{grp[grp['opt_type']=='CE']['lot_pnl'].sum():+9,.2f} | PE P&L: ₹{grp[grp['opt_type']=='PE']['lot_pnl'].sum():+9,.2f}")
        
    print("\n" + "=" * 85)
    print("  EXIT REASON DISTRIBUTION & PAYOUT PROFILE")
    print("=" * 85)
    for rsn, grp in trades.groupby('exit_reason'):
        print(f"  {rsn:12s}: {len(grp):2d} trades ({len(grp)/len(trades)*100:4.1f}%) | Net P&L: ₹{grp['lot_pnl'].sum():+10,.2f} | Avg P&L/trade: ₹{grp['lot_pnl'].mean():+7,.2f}")

if __name__ == "__main__":
    run_stress_test()
