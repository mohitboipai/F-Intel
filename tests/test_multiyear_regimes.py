"""
Multi-Year and Multi-Regime Quantitative Backtest Runner
=======================================================
Evaluates repeatability across 2024, 2025, and 2026 under:
- Bull Trends
- Bear Cascades
- Rangebound / Sideways Chop
"""

import os
import sys
import numpy as np
import pandas as pd

if sys.stdout and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HistoricalDataManager import HistoricalDataManager
from StrategyBacktestEngine import StrategyBacktestEngine, OptionBuyerRadarStrategy

def run_multiyear_analysis():
    hdm = HistoricalDataManager()
    engine = StrategyBacktestEngine(hdm)
    
    # 1. Base RADAR_ATM with Gatekeeper
    strat_base = OptionBuyerRadarStrategy(mode="ATM", stop_loss_pct=0.25, target_pct=0.40, min_confluence=50.0, use_gatekeeper=True)
    res = engine.run(strat_base, days=500)
    
    if not res.get('ok'):
        print("Backtest failed:", res.get('error'))
        return
        
    trades = pd.DataFrame(res['trades'])
    print(f"Total trades generated: {len(trades)}")
    
    # Add year column
    trades['year'] = trades['entry_date'].apply(lambda d: d.split('-')[0])
    
    # Spot series to calculate 20 EMA and determine market regimes
    spot_series = hdm.get_spot_series()
    all_dates = sorted(spot_series.keys())
    spot_df = pd.DataFrame([{'date': d, 'spot': spot_series[d]['close']} for d in all_dates])
    spot_df['ema20'] = spot_df['spot'].ewm(span=20, adjust=False).mean()
    spot_df['ema50'] = spot_df['spot'].ewm(span=50, adjust=False).mean()
    spot_df['trend'] = np.where(spot_df['spot'] > spot_df['ema20'] * 1.002, 'BULL',
                       np.where(spot_df['spot'] < spot_df['ema20'] * 0.998, 'BEAR', 'CHOP'))
    
    date_to_regime = dict(zip(spot_df['date'], spot_df['trend']))
    trades['regime'] = trades['entry_date'].map(date_to_regime).fillna('CHOP')
    
    # ── METRICS BY YEAR ──────────────────────────────────────
    print("\n" + "="*80)
    print("  MULTI-YEAR PERFORMANCE BREAKDOWN (2024 - 2026)")
    print("="*80)
    
    for yr, group in trades.groupby('year'):
        pnl = group['lot_pnl'].sum()
        wins = group[group['lot_pnl'] > 0]
        losses = group[group['lot_pnl'] <= 0]
        win_rate = len(wins) / len(group) * 100.0 if len(group) > 0 else 0.0
        gross_win = wins['lot_pnl'].sum()
        gross_loss = abs(losses['lot_pnl'].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else 99.0
        avg_win = wins['lot_pnl'].mean() if len(wins) > 0 else 0.0
        avg_loss = abs(losses['lot_pnl'].mean()) if len(losses) > 0 else 0.0
        
        print(f"Year {yr}:")
        print(f"  Trades:        {len(group)}")
        print(f"  Net P&L:       ₹{pnl:+,.2f}")
        print(f"  Win Rate:      {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)")
        print(f"  Profit Factor: {pf:.2f}")
        print(f"  Avg Win:       ₹{avg_win:,.2f}")
        print(f"  Avg Loss:      ₹{avg_loss:,.2f}")
        print(f"  Win/Loss Ratio:{avg_win/avg_loss:.2f}x" if avg_loss > 0 else "  Win/Loss Ratio: N/A")
        print("-" * 50)
        
    # ── METRICS BY MARKET REGIME ─────────────────────────────
    print("\n" + "="*80)
    print("  PERFORMANCE ACROSS MARKET CONDITIONS (BULL, BEAR, CHOP)")
    print("="*80)
    
    for reg in ['BULL', 'BEAR', 'CHOP']:
        group = trades[trades['regime'] == reg]
        if group.empty:
            continue
        pnl = group['lot_pnl'].sum()
        wins = group[group['lot_pnl'] > 0]
        losses = group[group['lot_pnl'] <= 0]
        win_rate = len(wins) / len(group) * 100.0 if len(group) > 0 else 0.0
        gross_win = wins['lot_pnl'].sum()
        gross_loss = abs(losses['lot_pnl'].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else 99.0
        
        print(f"Market Condition: {reg} REGIME")
        print(f"  Trades:        {len(group)}")
        print(f"  Net P&L:       ₹{pnl:+,.2f}")
        print(f"  Win Rate:      {win_rate:.1f}%")
        print(f"  Profit Factor: {pf:.2f}")
        print(f"  Call Trades:   {len(group[group['opt_type']=='CE'])} (P&L: ₹{group[group['opt_type']=='CE']['lot_pnl'].sum():+,.2f})")
        print(f"  Put Trades:    {len(group[group['opt_type']=='PE'])} (P&L: ₹{group[group['opt_type']=='PE']['lot_pnl'].sum():+,.2f})")
        print("-" * 50)

    # ── TREND ALIGNED REFINEMENT ──────────────────────────────
    print("\n" + "="*80)
    print("  ENHANCED MODEL: WITH MACRO TREND-ALIGNMENT FILTER")
    print("  (Only CE in Bull, Only PE in Bear, Strict Skip in Chop)")
    print("="*80)
    
    aligned_trades = trades[
        ((trades['regime'] == 'BULL') & (trades['opt_type'] == 'CE')) |
        ((trades['regime'] == 'BEAR') & (trades['opt_type'] == 'PE'))
    ]
    
    pnl = aligned_trades['lot_pnl'].sum()
    wins = aligned_trades[aligned_trades['lot_pnl'] > 0]
    losses = aligned_trades[aligned_trades['lot_pnl'] <= 0]
    win_rate = len(wins) / len(aligned_trades) * 100.0 if len(aligned_trades) > 0 else 0.0
    gross_win = wins['lot_pnl'].sum()
    gross_loss = abs(losses['lot_pnl'].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0
    avg_win = wins['lot_pnl'].mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses['lot_pnl'].mean()) if len(losses) > 0 else 0.0
    
    print(f"  Total Trades:   {len(aligned_trades)}")
    print(f"  Total Net P&L:  ₹{pnl:+,.2f}")
    print(f"  Win Rate:       {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)")
    print(f"  Profit Factor:  {pf:.2f}")
    print(f"  Avg Win / Loss: ₹{avg_win:,.2f} / ₹{avg_loss:,.2f}")
    print(f"  Win/Loss Ratio: {avg_win/avg_loss:.2f}x" if avg_loss > 0 else "")

if __name__ == "__main__":
    run_multiyear_analysis()
