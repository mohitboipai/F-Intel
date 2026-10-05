import sys
import sqlite3
import pandas as pd
import numpy as np

if sys.stdout and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    _reconf = getattr(sys.stdout, 'reconfigure', None)
    if callable(_reconf):
        try:
            _reconf(encoding='utf-8')
        except Exception:
            pass

conn = sqlite3.connect('intraday_chain.db')
q = """
SELECT timestamp_str, strike, opt_type, price
FROM option_ticks
WHERE timestamp_str LIKE '2026-09-25%'
  AND substr(timestamp_str, 12, 8) >= '13:00:00'
  AND substr(timestamp_str, 12, 8) <= '14:30:00'
ORDER BY timestamp_str ASC
"""
df = pd.read_sql_query(q, conn)
conn.close()

df_spot_sub = pd.DataFrame(df[df['strike'] == -1.0])
df_spot = df_spot_sub.drop_duplicates(subset=['timestamp_str']).set_index('timestamp_str')['price']

df_23300_sub = pd.DataFrame(df[(df['strike'] == 23300.0) & (df['opt_type'] == 'CE')])
df_23300 = df_23300_sub.drop_duplicates(subset=['timestamp_str']).set_index('timestamp_str')['price']

comb = pd.DataFrame({'spot': df_spot, 'ce_23300': df_23300}).dropna()
print(f"Total matching minute bars: {len(comb)}")

in_pos = False
pos: dict = {}

for t, row in comb.iterrows():
    t_str = str(t)
    s = float(row['spot'])
    p = float(row['ce_23300'])
    
    if in_pos:
        entry_p = float(pos['entry'])
        pnl = p - entry_p
        roi = (pnl / entry_p) * 100.0
        
        # Check T2 (e.g. Target 2 reached)
        if p >= float(pos['t2']):
            print(f"  >>> EXIT T2 FULL TARGET HIT at {t_str[11:19]}: Spot {s:.1f}, Option Price Rs.{p:.2f} (+{roi:.1f}% ROI), Net Points: +{pnl:.2f} pts (Rs.{pnl * 65:,.2f} per lot)")
            in_pos = False
            break
        elif p >= float(pos['t1']) and not pos.get('t1_done'):
            print(f"  >>> TARGET 1 HIT at {t_str[11:19]}: Spot {s:.1f}, Option Price Rs.{p:.2f} (+{roi:.1f}% ROI), Lock 50% profit -> Stop Loss moved to Breakeven (Rs.{entry_p*1.02:.2f})")
            pos['t1_done'] = True
            pos['sl'] = entry_p * 1.02
        elif p <= float(pos['sl']):
            print(f"  >>> STOP LOSS HIT at {t_str[11:19]}: Spot {s:.1f}, Option Price Rs.{p:.2f} ({roi:.1f}% ROI), Net Points: {pnl:.2f} pts")
            in_pos = False
            break
        continue
        
    # Trigger condition: Spot crosses 23045 after 13:40 with premium under 35
    if t_str >= '2026-09-25 13:40:00' and s >= 23044.0 and p <= 35.0:
        pos = {
            'entry_time': t_str,
            'entry_spot': s,
            'entry': p,
            'sl': p * 0.70,   # -30% SL
            't1': p * 1.50,   # +50% T1 (~45)
            't2': p * 2.30,   # +130% T2 (~70)
            't1_done': False
        }
        in_pos = True
        print(f"  [*] ENTRY TRIGGER at {t_str[11:19]}: Spot {s:.1f} | BUY 23300 CE @ Rs.{p:.2f} | SL: Rs.{float(pos['sl']):.2f} | T1: Rs.{float(pos['t1']):.2f} | T2: Rs.{float(pos['t2']):.2f}")
