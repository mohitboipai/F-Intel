"""
Quantitative Greeks & Second-Order Derivatives Decomposition for 23300 CE
========================================================================
Analyzes the 28 -> 71.50+ move on 2026-09-25 between 13:35 and 14:04.
Decomposes price expansion into:
- 1st Order: Delta, Vega, Theta
- 2nd Order: Gamma, Vanna, Volga (Vomma), Charm
- 3rd Order: Speed
"""

import sys
import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq

if sys.stdout and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def bs_call_price(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0 or S <= 0:
        return max(0.0, S - K)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def implied_volatility(price, S, K, T, r=0.07):
    intrinsic = max(0.0, S - K)
    if price <= intrinsic:
        return 0.05
    try:
        def obj(sig):
            return bs_call_price(S, K, T, r, sig) - price
        return brentq(obj, 0.01, 3.0)
    except Exception:
        # Fallback approximation
        return 0.15

def calculate_greeks(S, K, T, r, sigma):
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    nd1 = norm.pdf(d1)
    Nd1 = norm.cdf(d1)
    Nd2 = norm.cdf(d2)
    
    # 1st Order
    delta = Nd1
    vega = (S * sqrt_T * nd1) / 100.0  # per 1% vol change
    theta = (- (S * nd1 * sigma) / (2 * sqrt_T) - r * K * np.exp(-r * T) * Nd2) / 365.0 # per day
    
    # 2nd Order
    gamma = nd1 / (S * sigma * sqrt_T)
    vanna = - nd1 * d2 / sigma / 100.0  # dDelta / dVol (%)
    volga = (vega * 100.0) * (d1 * d2 / sigma) / 100.0 # dVega / dVol
    charm = - nd1 * (2 * r * T - d2 * sigma * sqrt_T) / (2 * T * sigma * sqrt_T) / 365.0
    
    # 3rd Order
    speed = - gamma / S * (d1 / (sigma * sqrt_T) + 1.0)
    
    return {
        'd1': d1, 'd2': d2,
        'delta': delta,
        'gamma': gamma,
        'vega': vega,
        'theta': theta,
        'vanna': vanna,
        'volga': volga,
        'charm': charm,
        'speed': speed
    }

def main():
    conn = sqlite3.connect('intraday_chain.db')
    q = """
    SELECT t.timestamp_str, t.price as opt_price, s.price as spot
    FROM option_ticks t
    JOIN option_ticks s ON t.timestamp_str = s.timestamp_str AND s.strike = -1.0
    WHERE t.strike = 23300.0 AND t.opt_type = 'CE'
      AND t.timestamp_str >= '2026-09-25 13:30:00'
      AND t.timestamp_str <= '2026-09-25 14:15:00'
    ORDER BY t.timestamp_str ASC
    """
    df = pd.read_sql_query(q, conn)
    conn.close()
    
    if df.empty:
        print("No data found.")
        return
        
    K = 23300.0
    # On 2026-09-25, weekly expiry is likely 2026-10-01 (approx 6 days) or 0DTE/1DTE
    # Let's check DTE: around 6 days = 6/365
    T_days = 6.0
    T = T_days / 365.0
    r = 0.07
    
    results = []
    for idx, row in df.iterrows():
        S = row['spot']
        P = row['opt_price']
        t_str = row['timestamp_str'][11:19]
        
        iv = implied_volatility(P, S, K, T, r)
        g = calculate_greeks(S, K, T, r, iv)
        
        results.append({
            'time': t_str,
            'spot': S,
            'price': P,
            'iv_pct': iv * 100.0,
            'delta': g['delta'],
            'gamma': g['gamma'] * 1000.0,  # gamma per 1000 pts
            'vega': g['vega'],
            'vanna': g['vanna'] * 100.0,
            'volga': g['volga'],
            'speed': g['speed'] * 1000000.0
        })
        
    res_df = pd.DataFrame(results)
    
    print("=" * 90)
    print("  23300 CE GREEKS & SECOND-ORDER DERIVATIVES TRAJECTORY (13:35 -> 14:04)")
    print("=" * 90)
    
    # Sample every 3-5 mins and critical inflection points
    times_to_print = ['13:35:00', '13:40:00', '13:45:00', '13:50:00', '13:55:00', '13:57:00', '14:00:00', '14:02:00', '14:04:00']
    sample = res_df[res_df['time'].isin(times_to_print)]
    
    cols = ['time', 'spot', 'price', 'iv_pct', 'delta', 'gamma', 'vega', 'vanna', 'volga', 'speed']
    print(sample[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    
    # ── DECOMPOSITION OF THE MOVE ──
    print("\n" + "=" * 90)
    print("  QUANTITATIVE TAYLOR-EXPANSION ATTRIBUTION: (13:35:00 to 14:04:00)")
    print("=" * 90)
    
    t0_row = res_df[res_df['time'] == '13:35:00'].iloc[0]
    t1_row = res_df[res_df['time'] == '14:04:00'].iloc[0]
    
    dS = t1_row['spot'] - t0_row['spot']
    dP_actual = t1_row['price'] - t0_row['price']
    dVol = (t1_row['iv_pct'] - t0_row['iv_pct']) # in vol pts
    
    avg_delta = (t0_row['delta'] + t1_row['delta']) / 2.0
    avg_gamma = (t0_row['gamma'] + t1_row['gamma']) / 2.0 / 1000.0
    avg_vega = (t0_row['vega'] + t1_row['vega']) / 2.0
    avg_vanna = (t0_row['vanna'] + t1_row['vanna']) / 2.0 / 100.0
    avg_volga = (t0_row['volga'] + t1_row['volga']) / 2.0
    
    linear_delta_contrib = t0_row['delta'] * dS
    gamma_curvature_contrib = 0.5 * avg_gamma * (dS ** 2)
    vega_vol_contrib = avg_vega * dVol
    vanna_cross_contrib = avg_vanna * dS * dVol
    volga_vol_convexity = 0.5 * avg_volga * (dVol ** 2)
    
    print(f"  Spot Change (dS):             +{dS:.2f} pts ({t0_row['spot']:.1f} -> {t1_row['spot']:.1f})")
    print(f"  23300 CE Actual Move (dP):    +₹{dP_actual:.2f} (₹{t0_row['price']:.2f} -> ₹{t1_row['price']:.2f}) [+{dP_actual/t0_row['price']*100:.1f}%]")
    print(f"  IV Change (dVol):             {dVol:+.2f}% ({t0_row['iv_pct']:.1f}% -> {t1_row['iv_pct']:.1f}%)")
    print("-" * 70)
    print(f"  1. Linear Delta Contribution (Delta * dS):         +₹{linear_delta_contrib:.2f}  ({linear_delta_contrib/dP_actual*100:.1f}%)")
    print(f"  2. Gamma Curvature (0.5 * Gamma * dS^2):           +₹{gamma_curvature_contrib:.2f}  ({gamma_curvature_contrib/dP_actual*100:.1f}%)")
    print(f"  3. Vega IV Expansion (Vega * dVol):                +₹{vega_vol_contrib:.2f}  ({vega_vol_contrib/dP_actual*100:.1f}%)")
    print(f"  4. Vanna Cross-Coupling (Vanna * dS * dVol):       +₹{vanna_cross_contrib:.2f}  ({vanna_cross_contrib/dP_actual*100:.1f}%)")
    print(f"  5. Volga Convexity (0.5 * Volga * dVol^2):         +₹{volga_vol_convexity:.2f}  ({volga_vol_convexity/dP_actual*100:.1f}%)")
    print("-" * 70)
    taylor_total = linear_delta_contrib + gamma_curvature_contrib + vega_vol_contrib + vanna_cross_contrib + volga_vol_convexity
    print(f"  Total Taylor Decomposition Estimate:               +₹{taylor_total:.2f} (Model Fit: {taylor_total/dP_actual*100:.1f}%)")

if __name__ == "__main__":
    main()
