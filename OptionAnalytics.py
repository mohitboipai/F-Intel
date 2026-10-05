import numpy as np
from scipy.stats import norm
import pandas as pd
from datetime import datetime
from typing import cast, Any
import math

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import config as _cfg
    _DEFAULT_R = _cfg.get("risk_free_rate", 0.051274)
    _DEFAULT_Q = _cfg.get("dividend_yield", 0.0122)
    _DEFAULT_IV_SEED = _cfg.get("iv_solver_seed", 0.15)
    _DEFAULT_LOT_SIZE = int(_cfg.get("nifty_lot_size", 65))
    _DEFAULT_FALLBACK_IV = float(_cfg.get("iv_fallback_flat", 0.15))
except Exception:
    _DEFAULT_R = 0.051274
    _DEFAULT_Q = 0.0122
    _DEFAULT_IV_SEED = 0.15
    _DEFAULT_LOT_SIZE = 65
    _DEFAULT_FALLBACK_IV = 0.15

class OptionAnalytics:
    def __init__(self):
        pass

    def get_time_to_expiry(self, expiry_date_str):
        """
        Calculate time to expiry in years.
        expiry_date_str: Format 'YYYY-MM-DD' or 'DD-MMM-YYYY' support
        """
        try:
            # Try ISO format first
            try:
                expiry = datetime.strptime(expiry_date_str, "%Y-%m-%d")
            except ValueError:
                # Try 08-Jan-2024 format often used in Indian markets
                expiry = datetime.strptime(expiry_date_str, "%d-%b-%Y")
                
            # Set expiry to 15:30:00 (Indian Market Close)
            expiry = expiry.replace(hour=15, minute=30, second=0)
            
            now = datetime.now()
            delta = expiry - now
            
            # Total seconds / seconds in a year
            seconds_in_year = 365.0 * 24.0 * 3600.0
            years = delta.total_seconds() / seconds_in_year
            
            return max(years, 1e-5) # Prevent divide by zero or negative
        except Exception as e:
            # print(f"Error calculating T: {e}") # Silent error
            return 0.01

    def calculate_iv_regime(self, df, window=20):
        """
        Analyze IV regime based on historical data.
        df: DataFrame containing 'iv' and 'timestamp'
        window: Rolling window size for comparison
        """
        if df is None or df.empty or 'iv' not in df.columns:
            return "Unknown"
            
        # Calculate rolling statistics
        current_iv = df['iv'].iloc[-1]
        rolling_mean = df['iv'].rolling(window=window).mean().iloc[-1]
        rolling_std = df['iv'].rolling(window=window).std().iloc[-1]
        
        if pd.isna(rolling_mean) or pd.isna(rolling_std):
            return "Insufficient Data"
            
        z_score = (current_iv - rolling_mean) / rolling_std if rolling_std != 0 else 0
        
        if z_score > 2:
            return "High / Spiking"
        elif z_score < -2:
            return "Low / Crushing"
        elif z_score > 1:
            return "Elevated"
        elif z_score < -1:
            return "Suppressed"
        else:
            return "Normal"

    def black_scholes(self, S, K, T, r, sigma, option_type='CE', q=0.0):
        """
        S: Spot Price
        K: Strike Price
        T: Time to Expiry (in years)
        r: Risk-free rate (decimal, e.g., 0.0513)
        sigma: Volatility (decimal, e.g., 0.15)
        q: Continuous dividend yield (decimal, e.g. 0.0122, Merton 1973)
        """
        if T <= 0 or sigma <= 0 or K <= 0 or S <= 0:
            return 0.0
            
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'CE':
            price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
            
        return price

    def vega(self, S, K, T, r, sigma, q=0.0):
        """Calculate Vega with optional continuous dividend yield."""
        if T <= 0 or sigma <= 0 or K <= 0 or S <= 0: return 0.0
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

    def implied_volatility(self, price, S, K, T, r, option_type='CE', tol=1e-5, max_iter=100, q=0.0):
        """
        Calculate Implied Volatility using Hybrid Newton-Raphson + Bisection.
        Uses iv_solver_seed from config (default 0.15 = 15%) as initial guess.
        """
        # 1. Bounds check (Intrinsic Value)
        intrinsic = 0
        if option_type == 'CE':
            intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0)
        else:
            intrinsic = max(K * np.exp(-r * T) - S * np.exp(-q * T), 0)
            
        if price <= intrinsic + 1e-6:
            return 0.0 # Price is too low, no volatility premium.

        # 2. Hybrid Solver
        # Standard Newton-Raphson with Bisection fallback
        low = 1e-6
        high = 5.0 # Max 500% IV
        sigma = _DEFAULT_IV_SEED # Initial guess from config
        
        for i in range(max_iter):
            # Calculate Price and Vega
            bs_price = self.black_scholes(S, K, T, r, sigma, option_type, q=q)
            diff = bs_price - price
            
            if abs(diff) < tol:
                return sigma * 100
                
            v = self.vega(S, K, T, r, sigma, q=q)
            
            # Newton Step
            if v > 1e-8:
                sigma_new = sigma - diff / v
                if low < sigma_new < high:
                    sigma = sigma_new
                    continue
            
            # Fallback to Bisection (or if Newton failed)
            if diff > 0: # Estimate too high
                high = sigma
            else: # Estimate too low
                low = sigma
                
            sigma = (low + high) / 2.0
            
            if abs(high - low) < 1e-4:
                break
                
        return sigma * 100

    @staticmethod
    def calculate_vanna(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """
        Vanna: ∂²V / (∂S ∂σ) = ∂Delta / ∂σ = ∂Vega / ∂S
        Formula: -e^{-q*T} * phi(d1) * (d2 / sigma)
        Measures Delta sensitivity to Implied Volatility shifts.
        """
        if T <= 1e-5 or sigma <= 1e-4 or S <= 0 or K <= 0:
            return 0.0
        
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        
        vanna = -np.exp(-q * T) * norm.pdf(d1) * (d2 / sigma)
        return float(vanna)

    @staticmethod
    def calculate_charm(S: float, K: float, T: float, r: float, q: float, sigma: float, option_type: str = 'CE') -> float:
        """
        Charm (Delta Decay): -∂Delta / ∂tau
        Measures Delta decay per unit time (scaled to per-day by dividing by 365).
        Formula:
          Call: [q * e^{-q*T} * N(d1) - e^{-q*T} * phi(d1) * (2(r-q)T - d2*sigma*sqrt(T)) / (2*T*sigma*sqrt(T))] / 365.0
          Put:  [-q * e^{-q*T} * N(-d1) - e^{-q*T} * phi(d1) * (2(r-q)T - d2*sigma*sqrt(T)) / (2*T*sigma*sqrt(T))] / 365.0
        """
        if T <= 1e-5 or sigma <= 1e-4 or S <= 0 or K <= 0:
            return 0.0
        
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        
        denom = 2.0 * T * sigma * sqrt_T
        if denom <= 0:
            return 0.0
            
        eq_T = np.exp(-q * T)
        phi_d1 = norm.pdf(d1)
        term2 = eq_T * phi_d1 * (2.0 * (r - q) * T - d2 * sigma * sqrt_T) / denom
        
        opt_upper = option_type.upper()
        if opt_upper in ('CE', 'CALL'):
            charm_annual = q * eq_T * norm.cdf(d1) - term2
        else:
            charm_annual = -q * eq_T * norm.cdf(-d1) - term2
            
        charm_daily = charm_annual / 365.0
        return float(charm_daily)

    @staticmethod
    def calculate_vomma(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """
        Vomma (Volga): ∂²V / ∂σ² = ∂Vega / ∂σ
        Formula: S * e^{-q*T} * phi(d1) * sqrt(T) * (d1 * d2 / sigma)
        Measures Vega sensitivity to Implied Volatility (OTM convexity).
        """
        if T <= 1e-5 or sigma <= 1e-4 or S <= 0 or K <= 0:
            return 0.0
            
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        
        vega_raw = S * np.exp(-q * T) * norm.pdf(d1) * sqrt_T
        vomma = vega_raw * (d1 * d2 / sigma)
        return float(vomma)

    def calculate_greeks(self, S, K, T, r, sigma, option_type='CE', q=0.0):
        """
        Calculate Delta, Gamma, Vega, Theta, Vanna, Charm, Vomma (Merton 1973 dividend adjusted)
        sigma: Expected as decimal (e.g. 0.20 for 20%)
        """
        if T <= 1e-5 or sigma <= 1e-4 or K <= 0 or S <= 0:
            return {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0, 'vanna': 0, 'charm': 0, 'vomma': 0}

        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'CE':
            delta = np.exp(-q * T) * norm.cdf(d1)
            theta = (-S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) 
                     - r * K * np.exp(-r * T) * norm.cdf(d2) 
                     + q * S * np.exp(-q * T) * norm.cdf(d1)) / 365.0
        else:
            delta = np.exp(-q * T) * (norm.cdf(d1) - 1)
            theta = (-S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) 
                     + r * K * np.exp(-r * T) * norm.cdf(-d2) 
                     - q * S * np.exp(-q * T) * norm.cdf(-d1)) / 365.0

        gamma = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega = (S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)) / 100.0 # Standard convention to divide by 100
        
        vanna = self.calculate_vanna(S, K, T, r, q, sigma)
        charm = self.calculate_charm(S, K, T, r, q, sigma, option_type)
        vomma = self.calculate_vomma(S, K, T, r, q, sigma)
        
        return {
            'delta': round(delta, 3),
            'gamma': round(gamma, 4),
            'vega': round(vega, 3),
            'theta': round(theta, 3),
            'vanna': round(vanna, 4),
            'charm': round(charm, 5),
            'vomma': round(vomma, 4)
        }

    def simulate_straddle(self, current_spot, target_spot, current_iv, days_to_expiry, risk_free_rate=0.10):
        """
        Simulate Straddle Price for a target spot price.
        """
        # Find ATM strike for target spot
        target_atm_strike = round(target_spot / 50) * 50
        
        T = days_to_expiry / 365.0
        sigma = current_iv / 100.0 
        
        # Calculate Call and Put prices
        ce_price = self.black_scholes(target_spot, target_atm_strike, T, risk_free_rate, sigma, 'CE')
        pe_price = self.black_scholes(target_spot, target_atm_strike, T, risk_free_rate, sigma, 'PE')
        
        straddle_price = ce_price + pe_price
        
        return {
            'target_spot': target_spot,
            'atm_strike': target_atm_strike,
            'ce_price': round(ce_price, 2),
            'pe_price': round(pe_price, 2),
            'straddle_price': round(straddle_price, 2),
            'iv_used': current_iv
        }

    def calculate_historical_volatility(self, price_series, window=20):
        """
        Calculate annualized Historical Volatility.
        price_series: List or Series of close prices.
        """
        try:
            if len(price_series) < window + 1:
                return 0.0
                
            # Convert to series if list
            if isinstance(price_series, list):    
                s = pd.Series(price_series)
            else:
                s = price_series
                
            # Log Returns: ln(P_t / P_{t-1})
            log_returns = np.log(s / s.shift(1))
            
            # Std Dev of returns
            vol = log_returns.rolling(window=window).std().iloc[-1]
            
            # Annualize (Crypto=365, Stocks=252. Fyers is stocks)
            annualized_vol = vol * np.sqrt(252)
            
            return round(annualized_vol * 100, 2) # Percent
        except Exception as e:
            print(f"HV Calc Error: {e}")
            return 0.0

    def calculate_forward_volatility(self, iv1, t1, iv2, t2):
        """
        Calculate Forward Volatility between time t1 and t2.
        iv1, iv2: Implied Volatility (decimal or percent, must be consistent)
        t1, t2: Time in years
        """
        try:
            # Ensure t2 > t1
            if t2 <= t1: return 0.0
            
            # Convert to variance
            var1 = (iv1 ** 2) * t1
            var2 = (iv2 ** 2) * t2
            
            # Forward Variance
            fwd_var = (var2 - var1) / (t2 - t1)
            
            if fwd_var < 0: return 0.0 # Impossible mathematically if arb-free, but possible in dirty data
            
            return np.sqrt(fwd_var)
        except Exception as e:
            print(f"Fwd Vol Calc Error: {e}")
            return 0.0

    def calculate_rolling_historical_volatility(self, price_series, window=20):
        """
        Calculate rolling annualized Historical Volatility series.
        Returns a pandas Series.
        """
        try:
            if isinstance(price_series, pd.Series):
                s = price_series
            elif isinstance(price_series, pd.DataFrame):
                s = price_series.iloc[:, 0]
            else:
                s = pd.Series(price_series)
                
            log_returns = pd.Series(np.log(s / s.shift(1)), index=s.index)
            rolling_vol = log_returns.rolling(window=window).std() * np.sqrt(252) * 100
            return rolling_vol.dropna()
        except Exception as e:
            print(f"Rolling HV Error: {e}")
            return pd.Series()

    def calculate_z_score(self, value, series):
        """
        Calculate Z-Score of a value relative to a historical series.
        """
        try:
            if series.empty: return 0.0
            mean = series.mean()
            std = series.std()
            if std == 0: return 0.0
            return (value - mean) / std
        except:
            return 0.0

    def calculate_parkinson_volatility(self, highs, lows, window=20):
        """
        Calculate Parkinson Volatility using High/Low range.
        More efficient (requires less data) and precise for intraday vol.
        """
        try:
            if not isinstance(highs, pd.Series): highs = pd.Series(highs)
            if not isinstance(lows, pd.Series): lows = pd.Series(lows)
            
            # Formula: sqrt(1 / (4 * N * ln(2)) * sum(ln(H/L)^2))
            log_hl = np.log(highs / lows) ** 2
            
            # Rolling sum for the window
            rolling_sum = log_hl.rolling(window=window).sum()
            
            factor = 1.0 / (4.0 * window * np.log(2.0))
            vol = np.sqrt(factor * rolling_sum) * np.sqrt(252) # Annualize
            
            return (vol * 100).dropna()
        except Exception as e:
            print(f"Parkinson Vol Error: {e}")
            return pd.Series()

    @staticmethod
    def compute_gex(df: pd.DataFrame, spot: float, T: float,
                    lot_size: int | None = None, r: float | None = None, q: float | None = None,
                    shared_cache=None) -> dict:
        """
        Computes Net Gamma Exposure (GEX) across an option chain.

        Mathematical Formula & Scaling:
        --------------------------------
        Net GEX is expressed as Rupee Exposure per 1% spot move:
            GEX_leg = dealer_sign * Gamma * OI * lot_size * Spot * (Spot * 0.01)
                    = dealer_sign * Gamma * OI * lot_size * (Spot**2 * 0.01)

        Units:
            INR (₹) of underlying delta hedge required per 1% change in spot price.

        Dealer Positioning Convention:
            - Calls (CE): dealer_sign = +1 (dealers assumed long calls, stabilizing/mean-reverting)
            - Puts (PE):  dealer_sign = -1 (dealers assumed short puts, destabilizing/trend-accelerating)
            - Positive Net GEX: Long Gamma regime (market maker hedges dampen volatility)
            - Negative Net GEX: Short Gamma regime (market maker hedges exacerbate volatility)

        Parameters:
            df           : pd.DataFrame with columns ['strike', 'type', 'oi'], optionally ['gamma', 'iv', 'price', 'ltp']
            spot         : float, current spot price of underlying
            T            : float, time to expiry in years
            lot_size     : int, contract multiplier (default: config.nifty_lot_size or 65)
            r            : float, risk-free rate (default: config.risk_free_rate or 0.051274)
            q            : float, dividend yield (default: config.dividend_yield or 0.0122)
            shared_cache : optional SharedDataCache instance for Heston/SVI calibration retrieval

        Returns:
            Dict containing:
                'net_gex': float, total net rupee GEX
                'profile': Dict[float, float], strike -> rupee GEX
                'gex_flip_point': float, spot/strike level where net GEX flips sign
                'atm_concentration': float, % of absolute GEX concentrated within ±1% of spot
                'df': pd.DataFrame, enriched options chain with computed columns
        """
        if df is None or df.empty or spot <= 0 or not math.isfinite(spot):
            return {
                'profile': {},
                'net_gex': 0.0,
                'gex_flip_point': 0.0,
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        lot_size = lot_size if lot_size is not None else _DEFAULT_LOT_SIZE
        r_val: float = float(r) if r is not None else float(_DEFAULT_R)
        q_val: float = float(q) if q is not None else float(_DEFAULT_Q)
        T_clipped = max(float(T), 1e-5)

        chain = df.copy()
        if 'strike' not in chain.columns or 'type' not in chain.columns:
            return {
                'profile': {},
                'net_gex': 0.0,
                'gex_flip_point': 0.0,
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        # Normalize option types: CE/CALL -> CE, PE/PUT -> PE
        chain['type'] = chain['type'].astype(str).str.upper().apply(
            lambda t: 'CE' if t in ('CE', 'CALL') else ('PE' if t in ('PE', 'PUT') else t)
        )
        chain = chain[chain['type'].isin(['CE', 'PE'])].copy()
        if chain.empty:
            return {
                'profile': {},
                'net_gex': 0.0,
                'gex_flip_point': 0.0,
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        if 'oi' not in chain.columns:
            chain['oi'] = 0.0

        chain['strike'] = cast(pd.Series, pd.to_numeric(chain['strike'], errors='coerce')).fillna(0.0)
        chain['oi'] = cast(pd.Series, pd.to_numeric(chain['oi'], errors='coerce')).fillna(0.0)
        chain = chain[chain['strike'] > 0].copy()
        if chain.empty:
            return {
                'profile': {},
                'net_gex': 0.0,
                'gex_flip_point': 0.0,
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        strikes_arr = np.asarray(chain['strike'], dtype=float)

        # ── Vectorized Gamma Resolution ──────────────────────────────
        gamma_numeric = cast(pd.Series, pd.to_numeric(chain['gamma'], errors='coerce')).fillna(0.0) if 'gamma' in chain.columns else None
        needs_gamma_calc = (gamma_numeric is None) or bool((gamma_numeric <= 0.0).any())

        # IV Resolution (Tier 1: Feed IV -> Tier 2: Heston / SVI -> Tier 3: Smile -> Tier 4: Flat + Warning)
        if 'iv' in chain.columns:
            ivs = np.asarray(cast(pd.Series, pd.to_numeric(chain['iv'], errors='coerce')).fillna(0.0), dtype=float)
        else:
            ivs = np.zeros(len(chain), dtype=float)
        ivs = np.where(ivs > 2.0, ivs / 100.0, ivs)

        missing_iv_mask = (ivs <= 0.001) | (ivs > 3.0)
        if np.any(missing_iv_mask):
            strikes = np.maximum(strikes_arr, 1e-4)
            log_m = np.log(np.maximum(strikes, 1.0) / max(spot, 1.0))

            heston_params = None
            if shared_cache is not None and hasattr(shared_cache, 'get_heston_params'):
                try:
                    heston_params = shared_cache.get_heston_params()
                except Exception:
                    heston_params = None

            if heston_params and 'v0' in heston_params and heston_params['v0'] > 0:
                heston_base_iv = np.sqrt(heston_params['v0'])
                interpolated_iv = np.clip(heston_base_iv - 0.10 * log_m + 0.20 * (log_m ** 2), 0.05, 1.5)
                ivs = np.where(missing_iv_mask, interpolated_iv, ivs)
            else:
                flat_base = _DEFAULT_FALLBACK_IV
                import logging
                logger = logging.getLogger("OptionAnalytics")
                logger.warning(
                    "IV feed missing/zero for %d strikes and no surface fit available. Falling back to flat IV %.2f%%.",
                    int(np.sum(missing_iv_mask)), flat_base * 100
                )
                ivs = np.where(missing_iv_mask, flat_base, ivs)

        strikes = np.maximum(strikes_arr, 1e-4)
        ivs_safe = np.maximum(np.nan_to_num(ivs, nan=_DEFAULT_FALLBACK_IV), 1e-4)
        sqrt_T = np.sqrt(T_clipped)
        ratio_spot = np.maximum(spot / strikes, 1e-12)
        d1 = (np.log(ratio_spot) + (r_val - q_val + 0.5 * (ivs_safe ** 2)) * T_clipped) / (ivs_safe * sqrt_T)
        d2 = d1 - ivs_safe * sqrt_T
        eq_T = np.exp(-q_val * T_clipped)
        phi_d1 = norm.pdf(d1)

        if needs_gamma_calc:
            calc_gamma = eq_T * phi_d1 / (spot * ivs_safe * sqrt_T)

            if 'gamma' in chain.columns:
                existing_gamma = np.asarray(cast(pd.Series, pd.to_numeric(chain['gamma'], errors='coerce')).fillna(0.0), dtype=float)
                chain['gamma'] = np.where(existing_gamma > 0, existing_gamma, calc_gamma)
            else:
                chain['gamma'] = calc_gamma
        else:
            chain['gamma'] = cast(pd.Series, pd.to_numeric(chain['gamma'], errors='coerce')).fillna(0.0)

        # ── Vectorized Vanna and Charm Resolution ────────────────────
        calc_vanna = -eq_T * phi_d1 * (d2 / ivs_safe)
        if 'vanna' in chain.columns:
            existing_vanna = np.asarray(cast(pd.Series, pd.to_numeric(chain['vanna'], errors='coerce')).fillna(0.0), dtype=float)
            chain['vanna'] = np.where(existing_vanna != 0.0, existing_vanna, calc_vanna)
        else:
            chain['vanna'] = calc_vanna

        denom_charm = np.maximum(2.0 * T_clipped * ivs_safe * sqrt_T, 1e-6)
        charm_term2 = eq_T * phi_d1 * (2.0 * (r_val - q_val) * T_clipped - d2 * ivs_safe * sqrt_T) / denom_charm
        charm_ce = (q_val * eq_T * norm.cdf(d1) - charm_term2) / 365.0
        charm_pe = (-q_val * eq_T * norm.cdf(-d1) - charm_term2) / 365.0
        calc_charm = np.where(chain['type'] == 'CE', charm_ce, charm_pe)
        if 'charm' in chain.columns:
            existing_charm = np.asarray(cast(pd.Series, pd.to_numeric(chain['charm'], errors='coerce')).fillna(0.0), dtype=float)
            chain['charm'] = np.where(existing_charm != 0.0, existing_charm, calc_charm)
        else:
            chain['charm'] = calc_charm

        # ── Vectorized Dealer Sign ───────────────────────────────────
        dealer_sign = np.where(chain['type'] == 'CE', 1.0, -1.0)

        # ── Net GEX Scaling ──────────────────────────────────────────
        # Rupee exposure per 1% spot move = dealer_sign * gamma * oi * lot_size * spot * (spot * 0.01)
        rupee_scale = spot * (spot * 0.01) * lot_size
        chain['gex'] = dealer_sign * chain['gamma'] * chain['oi'] * rupee_scale

        # Aggregate GEX, Vanna, Charm by strike:
        # Net_GEX_strike = (Gamma_call * OI_call - Gamma_put * OI_put) * S^2 * 0.01 (with lot_size multiplier)
        # Net_Vanna_strike = (Vanna_call * OI_call - Vanna_put * OI_put) * 100
        # Net_Charm_strike = (Charm_call * OI_call - Charm_put * OI_put) * 100
        chain['vanna_exp'] = dealer_sign * chain['vanna'] * chain['oi'] * 100.0
        chain['charm_exp'] = dealer_sign * chain['charm'] * chain['oi'] * 100.0

        profile_series: pd.Series = cast(pd.Series, chain.groupby('strike')['gex'].sum())
        profile = {float(cast(Any, k)): float(v) for k, v in profile_series.items()}
        net_gex = float(profile_series.sum())

        vanna_series: pd.Series = cast(pd.Series, chain.groupby('strike')['vanna_exp'].sum())
        vanna_profile = {float(cast(Any, k)): float(v) for k, v in vanna_series.items()}
        net_vanna = float(vanna_series.sum())

        charm_series: pd.Series = cast(pd.Series, chain.groupby('strike')['charm_exp'].sum())
        charm_profile = {float(cast(Any, k)): float(v) for k, v in charm_series.items()}
        net_charm = float(charm_series.sum())

        # ── Local Spot-Band GEX (Within ±1% or ±75 pts of Spot) ──────
        # Addresses the flaw where far OTM calls mask local negative gamma
        local_band_pts = max(75.0, spot * 0.0075)
        local_mask = (chain['strike'] >= spot - local_band_pts) & (chain['strike'] <= spot + local_band_pts)
        local_net_gex = float(chain.loc[local_mask, 'gex'].sum()) if local_mask.any() else net_gex
        local_regime = "LOCAL_LONG_GAMMA" if local_net_gex >= 0 else "LOCAL_SHORT_GAMMA"

        # ── ATM Concentration (within ±1% of spot) ───────────────────
        profile_vals = profile_series.to_numpy(dtype=float)
        total_abs_gex = float(np.sum(np.abs(profile_vals))) or 1.0
        strikes_index = np.asarray(profile_series.index, dtype=float)
        atm_mask = (strikes_index >= spot * 0.99) & (strikes_index <= spot * 1.01)
        atm_gex = float(np.sum(np.abs(profile_vals[atm_mask])))
        atm_concentration = (atm_gex / total_abs_gex) * 100.0

        # ── True Continuous Spot-Shift Zero-Gamma Root Finding ───────
        # Evaluates total portfolio gamma as spot shifts, solving NetGEX(S*) = 0
        flip_point = 0.0
        try:
            k_arr = np.maximum(np.asarray(chain['strike'], dtype=float), 1e-4)
            oi_arr = np.asarray(chain['oi'], dtype=float)
            iv_arr = np.maximum(np.asarray(ivs, dtype=float), 1e-4)
            d_sign = np.asarray(dealer_sign, dtype=float)

            # Search in band around spot first, then expand if needed
            band = min(350.0, max(50.0, spot * 0.03))
            test_spots = np.linspace(max(spot - band, 1e-4), spot + band, 71)
            eq_T_val = math.exp(-q_val * T_clipped)
            sqrt_T_val = math.sqrt(T_clipped)

            grid_gex = []
            for s_sim in test_spots:
                s_safe = max(float(s_sim), 1e-4)
                ratio = np.maximum(s_safe / k_arr, 1e-12)
                d1_sim = (np.log(ratio) + (r_val - q_val + 0.5 * iv_arr ** 2) * T_clipped) / (iv_arr * sqrt_T_val)
                gamma_sim = eq_T_val * norm.pdf(d1_sim) / (s_safe * iv_arr * sqrt_T_val)
                scale_sim = s_safe * (s_safe * 0.01) * lot_size
                tot_g = float(np.sum(d_sign * gamma_sim * oi_arr * scale_sim))
                grid_gex.append(tot_g)

            grid_gex_arr = np.array(grid_gex)
            sign_changes = np.where(np.diff(np.sign(grid_gex_arr)) != 0)[0]

            if len(sign_changes) > 0:
                # Pick zero crossing closest to current spot
                best_idx = min(sign_changes, key=lambda i: abs(test_spots[i] - spot))
                s1, s2 = test_spots[best_idx], test_spots[best_idx + 1]
                g1, g2 = grid_gex_arr[best_idx], grid_gex_arr[best_idx + 1]
                if g2 != g1 and math.isfinite(g1) and math.isfinite(g2):
                    calc_flip = float(s1 - g1 * (s2 - s1) / (g2 - g1))
                    flip_point = calc_flip if (math.isfinite(calc_flip) and calc_flip > 0) else float(s1)
                else:
                    flip_point = float(s1)
            else:
                # If no crossing in immediate band, check wider band
                wider_band = min(750.0, max(100.0, spot * 0.06))
                wider_spots = np.linspace(max(spot - wider_band, 1e-4), spot + wider_band, 31)
                wider_gex = []
                for s_sim in wider_spots:
                    s_safe = max(float(s_sim), 1e-4)
                    ratio = np.maximum(s_safe / k_arr, 1e-12)
                    d1_sim = (np.log(ratio) + (r_val - q_val + 0.5 * iv_arr ** 2) * T_clipped) / (iv_arr * sqrt_T_val)
                    gamma_sim = eq_T_val * norm.pdf(d1_sim) / (s_safe * iv_arr * sqrt_T_val)
                    scale_sim = s_safe * (s_safe * 0.01) * lot_size
                    wider_gex.append(float(np.sum(d_sign * gamma_sim * oi_arr * scale_sim)))
                w_arr = np.array(wider_gex)
                w_cross = np.where(np.diff(np.sign(w_arr)) != 0)[0]
                if len(w_cross) > 0:
                    best_w = min(w_cross, key=lambda i: abs(wider_spots[i] - spot))
                    s1, s2 = wider_spots[best_w], wider_spots[best_w + 1]
                    g1, g2 = w_arr[best_w], w_arr[best_w + 1]
                    if g2 != g1 and math.isfinite(g1) and math.isfinite(g2):
                        calc_flip = float(s1 - g1 * (s2 - s1) / (g2 - g1))
                        flip_point = calc_flip if (math.isfinite(calc_flip) and calc_flip > 0) else float(s1)
                    else:
                        flip_point = float(s1)
                else:
                    best_spot = float(test_spots[np.argmin(np.abs(grid_gex_arr))])
                    flip_point = best_spot if (math.isfinite(best_spot) and best_spot > 0) else float(spot)
        except Exception:
            # Fallback to strike closest to minimal profile absolute GEX
            sorted_strikes = np.array(sorted(profile.keys()))
            if len(sorted_strikes) > 0:
                flip_point = float(sorted_strikes[np.argmin(np.abs([profile[k] for k in sorted_strikes]))])
            else:
                flip_point = spot

        return {
            'profile': profile,
            'vanna_profile': vanna_profile,
            'charm_profile': charm_profile,
            'net_gex': net_gex,
            'net_vanna': net_vanna,
            'net_charm': net_charm,
            's_flip': round(flip_point, 2),
            'gex_flip_point': round(flip_point, 2),
            'local_net_gex': round(local_net_gex, 2),
            'local_regime': local_regime,
            'atm_concentration': round(atm_concentration, 2),
            'df': chain
        }
