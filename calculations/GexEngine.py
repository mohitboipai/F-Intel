import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, Any, Literal

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import config as _cfg
    _DEFAULT_LOT_SIZE = _cfg.get("nifty_lot_size", 65)
    _DEFAULT_R = _cfg.get("risk_free_rate", 0.051274)
    _DEFAULT_Q = _cfg.get("dividend_yield", 0.0122)
    _DEFAULT_GEX_SCALING = _cfg.get("gex_move_pct", 0.01)
    _DEFAULT_IV = _cfg.get("iv_fallback_flat", 0.15)
except Exception:
    _DEFAULT_LOT_SIZE = 65
    _DEFAULT_R = 0.051274
    _DEFAULT_Q = 0.0122
    _DEFAULT_GEX_SCALING = 0.01
    _DEFAULT_IV = 0.15

class GexEngine:
    """
    Institutional Gamma Exposure (GEX) Calculation Engine.
    Provides mathematically rigorous, vectorized analysis of options chains.
    Strictly isolated from visualization logic.
    """
    
    def __init__(self, 
                 lot_size: int | None = None, 
                 risk_free_rate: float | None = None,
                 dividend_yield: float | None = None,
                 gex_scaling: float | None = None,
                 positioning_model: Literal['standard', 'inverted', 'flow'] = 'standard',
                 default_iv: float | None = None,
                 oi_is_shares: bool | None = True):
        """
        Initialize the GexEngine.
        
        :param lot_size: Contract multiplier (defaults to config.nifty_lot_size, e.g. 65).
        :param risk_free_rate: Risk-free rate for BSM calculation (defaults to config.risk_free_rate, e.g. ~0.0513).
        :param dividend_yield: Continuous dividend yield for Merton (1973) gamma adjustment (defaults to config.dividend_yield).
        :param gex_scaling: Move magnitude for GEX output (0.01 = 1% Spot move).
        :param positioning_model: Inference model for dealer inventory.
            'standard': Assumes dealers are Long Calls (Overwriting flow) and Short Puts (Protective flow).
                        Call GEX is Positive (+), Put GEX is Negative (-).
            'inverted': Assumes dealers are Short Calls (Speculative flow) and Long Puts.
                        Call GEX is Negative (-), Put GEX is Positive (+).
            'flow': Uses actual trade initiation to infer exact dealer positioning (requires 'initiator' column).
        :param default_iv: Fallback Implied Volatility when unobservable (defaults to config.iv_fallback_flat).
        :param oi_is_shares: True if OI/volume data is already in shares (standard for NSE/Fyers). If False, multiplied by lot_size.
        """
        self.lot_size = lot_size if lot_size is not None else _DEFAULT_LOT_SIZE
        self.r = risk_free_rate if risk_free_rate is not None else _DEFAULT_R
        self.q = dividend_yield if dividend_yield is not None else _DEFAULT_Q
        self.gex_scaling = gex_scaling if gex_scaling is not None else _DEFAULT_GEX_SCALING
        self.positioning_model = positioning_model
        self.default_iv = default_iv if default_iv is not None else _DEFAULT_IV
        self.oi_is_shares = oi_is_shares if oi_is_shares is not None else True

    def compute_gamma_vectorized(self, S: float, K: np.ndarray, T: np.ndarray, iv: np.ndarray) -> np.ndarray:
        """
        Calculates Merton (1973) dividend-adjusted Gamma using NumPy vectorization.
        Gamma = e^{-qT} * n(d1) / (S * iv * sqrt(T))
        Gracefully handles zero DTE or extreme IV edge cases.
        """
        # Enforce mathematical boundaries to prevent NaN or Inf
        T = np.maximum(T, 1e-5)
        iv = np.maximum(iv, 1e-5)
        K = np.maximum(K, 1e-5)
        S = max(S, 1e-5)

        # Merton (1973): d1 uses (r - q) drift
        d1 = (np.log(S / K) + (self.r - self.q + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
        # Apply e^{-qT} dividend discount factor — collapses to 1.0 when q=0
        eq_T = np.exp(-self.q * T)
        gamma = eq_T * norm.pdf(d1) / (S * iv * np.sqrt(T))
        return gamma

    def _infer_dealer_sign(self, df: pd.DataFrame) -> np.ndarray:
        """
        Returns a multiplier (+1, -1, or 0) mapping Option Type & Flow to Dealer Gamma.
        Positive Dealer Gamma = Stabilizing Flow (Mean Reversion).
        Negative Dealer Gamma = Destabilizing Flow (Trend Acceleration).
        """
        types = df['type'].str.upper().values
        
        if self.positioning_model == 'standard':
            # Wall Street Standard: Calls = Dealer Long (+), Puts = Dealer Short (-)
            return np.where(types == 'CE', 1.0, -1.0)
            
        elif self.positioning_model == 'inverted':
            # Retail Speculative: Calls = Dealer Short (-), Puts = Dealer Long (+)
            return np.where(types == 'CE', -1.0, 1.0)
            
        elif self.positioning_model == 'flow':
            if 'initiator' not in df.columns:
                # Fallback to standard if explicit flow classification is missing
                return np.where(types == 'CE', 1.0, -1.0)
            
            # Flow model: 
            # If Customer BUYS (initiator = 'buyer'), Dealer SELLS -> Dealer is Short Gamma (-)
            # If Customer SELLS (initiator = 'seller'), Dealer BUYS -> Dealer is Long Gamma (+)
            initiators = df['initiator'].str.lower().values
            return np.where(initiators == 'buyer', -1.0, np.where(initiators == 'seller', 1.0, 0.0))
            
        else:
            raise ValueError(f"Unknown positioning model: {self.positioning_model}")

    def calculate_gex(self, chain_df: pd.DataFrame, spot_price: float) -> Dict[str, Any]:
        """
        Calculates comprehensive institutional GEX metrics from an options chain DataFrame.
        
        Required columns: 'strike', 'type' ('CE'/'PE'), 'oi', 'dte'
        Optional columns: 'iv' (falls back to default_iv), 'volume', 'initiator'
        
        :return: Dict containing structured, presentation-agnostic mathematical outputs.
        """
        if chain_df is None or chain_df.empty:
            return {}

        df = chain_df.copy()
        
        # 1. Clean & Prepare Columns
        df['type'] = df['type'].str.upper()
        
        if 'iv' not in df.columns:
            df['iv'] = self.default_iv
        else:
            # Ensure IV is a decimal and handle missing/NaN
            df['iv'] = df['iv'].fillna(self.default_iv)
            df['iv'] = np.where(df['iv'] > 2.0, df['iv'] / 100.0, df['iv'])
            df['iv'] = np.where(df['iv'] <= 0.001, self.default_iv, df['iv'])
            
        if 'dte' not in df.columns:
            df['dte'] = 1.0  # Safe fallback for 0DTE logic

        if 'volume' not in df.columns:
            df['volume'] = 0.0
            
        if 'oi' not in df.columns:
            df['oi'] = 0.0

        # Convert DTE to Years for BSM
        dte_arr = np.asarray(df['dte'], dtype=float)
        T_years = np.maximum(dte_arr / 365.0, 1e-5)
        
        # 2. Base Mathematical Greek Computation
        df['gamma'] = self.compute_gamma_vectorized(
            spot_price, 
            np.asarray(df['strike'], dtype=float), 
            T_years, 
            np.asarray(df['iv'], dtype=float)
        )
        
        # 3. Apply Institutional Positioning Inference
        dealer_sign = self._infer_dealer_sign(df)
        
        # GEX Scaling: Gamma * TotalShares * Spot^2 * 1%
        # In NSE / Fyers API, 'oi' and 'volume' are reported in underlying units/shares (e.g. 15M).
        # When oi_is_shares is False, multiply by lot_size to convert contract count to shares.
        is_shares = self.oi_is_shares if self.oi_is_shares is not None else True
        total_shares = df['oi'] if is_shares else (df['oi'] * self.lot_size)
        total_vol_shares = df['volume'] if is_shares else (df['volume'] * self.lot_size)

        rupee_scale = (spot_price * spot_price * self.gex_scaling)
        df['gex_oi'] = dealer_sign * df['gamma'] * total_shares * rupee_scale
        df['gex_vol'] = dealer_sign * df['gamma'] * total_vol_shares * rupee_scale

        # Market-Standard Units (Nifty Futures Lots per 50-pt move & ₹ Crores per 100-pt move)
        # Gamma * total_shares gives total delta shares per 1 point move.
        # For a standard 50-pt move, divide by lot_size to get Lots:
        df['gex_lots_50pt'] = dealer_sign * (50.0 * df['gamma'] * total_shares / max(self.lot_size, 1))
        df['gex_crores_100pt'] = dealer_sign * (100.0 * df['gamma'] * total_shares * spot_price / 1e7)
        
        # Time-weighted Gamma (scaled by sqrt(T) for normalization across expiries)
        df['rolling_gex'] = df['gex_oi'] * np.sqrt(T_years)
        
        # 4. Aggregate Analytics
        net_gex = df['gex_oi'].sum()
        net_gex_lots = df['gex_lots_50pt'].sum()
        net_gex_crores = df['gex_crores_100pt'].sum()
        profile = df.groupby('strike')['gex_oi'].sum()
        profile_lots = df.groupby('strike')['gex_lots_50pt'].sum()
        profile_crores = df.groupby('strike')['gex_crores_100pt'].sum()
        expiry_gex = df.groupby('dte')['gex_oi'].sum()
        
        # Identify Call Wall and Put Wall
        ce_df = df[df['type'] == 'CE']
        pe_df = df[df['type'] == 'PE']
        call_wall = float(ce_df.groupby('strike')['oi'].sum().idxmax()) if not ce_df.empty else 0.0
        put_wall = float(pe_df.groupby('strike')['oi'].sum().idxmax()) if not pe_df.empty else 0.0
        dist_call_wall = abs(spot_price - call_wall) if call_wall > 0 else 0.0
        dist_put_wall = abs(spot_price - put_wall) if put_wall > 0 else 0.0

        # Local Spot-Band GEX (Within ±85 pts of Spot)
        local_band_pts = max(75.0, spot_price * 0.0075)
        local_mask = (df['strike'] >= spot_price - local_band_pts) & (df['strike'] <= spot_price + local_band_pts)
        local_net_gex = float(np.asarray(df.loc[local_mask, 'gex_oi'], dtype=float).sum()) if local_mask.any() else net_gex
        local_net_gex_lots = float(np.asarray(df.loc[local_mask, 'gex_lots_50pt'], dtype=float).sum()) if local_mask.any() else net_gex_lots
        local_regime = "LOCAL_LONG_GAMMA" if local_net_gex >= 0 else "LOCAL_SHORT_GAMMA"

        # Identify True Zero Gamma Level (Continuous Spot-Shift Root Finding)
        flip_point = 0.0
        try:
            k_arr = np.asarray(df['strike'].values, dtype=float)
            iv_arr = np.maximum(np.asarray(df['iv'].values, dtype=float), 1e-4)
            d_sign = np.asarray(dealer_sign, dtype=float)
            tot_sh = np.asarray(total_shares.values if hasattr(total_shares, 'values') else total_shares, dtype=float)
            T_arr = np.maximum(np.asarray(T_years, dtype=float), 1e-5)

            # Test spots in band around spot
            test_spots = np.linspace(spot_price - 350.0, spot_price + 350.0, 71)
            grid_gex = []
            for s_sim in test_spots:
                s_safe = max(float(s_sim), 1e-4)
                gamma_sim = self.compute_gamma_vectorized(s_safe, k_arr, T_arr, iv_arr)
                scale_sim = s_safe * s_safe * self.gex_scaling
                grid_gex.append(float(np.sum(d_sign * gamma_sim * tot_sh * scale_sim)))

            grid_gex_arr = np.array(grid_gex)
            sign_changes = np.where(np.diff(np.sign(grid_gex_arr)) != 0)[0]
            if len(sign_changes) > 0:
                best_idx = min(sign_changes, key=lambda i: abs(test_spots[i] - spot_price))
                s1, s2 = test_spots[best_idx], test_spots[best_idx + 1]
                g1, g2 = grid_gex_arr[best_idx], grid_gex_arr[best_idx + 1]
                flip_point = float(s1 - g1 * (s2 - s1) / (g2 - g1)) if g2 != g1 else float(s1)
            else:
                # Wider search if no flip in immediate band
                wider_spots = np.linspace(spot_price - 750.0, spot_price + 750.0, 31)
                wider_gex = []
                for s_sim in wider_spots:
                    s_safe = max(float(s_sim), 1e-4)
                    gamma_sim = self.compute_gamma_vectorized(s_safe, k_arr, T_arr, iv_arr)
                    scale_sim = s_safe * s_safe * self.gex_scaling
                    wider_gex.append(float(np.sum(d_sign * gamma_sim * tot_sh * scale_sim)))
                w_arr = np.array(wider_gex)
                w_cross = np.where(np.diff(np.sign(w_arr)) != 0)[0]
                if len(w_cross) > 0:
                    best_w = min(w_cross, key=lambda i: abs(wider_spots[i] - spot_price))
                    s1, s2 = wider_spots[best_w], wider_spots[best_w + 1]
                    g1, g2 = w_arr[best_w], w_arr[best_w + 1]
                    flip_point = float(s1 - g1 * (s2 - s1) / (g2 - g1)) if g2 != g1 else float(s1)
                else:
                    flip_point = float(test_spots[np.argmin(np.abs(grid_gex_arr))])
        except Exception:
            sorted_strikes = list(profile.index.sort_values())
            flip_point = float(sorted_strikes[int(np.argmin(np.abs([profile[k] for k in sorted_strikes])))]) if len(sorted_strikes) > 0 else float(spot_price)

        dist_from_zero = (spot_price - flip_point) if flip_point > 0 else 0.0
        
        # Spot Gamma (GEX at nearest strike)
        try:
            nearest_strike = df['strike'].iloc[(df['strike'] - spot_price).abs().argsort()].values[0]
            val = profile.get(nearest_strike, 0.0)
            spot_gamma = float(val) if val is not None else 0.0
        except Exception:
            spot_gamma = 0.0
            
        # Time-based slices
        gex_0dte = df[df['dte'] <= 1]['gex_oi'].sum()
        forward_gex = df[df['dte'] > 1]['gex_oi'].sum()
        net_rolling_gex = df['rolling_gex'].sum()
        
        # Dealer Positioning Percentages
        pos_gex_total = df[df['gex_oi'] > 0]['gex_oi'].sum()
        neg_gex_total = df[df['gex_oi'] < 0]['gex_oi'].sum()
        total_abs_gex = abs(pos_gex_total) + abs(neg_gex_total)
        
        dealer_long_pct = (pos_gex_total / total_abs_gex * 100) if total_abs_gex > 0 else 0.0
        dealer_short_pct = (abs(neg_gex_total) / total_abs_gex * 100) if total_abs_gex > 0 else 0.0
        
        # Structure Heatmap
        heatmap = df.pivot_table(index='strike', columns='dte', values='gex_oi', aggfunc='sum').fillna(0)
        
        return {
            'net_gex': float(net_gex),
            'local_net_gex': float(local_net_gex),
            'local_net_gex_lots': float(local_net_gex_lots),
            'local_regime': local_regime,
            'net_gex_lots_50pt': float(net_gex_lots),
            'net_gex_crores_100pt': float(net_gex_crores),
            'call_wall': call_wall,
            'put_wall': put_wall,
            'dist_to_call_wall': float(dist_call_wall),
            'dist_to_put_wall': float(dist_put_wall),
            'spot_gamma': spot_gamma,
            'forward_gex': float(forward_gex),
            'rolling_gex': float(net_rolling_gex),
            '0dte_gex': float(gex_0dte),
            'zero_gamma_level': float(flip_point),
            'distance_from_zero': float(dist_from_zero),
            'dealer_long_pct': float(dealer_long_pct),
            'dealer_short_pct': float(dealer_short_pct),
            'profile': profile, # pd.Series
            'profile_lots': profile_lots, # pd.Series (Lots per 50pt move)
            'profile_crores': profile_crores, # pd.Series (₹ Cr per 100pt move)
            'expiry_gex': expiry_gex, # pd.Series
            'heatmap': heatmap, # pd.DataFrame
            'gex_vol_total': float(df['gex_vol'].sum()),
            'raw_df': df # Contains base computed Greeks for downstream modules
        }
