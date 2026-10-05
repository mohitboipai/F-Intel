import math
import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, Any, Optional, cast

try:
    import config as _cfg
    _DEFAULT_LOT_SIZE = _cfg.get("nifty_lot_size", 65)
    _DEFAULT_R = _cfg.get("risk_free_rate", 0.051274)
    _DEFAULT_Q = _cfg.get("dividend_yield", 0.0122)
    _DEFAULT_IV = _cfg.get("iv_fallback_flat", 0.15)
except Exception:
    _DEFAULT_LOT_SIZE = 65
    _DEFAULT_R = 0.051274
    _DEFAULT_Q = 0.0122
    _DEFAULT_IV = 0.15


class GEXEngine:
    """
    Unified Multi-Greek Gamma Exposure (GEX), Vanna, and Charm Microstructure Engine.
    Aggregates dealer second-order sensitivities across option chains and solves for the
    Zero-Gamma Flip level (S_flip).
    """

    def __init__(self,
                 lot_size: Optional[int] = None,
                 risk_free_rate: Optional[float] = None,
                 dividend_yield: Optional[float] = None,
                 default_iv: Optional[float] = None):
        self.lot_size = lot_size if lot_size is not None else _DEFAULT_LOT_SIZE
        self.r = risk_free_rate if risk_free_rate is not None else _DEFAULT_R
        self.q = dividend_yield if dividend_yield is not None else _DEFAULT_Q
        self.default_iv = default_iv if default_iv is not None else _DEFAULT_IV

    @staticmethod
    def calculate_zero_gamma_flip(profile: Dict[float, float],
                                  spot: float,
                                  df_chain: Optional[pd.DataFrame] = None,
                                  T: float = 0.02,
                                  r: float = _DEFAULT_R,
                                  q: float = _DEFAULT_Q,
                                  lot_size: int = _DEFAULT_LOT_SIZE) -> float:
        """
        Calculate Zero-Gamma Flip level (S_flip) where Net GEX crosses 0.0.
        Uses continuous spot-shift root finding if df_chain is available,
        with strike-profile interpolation fallback.
        """
        if spot <= 0 or not math.isfinite(spot):
            return 0.0

        # Method 1: Continuous spot-shift root finding across chain
        if df_chain is not None and not df_chain.empty and 'strike' in df_chain.columns and 'oi' in df_chain.columns:
            try:
                sub = df_chain.copy()
                sub['type'] = sub['type'].astype(str).str.upper()
                sub = sub[sub['type'].isin(['CE', 'CALL', 'PE', 'PUT'])]
                sub['strike'] = cast(pd.Series, pd.to_numeric(sub['strike'], errors='coerce'))
                sub['oi'] = cast(pd.Series, pd.to_numeric(sub['oi'], errors='coerce')).fillna(0.0)
                sub = sub[sub['strike'] > 0].copy()
                if not sub.empty:
                    k_arr = np.maximum(np.asarray(sub['strike'], dtype=float), 1e-4)
                    oi_arr = np.asarray(sub['oi'], dtype=float)
                    
                    if 'iv' in sub.columns:
                        ivs = np.asarray(cast(pd.Series, pd.to_numeric(sub['iv'], errors='coerce')).fillna(_DEFAULT_IV), dtype=float)
                        ivs = np.where(ivs > 2.0, ivs / 100.0, ivs)
                        ivs = np.where((ivs <= 0.001) | (ivs > 3.0), _DEFAULT_IV, ivs)
                    else:
                        ivs = np.full(len(sub), _DEFAULT_IV, dtype=float)
                        
                    iv_arr = np.maximum(np.nan_to_num(ivs, nan=_DEFAULT_IV), 1e-4)
                    is_call = np.asarray(sub['type'].isin(['CE', 'CALL']), dtype=bool)
                    d_sign = np.where(is_call, 1.0, -1.0)
                    
                    T_clipped = max(float(T), 1e-5)
                    eq_T_val = math.exp(-q * T_clipped)
                    sqrt_T_val = math.sqrt(T_clipped)

                    # Dynamic band scaling: for large indices ±400, for stocks min(400, max(50, 0.03 * spot))
                    band = min(400.0, max(50.0, spot * 0.03))
                    test_spots = np.linspace(max(spot - band, 1e-4), spot + band, 81)
                    grid_gex = []
                    for s_sim in test_spots:
                        s_safe = max(float(s_sim), 1e-4)
                        ratio = np.maximum(s_safe / k_arr, 1e-12)
                        d1_sim = (np.log(ratio) + (r - q + 0.5 * iv_arr ** 2) * T_clipped) / (iv_arr * sqrt_T_val)
                        gamma_sim = eq_T_val * norm.pdf(d1_sim) / (s_safe * iv_arr * sqrt_T_val)
                        tot_g = float(np.sum(d_sign * gamma_sim * oi_arr * (s_safe ** 2) * 0.01))
                        grid_gex.append(tot_g)

                    grid_arr = np.array(grid_gex)
                    sign_changes = np.where(np.diff(np.sign(grid_arr)) != 0)[0]
                    if len(sign_changes) > 0:
                        best_idx = min(sign_changes, key=lambda i: abs(test_spots[i] - spot))
                        s1, s2 = test_spots[best_idx], test_spots[best_idx + 1]
                        g1, g2 = grid_arr[best_idx], grid_arr[best_idx + 1]
                        if g2 != g1 and math.isfinite(g1) and math.isfinite(g2):
                            flip_val = float(s1 - g1 * (s2 - s1) / (g2 - g1))
                            if math.isfinite(flip_val) and flip_val > 0:
                                return float(round(flip_val, 2))
                        if math.isfinite(s1) and s1 > 0:
                            return float(round(s1, 2))
            except Exception:
                pass

        # Method 2: Linear interpolation across discrete strike profile
        if profile and len(profile) >= 2:
            sorted_strikes = sorted(profile.keys())
            gex_values = [profile[k] for k in sorted_strikes]

            for i in range(len(sorted_strikes) - 1):
                g1, g2 = gex_values[i], gex_values[i + 1]
                if (g1 <= 0 and g2 >= 0) or (g1 >= 0 and g2 <= 0):
                    k1, k2 = sorted_strikes[i], sorted_strikes[i + 1]
                    if g2 != g1:
                        flip = k1 - g1 * (k2 - k1) / (g2 - g1)
                        return float(round(flip, 2))
                    return float(round(k1, 2))

            # If no zero-crossing, closest strike to zero absolute GEX
            min_k = min(sorted_strikes, key=lambda k: abs(profile[k]))
            return float(round(min_k, 2))

        return float(round(spot, 2))

    @staticmethod
    def compute_gex(df: pd.DataFrame,
                    spot: float,
                    T: float,
                    lot_size: Optional[int] = None,
                    r_rate: Optional[float] = None,
                    q_rate: Optional[float] = None) -> Dict[str, Any]:
        """
        Computes Net_GEX, Net_Vanna, and Net_Charm surface aggregations by strike
        and calculates Zero-Gamma Flip level (S_flip).

        Mathematical Formulas:
            Net_GEX_strike   = (Gamma_call * OI_call - Gamma_put * OI_put) * S^2 * 0.01
            Net_Vanna_strike = (Vanna_call * OI_call - Vanna_put * OI_put) * 100
            Net_Charm_strike = (Charm_call * OI_call - Charm_put * OI_put) * 100
        """
        if df is None or df.empty or spot <= 0 or not math.isfinite(spot):
            return {
                'profile': {},
                'vanna_profile': {},
                'charm_profile': {},
                'net_gex': 0.0,
                'net_vanna': 0.0,
                'net_charm': 0.0,
                's_flip': 0.0,
                'gex_flip_point': 0.0,
                'local_net_gex': 0.0,
                'local_regime': 'NEUTRAL',
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        lot = lot_size if lot_size is not None else _DEFAULT_LOT_SIZE
        r = float(r_rate) if r_rate is not None else _DEFAULT_R
        q = float(q_rate) if q_rate is not None else _DEFAULT_Q
        T_clipped = max(float(T), 1e-5)

        chain = df.copy()
        if 'strike' not in chain.columns or 'type' not in chain.columns:
            return {
                'profile': {},
                'vanna_profile': {},
                'charm_profile': {},
                'net_gex': 0.0,
                'net_vanna': 0.0,
                'net_charm': 0.0,
                's_flip': 0.0,
                'gex_flip_point': 0.0,
                'local_net_gex': 0.0,
                'local_regime': 'NEUTRAL',
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        chain['type'] = chain['type'].astype(str).str.upper().apply(
            lambda t: 'CE' if t in ('CE', 'CALL') else ('PE' if t in ('PE', 'PUT') else t)
        )
        chain = chain[chain['type'].isin(['CE', 'PE'])].copy()
        if chain.empty:
            return {
                'profile': {},
                'vanna_profile': {},
                'charm_profile': {},
                'net_gex': 0.0,
                'net_vanna': 0.0,
                'net_charm': 0.0,
                's_flip': 0.0,
                'gex_flip_point': 0.0,
                'local_net_gex': 0.0,
                'local_regime': 'NEUTRAL',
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
                'vanna_profile': {},
                'charm_profile': {},
                'net_gex': 0.0,
                'net_vanna': 0.0,
                'net_charm': 0.0,
                's_flip': 0.0,
                'gex_flip_point': 0.0,
                'local_net_gex': 0.0,
                'local_regime': 'NEUTRAL',
                'atm_concentration': 0.0,
                'df': pd.DataFrame()
            }

        # IV handling
        if 'iv' in chain.columns:
            ivs = np.asarray(cast(pd.Series, pd.to_numeric(chain['iv'], errors='coerce')).fillna(_DEFAULT_IV), dtype=float)
            ivs = np.where(ivs > 2.0, ivs / 100.0, ivs)
            ivs = np.where((ivs <= 0.001) | (ivs > 3.0), _DEFAULT_IV, ivs)
        else:
            ivs = np.full(len(chain), _DEFAULT_IV, dtype=float)

        strikes = np.maximum(np.asarray(chain['strike'], dtype=float), 1e-4)
        ivs_safe = np.maximum(np.nan_to_num(ivs, nan=_DEFAULT_IV), 1e-4)
        sqrt_T = np.sqrt(T_clipped)
        ratio_spot = np.maximum(spot / strikes, 1e-12)

        # Core d1 / d2 calculation
        d1 = (np.log(ratio_spot) + (r - q + 0.5 * (ivs_safe ** 2)) * T_clipped) / (ivs_safe * sqrt_T)
        d2 = d1 - ivs_safe * sqrt_T
        eq_T = np.exp(-q * T_clipped)
        phi_d1 = norm.pdf(d1)

        # 1. Gamma
        calc_gamma = eq_T * phi_d1 / (spot * ivs_safe * sqrt_T)
        if 'gamma' in chain.columns:
            existing_gamma = np.asarray(cast(pd.Series, pd.to_numeric(chain['gamma'], errors='coerce')).fillna(0.0), dtype=float)
            chain['gamma'] = np.where(existing_gamma > 0.0, existing_gamma, calc_gamma)
        else:
            chain['gamma'] = calc_gamma

        # 2. Vanna: -e^{-qT} * phi(d1) * (d2 / sigma)
        calc_vanna = -eq_T * phi_d1 * (d2 / ivs_safe)
        if 'vanna' in chain.columns:
            existing_vanna = np.asarray(cast(pd.Series, pd.to_numeric(chain['vanna'], errors='coerce')).fillna(0.0), dtype=float)
            chain['vanna'] = np.where(existing_vanna != 0.0, existing_vanna, calc_vanna)
        else:
            chain['vanna'] = calc_vanna

        # 3. Charm: -∂Delta / ∂tau (scaled to per-day / 365)
        denom_charm = np.maximum(2.0 * T_clipped * ivs_safe * sqrt_T, 1e-6)
        charm_term2 = eq_T * phi_d1 * (2.0 * (r - q) * T_clipped - d2 * ivs_safe * sqrt_T) / denom_charm
        charm_ce = (q * eq_T * norm.cdf(d1) - charm_term2) / 365.0
        charm_pe = (-q * eq_T * norm.cdf(-d1) - charm_term2) / 365.0
        calc_charm = np.where(chain['type'] == 'CE', charm_ce, charm_pe)
        if 'charm' in chain.columns:
            existing_charm = np.asarray(cast(pd.Series, pd.to_numeric(chain['charm'], errors='coerce')).fillna(0.0), dtype=float)
            chain['charm'] = np.where(existing_charm != 0.0, existing_charm, calc_charm)
        else:
            chain['charm'] = calc_charm

        # Separate CE and PE by strike
        piv = chain.pivot_table(
            index='strike',
            columns='type',
            values=['gamma', 'vanna', 'charm', 'oi'],
            aggfunc='sum'
        ).fillna(0.0)

        all_strikes = np.asarray(piv.index.values, dtype=float)

        # Call legs
        gamma_ce = np.asarray(piv[('gamma', 'CE')].values, dtype=float) if ('gamma', 'CE') in piv.columns else np.zeros(len(all_strikes), dtype=float)
        vanna_ce = np.asarray(piv[('vanna', 'CE')].values, dtype=float) if ('vanna', 'CE') in piv.columns else np.zeros(len(all_strikes), dtype=float)
        charm_ce_vals = np.asarray(piv[('charm', 'CE')].values, dtype=float) if ('charm', 'CE') in piv.columns else np.zeros(len(all_strikes), dtype=float)
        oi_ce = np.asarray(piv[('oi', 'CE')].values, dtype=float) if ('oi', 'CE') in piv.columns else np.zeros(len(all_strikes), dtype=float)

        # Put legs
        gamma_pe = np.asarray(piv[('gamma', 'PE')].values, dtype=float) if ('gamma', 'PE') in piv.columns else np.zeros(len(all_strikes), dtype=float)
        vanna_pe = np.asarray(piv[('vanna', 'PE')].values, dtype=float) if ('vanna', 'PE') in piv.columns else np.zeros(len(all_strikes), dtype=float)
        charm_pe_vals = np.asarray(piv[('charm', 'PE')].values, dtype=float) if ('charm', 'PE') in piv.columns else np.zeros(len(all_strikes), dtype=float)
        oi_pe = np.asarray(piv[('oi', 'PE')].values, dtype=float) if ('oi', 'PE') in piv.columns else np.zeros(len(all_strikes), dtype=float)

        # Aggregate Net_GEX, Net_Vanna, Net_Charm by strike as per exact specification:
        # Net_GEX_strike   = (Gamma_call * OI_call - Gamma_put * OI_put) * S^2 * 0.01
        # Net_Vanna_strike = (Vanna_call * OI_call - Vanna_put * OI_put) * 100
        # Net_Charm_strike = (Charm_call * OI_call - Charm_put * OI_put) * 100
        strike_net_gex = (gamma_ce * oi_ce - gamma_pe * oi_pe) * (spot ** 2) * 0.01
        strike_net_vanna = (vanna_ce * oi_ce - vanna_pe * oi_pe) * 100.0
        strike_net_charm = (charm_ce_vals * oi_ce - charm_pe_vals * oi_pe) * 100.0

        profile = {float(k): float(v) for k, v in zip(all_strikes, strike_net_gex)}
        vanna_profile = {float(k): float(v) for k, v in zip(all_strikes, strike_net_vanna)}
        charm_profile = {float(k): float(v) for k, v in zip(all_strikes, strike_net_charm)}

        net_gex = float(np.sum(strike_net_gex))
        net_vanna = float(np.sum(strike_net_vanna))
        net_charm = float(np.sum(strike_net_charm))

        # Assign back to chain for downstream modules
        chain['gex'] = np.where(
            chain['type'] == 'CE',
            chain['gamma'] * chain['oi'] * (spot ** 2) * 0.01,
            -chain['gamma'] * chain['oi'] * (spot ** 2) * 0.01
        )
        chain['vanna_exp'] = np.where(
            chain['type'] == 'CE',
            chain['vanna'] * chain['oi'] * 100.0,
            -chain['vanna'] * chain['oi'] * 100.0
        )
        chain['charm_exp'] = np.where(
            chain['type'] == 'CE',
            chain['charm'] * chain['oi'] * 100.0,
            -chain['charm'] * chain['oi'] * 100.0
        )

        # Local Spot-Band GEX
        local_band_pts = max(75.0, spot * 0.0075)
        local_mask = (chain['strike'] >= spot - local_band_pts) & (chain['strike'] <= spot + local_band_pts)
        local_net_gex = float(chain.loc[local_mask, 'gex'].sum()) if local_mask.any() else net_gex
        local_regime = "LOCAL_LONG_GAMMA" if local_net_gex >= 0 else "LOCAL_SHORT_GAMMA"

        # ATM concentration (±1%)
        total_abs_gex = float(np.sum(np.abs(strike_net_gex))) or 1.0
        atm_mask = (all_strikes >= spot * 0.99) & (all_strikes <= spot * 1.01)
        atm_gex = float(np.sum(np.abs(strike_net_gex[atm_mask])))
        atm_concentration = (atm_gex / total_abs_gex) * 100.0

        # Calculate S_flip (Zero-Gamma Flip level)
        s_flip = GEXEngine.calculate_zero_gamma_flip(
            profile=profile,
            spot=spot,
            df_chain=cast(pd.DataFrame, chain),
            T=T_clipped,
            r=r,
            q=q,
            lot_size=lot
        )

        return {
            'profile': profile,
            'vanna_profile': vanna_profile,
            'charm_profile': charm_profile,
            'net_gex': round(net_gex, 2),
            'net_vanna': round(net_vanna, 2),
            'net_charm': round(net_charm, 2),
            's_flip': s_flip,
            'gex_flip_point': s_flip,
            'local_net_gex': round(local_net_gex, 2),
            'local_regime': local_regime,
            'atm_concentration': round(atm_concentration, 2),
            'df': chain
        }

    def calculate_surface(self, df: pd.DataFrame, spot: float, T: float) -> Dict[str, Any]:
        """Convenience instance method mapping to compute_gex with initialized params."""
        return self.compute_gex(df=df, spot=spot, T=T, lot_size=self.lot_size, r_rate=self.r, q_rate=self.q)
