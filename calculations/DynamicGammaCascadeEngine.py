"""
calculations/DynamicGammaCascadeEngine.py
=============================================================================
Dynamic 0 DTE Gamma Cascade & Runaway Supercriticality Engine
=============================================================================
Models the recursive Spot → Gamma → Dealer Rebalancing → Spot feedback loop.

Key Innovations:
1. Continuous Spot-Shift Grid Simulation:
   Evaluates Greeks, dealer delta (DEX), and gamma (GEX) across S in [S0 - 250, S0 + 250]
   at 10-point increments to simulate the forward trajectory of dealer hedging.
2. Dealer Hedging Gradient & Acceleration:
   - Hedging Rate: d(DEX)/dS (contracts or ₹ exposure per point of spot move).
   - Hedging Acceleration: d²(DEX)/dS² (rate of expansion of dealer hedging).
3. Supercriticality / Runaway Cascade Index:
   - Evaluates induced drift rate d(S_induced)/dS against market depth (Kyle's Lambda).
   - Flagged as SUPERCRITICAL when dealer rehedging outpaces liquidity depth (self-fulfilling trend).
4. Domino Strike Chain-Reaction Roadmap:
   - Identifies sequential strike ignitions (Strike 1 → Strike 2 → Strike 3)
   - Locates the Terminal Fortress exhaustion wall where cascade terminates.
5. Asymmetric 0 DTE Option Rocket Selector:
   - Evaluates Gamma Leverage Ratio (Γ · S / LTP) for cheap strikes (₹10–₹35) positioned
     directly in the cascade pathway, providing entry, target, and invalidation stops.
=============================================================================
"""

import math
import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, Any, List, Optional, Tuple, cast

try:
    import config as _cfg
    _DEFAULT_LOT_SIZE = int(_cfg.get("nifty_lot_size", 65))
    _DEFAULT_R = float(_cfg.get("risk_free_rate", 0.051274))
    _DEFAULT_Q = float(_cfg.get("dividend_yield", 0.0122))
except Exception:
    _DEFAULT_LOT_SIZE = 65
    _DEFAULT_R = 0.051274
    _DEFAULT_Q = 0.0122


def _calc_d1_d2(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, q: float, iv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T_safe = np.maximum(T, 1e-5)
    iv_safe = np.maximum(iv, 1e-4)
    K_safe = np.maximum(K, 1e-4)
    S_safe = np.maximum(S, 1e-4)
    sqrt_T = np.sqrt(T_safe)
    d1 = (np.log(S_safe / K_safe) + (r - q + 0.5 * iv_safe ** 2) * T_safe) / (iv_safe * sqrt_T)
    d2 = d1 - iv_safe * sqrt_T
    return d1, d2


def _vectorized_greeks(S: float, K: np.ndarray, T: np.ndarray, r: float, q: float, iv: np.ndarray, types: np.ndarray) -> Dict[str, np.ndarray]:
    """Calculates vectorized Delta, Gamma, Speed (dGamma/dS), Vanna, and Charm."""
    d1, d2 = _calc_d1_d2(np.array([S]), K, T, r, q, iv)
    eq_T = np.exp(-q * np.maximum(T, 1e-5))
    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    sqrt_T = np.sqrt(np.maximum(T, 1e-5))
    iv_safe = np.maximum(iv, 1e-4)

    # Delta
    call_delta = eq_T * cdf_d1
    put_delta = eq_T * (cdf_d1 - 1.0)
    delta = np.where(types == 'CE', call_delta, put_delta)

    # Gamma (identical for Call and Put)
    gamma = eq_T * pdf_d1 / (max(S, 1e-4) * iv_safe * sqrt_T)

    # Speed = dGamma / dS
    speed = - (gamma / max(S, 1e-4)) * (1.0 + d1 / (iv_safe * sqrt_T))

    # Vanna = dDelta / dIV = - e^(-qT) * pdf(d1) * d2 / IV
    vanna = - eq_T * pdf_d1 * d2 / iv_safe

    # Charm = - dDelta / dt
    charm = q * eq_T * cdf_d1 - eq_T * pdf_d1 * ((r - q) / (iv_safe * sqrt_T) - d2 / (2.0 * np.maximum(T, 1e-5)))
    charm = np.where(types == 'CE', charm, charm - q * eq_T)

    return {
        'delta': delta,
        'gamma': gamma,
        'speed': speed,
        'vanna': vanna,
        'charm': charm
    }


class DynamicGammaCascadeEngine:
    """
    Simulates dynamic spot moves and recursive dealer gamma cascades on 0 DTE / near-term expiries.
    """

    def __init__(self, lot_size: int = _DEFAULT_LOT_SIZE, risk_free_rate: float = _DEFAULT_R,
                 dividend_yield: float = _DEFAULT_Q):
        self.lot_size = lot_size
        self.r = risk_free_rate
        self.q = dividend_yield
        self.default_iv = 0.145

    def _prepare_chain(self, chain_df: pd.DataFrame, spot: float, dte: float) -> pd.DataFrame:
        if chain_df is None or chain_df.empty:
            return pd.DataFrame()
        df = chain_df.copy()
        df['type'] = df['type'].astype(str).str.upper()
        if 'strike' not in df.columns and 'strike_price' in df.columns:
            df['strike'] = cast(pd.Series, pd.to_numeric(df['strike_price'], errors='coerce')).fillna(0.0).astype(float)
        else:
            df['strike'] = cast(pd.Series, pd.to_numeric(df['strike'], errors='coerce')).fillna(0.0).astype(float)

        if 'oi' not in df.columns:
            df['oi'] = 0.0
        else:
            df['oi'] = cast(pd.Series, pd.to_numeric(df['oi'], errors='coerce')).fillna(0.0).astype(float)

        if 'iv' not in df.columns:
            df['iv'] = self.default_iv
        else:
            df['iv'] = cast(pd.Series, pd.to_numeric(df['iv'], errors='coerce')).fillna(self.default_iv).astype(float)
            df['iv'] = np.where(df['iv'] > 2.0, df['iv'] / 100.0, df['iv'])
            df['iv'] = np.where(df['iv'] <= 0.001, self.default_iv, df['iv'])

        if 'price' not in df.columns:
            df['price'] = df['ltp'] if 'ltp' in df.columns else 0.0
        df['price'] = cast(pd.Series, pd.to_numeric(df['price'], errors='coerce')).fillna(0.0).astype(float)

        if spot > 0:
            intrinsic = np.where(df['type'] == 'CE', np.maximum(0.0, spot - df['strike']), np.maximum(0.0, df['strike'] - spot))
            df['price'] = np.where(df['price'] <= 0.0, np.maximum(1.0, intrinsic), df['price'])

        df['dte'] = float(max(dte, 0.001))
        df['T'] = np.maximum(df['dte'] / 365.0, 1e-5)

        # Populate Delta and Gamma if not present
        if 'delta' not in df.columns or 'gamma' not in df.columns:
            K_arr = np.asarray(df['strike'].values, dtype=float)
            iv_arr = np.asarray(df['iv'].values, dtype=float)
            T_arr = np.asarray(df['T'].values, dtype=float)
            types_arr = np.asarray(df['type'].values, dtype=str)
            gk = _vectorized_greeks(spot, K_arr, T_arr, self.r, self.q, iv_arr, types_arr)
            df['delta'] = gk['delta']
            df['gamma'] = gk['gamma']

        return df

    def simulate_grid(self, chain_df: pd.DataFrame, spot: float, dte: float = 0.5,
                      grid_range: float = 250.0, step: float = 10.0,
                      kyle_lambda: float = 0.0018) -> Dict[str, Any]:
        """
        Runs continuous forward simulation across S in [spot - grid_range, spot + grid_range].
        Computes dynamic dealer hedging demand, hedging velocity/acceleration,
        and supercritical runaway threshold.
        """
        if chain_df is None or chain_df.empty or spot <= 0:
            return {"ok": False, "error": "Insufficient chain or spot data"}

        df = self._prepare_chain(chain_df, spot, dte)
        if df.empty:
            return {"ok": False, "error": "Empty normalized chain"}

        strikes = np.asarray(df['strike'].values, dtype=float)
        types = np.asarray(df['type'].values, dtype=str)
        ivs = np.asarray(df['iv'].values, dtype=float)
        ois = np.asarray(df['oi'].values, dtype=float)
        T_arr = np.asarray(df['T'].values, dtype=float)

        # Dealer Sign: Calls = +1 (dealers assumed long calls), Puts = -1 (dealers assumed short puts)
        dealer_sign = np.where(types == 'CE', 1.0, -1.0)

        # Baseline at current spot S0
        greeks_s0 = _vectorized_greeks(spot, strikes, T_arr, self.r, self.q, ivs, types)
        dex_s0 = float(np.sum(dealer_sign * greeks_s0['delta'] * ois * self.lot_size))
        gex_s0 = float(np.sum(dealer_sign * greeks_s0['gamma'] * ois * self.lot_size * (spot ** 2) * 0.01))

        # Generate Spot Grid
        shifts = np.arange(-grid_range, grid_range + step, step)
        spot_grid = spot + shifts

        grid_dex: List[float] = []
        grid_gex: List[float] = []
        grid_dealer_hedge_lots: List[float] = []
        grid_speed: List[float] = []

        for S_sim in spot_grid:
            gk = _vectorized_greeks(float(S_sim), strikes, T_arr, self.r, self.q, ivs, types)
            cur_dex = float(np.sum(dealer_sign * gk['delta'] * ois * self.lot_size))
            cur_gex = float(np.sum(dealer_sign * gk['gamma'] * ois * self.lot_size * (S_sim ** 2) * 0.01))
            cur_speed = float(np.sum(dealer_sign * gk['speed'] * ois * self.lot_size * S_sim))

            # Mandatory dealer delta-hedge requirement relative to S0:
            hedge_lots = - (cur_dex - dex_s0) / self.lot_size

            grid_dex.append(cur_dex)
            grid_gex.append(cur_gex)
            grid_dealer_hedge_lots.append(hedge_lots)
            grid_speed.append(cur_speed)

        grid_dex_arr = np.array(grid_dex)
        grid_gex_arr = np.array(grid_gex)
        grid_hedge_arr = np.array(grid_dealer_hedge_lots)

        # Numerical Derivatives of Dealer Hedging Demand w.r.t Spot (d(Hedge)/dS)
        d_hedge_ds = np.gradient(grid_hedge_arr, step)
        d2_hedge_ds2 = np.gradient(d_hedge_ds, step)

        center_idx = int(np.argmin(np.abs(spot_grid - spot)))

        current_hedging_gradient = float(d_hedge_ds[center_idx])
        current_hedging_accel = float(d2_hedge_ds2[center_idx])

        # Kyle's Lambda Induced Drift Rate:
        induced_drift_rate_up = float(kyle_lambda * max(0.0, float(d_hedge_ds[min(center_idx + 2, len(d_hedge_ds) - 1)])))
        induced_drift_rate_down = float(kyle_lambda * max(0.0, float(-d_hedge_ds[max(center_idx - 2, 0)])))
        max_induced_drift = max(induced_drift_rate_up, induced_drift_rate_down)

        # Supercriticality & Cascade State
        if max_induced_drift >= 1.0:
            cascade_state = "SUPERCRITICAL_EXPLOSION"
            criticality_score = 95
        elif max_induced_drift >= 0.65:
            cascade_state = "CASCADE_IMMINENT"
            criticality_score = 75
        elif max_induced_drift >= 0.35:
            cascade_state = "ACCELERATING_RUNWAY"
            criticality_score = 50
        else:
            cascade_state = "SUB_CRITICAL_RANGE"
            criticality_score = 25

        # Direction of greatest runaway potential
        if induced_drift_rate_up > induced_drift_rate_down * 1.2:
            favored_direction = "BULLISH_CASCADE"
        elif induced_drift_rate_down > induced_drift_rate_up * 1.2:
            favored_direction = "BEARISH_CASCADE"
        else:
            favored_direction = "NEUTRAL_EXPANSION"

        # Tipping Points (the spot levels where induced drift crosses critical thresholds)
        tipping_point_up = None
        tipping_point_down = None
        for i in range(center_idx, len(spot_grid)):
            if kyle_lambda * d_hedge_ds[i] >= 0.75:
                tipping_point_up = round(float(spot_grid[i]), 1)
                break
        for i in range(center_idx, -1, -1):
            if kyle_lambda * (-d_hedge_ds[i]) >= 0.75:
                tipping_point_down = round(float(spot_grid[i]), 1)
                break

        # Zero-Gamma Flipping levels on the grid
        sign_changes = np.where(np.diff(np.sign(grid_gex_arr)) != 0)[0]
        flip_levels = [round(float(spot_grid[idx]), 1) for idx in sign_changes]

        grid_summary = []
        for i in range(0, len(spot_grid), 2):  # Every 20 points for UI consumption
            grid_summary.append({
                "spot": round(float(spot_grid[i]), 1),
                "shift": round(float(shifts[i]), 1),
                "dealer_hedge_lots": round(float(grid_hedge_arr[i]), 0),
                "gex_cr": round(float(grid_gex_arr[i] / 1e7), 2),
                "hedging_rate": round(float(d_hedge_ds[i]), 1),
            })

        return {
            "ok": True,
            "spot": round(float(spot), 1),
            "dex_s0_cr": round(float(dex_s0 * self.lot_size * spot / 1e7), 2),
            "gex_s0_cr": round(float(gex_s0 / 1e7), 2),
            "cascade_state": cascade_state,
            "criticality_score": criticality_score,
            "favored_direction": favored_direction,
            "induced_drift_rate_up": round(induced_drift_rate_up, 3),
            "induced_drift_rate_down": round(induced_drift_rate_down, 3),
            "max_induced_drift": round(max_induced_drift, 3),
            "current_hedging_gradient": round(current_hedging_gradient, 2),
            "current_hedging_accel": round(current_hedging_accel, 4),
            "tipping_point_up": tipping_point_up or round(spot + 40, 1),
            "tipping_point_down": tipping_point_down or round(spot - 40, 1),
            "flip_levels": flip_levels,
            "grid": grid_summary
        }

    def detect_domino_pathway(self, chain_df: pd.DataFrame, spot: float, direction: str,
                              dte: float = 0.5) -> Dict[str, Any]:
        """
        Maps the sequential strike chain-reaction roadmap on 0 DTE.
        Strike 1 → Strike 2 → Strike 3, identifying unhedged gamma fuel and exhaustion walls.
        """
        df = self._prepare_chain(chain_df, spot, dte)
        if df.empty or spot <= 0:
            return {"dominoes": [], "exhaustion_strike": None, "total_runway_pts": 0}

        is_bull = "BULL" in direction.upper() or "UP" in direction.upper()
        target_type = "CE" if is_bull else "PE"

        sub_df = df[df['type'] == target_type].copy()
        if not isinstance(sub_df, pd.DataFrame) or sub_df.empty:
            return {"dominoes": [], "exhaustion_strike": None, "total_runway_pts": 0}

        # Filter strikes in cascade direction up to 250 points out
        if is_bull:
            mask = (sub_df['strike'] >= spot - 25) & (sub_df['strike'] <= spot + 250)
            filtered = sub_df.loc[mask]
            sub_df = filtered.sort_values(by='strike', ascending=True) if isinstance(filtered, pd.DataFrame) else pd.DataFrame()
        else:
            mask = (sub_df['strike'] <= spot + 25) & (sub_df['strike'] >= spot - 250)
            filtered = sub_df.loc[mask]
            sub_df = filtered.sort_values(by='strike', ascending=False) if isinstance(filtered, pd.DataFrame) else pd.DataFrame()

        if not isinstance(sub_df, pd.DataFrame) or sub_df.empty:
            return {"dominoes": [], "exhaustion_strike": None, "total_runway_pts": 0}

        # Find major resistance/fortress OI strike as terminal exhaustion
        try:
            max_idx = sub_df['oi'].idxmax()
            exhaustion_strike = float(cast(Any, sub_df.loc[max_idx, 'strike']))
        except Exception:
            exhaustion_strike = None

        dominoes = []
        cumulative_fuel_lots = 0.0

        for idx, (_, row) in enumerate(sub_df.head(5).iterrows()):
            k = float(cast(Any, row['strike']))
            oi = float(cast(Any, row['oi']))
            price = float(cast(Any, row['price']))
            iv = float(cast(Any, row['iv']))

            dist = abs(k - spot)
            fuel_lots = round(oi * (0.45 if dist < 30 else 0.30), 0)
            cumulative_fuel_lots += fuel_lots

            status = "IGNITED" if (is_bull and spot >= k) or (not is_bull and spot <= k) else ("NEXT_TRIGGER" if len(dominoes) == 0 else "QUEUED")

            dominoes.append({
                "sequence": idx + 1,
                "strike": k,
                "type": target_type,
                "ltp": round(price, 1),
                "oi": int(oi),
                "dist_pts": round(dist, 1),
                "fuel_lots": int(fuel_lots),
                "cumulative_fuel_lots": int(cumulative_fuel_lots),
                "status": status,
                "is_exhaustion_wall": (k == exhaustion_strike)
            })

        total_runway = abs(dominoes[-1]['strike'] - spot) if dominoes else 0.0

        return {
            "dominoes": dominoes,
            "exhaustion_strike": exhaustion_strike,
            "total_runway_pts": round(float(total_runway), 1),
            "total_cascade_fuel_lots": int(cumulative_fuel_lots)
        }

    def select_asymmetric_rocket(self, chain_df: pd.DataFrame, spot: float, direction: str,
                                 dte: float = 0.5, domino_data: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        Screens for extreme 0 DTE Asymmetric Option Rockets (₹10–₹35) positioned
        in the direct line of the gamma cascade, with convex 3x–8x upside.
        """
        df = self._prepare_chain(chain_df, spot, dte)
        if df.empty or spot <= 0:
            return None

        is_bull = "BULL" in direction.upper() or "UP" in direction.upper()
        target_type = "CE" if is_bull else "PE"

        sub_df = df[df['type'] == target_type].copy()
        if not isinstance(sub_df, pd.DataFrame) or sub_df.empty:
            return None

        # Sweet spot: price between ₹8 and ₹45, positioned OTM but within 120 points of spot
        if is_bull:
            mask = (sub_df['strike'] > spot) & (sub_df['strike'] <= spot + 150) & (sub_df['price'] >= 7.0) & (sub_df['price'] <= 50.0)
            cand = sub_df.loc[mask].copy() if isinstance(sub_df.loc[mask], pd.DataFrame) else pd.DataFrame()
        else:
            mask = (sub_df['strike'] < spot) & (sub_df['strike'] >= spot - 150) & (sub_df['price'] >= 7.0) & (sub_df['price'] <= 50.0)
            cand = sub_df.loc[mask].copy() if isinstance(sub_df.loc[mask], pd.DataFrame) else pd.DataFrame()

        if cand.empty:
            if is_bull:
                mask = (sub_df['strike'] > spot) & (sub_df['strike'] <= spot + 120)
                cand = sub_df.loc[mask].copy() if isinstance(sub_df.loc[mask], pd.DataFrame) else pd.DataFrame()
            else:
                mask = (sub_df['strike'] < spot) & (sub_df['strike'] >= spot - 120)
                cand = sub_df.loc[mask].copy() if isinstance(sub_df.loc[mask], pd.DataFrame) else pd.DataFrame()

        if not isinstance(cand, pd.DataFrame) or cand.empty:
            return None

        # Compute Gamma-to-LTP Leverage Efficiency: Gamma * Spot / LTP
        cand['gamma_leverage'] = (cand['gamma'].astype(float) * spot) / np.maximum(cand['price'].astype(float), 1.0)
        try:
            best_idx = cand['gamma_leverage'].idxmax()
            best_row = cand.loc[best_idx]
        except Exception:
            return None

        opt_strike = float(cast(Any, best_row['strike']))
        opt_price = float(cast(Any, best_row['price']))
        opt_iv = float(cast(Any, best_row['iv']))
        gamma_lev = float(cast(Any, best_row['gamma_leverage']))

        # Trade plan numbers
        buy_zone_low = round(max(1.0, opt_price * 0.92), 1)
        buy_zone_high = round(opt_price * 1.05, 1)

        # Target: expected premium when spot reaches the strike + next domino
        target_spot = opt_strike + (30.0 if is_bull else -30.0)
        target_intrinsic = max(0.0, target_spot - opt_strike if is_bull else opt_strike - target_spot)
        target_premium = round(max(opt_price * 2.5, target_intrinsic + opt_price * 0.5), 1)
        extended_target = round(opt_price * 4.0, 1)

        # Invalidation Stop: If spot reverses by 25 points or option drops 40%
        stop_premium = round(max(0.5, opt_price * 0.55), 1)
        risk_pts = round(opt_price - stop_premium, 1)
        reward_pts = round(target_premium - opt_price, 1)
        rr_ratio = round(reward_pts / max(0.1, risk_pts), 1)

        return {
            "strike": opt_strike,
            "type": target_type,
            "symbol_tag": f"{int(opt_strike)} {target_type}",
            "ltp": round(opt_price, 1),
            "iv_pct": round(opt_iv * 100.0, 1),
            "gamma_leverage_score": round(gamma_lev, 2),
            "buy_zone": f"₹{buy_zone_low} - ₹{buy_zone_high}",
            "target_1": f"₹{target_premium} (2.5x)",
            "target_2": f"₹{extended_target} (4.0x)",
            "stop_loss": f"₹{stop_premium} (-45%)",
            "risk_reward": f"1:{rr_ratio}",
            "rationale": f"Positioned at {int(opt_strike)} directly in the cascade corridor with gamma leverage {gamma_lev:.1f}x."
        }

    def evaluate_cascade(self, chain_df: pd.DataFrame, spot: float, dte: float = 0.5,
                         kyle_lambda: float = 0.0018) -> Dict[str, Any]:
        """
        Master evaluation pipeline: Grid simulation + Domino roadmap + Rocket selector.
        """
        grid_res = self.simulate_grid(chain_df, spot, dte=dte, kyle_lambda=kyle_lambda)
        if not grid_res.get("ok"):
            return {
                "ok": False,
                "status": "INSUFFICIENT_DATA",
                "action_summary": "Waiting for active option chain to simulate cascade grid."
            }

        favored_dir = grid_res.get("favored_direction", "NEUTRAL_EXPANSION")
        domino_res = self.detect_domino_pathway(chain_df, spot, favored_dir, dte=dte)
        rocket_res = self.select_asymmetric_rocket(chain_df, spot, favored_dir, dte=dte, domino_data=domino_res)

        state = grid_res.get("cascade_state", "SUB_CRITICAL_RANGE")
        crit_score = grid_res.get("criticality_score", 0)

        if state == "SUPERCRITICAL_EXPLOSION":
            action_summary = f"RUNAWAY CASCADE ACTIVE: Dealer rehedging outpaces liquidity depth ({grid_res.get('max_induced_drift'):.2f}x drift). Ride domino pathway to {domino_res.get('exhaustion_strike')}."
            badge_color = "#ef4444" if "BEAR" in favored_dir else "#10b981"
            trade_ready = True
        elif state == "CASCADE_IMMINENT":
            action_summary = f"CASCADE IMMINENT: Spot approaching tipping point ({grid_res.get('tipping_point_up' if 'BULL' in favored_dir else 'tipping_point_down')}). Prepare for domino breakout."
            badge_color = "#f59e0b"
            trade_ready = True
        elif state == "ACCELERATING_RUNWAY":
            action_summary = "ACCELERATING RUNWAY: Spot entering negative gamma vacuum. Squeeze momentum expanding."
            badge_color = "#3b82f6"
            trade_ready = False
        else:
            action_summary = "SUB-CRITICAL RANGE: Dealer hedging absorbing spot moves. High probability of pinning/mean-reversion."
            badge_color = "#6b7280"
            trade_ready = False

        return {
            "ok": True,
            "status": state,
            "badge_color": badge_color,
            "criticality_score": crit_score,
            "favored_direction": favored_dir,
            "action_summary": action_summary,
            "trade_ready": trade_ready,
            "spot": grid_res.get("spot"),
            "tipping_point_up": grid_res.get("tipping_point_up"),
            "tipping_point_down": grid_res.get("tipping_point_down"),
            "induced_drift_up": grid_res.get("induced_drift_rate_up"),
            "induced_drift_down": grid_res.get("induced_drift_rate_down"),
            "max_induced_drift": grid_res.get("max_induced_drift"),
            "hedging_gradient": grid_res.get("current_hedging_gradient"),
            "hedging_accel": grid_res.get("current_hedging_accel"),
            "dex_s0_cr": grid_res.get("dex_s0_cr"),
            "gex_s0_cr": grid_res.get("gex_s0_cr"),
            "domino_pathway": domino_res.get("dominoes", []),
            "exhaustion_strike": domino_res.get("exhaustion_strike"),
            "total_runway_pts": domino_res.get("total_runway_pts", 0),
            "total_cascade_fuel_lots": domino_res.get("total_cascade_fuel_lots", 0),
            "option_rocket": rocket_res,
            "grid_slice": grid_res.get("grid", [])
        }
