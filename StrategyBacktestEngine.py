"""
StrategyBacktestEngine.py
=========================
Modular, high-performance backtesting engine for options strategies.
Supports Option Buyer Radar (ATM & OTM), Gamma Ignition, and Option Seller strategies
across 1+ year of indexed historical NSE Bhavcopy data.
Outputs comprehensive institutional metrics and a granular trade-by-trade log.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from abc import ABC, abstractmethod

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HistoricalDataManager import HistoricalDataManager
from calculations.GexRebalanceEngine import GexRebalanceEngine
from calculations.GexEngine import GexEngine

try:
    import config as _cfg
    NIFTY_LOT_SIZE = int(_cfg.get("nifty_lot_size", 65))
except Exception:
    NIFTY_LOT_SIZE = 65


# ─────────────────────────────────────────────────────────────────────────────
# TRADE DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

class TradeLeg:
    def __init__(self, strike: float, opt_type: str, action: str,
                 entry_price: float, target_1: float, stop_loss: float,
                 target_2: Optional[float] = None):
        self.strike = float(strike)
        self.opt_type = opt_type.upper()
        self.action = action.upper()  # 'BUY' or 'SELL'
        self.entry_price = float(entry_price)
        self.target_1 = float(target_1)
        self.stop_loss = float(stop_loss)
        self.target_2 = float(target_2) if target_2 is not None else float(target_1 * 1.5)


class TradeSignal:
    def __init__(self, strategy_name: str, signal_date: str, expiry_date: str,
                 direction: str, legs: List[TradeLeg], max_hold_days: int = 3,
                 confluence_score: float = 60.0):
        self.strategy_name = strategy_name
        self.signal_date = signal_date
        self.expiry_date = expiry_date
        self.direction = direction
        self.legs = legs
        self.max_hold_days = max_hold_days
        self.confluence_score = confluence_score


class TradeResult:
    def __init__(self, trade_id: int, signal: TradeSignal, entry_date: str,
                 entry_price: float, exit_date: str, exit_price: float,
                 exit_reason: str, lot_size: int = NIFTY_LOT_SIZE, lots: int = 1,
                 capital_before: float = 0.0, capital_deployed: float = 0.0,
                 capital_after: float = 0.0):
        self.trade_id = trade_id
        self.strategy_name = signal.strategy_name
        self.signal_date = signal.signal_date
        self.entry_date = entry_date
        self.expiry_date = signal.expiry_date
        self.direction = signal.direction
        self.legs = signal.legs
        
        # Primary leg summary
        p_leg = signal.legs[0] if signal.legs else None
        self.strike = p_leg.strike if p_leg else 0.0
        self.opt_type = p_leg.opt_type if p_leg else 'CE'
        self.action = p_leg.action if p_leg else 'BUY'

        self.entry_price = round(entry_price, 2)
        self.exit_date = exit_date
        self.exit_price = round(exit_price, 2)
        self.exit_reason = exit_reason  # 'TARGET_1', 'TARGET_2', 'STOP_LOSS', 'EXPIRY', 'MAX_HOLD'
        self.lot_size = lot_size
        self.lots = lots
        self.capital_before = round(capital_before, 2)
        self.capital_deployed = round(capital_deployed, 2)
        self.capital_after = round(capital_after, 2)

        # Multipliers
        mult = 1 if self.action == 'BUY' else -1
        self.points = round(mult * (self.exit_price - self.entry_price), 2)
        self.lot_pnl = round(self.points * lot_size * lots, 2)
        
        base = max(0.5, self.entry_price)
        self.roi_pct = round((self.points / base) * 100.0, 1)

        try:
            d_in = datetime.strptime(self.entry_date, "%Y-%m-%d")
            d_out = datetime.strptime(self.exit_date, "%Y-%m-%d")
            self.duration_days = max(1, (d_out - d_in).days)
        except Exception:
            self.duration_days = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            'trade_id': self.trade_id,
            'strategy': self.strategy_name,
            'signal_date': self.signal_date,
            'entry_date': self.entry_date,
            'expiry_date': self.expiry_date,
            'strike': self.strike,
            'opt_type': self.opt_type,
            'contract': f"{int(self.strike)} {self.opt_type}",
            'action': self.action,
            'entry_price': self.entry_price,
            'exit_date': self.exit_date,
            'exit_price': self.exit_price,
            'exit_reason': self.exit_reason,
            'points': self.points,
            'lots': self.lots,
            'capital_before': self.capital_before,
            'capital_deployed': self.capital_deployed,
            'capital_after': self.capital_after,
            'lot_pnl': self.lot_pnl,
            'roi_pct': self.roi_pct,
            'duration_days': self.duration_days
        }


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY PLUGINS
# ─────────────────────────────────────────────────────────────────────────────

class BaseStrategy(ABC):
    name: str = "BaseStrategy"
    strategy_type: str = "BUYER"  # 'BUYER' or 'SELLER'

    @abstractmethod
    def generate_signal(self, date: str, spot: float, chain_df: pd.DataFrame,
                        hdm: HistoricalDataManager) -> Optional[TradeSignal]:
        pass


class OptionBuyerRadarStrategy(BaseStrategy):
    """
    Backtests the Option Buyer Radar (GexRebalanceEngine) breakout trades.
    Can trade either 'ATM' (Primary balanced delta) or 'OTM' (Momentum rocket).
    """

    def __init__(self, mode: str = "ATM", min_confluence: float = 50.0,
                 stop_loss_pct: float = 0.40, target_pct: float = 0.80,
                 target_2_pct: Optional[float] = None,
                 trailing_sl_mode: str = "FIXED",
                 target_mode: str = "BOTH",
                 book_pct_t1: float = 0.50,
                 lock_profit_pct: float = 0.15,
                 use_gatekeeper: bool = True, align_macro_trend: bool = False):
        self.mode = mode.upper()  # 'ATM' or 'OTM'
        self.align_macro_trend = align_macro_trend
        suffix = "_TREND" if align_macro_trend else ""
        self.name = f"RADAR_{self.mode}{suffix}"
        self.strategy_type = "BUYER"
        self.min_confluence = min_confluence
        self.stop_loss_pct = stop_loss_pct
        self.target_pct = target_pct
        self.target_2_pct = target_2_pct if target_2_pct is not None else (target_pct * 1.5)
        self.trailing_sl_mode = trailing_sl_mode.upper()
        self.target_mode = (target_mode or "BOTH").upper()
        self.book_pct_t1 = max(0.01, min(1.0, float(book_pct_t1 if book_pct_t1 is not None else 0.50)))
        self.lock_profit_pct = float(lock_profit_pct if lock_profit_pct is not None else 0.15)
        self.use_gatekeeper = use_gatekeeper
        self.engine = GexRebalanceEngine()

    def generate_signal(self, date: str, spot: float, chain_df: pd.DataFrame,
                        hdm: HistoricalDataManager) -> Optional[TradeSignal]:
        if chain_df.empty or spot <= 0:
            return None

        # Evaluate GEX Rebalance Radar
        radar = self.engine.evaluate(spot=spot, chain_df=chain_df)
        status = radar.get('status', '')
        direction = radar.get('direction', '')
        confluence = float(radar.get('confluence_score', 0.0) or 0.0)

        # Only trade on actionable breakout/momentum setups
        if status in ('INVALIDATED',):
            return None
        if direction not in ('BULLISH_CE', 'BEARISH_PE'):
            return None
        if confluence < self.min_confluence:
            return None
        if self.min_confluence > 50.0 and status not in ('IGNITED', 'ARMED', 'COILING'):
            return None

        # Macro Trend Alignment: Filter out counter-trend trades
        if self.align_macro_trend:
            spot_series = hdm.get_spot_series()
            prior_dates = sorted([d for d in spot_series.keys() if d <= date])
            if len(prior_dates) >= 15:
                closes = [spot_series[d]['close'] for d in prior_dates[-30:]]
                ema20 = float(pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-1])
                if direction == 'BULLISH_CE' and spot < (ema20 * 0.998):
                    return None
                if direction == 'BEARISH_PE' and spot > (ema20 * 1.002):
                    return None

        # Microstructure Gatekeeper: checks local gamma, wall breakouts, and momentum
        if self.use_gatekeeper:
            from GEXEngine import GEXEngine
            from ShiftEvaluator import evaluate_execution_gate
            gex_summary = GEXEngine.compute_gex(chain_df, spot, T=3.0 / 365.0)
            gex_summary['breakout_momentum'] = (status in ('IGNITED', 'ARMED', 'COILING'))
            gate_res = evaluate_execution_gate(spot, gex_summary)
            if not gate_res.allow_trade:
                return None

        opt_info = radar.get('primary_option') if self.mode == 'ATM' else radar.get('otm_gamma_rocket')
        if not opt_info or not opt_info.get('strike'):
            return None

        strike = float(opt_info['strike'])
        opt_type = str(opt_info.get('type', 'CE')).upper()
        entry_est = float(opt_info.get('current_price') or opt_info.get('ltp') or 0.0)

        if entry_est <= 1.0:
            return None

        # Set targets & stop loss
        t1 = entry_est * (1.0 + self.target_pct)
        sl = max(0.5, entry_est * (1.0 - self.stop_loss_pct))
        t2 = entry_est * (1.0 + self.target_2_pct)

        nearest_exp = hdm.get_nearest_expiry(date)
        if not nearest_exp:
            return None

        leg = TradeLeg(strike=strike, opt_type=opt_type, action="BUY",
                       entry_price=entry_est, target_1=t1, stop_loss=sl, target_2=t2)

        return TradeSignal(
            strategy_name=self.name,
            signal_date=date,
            expiry_date=nearest_exp,
            direction=direction,
            legs=[leg],
            max_hold_days=3,
            confluence_score=confluence
        )


class OTMConvexityRocketStrategy(BaseStrategy):
    """
    OTM Convexity Rocket Strategy:
    Scans for cheap, highly convex OTM contracts (₹15 to ₹48 sweet spot)
    when Dealer GEX indicates short gamma or when price breaches major walls.
    Aims for asymmetric payouts:
    - Stop Loss: -30%
    - Target 1: +50% (Lock in 50% profit, trail SL to Breakeven)
    - Target 2: +130% (Convexity Rocket Runner)
    """
    def __init__(self, stop_loss_pct: float = 0.30, target_pct: float = 0.50,
                 target_2_pct: float = 1.30, min_confluence: float = 50.0,
                 trailing_sl_mode: str = "BREAKEVEN",
                 target_mode: str = "BOTH",
                 book_pct_t1: float = 0.50,
                 lock_profit_pct: float = 0.15,
                 use_gatekeeper: bool = True, align_macro_trend: bool = True):
        self.name = "ROCKET_OTM"
        self.strategy_type = "BUYER"
        self.stop_loss_pct = stop_loss_pct
        self.target_pct = target_pct
        self.target_2_pct = target_2_pct
        self.min_confluence = min_confluence
        self.trailing_sl_mode = trailing_sl_mode.upper()
        self.target_mode = (target_mode or "BOTH").upper()
        self.book_pct_t1 = max(0.01, min(1.0, float(book_pct_t1 if book_pct_t1 is not None else 0.50)))
        self.lock_profit_pct = float(lock_profit_pct if lock_profit_pct is not None else 0.15)
        self.use_gatekeeper = use_gatekeeper
        self.align_macro_trend = align_macro_trend
        self.engine = GexRebalanceEngine()

    def generate_signal(self, date: str, spot: float, chain_df: pd.DataFrame,
                        hdm: HistoricalDataManager) -> Optional[TradeSignal]:
        if chain_df.empty or spot <= 0:
            return None

        radar = self.engine.evaluate(spot=spot, chain_df=chain_df)
        status = radar.get('status', '')
        direction = radar.get('direction', '')
        confluence = float(radar.get('confluence_score', 0.0) or 0.0)

        if status in ('INVALIDATED',):
            return None
        if direction not in ('BULLISH_CE', 'BEARISH_PE'):
            return None
        if confluence < self.min_confluence:
            return None
        if self.min_confluence > 50.0 and status not in ('IGNITED', 'ARMED', 'COILING'):
            return None

        # Macro Trend Alignment
        if self.align_macro_trend:
            spot_series = hdm.get_spot_series()
            prior_dates = sorted([d for d in spot_series.keys() if d <= date])
            if len(prior_dates) >= 15:
                closes = [spot_series[d]['close'] for d in prior_dates[-30:]]
                ema20 = float(pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-1])
                if direction == 'BULLISH_CE' and spot < (ema20 * 0.998):
                    return None
                if direction == 'BEARISH_PE' and spot > (ema20 * 1.002):
                    return None

        # Microstructure Gatekeeper
        if self.use_gatekeeper:
            from GEXEngine import GEXEngine
            from ShiftEvaluator import evaluate_execution_gate
            gex_summary = GEXEngine.compute_gex(chain_df, spot, T=3.0 / 365.0)
            gex_summary['breakout_momentum'] = (status in ('IGNITED', 'ARMED', 'COILING'))
            gate_res = evaluate_execution_gate(spot, gex_summary)
            if not gate_res.allow_trade:
                return None

        opt_type = 'CE' if direction == 'BULLISH_CE' else 'PE'
        sub = chain_df[chain_df['type'] == opt_type].copy()
        if sub.empty:
            return None

        # Scan candidate OTM strikes in the ₹15 to ₹48 convexity sweet spot
        if opt_type == 'CE':
            otm_sub = sub[(sub['strike'] > spot) & (sub['close'] >= 10.0) & (sub['close'] <= 48.0)]
        else:
            otm_sub = sub[(sub['strike'] < spot) & (sub['close'] >= 10.0) & (sub['close'] <= 48.0)]

        if not otm_sub.empty:
            otm_sub = otm_sub.copy()
            otm_sub['diff'] = (otm_sub['close'] - 30.0).abs()
            chosen_row = otm_sub.loc[otm_sub['diff'].idxmin()]
        else:
            opt_info = radar.get('otm_gamma_rocket') or radar.get('primary_option')
            if not opt_info or not opt_info.get('strike'):
                return None
            target_stk = float(opt_info['strike'])
            matched = sub[sub['strike'] == target_stk]
            chosen_row = matched.iloc[0] if not matched.empty else sub.iloc[0]

        strike = float(chosen_row['strike'])
        entry_est = float(chosen_row['close'])
        if entry_est <= 1.0:
            return None

        t1 = entry_est * (1.0 + self.target_pct)
        sl = max(0.5, entry_est * (1.0 - self.stop_loss_pct))
        t2 = entry_est * (1.0 + self.target_2_pct)

        nearest_exp = hdm.get_nearest_expiry(date)
        if not nearest_exp:
            return None

        leg = TradeLeg(strike=strike, opt_type=opt_type, action="BUY",
                       entry_price=entry_est, target_1=t1, stop_loss=sl, target_2=t2)

        return TradeSignal(
            strategy_name=self.name,
            signal_date=date,
            expiry_date=nearest_exp,
            direction=direction,
            legs=[leg],
            max_hold_days=2,
            confluence_score=confluence
        )


class ConvexityProfitMaximizerStrategy(OTMConvexityRocketStrategy):
    """
    High-Convexity Profit Maximizer Strategy:
    Focuses on explosive 0DTE / weekly OTM runners (+130% to +170%)
    with strict breakeven stop after Target 1 (+50%).
    Sweet spot: ₹18 to ₹45 premium, ~0.20 delta, max gamma gearing.
    """
    def __init__(self, stop_loss_pct: float = 0.30, target_pct: float = 0.50,
                 target_2_pct: float = 1.40, min_confluence: float = 50.0,
                 trailing_sl_mode: str = "BREAKEVEN",
                 target_mode: str = "BOTH",
                 book_pct_t1: float = 0.50,
                 lock_profit_pct: float = 0.15,
                 use_gatekeeper: bool = True, align_macro_trend: bool = True):
        super().__init__(
            stop_loss_pct=stop_loss_pct,
            target_pct=target_pct,
            target_2_pct=target_2_pct,
            min_confluence=min_confluence,
            trailing_sl_mode=trailing_sl_mode,
            target_mode=target_mode,
            book_pct_t1=book_pct_t1,
            lock_profit_pct=lock_profit_pct,
            use_gatekeeper=use_gatekeeper,
            align_macro_trend=align_macro_trend
        )
        self.name = "CONVEXITY_MAXIMIZER"


class MultiLegSellerStrategy(BaseStrategy):
    """
    Delta-neutral / Credit Spread Option Seller Strategy:
    Supports SHORT_STRADDLE, SHORT_STRANGLE, IRON_CONDOR, BULL_PUT_SPREAD, BEAR_CALL_SPREAD.
    """
    def __init__(self, strategy_name: str = "SHORT_STRADDLE", stop_loss_mult: float = 1.5):
        self.name = strategy_name.upper()
        self.strategy_type = "SELLER"
        self.stop_loss_mult = stop_loss_mult

    def generate_signal(self, date: str, spot: float, chain_df: pd.DataFrame,
                        hdm: HistoricalDataManager) -> Optional[TradeSignal]:
        if chain_df.empty or spot <= 0:
            return None

        # Enter on Mondays or weekly start
        d_obj = datetime.strptime(date, "%Y-%m-%d")
        if d_obj.weekday() != 0:  # 0 = Monday
            return None

        nearest_exp = hdm.get_nearest_expiry(date)
        if not nearest_exp:
            return None

        atm_strike = round(spot / 50.0) * 50.0
        legs = []

        if 'STRANGLE' in self.name:
            ce_s = round((spot * 1.015) / 50.0) * 50.0
            pe_s = round((spot * 0.985) / 50.0) * 50.0
            ce_row = chain_df[(chain_df['strike'] == ce_s) & (chain_df['type'] == 'CE')]
            pe_row = chain_df[(chain_df['strike'] == pe_s) & (chain_df['type'] == 'PE')]
            if ce_row.empty or pe_row.empty: return None
            ce_p = float(ce_row.iloc[0]['close'])
            pe_p = float(pe_row.iloc[0]['close'])
            if ce_p <= 1.0 or pe_p <= 1.0: return None
            sl_p = (ce_p + pe_p) * self.stop_loss_mult
            legs.append(TradeLeg(strike=ce_s, opt_type='CE', action='SELL', entry_price=ce_p, target_1=0.0, stop_loss=sl_p))
            legs.append(TradeLeg(strike=pe_s, opt_type='PE', action='SELL', entry_price=pe_p, target_1=0.0, stop_loss=sl_p))

        elif 'CONDOR' in self.name:
            short_ce = round((spot * 1.015) / 50.0) * 50.0
            long_ce = short_ce + 100.0
            short_pe = round((spot * 0.985) / 50.0) * 50.0
            long_pe = short_pe - 100.0
            r_sce = chain_df[(chain_df['strike'] == short_ce) & (chain_df['type'] == 'CE')]
            r_lce = chain_df[(chain_df['strike'] == long_ce) & (chain_df['type'] == 'CE')]
            r_spe = chain_df[(chain_df['strike'] == short_pe) & (chain_df['type'] == 'PE')]
            r_lpe = chain_df[(chain_df['strike'] == long_pe) & (chain_df['type'] == 'PE')]
            if r_sce.empty or r_spe.empty: return None
            p_sce = float(r_sce.iloc[0]['close'])
            p_spe = float(r_spe.iloc[0]['close'])
            p_lce = float(r_lce.iloc[0]['close']) if not r_lce.empty else 0.0
            p_lpe = float(r_lpe.iloc[0]['close']) if not r_lpe.empty else 0.0
            net_credit = (p_sce + p_spe) - (p_lce + p_lpe)
            if net_credit <= 1.0: return None
            sl_p = net_credit * self.stop_loss_mult
            legs.append(TradeLeg(strike=short_ce, opt_type='CE', action='SELL', entry_price=p_sce, target_1=0.0, stop_loss=sl_p))
            legs.append(TradeLeg(strike=short_pe, opt_type='PE', action='SELL', entry_price=p_spe, target_1=0.0, stop_loss=sl_p))
            if p_lce > 0: legs.append(TradeLeg(strike=long_ce, opt_type='CE', action='BUY', entry_price=p_lce, target_1=0.0, stop_loss=0.0))
            if p_lpe > 0: legs.append(TradeLeg(strike=long_pe, opt_type='PE', action='BUY', entry_price=p_lpe, target_1=0.0, stop_loss=0.0))

        elif 'BULL_PUT' in self.name or ('PUT' in self.name and 'SPREAD' in self.name):
            short_pe = round((spot * 0.99) / 50.0) * 50.0
            long_pe = short_pe - 100.0
            r_spe = chain_df[(chain_df['strike'] == short_pe) & (chain_df['type'] == 'PE')]
            r_lpe = chain_df[(chain_df['strike'] == long_pe) & (chain_df['type'] == 'PE')]
            if r_spe.empty: return None
            p_spe = float(r_spe.iloc[0]['close'])
            p_lpe = float(r_lpe.iloc[0]['close']) if not r_lpe.empty else 0.0
            net_credit = p_spe - p_lpe
            if net_credit <= 1.0: return None
            sl_p = net_credit * self.stop_loss_mult
            legs.append(TradeLeg(strike=short_pe, opt_type='PE', action='SELL', entry_price=p_spe, target_1=0.0, stop_loss=sl_p))
            if p_lpe > 0: legs.append(TradeLeg(strike=long_pe, opt_type='PE', action='BUY', entry_price=p_lpe, target_1=0.0, stop_loss=0.0))

        elif 'BEAR_CALL' in self.name or ('CALL' in self.name and 'SPREAD' in self.name):
            short_ce = round((spot * 1.01) / 50.0) * 50.0
            long_ce = short_ce + 100.0
            r_sce = chain_df[(chain_df['strike'] == short_ce) & (chain_df['type'] == 'CE')]
            r_lce = chain_df[(chain_df['strike'] == long_ce) & (chain_df['type'] == 'CE')]
            if r_sce.empty: return None
            p_sce = float(r_sce.iloc[0]['close'])
            p_lce = float(r_lce.iloc[0]['close']) if not r_lce.empty else 0.0
            net_credit = p_sce - p_lce
            if net_credit <= 1.0: return None
            sl_p = net_credit * self.stop_loss_mult
            legs.append(TradeLeg(strike=short_ce, opt_type='CE', action='SELL', entry_price=p_sce, target_1=0.0, stop_loss=sl_p))
            if p_lce > 0: legs.append(TradeLeg(strike=long_ce, opt_type='CE', action='BUY', entry_price=p_lce, target_1=0.0, stop_loss=0.0))

        else: # Default STRADDLE
            ce_row = chain_df[(chain_df['strike'] == atm_strike) & (chain_df['type'] == 'CE')]
            pe_row = chain_df[(chain_df['strike'] == atm_strike) & (chain_df['type'] == 'PE')]
            if ce_row.empty or pe_row.empty: return None
            ce_p = float(ce_row.iloc[0]['close'])
            pe_p = float(pe_row.iloc[0]['close'])
            if ce_p <= 1.0 or pe_p <= 1.0: return None
            sl_p = (ce_p + pe_p) * self.stop_loss_mult
            legs.append(TradeLeg(strike=atm_strike, opt_type='CE', action='SELL', entry_price=ce_p, target_1=0.0, stop_loss=sl_p))
            legs.append(TradeLeg(strike=atm_strike, opt_type='PE', action='SELL', entry_price=pe_p, target_1=0.0, stop_loss=sl_p))

        return TradeSignal(
            strategy_name=self.name,
            signal_date=date,
            expiry_date=nearest_exp,
            direction="NEUTRAL",
            legs=legs,
            max_hold_days=4
        )


ShortStraddleStrategy = MultiLegSellerStrategy


# ─────────────────────────────────────────────────────────────────────────────
# TRADE SIMULATOR & BACKTEST RUNNER
# ─────────────────────────────────────────────────────────────────────────────

class StrategyBacktestEngine:
    def __init__(self, hdm: Optional[HistoricalDataManager] = None):
        self.hdm = hdm if hdm is not None else HistoricalDataManager()

    def run(self, strategy: BaseStrategy, days: int = 365, start_date: str = "",
            end_date: str = "", lots: int = 1, initial_capital: float = 100_000.0,
            sizing_mode: str = "MAX_CAPITAL") -> Dict[str, Any]:
        """
        Executes a walk-forward backtest for the provided strategy.
        Returns aggregate stats, equity curve, drawdown array, and full trade log.
        """
        all_dates = self.hdm.get_available_dates(start_date, end_date)
        if not all_dates:
            return {'ok': False, 'error': f'No historical dates found between {start_date} and {end_date}.'}

        if not (start_date or end_date) and days > 0 and len(all_dates) > days:
            all_dates = all_dates[-days:]

        spot_series = self.hdm.get_spot_series()
        trades: List[TradeResult] = []
        trade_counter = 1
        current_capital = float(initial_capital if initial_capital and initial_capital > 0 else 100_000.0)
        sizing_mode = (sizing_mode or "MAX_CAPITAL").upper()
        is_max_capital = sizing_mode in ('MAX_CAPITAL', 'ALL_CAPITAL', 'COMPOUNDING')

        print(f"[StrategyBacktestEngine] Running {strategy.name} across {len(all_dates)} days (Capital: Rs.{current_capital:,.0f}, Mode: {sizing_mode})...")

        i = 0
        while i < len(all_dates) - 1:
            date_str = all_dates[i]
            spot_bar = spot_series.get(date_str)
            if not spot_bar or spot_bar['close'] <= 0:
                i += 1
                continue

            spot = spot_bar['close']
            nearest_exp = self.hdm.get_nearest_expiry(date_str)
            if not nearest_exp:
                i += 1
                continue

            chain_df = self.hdm.get_daily_chain(date_str, expiry=nearest_exp)
            if chain_df.empty:
                i += 1
                continue

            # 1. Generate Signal
            signal = strategy.generate_signal(date_str, spot, chain_df, self.hdm)
            if not signal or not signal.legs:
                i += 1
                continue

            # 2. Execute on Next Trading Day
            next_date = all_dates[i + 1]
            p_leg = signal.legs[0]
            
            # Retrieve exact Entry Bar for the option
            entry_bar = self.hdm.get_option_bar(next_date, signal.expiry_date, p_leg.strike, p_leg.opt_type)
            if not entry_bar or entry_bar['open'] <= 0.5:
                # Fallback to leg entry estimate
                actual_entry = p_leg.entry_price
            else:
                actual_entry = entry_bar['open']

            # Dynamic Capital & Position Sizing
            if p_leg.action == 'SELL':
                cost_per_lot = 110_000.0  # Option selling span margin
            else:
                cost_per_lot = max(10.0, actual_entry * NIFTY_LOT_SIZE)

            if is_max_capital:
                trade_lots = int(current_capital // cost_per_lot)
            else:
                trade_lots = max(1, lots)

            if trade_lots < 1:
                # Cannot afford 1 lot under current capital
                i += 1
                continue

            capital_before = round(current_capital, 2)
            capital_deployed = round(trade_lots * cost_per_lot, 2)

            # Recalculate target and SL based on actual entry
            eff_t1_pct = getattr(strategy, 'target_pct', 0.80)
            eff_t2_pct = getattr(strategy, 'target_2_pct', eff_t1_pct * 1.5)
            eff_sl_pct = getattr(strategy, 'stop_loss_pct', 0.40)
            target_mode = getattr(strategy, 'target_mode', 'BOTH').upper()
            book_pct_t1 = getattr(strategy, 'book_pct_t1', 0.50)
            lock_profit_pct = getattr(strategy, 'lock_profit_pct', 0.15)

            t1 = actual_entry * (1.0 + eff_t1_pct)
            t2 = actual_entry * (1.0 + eff_t2_pct)
            sl = max(0.5, actual_entry * (1.0 - eff_sl_pct))
            trailing_mode = getattr(strategy, 'trailing_sl_mode', 'FIXED').upper()
            t1_hit = False

            # 3. Simulate Forward Holding Days
            exit_date = next_date
            exit_price = actual_entry
            exit_reason = "EXPIRY"

            # Check from entry date forward until expiry or max hold days
            hold_indices = [idx for idx in range(i + 1, len(all_dates)) 
                            if all_dates[idx] <= signal.expiry_date and (idx - (i + 1)) < signal.max_hold_days]

            for h_idx in hold_indices:
                curr_date = all_dates[h_idx]
                curr_bar = self.hdm.get_option_bar(curr_date, signal.expiry_date, p_leg.strike, p_leg.opt_type)
                
                if not curr_bar:
                    continue

                c_high = curr_bar['high']
                c_low = curr_bar['low']
                c_close = curr_bar['close']

                # Check Target 2 Hit (Convexity Rocket Full Target)
                if (target_mode in ('BOTH', 'T2_ONLY')) and c_high >= t2:
                    exit_date = curr_date
                    t2_label = round(eff_t2_pct * 100)
                    if t1_hit:
                        exit_price = round(book_pct_t1 * t1 + (1.0 - book_pct_t1) * t2, 2)
                        exit_reason = f"TARGET_2 (+{t2_label}%) [RUNNER]"
                    else:
                        exit_price = t2
                        exit_reason = f"TARGET_2 (+{t2_label}%)"
                    break

                # Check Target 1 Hit
                if (target_mode in ('BOTH', 'T1_ONLY')) and c_high >= t1 and not t1_hit:
                    if target_mode == 'T1_ONLY' or book_pct_t1 >= 1.0:
                        exit_date = curr_date
                        exit_price = t1
                        t1_label = round(eff_t1_pct * 100)
                        exit_reason = f"TARGET_1 (+{t1_label}%)"
                        break
                    else:
                        t1_hit = True
                        if trailing_mode in ("BREAKEVEN", "CONVEXITY_MAXIMIZER"):
                            sl = max(sl, actual_entry)
                        elif trailing_mode == "LOCK_PROFIT":
                            sl = max(sl, round(actual_entry * (1.0 + lock_profit_pct), 2))
                        elif trailing_mode == "FIXED":
                            pass

                # Check Stop Loss Hit
                # Avoid same-bar retroactive trigger where morning low touches entry open before afternoon rally to T1
                can_trigger_sl = (curr_date != next_date) or (not t1_hit) or (c_close <= sl)
                if can_trigger_sl and c_low <= sl:
                    exit_date = curr_date
                    if t1_hit:
                        # Institutional scaling: book_pct_t1 at Target 1, remaining at SL
                        exit_price = round(book_pct_t1 * t1 + (1.0 - book_pct_t1) * sl, 2)
                        if sl >= actual_entry:
                            exit_reason = f"T1_LOCKED_BREAKEVEN ({int(book_pct_t1*100)}% Booked)"
                        else:
                            exit_reason = f"T1_PARTIAL_SL ({int(book_pct_t1*100)}% Booked)"
                    else:
                        exit_price = sl
                        exit_reason = "STOP_LOSS"
                    break

                # Expiry Settlement
                if curr_date == signal.expiry_date:
                    exit_date = curr_date
                    curr_spot = spot_series.get(curr_date, {}).get('close', spot)
                    if p_leg.opt_type == 'CE':
                        intrinsic = max(0.0, curr_spot - p_leg.strike)
                    else:
                        intrinsic = max(0.0, p_leg.strike - curr_spot)
                    base_ex = intrinsic if intrinsic > 0 else c_close
                    if t1_hit:
                        exit_price = round(book_pct_t1 * t1 + (1.0 - book_pct_t1) * base_ex, 2)
                        exit_reason = f"EXPIRY ({int(book_pct_t1*100)}% Booked)"
                    else:
                        exit_price = base_ex
                        exit_reason = "EXPIRY"
                    break

                exit_date = curr_date
                if t1_hit:
                    exit_price = round(book_pct_t1 * t1 + (1.0 - book_pct_t1) * c_close, 2)
                    exit_reason = f"MAX_HOLD ({int(book_pct_t1*100)}% Booked)"
                else:
                    exit_price = c_close
                    exit_reason = "MAX_HOLD"

            # Create trade record
            mult = 1 if p_leg.action == 'BUY' else -1
            calc_pts = round(mult * (exit_price - actual_entry), 2)
            calc_pnl = round(calc_pts * NIFTY_LOT_SIZE * trade_lots, 2)
            cap_after = round(current_capital + calc_pnl, 2)

            trade = TradeResult(
                trade_id=trade_counter,
                signal=signal,
                entry_date=next_date,
                entry_price=actual_entry,
                exit_date=exit_date,
                exit_price=exit_price,
                exit_reason=exit_reason,
                lot_size=NIFTY_LOT_SIZE,
                lots=trade_lots,
                capital_before=capital_before,
                capital_deployed=capital_deployed,
                capital_after=cap_after
            )
            current_capital = cap_after
            trades.append(trade)
            trade_counter += 1

            # Advance by at least 1 day
            i += 1

        if not trades:
            return {'ok': False, 'error': 'No trades executed under current parameters.'}

        # 4. Compute Comprehensive Statistics
        pnl_arr = np.array([t.lot_pnl for t in trades])
        wins = pnl_arr[pnl_arr > 0]
        losses = pnl_arr[pnl_arr <= 0]

        cum_pnl = np.cumsum(pnl_arr)
        running_max = np.maximum.accumulate(cum_pnl)
        drawdowns = cum_pnl - running_max
        max_dd = float(np.min(drawdowns)) if len(drawdowns) else 0.0

        win_rate = float(len(wins) / len(pnl_arr) * 100.0)
        tot_win = float(np.sum(wins)) if len(wins) else 0.0
        tot_loss = abs(float(np.sum(losses))) if len(losses) else 0.0
        profit_factor = float(round(tot_win / (tot_loss + 1e-9), 2))

        # Annualized Sharpe
        returns_pct = np.array([t.roi_pct for t in trades])
        sharpe = float(round((np.mean(returns_pct) / (np.std(returns_pct) + 1e-9)) * np.sqrt(52), 2)) if len(returns_pct) > 1 else 0.0

        # Capital Compounding statistics
        final_capital = round(current_capital, 2)
        total_roi_pct = round(((final_capital - initial_capital) / initial_capital) * 100.0, 2) if initial_capital > 0 else 0.0
        cap_series = np.array([t.capital_after for t in trades])
        cap_peaks = np.maximum.accumulate(cap_series) if len(cap_series) else np.array([initial_capital])
        cap_dd = cap_peaks - cap_series if len(cap_series) else np.array([0.0])
        max_dd_val = float(np.max(cap_dd)) if len(cap_dd) else 0.0
        max_dd_pct = float(round(np.max(cap_dd / (cap_peaks + 1e-9)) * 100.0, 2)) if len(cap_dd) else 0.0
        peak_capital = float(round(np.max(cap_series), 2)) if len(cap_series) else initial_capital
        min_lots_used = min(t.lots for t in trades) if trades else lots
        max_lots_used = max(t.lots for t in trades) if trades else lots

        equity_curve = [
            {
                'date': t.exit_date,
                'trade_id': t.trade_id,
                'pnl': float(t.lot_pnl),
                'cum_pnl': float(round(cum, 2)),
                'capital': float(t.capital_after),
                'lots': t.lots
            }
            for t, cum in zip(trades, cum_pnl)
        ]

        summary = {
            'strategy': strategy.name,
            'initial_capital': initial_capital,
            'final_capital': final_capital,
            'total_roi_pct': total_roi_pct,
            'peak_capital': peak_capital,
            'sizing_mode': sizing_mode,
            'min_lots': min_lots_used,
            'max_lots': max_lots_used,
            'target_mode': getattr(strategy, 'target_mode', 'BOTH'),
            'book_pct_t1': getattr(strategy, 'book_pct_t1', 0.50),
            'sl_pct': getattr(strategy, 'stop_loss_pct', 0.40),
            't1_pct': getattr(strategy, 'target_pct', 0.50),
            't2_pct': getattr(strategy, 'target_2_pct', 1.40),
            'trailing_sl_mode': getattr(strategy, 'trailing_sl_mode', 'FIXED'),
            'total_trades': len(trades),
            'total_net_pnl': round(float(np.sum(pnl_arr)), 2),
            'win_rate_pct': round(win_rate, 1),
            'profit_factor': profit_factor,
            'max_drawdown': -round(max_dd_val, 2) if is_max_capital else round(max_dd, 2),
            'max_drawdown_pct': -round(max_dd_pct, 2),
            'sharpe_ratio': sharpe,
            'avg_trade_pnl': round(float(np.mean(pnl_arr)), 2),
            'avg_win': round(float(np.mean(wins)), 2) if len(wins) else 0.0,
            'avg_loss': round(float(np.mean(losses)), 2) if len(losses) else 0.0,
            'max_profit': round(float(np.max(pnl_arr)), 2) if len(pnl_arr) else 0.0,
            'max_loss': round(float(np.min(pnl_arr)), 2) if len(pnl_arr) else 0.0,
            'avg_duration_days': round(float(np.mean([t.duration_days for t in trades])), 1),
            'target_1_hits': sum(1 for t in trades if 'TARGET_1' in t.exit_reason),
            'target_2_hits': sum(1 for t in trades if 'TARGET_2' in t.exit_reason),
            'breakeven_sl_hits': sum(1 for t in trades if 'BREAKEVEN' in t.exit_reason),
            'stop_loss_hits': sum(1 for t in trades if 'STOP_LOSS' in t.exit_reason or 'PARTIAL_SL' in t.exit_reason),
            'expiry_settlements': sum(1 for t in trades if 'EXPIRY' in t.exit_reason or 'MAX_HOLD' in t.exit_reason),
        }

        return {
            'ok': True,
            'strategy_name': strategy.name,
            'start_date': trades[0].entry_date,
            'end_date': trades[-1].exit_date,
            'summary': summary,
            'equity_curve': equity_curve,
            'trades': [t.to_dict() for t in trades]
        }
