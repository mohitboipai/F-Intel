import sys
import os
import json
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from HistoricalDataManager import HistoricalDataManager
from StrategyBacktestEngine import StrategyBacktestEngine, OptionBuyerRadarStrategy, ShortStraddleStrategy, OTMConvexityRocketStrategy
from IntradayBacktestEngine import IntradayBacktestEngine
from GexMoveForecaster import GexBacktestEngine

hdm = HistoricalDataManager()
engine = StrategyBacktestEngine(hdm)

strategies = [
    "ROCKET_OTM",
    "INTRADAY_CONVEXITY_ROCKET",
    "RADAR_TREND",
    "INTRADAY_MOMENTUM_DSP",
    "RADAR_ATM",
    "RADAR_OTM",
    "SHORT_STRADDLE",
    "GEX_MOVES"
]

print("=" * 80)
print("TESTING ALL 8 STRATEGIES FROM THE UI DROPDOWN")
print("=" * 80)

for sname in strategies:
    print(f"\n---> Testing Strategy: {sname} ...")
    try:
        if sname == "GEX_MOVES":
            g_eng = GexBacktestEngine(hdm)
            res = g_eng.run(days=365)
            if not res.get("ok"):
                print(f"FAILED: {res.get('error')}")
            else:
                summ = res["summary"]
                print(f"SUCCESS: Days={summ['total_days_evaluated']}, TierAcc={summ['tier_accuracy_pct']}%, RangeHit={summ['range_hit_rate_pct']}%")
        elif sname in ("INTRADAY_CONVEXITY_ROCKET", "INTRADAY_MOMENTUM_DSP"):
            intra_engine = IntradayBacktestEngine()
            strike_mode = "OTM_ROCKET" if sname == "INTRADAY_CONVEXITY_ROCKET" else "ATM"
            sl = 0.30 if strike_mode == "OTM_ROCKET" else 0.20
            t1 = 0.50 if strike_mode == "OTM_ROCKET" else 0.35
            t2 = 1.30 if strike_mode == "OTM_ROCKET" else t1 * 2
            res = intra_engine.run(sl_pct=sl, t1_pct=t1, t2_pct=t2, lots=1, strike_mode=strike_mode)
            if not res.get("ok"):
                print(f"FAILED: {res.get('error')}")
            else:
                summ = res["summary"]
                print(f"SUCCESS: Trades={summ['total_trades']}, PnL=Rs.{summ['total_net_pnl']:,.2f}, WinRate={summ['win_rate_pct']}%, PF={summ['profit_factor']}")
        else:
            strat = None
            if sname == "ROCKET_OTM":
                strat = OTMConvexityRocketStrategy(stop_loss_pct=0.30, target_pct=0.50, target_2_pct=1.30, min_confluence=50.0, align_macro_trend=True)
            elif sname == "RADAR_TREND":
                strat = OptionBuyerRadarStrategy(mode='ATM', stop_loss_pct=0.40, target_pct=0.80, min_confluence=50.0, align_macro_trend=True)
            elif sname == "RADAR_ATM":
                strat = OptionBuyerRadarStrategy(mode='ATM', stop_loss_pct=0.40, target_pct=0.80, min_confluence=50.0)
            elif sname == "RADAR_OTM":
                strat = OptionBuyerRadarStrategy(mode='OTM', stop_loss_pct=0.40, target_pct=0.80, min_confluence=50.0)
            elif sname == "SHORT_STRADDLE":
                strat = ShortStraddleStrategy(stop_loss_mult=1.5)

            if strat is None:
                continue

            res = engine.run(strat, days=365, lots=1)
            if not res.get("ok"):
                print(f"FAILED: {res.get('error')}")
            else:
                summ = res["summary"]
                print(f"SUCCESS: Trades={summ['total_trades']}, PnL=Rs.{summ['total_net_pnl']:,.2f}, WinRate={summ['win_rate_pct']}%, PF={summ['profit_factor']}, MaxDD=Rs.{summ['max_drawdown']:,.2f}")
    except Exception as e:
        print(f"EXCEPTION in {sname}: {e}")
        traceback.print_exc()

print("\n" + "=" * 80)
