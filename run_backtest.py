"""
run_backtest.py
===============
Command-line runner and optimizer for Options Backtesting.

Usage Examples:
    # 1. Backtest Option Buyer Radar across 1 year (ATM Strike)
    python run_backtest.py --strategy RADAR_ATM --days 365 --sl 0.40 --target 0.80

    # 2. Backtest Option Buyer Radar across 1 year (OTM Momentum Strike)
    python run_backtest.py --strategy RADAR_OTM --days 365 --sl 0.50 --target 1.20

    # 3. Run GEX Move-Size Backtest (Big vs Small move classification)
    python run_backtest.py --gex-moves --days 365

    # 4. Compare Buyer Radar against Seller Strategies
    python run_backtest.py --compare --days 365

    # 5. Export complete granular trade log to CSV
    python run_backtest.py --strategy RADAR_ATM --days 365 --export trades.csv
"""

import os
import sys
import argparse
import json
import pandas as pd

if sys.stdout and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    try:
        reconfig = getattr(sys.stdout, 'reconfigure', None)
        if callable(reconfig):
            reconfig(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HistoricalDataManager import HistoricalDataManager
from StrategyBacktestEngine import (StrategyBacktestEngine, OptionBuyerRadarStrategy,
                                    ShortStraddleStrategy, OTMConvexityRocketStrategy,
                                    ConvexityProfitMaximizerStrategy)
from GexMoveForecaster import GexBacktestEngine
from IntradayBacktestEngine import IntradayBacktestEngine


def print_banner(title: str):
    print("\n" + "═" * 70)
    print(f"  {title}".center(70))
    print("═" * 70)


def format_currency(val: float) -> str:
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"{sign}₹{abs(val):,.2f}"


def print_strategy_summary(res: dict):
    if not res.get('ok'):
        print(f"Error: {res.get('error')}")
        return

    s = res['summary']
    print(f"  Strategy:               {s['strategy']}")
    print(f"  Evaluation Period:      {res['start_date']}  to  {res['end_date']}")
    if 'initial_capital' in s:
        print(f"  Initial Capital:        {format_currency(s['initial_capital'])}")
        print(f"  Final Equity:           {format_currency(s['final_capital'])}  (ROI: {s.get('total_roi_pct', 0.0):+.2f}%)")
        print(f"  Peak Equity:            {format_currency(s.get('peak_capital', s['final_capital']))}")
        if 'max_drawdown_pct' in s:
            print(f"  Max Drawdown %:         {s['max_drawdown_pct']:.2f}%")
        print(f"  Lots Range (Min - Max): {s.get('min_lots', 1)}  to  {s.get('max_lots', 1)} lots (Sizing: {s.get('sizing_mode', 'FIXED')})")
    print(f"  Total Trades:           {s['total_trades']}")
    print(f"  Total Net P&L:          {format_currency(s['total_net_pnl'])}")
    print(f"  Win Rate:               {s['win_rate_pct']:.1f}%")
    print(f"  Profit Factor:          {s['profit_factor']:.2f}")
    print(f"  Max Drawdown:           {format_currency(s['max_drawdown'])}")
    print(f"  Sharpe Ratio:           {s['sharpe_ratio']:.2f}")
    print(f"  Avg Trade P&L:          {format_currency(s['avg_trade_pnl'])}")
    print(f"  Avg Win / Avg Loss:     {format_currency(s['avg_win'])}  /  {format_currency(s['avg_loss'])}")
    print(f"  Best / Worst Trade:     {format_currency(s['max_profit'])}  /  {format_currency(s['max_loss'])}")
    print(f"  Target 1 Hits:          {s['target_1_hits']} ({s['target_1_hits']/s['total_trades']*100:.1f}%)")
    if 'target_2_hits' in s and s['target_2_hits'] > 0:
        print(f"  Target 2 Runner Hits:   {s['target_2_hits']} ({s['target_2_hits']/s['total_trades']*100:.1f}%)")
    print(f"  Stop Loss Hits:         {s['stop_loss_hits']} ({s['stop_loss_hits']/s['total_trades']*100:.1f}%)")
    print(f"  Avg Holding Duration:   {s['avg_duration_days']:.1f} days")


def print_gex_summary(res: dict):
    if not res.get('ok'):
        print(f"Error: {res.get('error')}")
        return

    s = res['summary']
    print(f"  Historical Evaluation:  {res['start_date']}  to  {res['end_date']}")
    print(f"  Total Days Evaluated:   {s['total_days_evaluated']} days")
    print(f"  Tier Accuracy:          {s['tier_accuracy_pct']:.1f}%")
    print(f"  Range Hit Rate:         {s['range_hit_rate_pct']:.1f}%")
    print(f"  Avg Next-Day Range:     {s['avg_next_day_range_pts']:.1f} pts")
    print(f"  Net GEX Correlation:    {s['net_gex_range_correlation']:.3f}")
    print("─" * 70)
    print(f"  🔴 BIG MOVE Days:       {s['big_move_days_count']} days (Avg Range: {s['avg_range_on_big_move_days']:.1f} pts)")
    print(f"     Realization Rate:    {s['big_move_realization_rate']:.1f}%")
    print(f"  🟢 SMALL MOVE Days:     {s['small_move_days_count']} days (Avg Range: {s['avg_range_on_small_move_days']:.1f} pts)")
    print(f"     Realization Rate:    {s['small_move_realization_rate']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Options Backtesting & GEX Move CLI")
    parser.add_argument("--mode", type=str, default="", choices=["", "daily", "intraday"],
                        help="Backtest mode: daily (Bhavcopy) or intraday (tick replay)")
    parser.add_argument("--strike-mode", type=str, default="", choices=["", "ATM", "OTM_ROCKET", "OTM", "CONVEXITY_MAXIMIZER"],
                        help="Strike selection mode for intraday (ATM or CONVEXITY_MAXIMIZER)")
    parser.add_argument("--strategy", type=str, default="CONVEXITY_MAXIMIZER",
                        choices=["CONVEXITY_MAXIMIZER", "RADAR_ATM", "RADAR_OTM", "RADAR_TREND", "ROCKET_OTM", "SHORT_STRADDLE", "ALL"],
                        help="Strategy to backtest")
    parser.add_argument("--days", type=int, default=365, help="Number of lookback days (default: 365)")
    parser.add_argument("--start-date", type=str, default="", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="", help="End date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=100000.0, help="Initial trading capital in INR (default: 100000.0)")
    parser.add_argument("--sizing-mode", type=str, default="MAX_CAPITAL", choices=["MAX_CAPITAL", "FIXED_LOTS"],
                        help="Position sizing mode: MAX_CAPITAL (use all capital, max lots compounded) or FIXED_LOTS")
    parser.add_argument("--sl", type=float, default=0.25, help="Stop loss pct (e.g. 0.25 = 25%%)")
    parser.add_argument("--target", type=float, default=0.40, help="Target 1 pct (e.g. 0.40 = 40%%)")
    parser.add_argument("--target-2", type=float, default=None, help="Target 2 / Runner pct (e.g. 1.30 = 130%%)")
    parser.add_argument("--target-mode", type=str, default="BOTH", choices=["BOTH", "T1_ONLY", "T2_ONLY"],
                        help="Target mode: BOTH (scale & trail), T1_ONLY (single scalp), T2_ONLY (runner moonshot)")
    parser.add_argument("--book-t1", type=float, default=0.50,
                        help="Fraction to book at Target 1 (e.g. 0.50 for 50%% / booking half)")
    parser.add_argument("--lock-profit", type=float, default=0.15,
                        help="Profit pct to lock if trailing_sl is LOCK_PROFIT (e.g. 0.15 for +15%%)")
    parser.add_argument("--trailing-sl", type=str, default="BREAKEVEN", choices=["BREAKEVEN", "LOCK_PROFIT", "DYNAMIC", "FIXED", "MOMENTUM_REVERSAL"],
                        help="Trailing stop loss mode (default: BREAKEVEN)")
    parser.add_argument("--confluence", type=float, default=50.0, help="Min confluence score")
    parser.add_argument("--lots", type=int, default=1, help="Number of lots per trade (used when sizing-mode is FIXED_LOTS)")
    parser.add_argument("--gex-moves", action="store_true", help="Run GEX move-size backtest")
    parser.add_argument("--compare", action="store_true", help="Compare Buyer Radar vs Seller strategies")
    parser.add_argument("--gatekeeper", dest="gatekeeper", action="store_true", default=True, help="Enable Microstructure Gatekeeper (filters out Positive GEX chop)")
    parser.add_argument("--no-gatekeeper", dest="gatekeeper", action="store_false", help="Disable Microstructure Gatekeeper")
    parser.add_argument("--trend-filter", action="store_true", default=False, help="Align entries strictly with Daily 20-EMA trend")
    parser.add_argument("--intraday", action="store_true", help="Run intraday momentum & DSP tick backtest from intraday_chain.db")
    parser.add_argument("--date", type=str, default="", help="Specific date to backtest (e.g. 2026-09-25)")
    parser.add_argument("--export", type=str, default="", help="Export trade log to CSV file")
    parser.add_argument("--factors-info", action="store_true", help="Display full strategy confluence and factors guide")
    args = parser.parse_args()

    if args.factors_info:
        print_banner("F-INTEL STRATEGY CONFLUENCE & FACTORS GUIDE")
        from DataServer import api_backtest_strategy_factors
        # We can print directly from DataServer's catalog logic or instantiate cleanly
        import DataServer
        with DataServer.app.test_request_context():
            resp = DataServer.api_backtest_strategy_factors()
            data = resp.get_json()
            for s in data['strategies']:
                print(f"\n⚡ [{s['id']}] {s['name']}")
                print(f"   Category:   {s['category']} | Timeframe: {s['timeframe']}")
                print(f"   Strike:     {s['strike_selection']}")
                print(f"   Defaults:   T1: +{s['default_t1_pct']}% | Book T1: {s['default_book_pct']}% | T2: +{s['default_t2_pct']}% | SL: -{s['default_sl_pct']}%")
                print(f"   TargetMode: {s['target_mode_default']} | TrailingSL: {s['trailing_sl_default']}")
                print("   Confluence Factors:")
                for f in s.get('confluence_factors', []):
                    print(f"     • {f['factor']} ({f['weight']}): {f['condition']} [{f['metric']}]")
                if 'exit_rules' in s:
                    print("   Exit Rules:")
                    for k, v in s['exit_rules'].items():
                        print(f"     • {k}: {v}")
        return

    is_intraday = args.intraday or (args.mode == "intraday")
    if is_intraday:
        print_banner("INTRADAY OPTION MOMENTUM & DSP TICK BACKTEST")
        intra_engine = IntradayBacktestEngine()
        target_dates = [args.date] if args.date else None
        if args.strike_mode:
            strike_mode = "CONVEXITY_MAXIMIZER" if any(k in args.strike_mode.upper() for k in ("CONVEXITY", "ROCKET", "OTM")) else "ATM"
        else:
            strike_mode = "CONVEXITY_MAXIMIZER" if args.strategy in ("CONVEXITY_MAXIMIZER", "ROCKET_OTM") else "ATM"
        eff_t2 = args.target_2 if args.target_2 is not None else (1.40 if strike_mode == "CONVEXITY_MAXIMIZER" else args.target * 2.5)
        res = intra_engine.run(
            target_dates=target_dates,
            start_date=args.start_date,
            end_date=args.end_date,
            sl_pct=args.sl,
            t1_pct=args.target,
            t2_pct=eff_t2,
            lots=args.lots,
            strike_mode=strike_mode,
            trailing_sl_mode=args.trailing_sl,
            target_mode=args.target_mode,
            book_pct_t1=args.book_t1,
            lock_profit_pct=args.lock_profit,
            strategy_name=args.strategy,
            initial_capital=args.capital,
            sizing_mode=args.sizing_mode
        )
        print_strategy_summary(res)
        trades = res.get('trades', [])
        if trades:
            print("\n" + "─" * 70)
            print("  RECENT TRADE SAMPLE:")
            sample_df = pd.DataFrame(trades[-8:])
            cols_to_show = ['trade_id', 'date', 'entry_time', 'contract', 'lots', 'entry_price', 'exit_price', 'capital_deployed', 'lot_pnl', 'capital_after', 'exit_reason']
            valid_cols = [c for c in cols_to_show if c in sample_df.columns]
            print(sample_df[valid_cols].to_string(index=False))

        if args.export and trades:
            df = pd.DataFrame(trades)
            df.to_csv(args.export, index=False)
            print(f"\n  ✓ Successfully exported all {len(trades)} intraday trades to: {args.export}")
        return

    hdm = HistoricalDataManager()
    # Ensure database has latest data
    hdm.sync_bhavcopy_data()

    if args.gex_moves:
        print_banner("GEX MOVE-SIZE BACKTEST (BIG VS SMALL MOVES)")
        gex_engine = GexBacktestEngine(hdm)
        res = gex_engine.run(days=args.days)
        print_gex_summary(res)
        if args.export and res.get('records'):
            df = pd.DataFrame(res['records'])
            df.to_csv(args.export, index=False)
            print(f"\n  ✓ Exported {len(df)} GEX records to {args.export}")
        return

    bt_engine = StrategyBacktestEngine(hdm)

    if args.compare or args.strategy == "ALL":
        print_banner("STRATEGY COMPARISON (MULTI-STRATEGY WALK-FORWARD)")
        strats = [
            OTMConvexityRocketStrategy(stop_loss_pct=0.30, target_pct=0.50, target_2_pct=1.30, target_mode=args.target_mode, book_pct_t1=args.book_t1, min_confluence=args.confluence, use_gatekeeper=args.gatekeeper, align_macro_trend=True),
            OptionBuyerRadarStrategy(mode="ATM", stop_loss_pct=args.sl, target_pct=args.target, target_mode=args.target_mode, book_pct_t1=args.book_t1, min_confluence=args.confluence, use_gatekeeper=args.gatekeeper, align_macro_trend=True),
            OptionBuyerRadarStrategy(mode="ATM", stop_loss_pct=args.sl, target_pct=args.target, target_mode=args.target_mode, book_pct_t1=args.book_t1, min_confluence=args.confluence, use_gatekeeper=args.gatekeeper, align_macro_trend=False),
            OptionBuyerRadarStrategy(mode="OTM", stop_loss_pct=args.sl, target_pct=args.target, target_mode=args.target_mode, book_pct_t1=args.book_t1, min_confluence=args.confluence, use_gatekeeper=args.gatekeeper, align_macro_trend=False),
            ShortStraddleStrategy(stop_loss_mult=1.5),
        ]
        results = []
        for s in strats:
            r = bt_engine.run(s, days=args.days, lots=args.lots, initial_capital=args.capital, sizing_mode=args.sizing_mode)
            if r.get('ok'):
                summ = r['summary']
                results.append({
                    'Strategy': summ['strategy'],
                    'Trades': summ['total_trades'],
                    'Net P&L (₹)': f"{summ['total_net_pnl']:,.2f}",
                    'Win Rate': f"{summ['win_rate_pct']:.1f}%",
                    'Profit Factor': f"{summ['profit_factor']:.2f}",
                    'Max DD (₹)': f"{summ['max_drawdown']:,.2f}",
                    'Sharpe': f"{summ['sharpe_ratio']:.2f}",
                })
        comp_df = pd.DataFrame(results)
        print(comp_df.to_string(index=False))
        return

    # Single strategy execution
    use_trend = args.trend_filter or (args.strategy == "RADAR_TREND")
    eff_t2 = args.target_2 if args.target_2 is not None else (1.30 if args.strategy == "ROCKET_OTM" else (args.target * 1.5))
    if args.strategy in ("RADAR_ATM", "RADAR_TREND"):
        strat = OptionBuyerRadarStrategy(mode="ATM", stop_loss_pct=args.sl, target_pct=args.target,
                                         target_2_pct=eff_t2, trailing_sl_mode=args.trailing_sl,
                                         target_mode=args.target_mode, book_pct_t1=args.book_t1,
                                         lock_profit_pct=args.lock_profit,
                                         min_confluence=args.confluence, use_gatekeeper=args.gatekeeper,
                                         align_macro_trend=use_trend)
    elif args.strategy in ("CONVEXITY_MAXIMIZER", "ROCKET_OTM"):
        strat = ConvexityProfitMaximizerStrategy(stop_loss_pct=args.sl if args.sl != 0.25 else 0.30,
                                                target_pct=args.target if args.target != 0.40 else 0.50,
                                                target_2_pct=eff_t2 if eff_t2 else 1.40,
                                                trailing_sl_mode=args.trailing_sl,
                                                target_mode=args.target_mode,
                                                book_pct_t1=args.book_t1,
                                                lock_profit_pct=args.lock_profit,
                                                min_confluence=args.confluence,
                                                use_gatekeeper=args.gatekeeper,
                                                align_macro_trend=True)
    elif args.strategy == "RADAR_OTM":
        strat = OptionBuyerRadarStrategy(mode="OTM", stop_loss_pct=args.sl, target_pct=args.target,
                                         target_2_pct=eff_t2, trailing_sl_mode=args.trailing_sl,
                                         target_mode=args.target_mode, book_pct_t1=args.book_t1,
                                         lock_profit_pct=args.lock_profit,
                                         min_confluence=args.confluence, use_gatekeeper=args.gatekeeper,
                                         align_macro_trend=use_trend)
    elif args.strategy == "SHORT_STRADDLE":
        strat = ShortStraddleStrategy(stop_loss_mult=1.5)
    else:
        strat = OptionBuyerRadarStrategy(mode="ATM", stop_loss_pct=args.sl, target_pct=args.target,
                                         target_2_pct=eff_t2, trailing_sl_mode=args.trailing_sl,
                                         target_mode=args.target_mode, book_pct_t1=args.book_t1,
                                         lock_profit_pct=args.lock_profit,
                                         use_gatekeeper=args.gatekeeper, align_macro_trend=use_trend)

    print_banner(f"BACKTEST: {strat.name}")
    res = bt_engine.run(strat, days=args.days, start_date=args.start_date, end_date=args.end_date, lots=args.lots, initial_capital=args.capital, sizing_mode=args.sizing_mode)
    print_strategy_summary(res)

    # Show first 5 and last 5 trades if present
    trades = res.get('trades', [])
    if trades:
        print("\n" + "─" * 70)
        print("  RECENT TRADE SAMPLE:")
        sample_df = pd.DataFrame(trades[-5:])
        cols_to_show = ['trade_id', 'entry_date', 'contract', 'lots', 'action', 'entry_price', 'exit_date', 'exit_price', 'capital_deployed', 'lot_pnl', 'capital_after', 'exit_reason']
        valid_cols = [c for c in cols_to_show if c in sample_df.columns]
        print(sample_df[valid_cols].to_string(index=False))

    if args.export and trades:
        export_path = args.export
        df = pd.DataFrame(trades)
        df.to_csv(export_path, index=False)
        print(f"\n  ✓ Successfully exported all {len(trades)} trades to: {export_path}")


if __name__ == "__main__":
    main()
