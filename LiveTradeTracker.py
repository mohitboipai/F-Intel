"""
LiveTradeTracker.py
───────────────────
Real-Time Guidance and Trade Tracking Engine for F-Intel.

Monitors active positions (especially MOMENTUM_TRIGGER and CONVEXITY_MAXIMIZER
trades) against live market context:
  1. Option premium movement vs. dynamic targets (T1, T2) and stop-loss (SL)
  2. Execution Gate re-scoring (ShiftEvaluator / GEX regime transitions)
  3. Digital Signal Processing re-scoring (MasterSignalEngine SuperSmoother slope & COG)
  4. Real-time phase classification & contextual tactical guidance
"""

import logging
from typing import Dict, Any, Optional, List

try:
    import config as _cfg
    _LOT_SIZE = _cfg.get("nifty_lot_size", 65)
except Exception:
    _LOT_SIZE = 65

logger = logging.getLogger("LiveTradeTracker")


class LiveTradeTracker:
    """
    Analyzes active positions against live market conditions and delivers
    instantaneous situational awareness and step-by-step guidance.
    """

    def __init__(self, lot_size: int = _LOT_SIZE):
        self.lot_size = lot_size

    def evaluate_position(
        self,
        position: Dict[str, Any],
        spot: float,
        gate_result: Optional[Any] = None,
        dsp_signals: Optional[Dict[str, Any]] = None,
        live_chain: Optional[Dict[str, Any]] = None,
        session_window: str = ""
    ) -> Dict[str, Any]:
        """
        Evaluate a single active position against live telemetry.

        :param position: Position dictionary from PortfolioManager
        :param spot: Current underlying spot price
        :param gate_result: GateResult or dict from ShiftEvaluator
        :param dsp_signals: Dict from MasterSignalEngine.evaluate_dsp_signals
        :param live_chain: Live prices map {'CE': {strike: ltp}, 'PE': {strike: ltp}}
        :return: Guidance dictionary
        """
        pos_id = position.get("id", "")
        name = position.get("name", "Custom Strategy")
        source = position.get("source", "MANUAL")
        legs = position.get("legs", [])
        entry_spot = float(position.get("entry_spot", spot) or spot)

        if not legs:
            return {
                "ok": False,
                "position_id": pos_id,
                "name": name,
                "phase": "EMPTY",
                "guidance_text": "No active legs found in position.",
                "badge_color": "#94a3b8"
            }

        # ── 1. Primary Leg Telemetry ─────────────────────────────────────────
        primary_leg = legs[0]
        opt_type = primary_leg.get("opt_type") or primary_leg.get("type", "CE")
        strike = float(primary_leg.get("strike", spot))
        action = primary_leg.get("action", "BUY").upper()
        lots = int(primary_leg.get("lots", 1))
        entry_price = float(primary_leg.get("price", primary_leg.get("entry_price", 0.0)))

        # Resolve live price with flexible key matching (float, int, string, composite tuples)
        def _get_chain_price(sub_chain, opt_t, s_val, fallback_p):
            if not sub_chain:
                return fallback_p
            clean_t = "CE" if str(opt_t).strip().upper() in ("CE", "CALL") else "PE"
            # 1. Check composite tuple keys
            for key in ((s_val, clean_t), (int(round(s_val)), clean_t), (float(s_val), clean_t)):
                if key in sub_chain and float(sub_chain[key]) > 0:
                    return float(sub_chain[key])
            # 2. Check nested dictionary
            bucket = sub_chain.get(clean_t)
            if isinstance(bucket, dict):
                for key in (s_val, float(s_val), int(round(s_val)), str(int(round(s_val))), str(s_val), f"{s_val:.1f}"):
                    if key in bucket and float(bucket[key]) > 0:
                        return float(bucket[key])
            return fallback_p

        live_price = _get_chain_price(live_chain, opt_type, strike, entry_price)
        if live_price == entry_price and "live_price" in primary_leg:
            live_price = float(primary_leg["live_price"])

        # P&L calculation
        if action == "BUY":
            price_diff = live_price - entry_price
        else:
            price_diff = entry_price - live_price

        leg_pnl = price_diff * lots * self.lot_size
        pnl_pct = (price_diff / entry_price * 100.0) if entry_price > 0 else 0.0

        # Total position P&L across all legs
        total_pnl = leg_pnl
        for extra_leg in legs[1:]:
            e_type = extra_leg.get("opt_type") or extra_leg.get("type", "CE")
            e_strike = float(extra_leg.get("strike", spot))
            e_act = extra_leg.get("action", "BUY").upper()
            e_lots = int(extra_leg.get("lots", 1))
            e_entry = float(extra_leg.get("price", extra_leg.get("entry_price", 0.0)))
            e_live = _get_chain_price(live_chain, e_type, e_strike, e_entry)
            if e_live == e_entry and "live_price" in extra_leg:
                e_live = float(extra_leg["live_price"])
            e_diff = (e_live - e_entry) if e_act == "BUY" else (e_entry - e_live)
            total_pnl += e_diff * e_lots * self.lot_size

        # ── 2. Targets and Stop Loss Levels ──────────────────────────────────
        sl = position.get("sl_premium")
        if sl is None:
            sl = round(entry_price * 0.80, 1)  # Fallback: -20%
        else:
            sl = float(sl)

        targets = position.get("target_premiums") or []
        t1 = float(targets[0]) if len(targets) > 0 else round(entry_price * 1.35, 1)
        t2 = float(targets[1]) if len(targets) > 1 else round(entry_price * 1.70, 1)

        t1_dist_pts = round(t1 - live_price, 1)
        t1_dist_pct = round((t1 - live_price) / live_price * 100.0, 1) if live_price > 0 else 0.0
        sl_dist_pts = round(live_price - sl, 1)
        sl_dist_pct = round((live_price - sl) / live_price * 100.0, 1) if live_price > 0 else 0.0

        # ── 3. Gatekeeper Status ─────────────────────────────────────────────
        gate_allowed = True
        gate_regime = "Open Regime"
        gate_reason = ""
        if gate_result is not None:
            if hasattr(gate_result, "allow_trade"):
                gate_allowed = bool(gate_result.allow_trade)
                gate_regime = str(getattr(gate_result, "regime", gate_regime))
                gate_reason = str(getattr(gate_result, "reason", ""))
            elif isinstance(gate_result, dict):
                gate_allowed = bool(gate_result.get("allow_trade", True))
                gate_regime = str(gate_result.get("regime", gate_regime))
                gate_reason = str(gate_result.get("reason", ""))

        # ── 4. DSP Momentum Status ───────────────────────────────────────────
        dsp_slope = 0.0
        dsp_trigger = "NEUTRAL"
        cog_cross = False
        dominant_cycle = 20
        if dsp_signals:
            dsp_slope = float(dsp_signals.get("ss_slope", 0.0) or 0.0)
            dsp_trigger = str(dsp_signals.get("trigger", "NEUTRAL"))
            dominant_cycle = int(dsp_signals.get("dominant_cycle", 20) or 20)
            cog_val = float(dsp_signals.get("current_cog", 0.0) or 0.0)
            cog_sig = float(dsp_signals.get("current_cog_signal", 0.0) or 0.0)
            cog_cross = (cog_val > cog_sig) if opt_type == "CE" else (cog_val < cog_sig)

        # Directional support check
        dsp_supports = False
        dsp_reversing = False
        if opt_type == "CE":
            if dsp_slope > 0.08 and cog_cross:
                dsp_supports = True
            elif dsp_slope < -0.05 or dsp_trigger == "LONG_PUT":
                dsp_reversing = True
        elif opt_type == "PE":
            if dsp_slope < -0.08 and cog_cross:
                dsp_supports = True
            elif dsp_slope > 0.05 or dsp_trigger == "LONG_CALL":
                dsp_reversing = True

        # Track consecutive checks with adverse slope for Early Loss-Cutting
        if dsp_signals:
            slope_is_dead = (opt_type == "CE" and dsp_slope < 0.05) or (opt_type == "PE" and dsp_slope > -0.05)
            if slope_is_dead:
                position["bars_slope_against"] = position.get("bars_slope_against", 0) + 1
            elif (opt_type == "CE" and dsp_slope >= 0.08) or (opt_type == "PE" and dsp_slope <= -0.08):
                position["bars_slope_against"] = 0

        # ── 5. Phase Classification ──────────────────────────────────────────
        # Priority order: T2 Hit -> T1 Hit -> SL Breached -> Near T1 -> Near SL -> Gate Closed -> DSP Reversal -> Trending -> Stalling
        phase = "DEVELOPING"
        badge_color = "#00e5ff"
        status_level = "INFO"
        guidance = ""

        if action == "BUY" and live_price >= t2:
            phase = "T2_HIT"
            badge_color = "#ffd54f"
            status_level = "SUCCESS"
            guidance = f"🚀 TARGET 2 RUNNER HIT at ₹{live_price:.1f}! Target 2 (+65-70%) achieved. Close full runner or trail stop tightly to Target 1 (₹{t1:.1f})."
        elif action == "BUY" and live_price >= t1:
            phase = "T1_HIT"
            badge_color = "#00e676"
            status_level = "SUCCESS"
            guidance = f"🎯 TARGET 1 HIT at ₹{live_price:.1f}! Book 50% lots. Trail stop to breakeven (₹{entry_price:.1f}) or lock +15% profit on remainder."
        elif action == "BUY" and live_price <= sl:
            phase = "SL_BREACHED"
            badge_color = "#ff3366"
            status_level = "DANGER"
            guidance = f"🚨 STOP LOSS BREACHED at ₹{live_price:.1f} (SL was ₹{sl:.1f}). Execute hard exit immediately to preserve capital."
        elif action == "BUY" and live_price >= t1 * 0.95:
            phase = "NEAR_T1"
            badge_color = "#00e676"
            status_level = "SUCCESS"
            guidance = f"🟢 Approaching Target 1 ({t1_dist_pts:+.1f} pts away). Prepare to book partial profits. Do not let this green trade turn red."
        elif action == "BUY" and live_price <= sl * 1.04:
            phase = "NEAR_SL"
            badge_color = "#ff3366"
            status_level = "WARNING"
            guidance = f"⚠️ Near Stop Loss (only {sl_dist_pts:.1f} pts cushion remaining). Observe 9-EMA price action. Do not widen stop loss."
        elif action == "BUY" and session_window == "DEAD_ZONE_FREEZE" and pnl_pct < 0:
            phase = "DEAD_ZONE_CUT"
            badge_color = "#ef4444"
            status_level = "DANGER"
            guidance = f"🛑 DEAD ZONE FREEZE (11:30–13:00) reached with open loss ({pnl_pct:+.1f}%). Mid-day theta burn accelerates. CUT POSITION to preserve capital."
        elif action == "BUY" and (
            (opt_type == "CE" and dsp_slope < 0.05) or (opt_type == "PE" and dsp_slope > -0.05)
        ) and pnl_pct < 0 and position.get("bars_slope_against", 0) >= 2:
            phase = "SLOPE_DEAD"
            badge_color = "#ff1744"
            status_level = "DANGER"
            guidance = f"🛑 SLOPE DEAD for 2+ checks ({dsp_slope:+.3f}). Momentum impulse has completely evaporated. CUT POSITION NOW at {pnl_pct:+.1f}% before theta eats remaining premium!"
        elif not gate_allowed:
            phase = "GATE_CLOSED"
            badge_color = "#ffd54f"
            status_level = "WARNING"
            guidance = f"🔴 Microstructure Gate flipped to BLOCKED ({gate_regime}). Dealer hedging has turned adverse ({gate_reason}). Protect open gains."
        elif dsp_reversing:
            if pnl_pct <= 0:
                phase = "MOMENTUM_INVALIDATED"
                badge_color = "#d50000"
                status_level = "DANGER"
                guidance = f"🚨 MOMENTUM INVALIDATED (Slope: {dsp_slope:+.4f}, Trigger: {dsp_trigger}). Fast market structure has failed. CUT IMMEDIATELY at small loss ({pnl_pct:+.1f}%) to prevent full stop-loss!"
            else:
                phase = "MOMENTUM_EXHAUSTION"
                badge_color = "#ff9100"
                status_level = "WARNING"
                guidance = f"⚠️ Momentum Exhaustion detected with open profit ({pnl_pct:+.1f}%). Cycle momentum is rolling over. Lock profits or trail stop to breakeven immediately."
        elif dsp_supports and pnl_pct > 0:
            phase = "TRENDING"
            badge_color = "#00e676"
            status_level = "SUCCESS"
            guidance = f"🟢 Momentum intact! Ehlers SuperSmoother slope {dsp_slope:+.3f} in favor. Price trending nicely toward T1 (₹{t1:.1f}). Hold position."
        elif abs(dsp_slope) < 0.12 and abs(pnl_pct) < 6.0:
            phase = "STALLING"
            badge_color = "#ffd54f"
            status_level = "WARNING"
            guidance = f"⚠️ Momentum slowing (Slope: {dsp_slope:+.3f}). Position consolidating around entry. Watch for 9-EMA breakdown or breakout."
        else:
            phase = "DEVELOPING"
            badge_color = "#00e5ff"
            status_level = "INFO"
            guidance = f"Trade developing. Spot: {spot:.1f} (Entry: {entry_spot:.1f}). Monitoring momentum slope and wall proximity."

        # ── 6. Action Suggestions & Capabilities ─────────────────────────────
        actions = []
        can_trail_be = pnl_pct >= 5.0 and sl < entry_price
        can_mark_t1 = live_price >= t1 * 0.98 and not position.get("target_1_hit", False)
        can_exit_now = True

        if can_trail_be:
            actions.append({
                "action": "tighten_be",
                "label": "🛡️ Trail SL to Breakeven",
                "target_sl": round(entry_price * 1.02, 1),
                "description": f"Move stop loss from ₹{sl:.1f} to ₹{entry_price * 1.02:.1f} (entry + 2% cushion)"
            })

        if can_mark_t1:
            actions.append({
                "action": "mark_t1",
                "label": "🎯 Mark T1 Hit & Trail",
                "target_sl": round(entry_price * 1.10, 1),
                "description": "Mark T1 achieved, book 50% and trail SL to lock +10%"
            })

        actions.append({
            "action": "exit",
            "label": "🚨 Market Exit Now",
            "description": f"Close entire position at current market price (P&L: ₹{total_pnl:+.0f})"
        })

        # Spot movement relative to entry
        spot_move = round(spot - entry_spot, 1)
        spot_move_pct = round((spot - entry_spot) / entry_spot * 100.0, 2) if entry_spot > 0 else 0.0

        return {
            "ok": True,
            "position_id": pos_id,
            "strategy_name": name,
            "source": source,
            "phase": phase,
            "status_level": status_level,
            "badge_color": badge_color,
            "guidance_text": guidance,
            "primary_leg": {
                "strike": strike,
                "opt_type": opt_type,
                "action": action,
                "lots": lots,
                "entry_price": entry_price,
                "live_price": round(live_price, 1),
                "leg_pnl": round(leg_pnl, 1),
                "pnl_pct": round(pnl_pct, 1)
            },
            "total_pnl": round(total_pnl, 1),
            "pnl_pct": round(pnl_pct, 1),
            "spot": round(spot, 1),
            "entry_spot": round(entry_spot, 1),
            "spot_move": spot_move,
            "spot_move_pct": spot_move_pct,
            "levels": {
                "entry": entry_price,
                "target_1": t1,
                "target_2": t2,
                "stop_loss": sl,
                "dist_t1_pts": t1_dist_pts,
                "dist_t1_pct": t1_dist_pct,
                "dist_sl_pts": sl_dist_pts,
                "dist_sl_pct": sl_dist_pct
            },
            "gate": {
                "allowed": gate_allowed,
                "regime": gate_regime,
                "reason": gate_reason
            },
            "dsp": {
                "slope": round(dsp_slope, 4),
                "trigger": dsp_trigger,
                "supports": dsp_supports,
                "reversing": dsp_reversing,
                "dominant_cycle": dominant_cycle,
                "cog_cross": cog_cross
            },
            "actions": actions,
            "flags": {
                "can_trail_be": can_trail_be,
                "can_mark_t1": can_mark_t1,
                "target_1_hit": bool(position.get("target_1_hit", False)),
                "target_2_hit": bool(position.get("target_2_hit", False)),
                "sl_hit": bool(position.get("sl_hit", False))
            }
        }
