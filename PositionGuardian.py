"""
PositionGuardian.py
===================
Automated Background Position Guardian for F-Intel.

Runs continuously in the DataServer poll loop to protect capital and lock in gains:
  1. Stop-Loss Protection: Hard SL breach (live_price <= sl)
  2. Early Loss Cutting:
     - SLOPE_DEAD: Adverse DSP slope for 2+ consecutive checks with open loss
     - MOMENTUM_INVALIDATED: Faster cycle/momentum reversal with open loss
     - DEAD_ZONE_CUT: Dead zone (11:30–13:00) with open loss
  3. Dynamic Trailing:
     - Auto-trails SL to Breakeven (+2% cushion) when Target 1 is approached/hit
  4. Auto-Pilot Mode:
     - When ENABLED: Automatically executes exit in PortfolioManager without delay
     - When DISABLED: Dispatches high-urgency sirens, Telegram alerts, and flashes 1-click cut button on UI
"""

import logging
import time
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("PositionGuardian")

class PositionGuardian:
    """
    Background guardian evaluating all active portfolio positions on live ticks.
    """

    def __init__(self, auto_pilot: bool = False):
        self.auto_pilot: bool = auto_pilot
        self._last_alert_ts: Dict[str, float] = {}  # pos_id -> last alert timestamp
        self._alert_cooldown_secs: float = 60.0     # 60s cooldown per position for non-exit guidance

    def get_auto_pilot(self) -> bool:
        return self.auto_pilot

    def set_auto_pilot(self, enabled: bool) -> bool:
        self.auto_pilot = bool(enabled)
        logger.info(f"[PositionGuardian] Auto-Pilot set to: {self.auto_pilot}")
        return self.auto_pilot

    def evaluate_active_positions(
        self,
        portfolio_mgr: Any,
        live_tracker: Any,
        spot: float,
        gate_res: Optional[Any] = None,
        dsp_res: Optional[Dict[str, Any]] = None,
        live_chain: Optional[Dict[str, Any]] = None,
        session_window: str = "",
        hub: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Evaluates all active positions, executes auto-trails and auto-exits if enabled,
        and returns enriched analysis records for WebSocket streaming.
        """
        if not portfolio_mgr or not live_tracker:
            return []

        active_positions = list(portfolio_mgr.data.get("active", []))
        if not active_positions:
            return []

        results = []
        now_ts = time.time()

        for pos in active_positions:
            pos_id = pos.get("id")
            if not pos_id:
                continue

            try:
                # 1. Evaluate position telemetry via LiveTradeTracker
                analysis = live_tracker.evaluate_position(
                    position=pos,
                    spot=spot,
                    gate_result=gate_res,
                    dsp_signals=dsp_res,
                    live_chain=live_chain,
                    session_window=session_window
                )
                if not analysis.get("ok"):
                    continue

                phase = str(analysis.get("phase", "DEVELOPING"))
                live_price = float(analysis.get("primary_leg", {}).get("live_price", 0.0))
                pnl_pct = float(analysis.get("pnl_pct", 0.0))
                entry_price = float(analysis.get("primary_leg", {}).get("entry_price", live_price))
                levels = analysis.get("levels", {})
                t1 = float(levels.get("target_1", 0.0) or 0.0)
                sl = float(levels.get("stop_loss", 0.0) or 0.0)
                strat_name = pos.get("name", "Option Strategy")

                # 2. Dynamic Trailing SL Automation
                # When price hits/approaches T1 (>= 98% of T1) and SL is below entry + 2%, auto-trail to BE+2%
                be_level = round(entry_price * 1.02, 1)
                can_auto_trail = (
                    t1 > 0
                    and live_price >= (t1 * 0.98)
                    and sl < be_level
                    and pnl_pct >= 5.0
                )
                if can_auto_trail:
                    portfolio_mgr.mark_target_hit(pos_id, target_index=1, trail_sl=be_level)
                    logger.info(f"[PositionGuardian] 🛡️ AUTO-TRAIL: {strat_name} ({pos_id}) SL trailed from ₹{sl} to ₹{be_level} (Breakeven + 2%)")
                    analysis["sl"] = be_level
                    if "levels" in analysis:
                        analysis["levels"]["stop_loss"] = be_level
                    analysis["guidance_text"] = f"🛡️ TARGET 1 ACHIEVED! Stop-Loss automatically trailed to ₹{be_level} (Breakeven + 2%). Risk is zeroed!"

                    if hub and hasattr(hub, 'broadcast'):
                        hub.broadcast({
                            "type": "position_sl_trailed",
                            "payload": {
                                "pos_id": pos_id,
                                "name": strat_name,
                                "new_sl": be_level,
                                "live_price": live_price,
                                "pnl_pct": pnl_pct
                            }
                        })

                # 3. Exit Condition Checks
                is_hard_sl = (phase in ("STOPPED_OUT", "SL_BREACHED") or (sl > 0 and live_price <= sl))
                is_slope_dead = (phase == "SLOPE_DEAD")
                is_mom_invalidated = (phase == "MOMENTUM_INVALIDATED")
                is_dead_zone = (phase == "DEAD_ZONE_CUT")

                should_exit = is_hard_sl or is_slope_dead or is_mom_invalidated or is_dead_zone
                exit_reason = phase

                if should_exit:
                    if self.auto_pilot or pos.get("auto_pilot", False):
                        # ── AUTO-PILOT EXECUTION ──
                        pos["exit_reason"] = exit_reason
                        exited_pos = portfolio_mgr.exit_position(pos_id, live_chain)
                        realized_pnl = exited_pos.get("realized_pnl", 0.0) if exited_pos else 0.0
                        logger.warning(
                            f"[PositionGuardian] 🚨 AUTO-EXIT TRIGGERED: {strat_name} ({pos_id}) "
                            f"exited at ₹{live_price} | Reason: {exit_reason} | P&L: ₹{realized_pnl:+.1f} ({pnl_pct:+.1f}%)"
                        )

                        # Fire Alert
                        try:
                            from AlertDispatcher import fire as _ad_fire
                            _ad_fire(
                                "PositionGuardian", "CRITICAL",
                                f"🚨 AUTO-EXIT: {strat_name}",
                                f"Position closed at ₹{live_price:.1f} ({pnl_pct:+.1f}%) | Reason: {exit_reason} | P&L: ₹{realized_pnl:+.0f}",
                                data={"position_id": pos_id, "reason": exit_reason, "pnl": realized_pnl}
                            )
                        except Exception:
                            pass

                        # Update SignalMemory
                        try:
                            from SignalMemory import SignalMemory
                            SignalMemory().update_signal_state(
                                signal_id=pos.get("signal_id", pos_id),
                                outcome="LOSS" if realized_pnl < 0 else "WIN",
                                pnl=realized_pnl
                            )
                        except Exception:
                            pass

                        if hub and hasattr(hub, 'broadcast'):
                            hub.broadcast({
                                "type": "position_auto_exited",
                                "payload": {
                                    "pos_id": pos_id,
                                    "name": strat_name,
                                    "exit_price": live_price,
                                    "realized_pnl": realized_pnl,
                                    "pnl_pct": pnl_pct,
                                    "reason": exit_reason
                                }
                            })
                        analysis["status"] = "CLOSED"
                        analysis["exit_reason"] = exit_reason
                    else:
                        # ── MANUAL NOTIFICATION MODE (High Urgency) ──
                        last_alert = self._last_alert_ts.get(pos_id, 0.0)
                        if (now_ts - last_alert) >= self._alert_cooldown_secs:
                            self._last_alert_ts[pos_id] = now_ts
                            try:
                                from AlertDispatcher import fire as _ad_fire
                                _ad_fire(
                                    "PositionGuardian", "CRITICAL",
                                    f"⚠️ ACTION REQUIRED: {exit_reason} on {strat_name}",
                                    f"{analysis.get('guidance_text')} | Live: ₹{live_price:.1f} ({pnl_pct:+.1f}%)",
                                    data={"position_id": pos_id, "reason": exit_reason, "action_suggested": "EXIT"}
                                )
                            except Exception:
                                pass

                results.append(analysis)

            except Exception as _p_err:
                logger.error(f"[PositionGuardian] Error evaluating position {pos.get('id')}: {_p_err}")

        # Broadcast real-time position tracker updates to UI
        if results and hub and hasattr(hub, 'broadcast'):
            try:
                hub.broadcast({
                    "type": "position_tracker_update",
                    "payload": results
                })
            except Exception:
                pass

        return results


# Global singleton instance
_position_guardian_instance: Optional[PositionGuardian] = None

def get_position_guardian(auto_pilot: bool = False) -> PositionGuardian:
    global _position_guardian_instance
    if _position_guardian_instance is None:
        _position_guardian_instance = PositionGuardian(auto_pilot=auto_pilot)
    return _position_guardian_instance
