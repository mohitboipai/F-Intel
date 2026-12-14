"""
SignalMemory.py — Shared Signal Memory & Context Layer
=======================================================
Persists all trading signals to market_memory.json so every
module can see what other modules have recommended, detect
clashes, and track whether those predictions came true.

Usage:
    from SignalMemory import SignalMemory
    mem = SignalMemory()

    # Log a recommendation
    sig_id = mem.log_signal("OptionBuyerAdvisor", {
        "direction": "BULLISH",
        "action": "BUY 25700 CE",
        "entry": 88.50,
        "sl_premium": 44.25,
        "sl_spot": 25415,
        "t1_spot": 25600,
        "t2_spot": 25745,
        "score": 73.0,
        "atm_iv": 11.9,
        "consensus_rv": 15.2,
        "vrp": -3.3,
    }, spot=25466, expiry="2026-02-27")

    # Auto-check outcomes
    mem.check_signal_outcomes(current_spot)

    # Show full brief in console
    mem.print_brief(current_spot)

    # Update rolling market context (called by each module)
    mem.update_context({"regime": "UNDERPRICED", "vrp": -3.3, ...})
"""

import os
import json
import re
import uuid
import threading
from datetime import datetime
from typing import Optional


MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "market_memory.json")
SIGNALS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signals_memory.json")
MAX_HISTORY = 5000   # Retain all historical signals (up to 5000)


class SignalMemory:

    # ─────────────────────────────────────────────────────────────────
    # INIT / LOAD / SAVE
    # ─────────────────────────────────────────────────────────────────

    def __init__(self, memory_file: str = MEMORY_FILE, signals_file: str = SIGNALS_FILE):
        self.memory_file = memory_file
        self.signals_file = signals_file
        self._lock = threading.Lock()
        self._data = self._load()
        try:
            self._last_sig_mtime = os.path.getmtime(self.signals_file) if os.path.exists(self.signals_file) else 0.0
        except Exception:
            self._last_sig_mtime = 0.0

    def _sync(self):
        """Reload from disk if signals_memory.json was updated."""
        try:
            if os.path.exists(self.signals_file):
                mtime = os.path.getmtime(self.signals_file)
                if not hasattr(self, '_last_sig_mtime') or mtime > getattr(self, '_last_sig_mtime', 0.0):
                    fresh = self._load()
                    with self._lock:
                        self._data["active_signals"] = fresh.get("active_signals", [])
                        self._data["resolved_signals"] = fresh.get("resolved_signals", [])
                        self._data["conflicts"] = fresh.get("conflicts", [])
                        self._last_sig_mtime = mtime
        except Exception:
            pass

    def _load(self) -> dict:
        data = self._empty_store()
        # 1. Load context from market_memory.json if it exists
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, 'r', encoding='utf-8') as f:
                    m = json.load(f)
                    if isinstance(m, dict):
                        data["context"] = m.get("context", data["context"])
            except Exception:
                pass

        # 2. Load authoritative signals & conflicts from signals_memory.json
        if os.path.exists(self.signals_file):
            try:
                with open(self.signals_file, 'r', encoding='utf-8') as f:
                    s = json.load(f)
                    if isinstance(s, dict):
                        data["active_signals"] = s.get("active_signals", [])
                        data["resolved_signals"] = s.get("resolved_signals", [])
                        data["conflicts"] = s.get("conflicts", [])
            except Exception:
                pass
        elif os.path.exists(self.memory_file):
            # Fallback migration from legacy market_memory.json
            try:
                with open(self.memory_file, 'r', encoding='utf-8') as f:
                    m = json.load(f)
                    if isinstance(m, dict):
                        data["active_signals"] = m.get("active_signals", [])
                        data["resolved_signals"] = m.get("resolved_signals", [])
                        data["conflicts"] = m.get("conflicts", [])
            except Exception:
                pass

        return data

    def _save(self):
        with self._lock:
            try:
                # 1. Save authoritative signals and conflicts to signals_memory.json
                sig_store = {
                    "schema_version": 2,
                    "last_updated": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    "active_signals": self._data.get("active_signals", []),
                    "resolved_signals": self._data.get("resolved_signals", [])[-MAX_HISTORY:],
                    "conflicts": self._data.get("conflicts", [])[-50:]
                }
                with open(self.signals_file, 'w', encoding='utf-8') as f:
                    json.dump(sig_store, f, indent=2, default=str)
                self._last_sig_mtime = os.path.getmtime(self.signals_file)

                # 2. Also write to market_memory.json for backward compatibility
                try:
                    with open(self.memory_file, 'w', encoding='utf-8') as f:
                        json.dump(self._data, f, indent=2, default=str)
                except Exception:
                    pass
            except Exception as e:
                print(f"  [SignalMemory] Save error: {e}")


    @staticmethod
    def _empty_store() -> dict:
        return {
            "schema_version": 2,
            "active_signals": [],
            "resolved_signals": [],
            "conflicts": [],
            "context": {
                "last_updated": None,
                "spot": 0,
                "regime": None,
                "vrp": None,
                "gex_regime": None,
                "explosion_score": None,
                "explosion_direction": None,
                "atm_iv": None,
                "rv_5d": None,
                "rv_20d": None,
                "consensus_rv": None,
            }
        }

    # ─────────────────────────────────────────────────────────────────
    # CONFLICT MANAGEMENT & VALIDATION
    # ─────────────────────────────────────────────────────────────────

    def can_emit_signal(self, candidate: dict) -> tuple[bool, str, Optional[dict]]:
        """
        Conflict Prevention Engine:
        Evaluates whether a candidate signal can be emitted or if it conflicts
        with an active signal that is currently in progress.

        Rules:
        1. Trade Type Awareness: Distinguishes OPTION_BUY vs OPTION_SELL vs SPREAD.
        2. Directional Conflict (Buyers): If an active buyer signal exists in the OPPOSITE direction
           (e.g., active is BUY CE, incoming is BUY PE), BLOCK the new signal
           until the active position hits its Stop Loss or resolves.
        3. Strike Collision (Cross-Type): If an active Option Seller is shorting strike K,
           an Option Buyer trying to BUY that exact strike is BLOCKED due to direct thesis clash.
        4. Option Selling Coexistence: Delta-neutral / Theta selling (Strangles, Condors)
           can coexist with directional momentum buyers on different strikes.
        5. Duplicate Filter: If an active signal exists in the SAME trade_type & strike/action,
           mark as ALIGNED_UPDATE to refresh telemetry instead of duplicating trades.
        """
        self._sync()
        active = self._data.get("active_signals", [])
        cand_act = (candidate.get("action") or "").upper()
        cand_trade_type = (candidate.get("trade_type") or ("OPTION_SELL" if "SELL" in cand_act else "OPTION_BUY")).upper()
        cand_dir = (candidate.get("direction") or "").upper()
        cand_strike = float(candidate.get("strike", 0.0) or 0.0)

        # Disambiguate candidate direction based on trade type
        if cand_trade_type == "OPTION_BUY":
            if "CE" in cand_act or "CALL" in cand_act or cand_dir in ("BULLISH", "UPSIDE"):
                cand_dir = "BULLISH"
            elif "PE" in cand_act or "PUT" in cand_act or cand_dir in ("BEARISH", "DOWNSIDE"):
                cand_dir = "BEARISH"
        elif cand_trade_type in ("OPTION_SELL", "SPREAD"):
            if "STRANGLE" in cand_act or "CONDOR" in cand_act or cand_dir == "NEUTRAL":
                cand_dir = "NEUTRAL"
            elif ("SELL" in cand_act and "CE" in cand_act) or "BEAR" in cand_act:
                cand_dir = "BEARISH"
            elif ("SELL" in cand_act and "PE" in cand_act) or "BULL" in cand_act:
                cand_dir = "BULLISH"
            elif not cand_dir:
                cand_dir = "NEUTRAL"

        for sig in active:
            s = sig.get("signal", {})
            act_act = (s.get("action") or "").upper()
            act_trade_type = (s.get("trade_type") or ("OPTION_SELL" if "SELL" in act_act else "OPTION_BUY")).upper()
            act_dir = (s.get("direction") or "").upper()
            act_strike = float(s.get("strike", 0.0) or 0.0)

            # Disambiguate active direction
            if act_trade_type == "OPTION_BUY":
                if "CE" in act_act or "CALL" in act_act or act_dir in ("BULLISH", "UPSIDE"):
                    act_dir = "BULLISH"
                elif "PE" in act_act or "PUT" in act_act or act_dir in ("BEARISH", "DOWNSIDE"):
                    act_dir = "BEARISH"
            elif act_trade_type in ("OPTION_SELL", "SPREAD"):
                if "STRANGLE" in act_act or "CONDOR" in act_act or act_dir == "NEUTRAL":
                    act_dir = "NEUTRAL"
                elif ("SELL" in act_act and "CE" in act_act) or "BEAR" in act_act:
                    act_dir = "BEARISH"
                elif ("SELL" in act_act and "PE" in act_act) or "BULL" in act_act:
                    act_dir = "BULLISH"
                elif not act_dir:
                    act_dir = "NEUTRAL"

            # ── 1. Cross-Strategy Direct Strike Collision (Buyer buying what Seller is selling) ──
            if cand_strike > 0 and act_strike > 0 and abs(cand_strike - act_strike) < 1.0:
                if (cand_trade_type == "OPTION_BUY" and act_trade_type == "OPTION_SELL") or (cand_trade_type == "OPTION_SELL" and act_trade_type == "OPTION_BUY"):
                    reason = (f"Strike Conflict Blocked: Candidate {cand_trade_type} ({candidate.get('action') or cand_act}) "
                              f"clashes with active {act_trade_type} ({s.get('action') or act_act}) on exact strike {cand_strike:.0f}.")
                    conflict_record = {
                        "id": str(uuid.uuid4())[:8],
                        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        "candidate_action": candidate.get("action", cand_act),
                        "candidate_direction": cand_dir,
                        "candidate_trade_type": cand_trade_type,
                        "candidate_strategy": candidate.get("strategy_id", "STRATEGY"),
                        "blocked_by_id": sig.get("id"),
                        "blocked_by_action": s.get("action", act_act),
                        "blocked_by_direction": act_dir,
                        "blocked_by_trade_type": act_trade_type,
                        "conflict_type": "STRIKE_COLLISION",
                        "reason": reason
                    }
                    conflicts = self._data.setdefault("conflicts", [])
                    conflicts.append(conflict_record)
                    if len(conflicts) > 50:
                        self._data["conflicts"] = conflicts[-50:]
                    self._save()
                    return False, reason, sig

            # ── 2. Direct Directional Conflict between Option Buyers ──
            if cand_trade_type == "OPTION_BUY" and act_trade_type == "OPTION_BUY":
                if (cand_dir == "BULLISH" and act_dir == "BEARISH") or (cand_dir == "BEARISH" and act_dir == "BULLISH"):
                    reason = (f"Directional Conflict Blocked: Active {s.get('action') or act_dir} (ID: {sig.get('id')}) "
                              f"is in progress. Opposite {candidate.get('action') or cand_dir} signal rejected to prevent conflicting positions.")
                    conflict_record = {
                        "id": str(uuid.uuid4())[:8],
                        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        "candidate_action": candidate.get("action", cand_act),
                        "candidate_direction": cand_dir,
                        "candidate_trade_type": cand_trade_type,
                        "candidate_strategy": candidate.get("strategy_id", "STRATEGY"),
                        "blocked_by_id": sig.get("id"),
                        "blocked_by_action": s.get("action", act_act),
                        "blocked_by_direction": act_dir,
                        "blocked_by_trade_type": act_trade_type,
                        "conflict_type": "DIRECTIONAL_CONTRADICTION",
                        "reason": reason
                    }
                    conflicts = self._data.setdefault("conflicts", [])
                    conflicts.append(conflict_record)
                    if len(conflicts) > 50:
                        self._data["conflicts"] = conflicts[-50:]
                    self._save()
                    return False, reason, sig

            # ── 2b. Cross-Type Directional Cannibalization (Naked Seller vs Active Buyer) ──
            if cand_trade_type == "OPTION_SELL" and act_trade_type == "OPTION_BUY":
                if ("CE" in cand_act and act_dir == "BULLISH" and "STRANGLE" not in cand_act and "CONDOR" not in cand_act) or \
                   ("PE" in cand_act and act_dir == "BEARISH" and "STRANGLE" not in cand_act and "CONDOR" not in cand_act):
                    reason = (f"Directional Cannibalization Blocked: Candidate naked {cand_act} directly opposes active "
                              f"{act_trade_type} {act_act} ({act_dir} run in progress). Stand aside.")
                    conflict_record = {
                        "id": str(uuid.uuid4())[:8],
                        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        "candidate_action": candidate.get("action", cand_act),
                        "candidate_direction": cand_dir,
                        "candidate_trade_type": cand_trade_type,
                        "candidate_strategy": candidate.get("strategy_id", "STRATEGY"),
                        "blocked_by_id": sig.get("id"),
                        "blocked_by_action": s.get("action", act_act),
                        "blocked_by_direction": act_dir,
                        "blocked_by_trade_type": act_trade_type,
                        "conflict_type": "DIRECTIONAL_CANNIBALIZATION",
                        "reason": reason
                    }
                    conflicts = self._data.setdefault("conflicts", [])
                    conflicts.append(conflict_record)
                    if len(conflicts) > 50:
                        self._data["conflicts"] = conflicts[-50:]
                    self._save()
                    return False, reason, sig

            # ── 3. Same-Strategy Corridor Shift or Parameter Rebalance ──
            cand_strat = candidate.get("strategy_id")
            act_strat = s.get("strategy_id")
            if cand_strat and act_strat and cand_strat == act_strat:
                if cand_act == act_act or (cand_strike == act_strike and cand_dir == act_dir):
                    return True, "ALIGNED_UPDATE", sig
                else:
                    # Same strategy rebalancing into new strikes/parameters:
                    # Retire existing signal cleanly so new setup can deploy without clash
                    cur_p = float(s.get("current_price", s.get("entry_price", 0)))
                    ent_p = float(s.get("entry_price", 0))
                    pnl_change = round(ent_p - cur_p, 2) if (act_trade_type == "OPTION_SELL") else round(cur_p - ent_p, 2)
                    self.resolve_signal(sig["id"], {
                        "hit_sl": False, "hit_t1": False, "hit_t2": False,
                        "exit_price": cur_p, "spot_at_exit": candidate.get("spot", 0),
                        "pnl_pts": pnl_change,
                        "status": "STRATEGY_UPDATED",
                        "reason": f"Strategy parameters rebalanced: {act_act} shifted to {cand_act}"
                    })
                    continue

            # ── 3b. Duplicate / Aligned update check across same strike & direction ──
            if cand_act and act_act and (cand_act == act_act or (cand_trade_type == act_trade_type and cand_strike == act_strike and cand_dir == act_dir)):
                return True, "ALIGNED_UPDATE", sig

        return True, "OK", None

    # ─────────────────────────────────────────────────────────────────
    # STRATEGY SIGNAL LOGGING
    # ─────────────────────────────────────────────────────────────────

    def log_strategy_signal(self,
                            strategy_id: str,
                            strategy_name: str,
                            action: str,
                            direction: str,
                            strike: float,
                            option_type: str,
                            entry_price: float,
                            sl_premium: float,
                            t1_premium: float,
                            t2_premium: float,
                            confluence_score: float = 60.0,
                            spot: float = 0.0,
                            expiry: str = "",
                            metadata: Optional[dict] = None,
                            force: bool = False,
                            trade_type: str = "OPTION_BUY") -> tuple[Optional[str], bool, str]:
        """
        Registers a structured, backtested strategy signal into persistent memory
        with full conflict prevention, trade_type classification, and state validation.
        """
        cand = {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "trade_type": trade_type.upper(),
            "action": action,
            "direction": direction,
            "strike": float(strike),
            "entry": float(entry_price)
        }
        if not force:
            allowed, reason, conflict_sig = self.can_emit_signal(cand)
            if not allowed:
                return None, False, reason
            if reason == "ALIGNED_UPDATE" and conflict_sig:
                # Update existing signal in-place with all updated parameters
                sig_obj = conflict_sig["signal"]
                sig_obj["current_price"] = float(entry_price)
                sig_obj["sl_premium"] = float(sl_premium)
                sig_obj["t1_premium"] = float(t1_premium)
                sig_obj["t2_premium"] = float(t2_premium)
                sig_obj["score"] = float(confluence_score)
                sig_obj["confluence_score"] = float(confluence_score)
                if metadata:
                    sig_obj.setdefault("metadata", {}).update(metadata)
                conflict_sig["timestamp"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                self._save()
                return conflict_sig["id"], True, "Existing aligned signal updated in-place"

        # Extract CE/PE strikes if multi-leg
        ce_stk_val = float((metadata or {}).get("ce_strike") or 0.0)
        pe_stk_val = float((metadata or {}).get("pe_strike") or 0.0)
        if ce_stk_val <= 0 or pe_stk_val <= 0:
            m_ce = re.search(r'(\d{5})\s*CE', action, re.IGNORECASE)
            m_pe = re.search(r'(\d{5})\s*PE', action, re.IGNORECASE)
            if m_ce: ce_stk_val = float(m_ce.group(1))
            if m_pe: pe_stk_val = float(m_pe.group(1))

        sig_payload = {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "trade_type": trade_type.upper(),
            "action": action,
            "direction": direction.upper(),
            "strike": float(strike),
            "ce_strike": ce_stk_val,
            "pe_strike": pe_stk_val,
            "option_type": option_type.upper(),
            "entry": float(entry_price),
            "entry_price": float(entry_price),
            "current_price": float(entry_price),
            "sl_premium": float(sl_premium),
            "t1_premium": float(t1_premium),
            "t2_premium": float(t2_premium),
            "trailing_sl": float(sl_premium),
            "score": float(confluence_score),
            "confluence_score": float(confluence_score),
            "status": "ACTIVE",
            "metadata": metadata or {}
        }
        sig_id = self.log_signal(source=strategy_id, signal=sig_payload, spot=spot, expiry=expiry)
        return sig_id, True, "Signal registered successfully into memory"

    def log_signal(self, source: str, signal: dict,
                   spot: float = 0, expiry: str = "") -> str:
        """
        Persist a new signal recommendation.
        Returns the signal_id (UUID) for later resolution.
        """
        sig_id = str(uuid.uuid4())[:8]
        entry = {
            "id":          sig_id,
            "timestamp":   datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "source":      source,
            "spot_at_log": spot,
            "expiry":      expiry,
            "signal":      signal,
            "outcome": {
                "resolved":       False,
                "spot_at_exit":   None,
                "exit_price":     None,
                "hit_t1":         False,
                "hit_t2":         False,
                "hit_sl":         False,
                "pnl_pts":        None,
                "roi_pct":        None,
                "resolved_at":    None,
                "reason":         ""
            }
        }
        self._data["active_signals"].append(entry)
        self._save()
        try:
            from HistoricalDataWriter import get_writer
            get_writer().push_signal({
                "signal_id": sig_id,
                "source": source,
                "direction": signal.get("direction", ""),
                "action": signal.get("action", ""),
                "strike": float(signal.get("strike", 0.0) or 0.0),
                "entry_price": float(signal.get("entry", 0.0) or 0.0),
                "sl_spot": float(signal.get("sl_spot", 0.0) or 0.0),
                "t1_spot": float(signal.get("t1_spot", 0.0) or 0.0),
                "t2_spot": float(signal.get("t2_spot", 0.0) or 0.0),
                "score": float(signal.get("score", 0.0) or 0.0),
                "status": "ACTIVE",
                "outcome_pnl": 0.0,
                "context": signal
            })
        except Exception:
            pass
        return sig_id

    def resolve_signal(self, sig_id: str, outcome: dict):
        """Mark a signal as resolved with its outcome."""
        for sig in list(self._data["active_signals"]):
            if sig["id"] == sig_id:
                sig["outcome"].update(outcome)
                sig["outcome"]["resolved"]    = True
                sig["outcome"]["resolved_at"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                sig["outcome"]["generated_at"] = sig.get("timestamp") or sig.get("signal", {}).get("timestamp", "")
                try:
                    t_gen_str = sig["outcome"]["generated_at"]
                    if t_gen_str:
                        t_gen = datetime.strptime(t_gen_str, '%Y-%m-%d %H:%M:%S')
                        sig["outcome"]["duration_sec"] = max(0, int((datetime.now() - t_gen).total_seconds()))
                except Exception:
                    sig["outcome"]["duration_sec"] = 0
                sig["signal"]["status"]       = outcome.get("status", "RESOLVED")
                self._data["resolved_signals"].append(sig)
                self._data["active_signals"].remove(sig)
                # Trim history
                if len(self._data["resolved_signals"]) > MAX_HISTORY:
                    self._data["resolved_signals"] = self._data["resolved_signals"][-MAX_HISTORY:]
                self._save()
                try:
                    from HistoricalDataWriter import get_writer
                    s_data = sig.get("signal", {})
                    pnl = float(outcome.get("pnl_pts", 0.0) or 0.0)
                    status = "HIT_T2" if outcome.get("hit_t2") else ("HIT_T1" if outcome.get("hit_t1") else ("HIT_SL" if outcome.get("hit_sl") else "RESOLVED"))
                    get_writer().push_signal({
                        "signal_id": sig_id,
                        "source": sig.get("source", ""),
                        "direction": s_data.get("direction", ""),
                        "action": s_data.get("action", ""),
                        "strike": float(s_data.get("strike", 0.0) or 0.0),
                        "entry_price": float(s_data.get("entry", 0.0) or 0.0),
                        "sl_spot": float(s_data.get("sl_spot", 0.0) or 0.0),
                        "t1_spot": float(s_data.get("t1_spot", 0.0) or 0.0),
                        "t2_spot": float(s_data.get("t2_spot", 0.0) or 0.0),
                        "score": float(s_data.get("score", 0.0) or 0.0),
                        "status": status,
                        "outcome_pnl": pnl,
                        "context": outcome
                    })
                except Exception:
                    pass
                return

    def update_signal(self, sig_id: str, updates: dict):
        """Update an existing active signal in-place (for dedup)."""
        for sig in self._data["active_signals"]:
            if sig["id"] == sig_id:
                sig["signal"].update(updates)
                sig["timestamp"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                self._save()
                return True
        return False

    def get_last_signal_by_source(self, source: str):
        """Return the most recent active signal from a given source, or None."""
        for sig in reversed(self._data["active_signals"]):
            if sig["source"] == source:
                return sig
        return None

    def get_synthesized_recommendation(self, current_spot: float = 0) -> dict:
        """
        Synthesize all active signals into one coherent recommendation.
        Returns: {bias, confidence, play, risk, details}
        """
        active = self._data["active_signals"]
        ctx    = self.get_context()

        if not active and not ctx.get("regime"):
            return {
                'bias': 'NO DATA',
                'confidence': 'LOW',
                'play': 'Run an analysis module first to generate signals',
                'risk': '─',
                'details': []
            }

        # Count directional votes
        DIRECTION_MAP = {
            "BULLISH": 1, "UPSIDE": 1,
            "BEARISH": -1, "DOWNSIDE": -1,
            "NEUTRAL": 0, "UNCLEAR": 0,
        }
        votes = []
        details = []
        sl_levels = []

        for sig in active:
            s = sig["signal"]
            d_raw = (s.get("direction") or s.get("explosion_direction") or "").upper()
            vote = DIRECTION_MAP.get(d_raw, 0)
            votes.append(vote)
            details.append(f"{sig['source']}: {s.get('action', d_raw)}")

            if s.get("sl_spot"):
                sl_levels.append(float(s["sl_spot"]))

        # Detect signal clashes early for turbulence check
        clashes = self.detect_clashes()

        # Context regime vote
        regime = (ctx.get("regime") or "").upper()
        if regime in ("UNDERPRICED", "SQUEEZE"):
            votes.append(0.5)  # mild buy-vol bias
            details.append(f"Regime: {regime} → BUY VOL edge")
        elif regime in ("OVERPRICED",):
            votes.append(-0.3)
            details.append(f"Regime: {regime} → SELL VOL edge")

        # GEX regime vote
        gex = (ctx.get("gex_regime") or "").upper()
        expl_score = ctx.get("explosion_score") or 0
        expl_dir = (ctx.get("explosion_direction") or "").upper()
        if "SHORT" in gex and expl_score >= 50:
            v = 0.5 if expl_dir == "UPSIDE" else -0.5 if expl_dir == "DOWNSIDE" else 0
            votes.append(v)
            details.append(f"GEX: {gex}, explosion {expl_score}/100 → {expl_dir}")
            
        # VWAP trend vote (added from RealizedVolEngine)
        vwap_dist = ctx.get("vwap_dist")
        if vwap_dist is not None:
            v_vote = 0.4 if vwap_dist > 0 else -0.4
            votes.append(v_vote)
            dir_txt = "BULLISH" if vwap_dist > 0 else "BEARISH"
            details.append(f"Intraday VWAP: Spot is {abs(vwap_dist):.1f} pts {'above' if vwap_dist > 0 else 'below'} ({dir_txt})")

        total = sum(votes)
        n = len(votes) or 1
        
        # Check alignment across technical (VWAP) and Gamma (GEX)
        is_bull_aligned = (total > 1.0 and (vwap_dist is None or vwap_dist > 0) and ("LONG" in gex or ("SHORT" in gex and expl_dir == "UPSIDE")))
        is_bear_aligned = (total < -1.0 and (vwap_dist is None or vwap_dist < 0) and ("SHORT" in gex and expl_dir == "DOWNSIDE"))

        if is_bull_aligned:
            bias = "STRONG BULLISH"
            confidence = "HIGH"
        elif is_bear_aligned:
            bias = "STRONG BEARISH"
            confidence = "HIGH"
        elif total > 0.3:
            bias = "BULLISH"
            confidence = "MEDIUM" if abs(total)/n > 0.3 else "LOW"
        elif total < -0.3:
            bias = "BEARISH"
            confidence = "MEDIUM" if abs(total)/n > 0.3 else "LOW"
        elif clashes:
            bias = "TURBULENCE"
            confidence = "LOW"
        else:
            bias = "NEUTRAL"
            confidence = "LOW"

        # Build play suggestion
        if "BULLISH" in bias:
            play = "BUY CE directional or debit call spread"
            if "STRONG" in bias: play = "HIGH CONVICTION: " + play
            if sl_levels:
                play += f" — SL at {min(sl_levels):.0f}"
        elif "BEARISH" in bias:
            play = "BUY PE directional or debit put spread"
            if "STRONG" in bias: play = "HIGH CONVICTION: " + play
            if sl_levels:
                play += f" — SL at {max(sl_levels):.0f}"
        elif bias == "TURBULENCE":
            play = "Conflicting signals detected. Do not deploy directional trades."
        else:
            play = "Wait for clearer signal alignment or sell premium (iron condor)"

        # Risk
        if clashes:
            risk = f"⚠ {len(clashes)} signal clash(es) — reduce size"
        elif confidence == "HIGH":
            risk = "Controlled — signals aligned"
        else:
            risk = "Moderate — mixed signals"

        return {
            'bias':       bias,
            'confidence': confidence,
            'play':       play,
            'risk':       risk,
            'details':    details,
            'vote_total': round(total, 2),
            'vote_count': n,
        }

    def check_signal_outcomes(self, current_spot: float = 0, live_chain: Optional[dict] = None, spot: Optional[float] = None, **kwargs):
        """
        Auto-evaluates active signals against live market spot & option chain prices.
        Manages real-time lifecycle:
        - Target 1 hit: trails Stop Loss to entry (Breakeven lock!) and keeps runner open.
        - Target 2 hit: full profit take, resolves runner.
        - Stop Loss hit: capital protection exit, resolves trade.
        """
        if spot is not None and current_spot == 0:
            current_spot = float(spot)
        self._sync()
        to_resolve = []
        with self._lock:
            for sig in list(self._data.get("active_signals", [])):
                s = sig.get("signal", {})
                spot_at_log = float(sig.get("spot_at_log", 0) or 0)
                direction = s.get("direction", "").upper()
                raw_opt_type = str(s.get("option_type", "")).upper()
                action_str = str(s.get("action", ""))
                strike = float(s.get("strike", 0.0) or 0.0)
                entry_p = float(s.get("entry_price", s.get("entry", 0.0)) or 0.0)
                sl_p = float(s.get("trailing_sl", s.get("sl_premium", 0.0)) or 0.0)
                t1_p = float(s.get("t1_premium", 0.0) or 0.0)
                t2_p = float(s.get("t2_premium", 0.0) or 0.0)

                # Fallback: extract strike from action string if strike <= 0
                import re
                if strike <= 0 and action_str:
                    stk_match = re.search(r'(\d{5})', action_str)
                    if stk_match:
                        strike = float(stk_match.group(1))

                # Normalize option type
                is_multi_leg = raw_opt_type in ("STRANGLE", "CONDOR", "SPREAD") or "STRANGLE" in action_str or "CONDOR" in action_str
                opt_type = "CE" if raw_opt_type in ("CE", "CALL") else ("PE" if raw_opt_type in ("PE", "PUT") else raw_opt_type)

                # 1. Resolve live price for the option leg(s)
                live_price = entry_p
                found_live = False

                if live_chain:
                    if is_multi_leg:
                        # Extract exact CE and PE strikes for multi-leg strategies (never fallback to mismatched optimal strikes)
                        ce_stk = float(s.get("ce_strike") or 0.0)
                        pe_stk = float(s.get("pe_strike") or 0.0)

                        if ce_stk <= 0 or pe_stk <= 0:
                            m_ce = re.search(r'(\d{5})\s*CE', action_str, re.IGNORECASE)
                            m_pe = re.search(r'(\d{5})\s*PE', action_str, re.IGNORECASE)
                            if m_ce: ce_stk = float(m_ce.group(1))
                            if m_pe: pe_stk = float(m_pe.group(1))

                        if ce_stk <= 0 or pe_stk <= 0:
                            meta = s.get("metadata", {}) or {}
                            safe_model = meta.get("strikes", {}).get("safe") or meta.get("strikes", {}).get("optimal") or {}
                            if ce_stk <= 0: ce_stk = float(safe_model.get("ce_strike") or 0.0)
                            if pe_stk <= 0: pe_stk = float(safe_model.get("pe_strike") or 0.0)

                        ce_ltp = 0.0
                        pe_ltp = 0.0
                        ce_chain = live_chain.get("CE", {}) if isinstance(live_chain.get("CE"), dict) else {}
                        for k in (ce_stk, float(ce_stk), round(ce_stk), str(round(ce_stk)), str(ce_stk)):
                            if k in ce_chain and float(ce_chain[k]) > 0:
                                ce_ltp = float(ce_chain[k])
                                break
                        pe_chain = live_chain.get("PE", {}) if isinstance(live_chain.get("PE"), dict) else {}
                        for k in (pe_stk, float(pe_stk), round(pe_stk), str(round(pe_stk)), str(pe_stk)):
                            if k in pe_chain and float(pe_chain[k]) > 0:
                                pe_ltp = float(pe_chain[k])
                                break

                        # Strict multi-leg validation: Both legs must be live to compute a valid strangle premium!
                        if ce_ltp > 0 and pe_ltp > 0:
                            live_price = round(ce_ltp + pe_ltp, 2)
                            found_live = True
                        else:
                            # Do NOT use partial single-leg sum; keep current tracked price to avoid false Stop Loss spikes
                            live_price = float(s.get("current_price") or entry_p)
                    else:
                        # Single-leg resolution
                        # A. Check composite tuple keys
                        for k in ((strike, opt_type), (round(strike), opt_type), (float(strike), opt_type)):
                            if k in live_chain and float(live_chain[k]) > 0:
                                live_price = float(live_chain[k])
                                found_live = True
                                break

                        # B. Check nested dictionary
                        if not found_live and opt_type in live_chain and isinstance(live_chain[opt_type], dict):
                            sub_chain = live_chain[opt_type]
                            for k in (strike, float(strike), round(strike), str(round(strike)), str(strike), f"{strike:.1f}"):
                                if k in sub_chain and float(sub_chain[k]) > 0:
                                    live_price = float(sub_chain[k])
                                    found_live = True
                                    break

                # Fallback to delta approximation ONLY if live chain was completely unavailable/not provided
                if not found_live and not live_chain and current_spot > 0 and spot_at_log > 0:
                    spot_delta = (current_spot - spot_at_log) if direction == "BULLISH" else (spot_at_log - current_spot)
                    approx_delta = 0.50 if opt_type == "CE" else -0.50
                    raw_p = max(0.5, entry_p + abs(approx_delta) * spot_delta)
                    live_price = round(round(raw_p / 0.05) * 0.05, 2)

                trade_type = (s.get("trade_type") or ("OPTION_SELL" if "SELL" in s.get("action", "").upper() else "OPTION_BUY")).upper()
                is_seller = (trade_type == "OPTION_SELL")

                # PnL & ROI Calculation (Inverted for Option Sellers: decay is profit)
                if is_seller:
                    pnl_pts = round(entry_p - live_price, 2)
                    roi_pct = round((pnl_pts / max(0.5, entry_p)) * 100.0, 1) if entry_p > 0 else 0.0
                else:
                    pnl_pts = round(live_price - entry_p, 2)
                    roi_pct = round((pnl_pts / max(0.5, entry_p)) * 100.0, 1) if entry_p > 0 else 0.0

                s["current_price"] = round(live_price, 2)
                s["unrealized_pnl_pts"] = pnl_pts
                s["unrealized_roi_pct"] = roi_pct

                sl_spot = s.get("sl_spot")
                t1_spot = s.get("t1_spot")
                t2_spot = s.get("t2_spot")

                # Check Stop Loss
                if is_seller:
                    # Seller SL: live price spikes above buyback SL premium
                    sl_hit = (sl_p > 0 and live_price >= sl_p)
                else:
                    # Buyer SL: live price falls below SL premium or spot drops
                    sl_hit = (sl_p > 0 and live_price <= sl_p) or (
                        direction == "BULLISH" and sl_spot and current_spot <= sl_spot
                    ) or (
                        direction == "BEARISH" and sl_spot and current_spot >= sl_spot
                    )

                if sl_hit:
                    outcome = {
                        "hit_sl": True,
                        "hit_t1": bool(sig.get("outcome", {}).get("hit_t1", False)),
                        "hit_t2": False,
                        "exit_price": round(live_price, 2),
                        "spot_at_exit": current_spot,
                        "pnl_pts": pnl_pts,
                        "roi_pct": roi_pct,
                        "status": "STOP_LOSS_HIT",
                        "reason": f"Stop loss hit at ₹{live_price:.1f} (SL was ₹{sl_p:.1f})"
                    }
                    to_resolve.append((sig["id"], outcome))
                    continue

                # ── Early Momentum Invalidation Cuts for Option Buyer Trades ──
                dsp_sig = kwargs.get("dsp_signals")
                session_win = kwargs.get("session_window", "")
                if not is_seller and dsp_sig:
                    slope = float(dsp_sig.get("ss_slope", 0.0) or 0.0)
                    # Rule 4a: Hard momentum reversal against position
                    is_hard_reversed = (
                        (opt_type == "CE" and slope <= -0.20) or
                        (opt_type == "PE" and slope >= 0.20)
                    )
                    if is_hard_reversed and pnl_pts < 0:
                        outcome = {
                            "hit_sl": False,
                            "hit_t1": bool(sig.get("outcome", {}).get("hit_t1", False)),
                            "hit_t2": False,
                            "exit_price": round(live_price, 2),
                            "spot_at_exit": current_spot,
                            "pnl_pts": pnl_pts,
                            "roi_pct": roi_pct,
                            "status": "MOMENTUM_REVERSAL_EXIT",
                            "reason": f"Early cutoff: SuperSmoother slope reversed ({slope:+.3f}) against {direction}. Loss cut early at {roi_pct:+.1f}% to preserve capital."
                        }
                        to_resolve.append((sig["id"], outcome))
                        continue

                    # Rule 4b: 2-bar slope death (momentum dead for 2 checks)
                    slope_is_dead = (
                        (opt_type == "CE" and slope < 0.05) or
                        (opt_type == "PE" and slope > -0.05)
                    )
                    s["bars_slope_against"] = s.get("bars_slope_against", 0) + 1 if slope_is_dead else 0
                    if s["bars_slope_against"] >= 2 and pnl_pts < 0:
                        outcome = {
                            "hit_sl": False,
                            "hit_t1": bool(sig.get("outcome", {}).get("hit_t1", False)),
                            "hit_t2": False,
                            "exit_price": round(live_price, 2),
                            "spot_at_exit": current_spot,
                            "pnl_pts": pnl_pts,
                            "roi_pct": roi_pct,
                            "status": "SLOPE_DEAD_EXIT",
                            "reason": f"Early cutoff: Slope dead for 2+ checks ({slope:+.3f}). Momentum structure failed. Loss cut early at {roi_pct:+.1f}%.",
                        }
                        to_resolve.append((sig["id"], outcome))
                        continue

                    # Rule 5: Dead Zone with open loss
                    if session_win == "DEAD_ZONE_FREEZE" and pnl_pts < 0:
                        outcome = {
                            "hit_sl": False,
                            "hit_t1": bool(sig.get("outcome", {}).get("hit_t1", False)),
                            "hit_t2": False,
                            "exit_price": round(live_price, 2),
                            "spot_at_exit": current_spot,
                            "pnl_pts": pnl_pts,
                            "roi_pct": roi_pct,
                            "status": "DEAD_ZONE_EXIT",
                            "reason": f"Early cutoff: Dead Zone active with open loss ({roi_pct:+.1f}%). Cut before mid-day theta decay accelerates.",
                        }
                        to_resolve.append((sig["id"], outcome))
                        continue

                # Check Target 2 (Runner / Max Decay Target)
                if is_seller:
                    # Seller T2: 80% decay harvest (live price falls below t2_p)
                    t2_hit = (t2_p > 0 and live_price <= t2_p)
                else:
                    t2_hit = (t2_p > 0 and live_price >= t2_p) or (
                        direction == "BULLISH" and t2_spot and current_spot >= t2_spot
                    ) or (
                        direction == "BEARISH" and t2_spot and current_spot <= t2_spot
                    )

                if t2_hit:
                    outcome = {
                        "hit_t2": True,
                        "hit_t1": True,
                        "hit_sl": False,
                        "exit_price": round(live_price, 2),
                        "spot_at_exit": current_spot,
                        "pnl_pts": pnl_pts,
                        "roi_pct": roi_pct,
                        "status": "TARGET_2_RUNNER_HIT",
                        "reason": f"Target 2 reached at ₹{live_price:.1f} ({'+' if roi_pct >= 0 else ''}{roi_pct:.1f}%)"
                    }
                    to_resolve.append((sig["id"], outcome))
                    continue

                # Check Target 1 (Lock Partial / Trail SL to Breakeven)
                if is_seller:
                    # Seller T1: 50% decay harvest (live price falls below t1_p)
                    t1_hit = (t1_p > 0 and live_price <= t1_p)
                else:
                    t1_hit = (t1_p > 0 and live_price >= t1_p) or (
                        direction == "BULLISH" and t1_spot and current_spot >= t1_spot
                    ) or (
                        direction == "BEARISH" and t1_spot and current_spot <= t1_spot
                    )

                if t1_hit and not sig.get("outcome", {}).get("hit_t1"):
                    sig.setdefault("outcome", {})["hit_t1"] = True
                    # Trail SL to entry (breakeven lock!)
                    if is_seller:
                        s["trailing_sl"] = min(s.get("trailing_sl", sl_p), entry_p)
                    else:
                        s["trailing_sl"] = max(s.get("trailing_sl", sl_p), entry_p)
                    s["status"] = "TARGET_1_HIT (SL Trailed to Breakeven)"
                    sig["outcome"]["trailing_sl_active"] = True

        for sig_id, outcome in to_resolve:
            self.resolve_signal(sig_id, outcome)

        self._save()

    def get_conflicts(self, limit: int = 30) -> list:
        self._sync()
        return self._data.get("conflicts", [])[-limit:]

    def get_active_signals(self) -> list:
        self._sync()
        return self._data.get("active_signals", [])

    def get_resolved_signals(self, limit: Optional[int] = None) -> list:
        self._sync()
        res = self._data.get("resolved_signals", [])
        if limit is not None and limit > 0:
            return res[-limit:]
        return list(res)

    def get_signal_summary(self) -> dict:
        self._sync()
        active = self.get_active_signals()
        resolved = self._data.get("resolved_signals", [])
        conflicts = self._data.get("conflicts", [])

        buyers = [a for a in active if (a.get("signal", {}).get("trade_type") or "OPTION_BUY").upper() == "OPTION_BUY"]
        sellers = [a for a in active if (a.get("signal", {}).get("trade_type") or "").upper() in ("OPTION_SELL", "SPREAD")]

        wins = [r for r in resolved if float(r.get("outcome", {}).get("pnl_pts", 0.0) or 0.0) > 0]
        losses = [r for r in resolved if float(r.get("outcome", {}).get("pnl_pts", 0.0) or 0.0) <= 0]
        tot_pts = sum(float(r.get("outcome", {}).get("pnl_pts", 0.0) or 0.0) for r in resolved)

        win_rate = (len(wins) / len(resolved) * 100.0) if resolved else 0.0
        return {
            "active_count": len(active),
            "active_buyers": len(buyers),
            "active_sellers": len(sellers),
            "resolved_count": len(resolved),
            "win_count": len(wins),
            "loss_count": len(losses),
            "win_rate_pct": round(win_rate, 1),
            "total_pnl_pts": round(tot_pts, 2),
            "conflicts_prevented": len(conflicts),
            "active_bias": self.get_synthesized_recommendation().get("bias", "NEUTRAL")
        }

    # ─────────────────────────────────────────────────────────────────
    # CONTEXT UPDATE
    # ─────────────────────────────────────────────────────────────────

    def update_context(self, updates: dict, spot: float = 0):
        """
        Update the rolling market context dict.
        Called by each module after computing regime/VRP/GEX etc.
        """
        ctx = self._data["context"]
        ctx.update(updates)
        ctx["last_updated"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        if spot > 0:
            ctx["spot"] = spot
        self._save()

    def get_context(self) -> dict:
        return self._data.get("context", {})

    # ─────────────────────────────────────────────────────────────────
    # CLASH DETECTION
    # ─────────────────────────────────────────────────────────────────

    def detect_clashes(self) -> list:
        """
        Find pairs of active signals with contradictory directions or strike collisions.
        Returns list of clash dicts: {sig_a, sig_b, reason, severity, type}
        """
        active = self._data["active_signals"]
        clashes = []

        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a = active[i]
                b = active[j]
                s_a = a.get("signal", {})
                s_b = b.get("signal", {})
                d_a = s_a.get("direction", "").upper()
                d_b = s_b.get("direction", "").upper()
                t_a = (s_a.get("trade_type") or "OPTION_BUY").upper()
                t_b = (s_b.get("trade_type") or "OPTION_BUY").upper()
                stk_a = float(s_a.get("strike", 0.0) or 0.0)
                stk_b = float(s_b.get("strike", 0.0) or 0.0)

                # 1. Direct contradiction between directional Option Buyers
                if t_a == "OPTION_BUY" and t_b == "OPTION_BUY":
                    if ((d_a == "BULLISH" and d_b == "BEARISH") or
                            (d_a == "BEARISH" and d_b == "BULLISH")):
                        clashes.append({
                            "sig_a":    a,
                            "sig_b":    b,
                            "reason":   f"{a['source']} says {d_a} ↔ {b['source']} says {d_b}",
                            "severity": "HIGH",
                            "type":     "DIRECTION_CLASH"
                        })

                # 2. Strike collision across Buyer vs Seller (Buyer buying what Seller is shorting)
                if stk_a > 0 and stk_b > 0 and abs(stk_a - stk_b) < 1.0 and t_a != t_b:
                    clashes.append({
                        "sig_a":    a,
                        "sig_b":    b,
                        "reason":   f"Strike collision on {stk_a:.0f}: {a['source']} ({t_a}) clashes with {b['source']} ({t_b})",
                        "severity": "HIGH",
                        "type":     "STRIKE_COLLISION"
                    })

                # 3. Gamma regime vs buyer direction clash
                a_is_buyer = a["source"] == "OptionBuyerAdvisor" or t_a == "OPTION_BUY"
                b_is_buyer = b["source"] == "OptionBuyerAdvisor" or t_b == "OPTION_BUY"
                a_is_gamma = a["source"] == "GammaExplosionModel"
                b_is_gamma = b["source"] == "GammaExplosionModel"

                if (a_is_gamma and b_is_buyer) or (b_is_gamma and a_is_buyer):
                    gamma_sig  = a if a_is_gamma else b
                    other_sig  = b if a_is_gamma else a
                    expl_dir   = gamma_sig["signal"].get("explosion_direction", "")
                    other_dir  = other_sig["signal"].get("direction", "").upper()

                    if expl_dir == "UPSIDE" and other_dir == "BEARISH":
                        clashes.append({
                            "sig_a":    gamma_sig,
                            "sig_b":    other_sig,
                            "reason":   f"GEX says UPSIDE explosion ↔ {other_sig['source']} says BEARISH",
                            "severity": "MEDIUM",
                            "type":     "GEX_DIRECTION_CLASH"
                        })
                    elif expl_dir == "DOWNSIDE" and other_dir == "BULLISH":
                        clashes.append({
                            "sig_a":    gamma_sig,
                            "sig_b":    other_sig,
                            "reason":   f"GEX says DOWNSIDE explosion ↔ {other_sig['source']} says BULLISH",
                            "severity": "MEDIUM",
                            "type":     "GEX_DIRECTION_CLASH"
                        })

        return clashes

    def detect_alignments(self) -> list:
        """
        Find pairs of active signals that point the same direction.
        Returns list of alignment dicts.
        """
        active = self._data["active_signals"]
        alignments = []

        DIRECTION_MAP = {
            "UPSIDE": "BULLISH", "DOWNSIDE": "BEARISH",
            "BULLISH": "BULLISH", "BEARISH":  "BEARISH"
        }

        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a = active[i]
                b = active[j]

                d_a_raw = a["signal"].get("direction") or \
                          a["signal"].get("explosion_direction", "")
                d_b_raw = b["signal"].get("direction") or \
                          b["signal"].get("explosion_direction", "")

                d_a = DIRECTION_MAP.get(d_a_raw.upper(), "")
                d_b = DIRECTION_MAP.get(d_b_raw.upper(), "")

                if d_a and d_b and d_a == d_b:
                    alignments.append({
                        "sig_a":  a,
                        "sig_b":  b,
                        "reason": f"{a['source']} + {b['source']} both say {d_a}",
                        "type":   "ALIGNMENT"
                    })

        return alignments

    # ─────────────────────────────────────────────────────────────────
    # STARTUP BRIEF  (one-line text for module startup)
    # ─────────────────────────────────────────────────────────────────

    def get_brief_text(self, current_spot: float = 0) -> str:
        """
        One-paragraph context brief printed at startup of each module.
        """
        ctx = self.get_context()
        active = self._data["active_signals"]
        clashes = self.detect_clashes()
        alignments = self.detect_alignments()

        lines = ["  ── Signal Memory Context ─────────────────────────────────"]

        if ctx.get("last_updated"):
            lines.append(f"  Last update: {ctx['last_updated']}  |  Spot: {ctx.get('spot', '─')}")

        if ctx.get("regime"):
            lines.append(f"  Regime: {ctx['regime']:15s}  VRP: {ctx.get('vrp', '─'):+.2f}%  "
                         f"IV: {ctx.get('atm_iv', '─')}")

        if ctx.get("gex_regime"):
            expl = ctx.get("explosion_score")
            lines.append(f"  GEX: {ctx['gex_regime']:25s}  "
                         f"Explosion Score: {expl if expl else '─'}")

        if active:
            lines.append(f"\n  Active signals: {len(active)}")
            for sig in active[-3:]:   # Show last 3
                s = sig["signal"]
                spot_at_log = sig.get("spot_at_log", 0)
                delta_str = ""
                if current_spot > 0 and spot_at_log > 0:
                    delta = current_spot - spot_at_log
                    delta_str = f"  (spot Δ: {delta:+.0f} since signal)"
                lines.append(
                    f"  [{sig['id']}] {sig['timestamp'][11:16]}  "
                    f"{sig['source']}: {s.get('action', s.get('direction','?'))}"
                    f"{delta_str}"
                )
        else:
            lines.append("  No active signals in memory.")

        if clashes:
            lines.append(f"\n  ⚠ SIGNAL CLASHES ({len(clashes)}):")
            for c in clashes:
                lines.append(f"    [{c['severity']}] {c['reason']}")
        elif alignments:
            lines.append(f"\n  ✓ SIGNALS ALIGNED ({len(alignments)}):")
            for al in alignments[:2]:
                lines.append(f"    ✓ {al['reason']}")

        lines.append("  " + "─" * 60)
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────
    # FULL CONSOLE BRIEFING
    # ─────────────────────────────────────────────────────────────────

    def print_brief(self, current_spot: float = 0):
        """Full rich console briefing — called by menu option 8."""
        self.check_signal_outcomes(current_spot)
        ctx     = self.get_context()
        active  = self._data["active_signals"]
        resolved = self._data["resolved_signals"]
        clashes  = self.detect_clashes()
        aligns   = self.detect_alignments()

        now = datetime.now().strftime('%Y-%m-%d %H:%M')
        print("\n" + "═" * 60)
        print(f"  SIGNAL MEMORY BRIEFING  |  {now}")
        print("═" * 60)

        # ── Context ────────────────────────────────────────────────
        print("\n  Current Market Context:")
        print(f"  {'─' * 56}")
        if ctx.get("last_updated"):
            print(f"  Last Updated   : {ctx['last_updated']}")
            print(f"  Spot (context) : {ctx.get('spot', '─')}")
            print(f"  Now Spot       : {current_spot:,.2f}" if current_spot else "")
        if ctx.get("regime"):
            vrp = ctx.get("vrp")
            vrp_str = f"{vrp:+.2f}%" if vrp is not None else "─"
            print(f"  Regime         : {ctx['regime']}")
            print(f"  VRP            : {vrp_str}")
            iv = ctx.get("atm_iv")
            rv = ctx.get("consensus_rv")
            print(f"  ATM IV         : {f'{iv:.2f}%' if iv else '─':10s}  "
                  f"Consensus RV: {f'{rv:.2f}%' if rv else '─'}")
        if ctx.get("gex_regime"):
            expl = ctx.get("explosion_score")
            expl_dir = ctx.get("explosion_direction", "─")
            print(f"  GEX Regime     : {ctx['gex_regime']}")
            print(f"  Explosion Score: {expl if expl else '─'}    "
                  f"Direction: {expl_dir}")

        # ── Active Signals ─────────────────────────────────────────
        print(f"\n  Active Signals ({len(active)}):")
        print(f"  {'─' * 56}")

        if not active:
            print("  No active signals.")
        else:
            for sig in active:
                s = sig["signal"]
                spot_at_log  = sig.get("spot_at_log", 0)
                delta_spot   = current_spot - spot_at_log if current_spot and spot_at_log else 0
                direction    = s.get("direction", "─").upper()
                pnl_indicator = ""
                if direction == "BULLISH" and delta_spot != 0:
                    pnl_indicator = f"  ({'▲' if delta_spot > 0 else '▼'} {abs(delta_spot):.0f} pts)"
                elif direction == "BEARISH" and delta_spot != 0:
                    pnl_indicator = f"  ({'▲' if delta_spot < 0 else '▼'} {abs(delta_spot):.0f} pts {'toward' if direction == 'BEARISH' and delta_spot < 0 else 'away'})"

                print(f"\n  ┌── [{sig['id']}] {sig['timestamp']}  ─────────────────────")
                print(f"  │  Source   : {sig['source']}")
                print(f"  │  Action   : {s.get('action', s.get('direction', '─'))}")
                if s.get("entry"):
                    print(f"  │  Entry    : {s['entry']:.2f}  "
                          f"SL: {s.get('sl_premium', '─')}  "
                          f"T1: {s.get('t1_prem', '─')}  T2: {s.get('t2_prem', '─')}")
                if s.get("sl_spot"):
                    print(f"  │  Spot SL  : {s['sl_spot']:.0f}  "
                          f"T1 Spot: {s.get('t1_spot', '─')}  "
                          f"T2 Spot: {s.get('t2_spot', '─')}")
                print(f"  │  Spot @ Log: {spot_at_log:.0f}  Now: {current_spot:.0f}{pnl_indicator}")
                if s.get("score"):
                    print(f"  │  Score    : {s['score']:.1f}")
                print(f"  └{'─' * 54}")

        # ── Clash / Alignment ──────────────────────────────────────
        if clashes:
            print(f"\n  ⚠ SIGNAL CLASHES DETECTED ({len(clashes)}):")
            print(f"  {'─' * 56}")
            for c in clashes:
                print(f"  [{c['severity']}] {c['reason']}")
                print(f"          → Consider reducing position size or waiting for resolution")
        elif active and aligns:
            print(f"\n  ✓ SIGNAL ALIGNMENT ({len(aligns)}):")
            print(f"  {'─' * 56}")
            for al in aligns:
                print(f"  ✓ {al['reason']} → Confidence BOOSTED")

        # ── Recent History ─────────────────────────────────────────
        recent = resolved[-7:] if resolved else []
        if recent:
            print(f"\n  Signal History (last {len(recent)}):")
            print(f"  {'─' * 56}")
            print(f"  {'Time':<17} {'Source':<22} {'Result':<12} {'P&L'}")
            print(f"  {'─'*17}  {'─'*22}  {'─'*12}  {'─'*8}")
            for sig in reversed(recent):
                o = sig["outcome"]
                result = ("T2 HIT" if o.get("hit_t2")
                          else "T1 HIT" if o.get("hit_t1")
                          else "SL HIT" if o.get("hit_sl")
                          else "MANUAL")
                pnl = f"{o['pnl_pts']:+.1f}" if o.get("pnl_pts") is not None else "─"
                icon = "✓" if not o.get("hit_sl") else "✗"
                print(f"  {icon} {sig['timestamp'][5:16]:<16} {sig['source']:<22} "
                      f"{result:<12} {pnl}")

        print("\n" + "═" * 60)
