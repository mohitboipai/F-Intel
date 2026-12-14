"""
RegimeArbiter.py
================
Single source of truth for the F-Intel platform's top-level trading mode decision.

Every trade — buy OR sell — must pass through RegimeArbiter before execution.
It synthesizes:
  1. MasterSignalEngine verdict (DSP slope, COG, momentum state)
  2. OptionRegimeModel verdict (VRP, GEX, OI corridor, range compression)
  3. Session window (time-of-day routing)

Output:
  mode:             "BUYING" | "SELLING" | "NEUTRAL"
  buyer_allowed:    bool
  seller_allowed:   bool
  dsp_conviction:   "NONE" | "WEAK" | "MODERATE" | "STRONG" | "EXPLOSIVE"
  min_slope_for_entry: float   (dynamic threshold based on seller score)
  reason:           str
  session_bias:     str        (session window label)
  hybrid_allowed:   bool       (True = breakout buy permitted inside selling regime)
"""

import logging
from datetime import datetime, time as dtime
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Slope Conviction Tiers
# ─────────────────────────────────────────────────────────────────────────────

SLOPE_TIERS = [
    # (abs_slope_threshold, tier_name, min_size_pct)
    (0.20, "WEAK",      0.0),    # < 0.20  → no entry, wait for conviction
    (0.35, "MODERATE",  0.50),   # 0.20–0.35 → enter half size (50%)
    (0.55, "STRONG",    1.00),   # 0.35–0.55 → full entry
    (999,  "EXPLOSIVE", 1.00),   # > 0.55   → full entry + rocket companion eligible
]


def classify_slope(abs_slope: float) -> Tuple[str, float]:
    """
    Returns (tier_name, min_size_pct) for a given absolute DSP slope.
    """
    for threshold, tier, size in SLOPE_TIERS:
        if abs_slope < threshold:
            return tier, size
    return "EXPLOSIVE", 1.00


# ─────────────────────────────────────────────────────────────────────────────
# Session Window Routing
# ─────────────────────────────────────────────────────────────────────────────

def get_session_bias(now_time: Optional[Any] = None) -> Dict[str, Any]:
    """
    Returns the session's natural bias toward buying or selling.

    09:15–09:40  OPENING_RANGE      → NEUTRAL (no trade, price discovery)
    09:40–11:30  MORNING_EXPANSION  → BUYING favoured (momentum impulse)
    11:30–13:00  DEAD_ZONE_FREEZE   → SELLING favoured (theta decay peak)
    13:00–15:00  AFTERNOON_GAMMA    → BUYING permitted (if regime supports)
    15:00–15:30  SESSION_CLOSE      → SELLING cleanup / no fresh buys
    """
    t = now_time
    if t is None:
        t = datetime.now().time()
    elif isinstance(t, str):
        try:
            parts = t.strip().split(':')
            t = dtime(int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else 0)
        except Exception:
            t = datetime.now().time()
    elif isinstance(t, datetime):
        t = t.time()

    if t < dtime(9, 40):
        return {
            'window': 'OPENING_RANGE',
            'natural_bias': 'NEUTRAL',
            'buying_allowed': False,
            'selling_allowed': False,
            'selling_bonus': 0,
            'label': 'Opening Range (09:15–09:40): Price discovery — no trades'
        }
    elif dtime(9, 40) <= t < dtime(11, 30):
        return {
            'window': 'MORNING_EXPANSION',
            'natural_bias': 'BUYING',
            'buying_allowed': True,
            'selling_allowed': True,
            'selling_bonus': 0,
            'label': '⚡ Morning Expansion (09:40–11:30): Buying window active'
        }
    elif dtime(11, 30) <= t < dtime(13, 0):
        return {
            'window': 'DEAD_ZONE_FREEZE',
            'natural_bias': 'SELLING',
            'buying_allowed': False,
            'selling_allowed': True,
            'selling_bonus': 15,   # boost selling score by this during dead zone
            'label': '🛑 Dead Zone (11:30–13:00): Selling active, buying blocked'
        }
    elif dtime(13, 0) <= t < dtime(15, 0):
        return {
            'window': 'AFTERNOON_GAMMA',
            'natural_bias': 'BUYING',
            'buying_allowed': True,
            'selling_allowed': True,
            'selling_bonus': 0,
            'label': '🔥 Afternoon Gamma (13:00–15:00): Buying permitted on signal'
        }
    else:
        return {
            'window': 'SESSION_CLOSE',
            'natural_bias': 'NEUTRAL',
            'buying_allowed': False,
            'selling_allowed': False,
            'selling_bonus': 0,
            'label': 'Session Close (15:00–15:30): Square-off only'
        }


# ─────────────────────────────────────────────────────────────────────────────
# RegimeArbiter
# ─────────────────────────────────────────────────────────────────────────────

class RegimeArbiter:
    """
    Single source of truth for regime-level trade permission.

    Usage:
        arbiter = RegimeArbiter()
        decision = arbiter.arbitrate(
            master_verdict=master_signal_engine.evaluate(memory, price_series),
            seller_regime=option_regime_model.evaluate(...),
            session_time=datetime.now()
        )

        if decision['mode'] == 'BUYING' and decision['buyer_allowed']:
            # proceed with OptionBuyerEngine
        elif decision['mode'] == 'SELLING' and decision['seller_allowed']:
            # proceed with OptionSellerEngine
    """

    # When seller_score exceeds this, buyers need extra slope conviction
    SELLER_DOMINANT_THRESHOLD = 30.0
    SELLER_MILD_THRESHOLD = 10.0

    # When buyer master score exceeds this, sellers should not write on that side
    BUYER_DOMINANT_THRESHOLD = 1.2
    BUYER_MODERATE_THRESHOLD = 0.7

    # Hybrid: a buyer CAN enter in a mild selling regime if slope is explosive AND
    # spot is breaking an OI wall (GEX confirms breakout)
    HYBRID_MIN_SLOPE = 0.55
    HYBRID_SELLER_CEILING = 35.0    # don't allow hybrid if selling is very strong

    def __init__(
        self,
        seller_dominant_threshold: float = SELLER_DOMINANT_THRESHOLD,
        buyer_dominant_threshold: float = BUYER_DOMINANT_THRESHOLD,
    ):
        self.seller_dominant_threshold = seller_dominant_threshold
        self.buyer_dominant_threshold = buyer_dominant_threshold

    def arbitrate(
        self,
        master_verdict: Dict[str, Any],
        seller_regime: Dict[str, Any],
        session_time: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Arbitrate between buying and selling regime.

        Parameters
        ----------
        master_verdict : dict
            Output of MasterSignalEngine.evaluate() — contains 'dsp_signals',
            'verdict', 'score', 'confidence'.
        seller_regime : dict
            Output of OptionRegimeModel.evaluate() — contains 'net_score',
            'market_type', 'pillars'.
        session_time : datetime | time | str | None
            Current time. Defaults to now().

        Returns
        -------
        dict with keys:
            mode, buyer_allowed, seller_allowed, dsp_conviction,
            min_slope_for_entry, reason, session_bias, hybrid_allowed,
            slope_tier_size, blocks
        """
        session = get_session_bias(session_time)
        dsp = master_verdict.get('dsp_signals', {}) if master_verdict else {}
        master_score = float(master_verdict.get('score', 0.0)) if master_verdict else 0.0
        master_verdict_str = str(master_verdict.get('verdict', 'NEUTRAL')) if master_verdict else 'NEUTRAL'
        momentum_state = str(dsp.get('momentum_state', 'NEUTRAL'))
        call_exhaustion = bool(dsp.get('call_exhaustion', False))
        put_exhaustion = bool(dsp.get('put_exhaustion', False))
        call_invalidation = bool(dsp.get('call_invalidation', False))
        put_invalidation = bool(dsp.get('put_invalidation', False))

        raw_slope = float(dsp.get('ss_slope', 0.0))
        abs_slope = abs(raw_slope)
        slope_accel = float(dsp.get('slope_accel', 0.0))
        slope_tier, slope_size = classify_slope(abs_slope)

        selling_score = float(seller_regime.get('net_score', 0.0)) if seller_regime else 0.0
        market_type = str(seller_regime.get('market_type', 'NEUTRAL_WAIT')) if seller_regime else 'NEUTRAL_WAIT'

        # Apply session selling bonus to the effective selling score
        selling_score_eff = selling_score + session.get('selling_bonus', 0)

        blocks = []
        reasons = []

        # ── Step 1: Session window hard gates ──────────────────────────────
        session_blocks_buying = not session['buying_allowed']
        session_blocks_selling = not session['selling_allowed']

        if session_blocks_buying:
            blocks.append(f"SESSION_BLOCKS_BUYING: {session['window']}")
        if session_blocks_selling:
            blocks.append(f"SESSION_BLOCKS_SELLING: {session['window']}")

        # ── Step 2: DSP conviction gate ────────────────────────────────────
        # In a dominant selling regime, buyers need more slope conviction.
        if selling_score_eff >= self.seller_dominant_threshold:
            # Seller dominant: require explosive slope to override
            min_slope = self.HYBRID_MIN_SLOPE
            reasons.append(
                f"Seller dominant (score={selling_score_eff:.1f}): "
                f"Buyers need slope ≥ {min_slope:.2f} to enter"
            )
        elif selling_score_eff >= self.SELLER_MILD_THRESHOLD:
            # Mild selling bias: require STRONG slope
            min_slope = 0.35
            reasons.append(
                f"Mild selling bias (score={selling_score_eff:.1f}): "
                f"Buyers need slope ≥ {min_slope:.2f}"
            )
        else:
            # Neutral to buying regime: standard MODERATE threshold
            min_slope = 0.20
            reasons.append(
                f"Neutral/buying regime (score={selling_score_eff:.1f}): "
                f"Standard slope threshold {min_slope:.2f}"
            )

        buyer_slope_ok = (abs_slope >= min_slope)

        # ── Step 3: Exhaustion / Invalidation blocks ───────────────────────
        call_blocked = call_invalidation or (call_exhaustion and slope_accel < -0.05 and abs_slope < 0.35)
        put_blocked = put_invalidation or (put_exhaustion and slope_accel > 0.05 and abs_slope < 0.35)
        if raw_slope > 0 and call_blocked:
            blocks.append(
                "CALL_EXHAUSTION_BLOCK: COG crossed against bullish slope — "
                "momentum structure broken, do not enter CE"
            )
        if raw_slope < 0 and put_blocked:
            blocks.append(
                "PUT_EXHAUSTION_BLOCK: COG crossed against bearish slope — "
                "momentum structure broken, do not enter PE"
            )

        # ── Step 4: Determine if buyer is protected by seller ──────────────
        # If master_score is strongly bullish, prevent sellers from writing CEs
        # (and vice versa for bearish)
        seller_ce_blocked = False
        seller_pe_blocked = False
        if master_score >= self.buyer_dominant_threshold and 'BULLISH' in master_verdict_str:
            seller_ce_blocked = True
            reasons.append(
                f"Buyer CE dominant (master_score={master_score:.2f}): "
                f"Short CE selling discouraged this bar"
            )
        if master_score <= -self.buyer_dominant_threshold and 'BEARISH' in master_verdict_str:
            seller_pe_blocked = True
            reasons.append(
                f"Buyer PE dominant (master_score={master_score:.2f}): "
                f"Short PE selling discouraged this bar"
            )

        # ── Step 5: Hybrid check ───────────────────────────────────────────
        # A breakout buyer can enter even in mild selling regime IF:
        # slope is explosive AND seller score is not overwhelmingly high
        gex_breakout = bool(
            (seller_regime or {}).get('pillars', {}).get('gex', {}).get('verdict', '') in
            ('NEGATIVE_EXPANSION', 'NEGATIVE_LEAN')
        )
        hybrid_allowed = (
            not session_blocks_buying
            and abs_slope >= self.HYBRID_MIN_SLOPE
            and selling_score_eff < self.HYBRID_SELLER_CEILING
            and gex_breakout
        )

        # ── Step 6: Final mode decision ────────────────────────────────────
        buyer_allowed = (
            not session_blocks_buying
            and buyer_slope_ok
            and slope_tier not in ('NONE', 'WEAK')
            and not (raw_slope > 0 and call_blocked)
            and not (raw_slope < 0 and put_blocked)
        ) or hybrid_allowed

        seller_allowed = (
            not session_blocks_selling
            and selling_score_eff > 0
        )

        # Determine dominant mode
        if session['window'] == 'DEAD_ZONE_FREEZE':
            mode = 'SELLING'
        elif session['window'] in ('OPENING_RANGE', 'SESSION_CLOSE'):
            mode = 'NEUTRAL'
        elif buyer_allowed and not seller_allowed:
            mode = 'BUYING'
        elif seller_allowed and not buyer_allowed:
            mode = 'SELLING'
        elif buyer_allowed and seller_allowed:
            # Both possible — decide by score differential
            buying_strength = abs(master_score) * 10   # scale to ~0-20
            if selling_score_eff > buying_strength * 2:
                mode = 'SELLING'
            elif buying_strength > selling_score_eff * 1.5:
                mode = 'BUYING'
            else:
                mode = 'NEUTRAL'  # genuinely mixed — stand aside
        else:
            mode = 'NEUTRAL'

        reason_str = ' | '.join(reasons) if reasons else 'Standard regime evaluation'
        if blocks:
            reason_str += ' | BLOCKS: ' + '; '.join(blocks)

        result = {
            'mode': mode,
            'buyer_allowed': buyer_allowed,
            'seller_allowed': seller_allowed,
            'seller_ce_blocked': seller_ce_blocked,
            'seller_pe_blocked': seller_pe_blocked,
            'dsp_conviction': slope_tier,
            'min_slope_for_entry': min_slope,
            'slope_size': slope_size,
            'raw_slope': round(raw_slope, 4),
            'abs_slope': round(abs_slope, 4),
            'momentum_state': momentum_state,
            'selling_score': round(selling_score, 1),
            'selling_score_effective': round(selling_score_eff, 1),
            'master_score': round(master_score, 2),
            'market_type': market_type,
            'session_bias': session,
            'session_window': session['window'],
            'hybrid_allowed': hybrid_allowed,
            'gex_breakout': gex_breakout,
            'blocks': blocks,
            'reason': reason_str,
        }

        logger.debug(
            f"RegimeArbiter: mode={mode} | buyer={buyer_allowed} | seller={seller_allowed} "
            f"| conviction={slope_tier} | sell_score={selling_score_eff:.1f} "
            f"| slope={raw_slope:.4f} | window={session['window']}"
        )

        return result

    def get_slope_tier(self, abs_slope: float) -> Tuple[str, float]:
        """Public helper — classify a slope value."""
        return classify_slope(abs_slope)

    def format_dashboard_summary(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns a compact human-readable summary for the dashboard.
        """
        mode = decision.get('mode', 'NEUTRAL')
        conviction = decision.get('dsp_conviction', 'NONE')
        window = decision.get('session_window', 'UNKNOWN')
        seller_score = decision.get('selling_score_effective', 0)
        master_score = decision.get('master_score', 0)

        color_map = {
            'BUYING': '#00e676',
            'SELLING': '#ff7043',
            'NEUTRAL': '#ffd54f'
        }
        conviction_color_map = {
            'EXPLOSIVE': '#ff1744',
            'STRONG': '#00e676',
            'MODERATE': '#00b0ff',
            'WEAK': '#ffd54f',
            'NONE': '#888888'
        }

        return {
            'regime_mode': mode,
            'regime_color': color_map.get(mode, '#888888'),
            'conviction': conviction,
            'conviction_color': conviction_color_map.get(conviction, '#888888'),
            'session_window': window,
            'session_label': decision.get('session_bias', {}).get('label', window),
            'buyer_allowed': decision.get('buyer_allowed', False),
            'seller_allowed': decision.get('seller_allowed', False),
            'hybrid_mode': decision.get('hybrid_allowed', False),
            'selling_score': seller_score,
            'master_score': master_score,
            'blocks': decision.get('blocks', []),
            'reason': decision.get('reason', ''),
        }
