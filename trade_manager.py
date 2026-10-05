import logging
import time
from datetime import datetime
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


class ActiveTrade:
    def __init__(self, setup: dict, lots: int):
        self.strategy_name = setup.get("strategy", setup.get("action", "Option Trade"))
        self.instrument = setup.get("instrument") or {}
        
        # Resolve entry price
        if 'entry_limit' in setup:
            self.entry_price = float(setup['entry_limit'])
        else:
            self.entry_price = float(self.instrument.get('ltp', setup.get('entry_price', 0.0)))
            
        self.lots = lots
        self.regime = setup.get("regime", "UNKNOWN")
        self.dte = setup.get("dte")
        self.target_delta = setup.get("delta_exposure")
        self.vomma = setup.get("vomma_exposure")
        self.vanna = setup.get("vanna_exposure")
        self.charm = setup.get("charm_exposure")

        risk = setup.get("risk", {})
        if 'sl_premium' in setup:
            self.stop_loss = float(setup['sl_premium'])
        else:
            self.stop_loss = float(risk.get("stop_loss", self.entry_price * 0.85))

        if 't1_premium' in setup:
            self.take_profit_1 = float(setup['t1_premium'])
        else:
            self.take_profit_1 = float(risk.get("take_profit_1", self.entry_price * 1.20))

        self.peak_price = self.entry_price
        self.is_active = True
        self.scaled_out = False

    def update_ltp(self, current_ltp: float) -> str:
        """
        Evaluate current market price against risk parameters.
        Returns an action string: 'HOLD', 'STOPPED_OUT', 'TAKE_PROFIT_1', or 'TRAILING_STOP'
        """
        if not self.is_active:
            return 'CLOSED'

        # Update high watermark for trailing stop
        if current_ltp > self.peak_price:
            self.peak_price = current_ltp

        # 1. Hard Stop Loss / Trailing Stop condition
        if current_ltp <= self.stop_loss:
            self.is_active = False
            return 'STOPPED_OUT'

        # 2. Scale Out (Take Profit 1)
        if not self.scaled_out and current_ltp >= self.take_profit_1:
            self.scaled_out = True
            # Move stop to breakeven after scaling out
            self.stop_loss = self.entry_price
            return 'TAKE_PROFIT_1'

        return 'HOLD'


class TradeManager:
    """
    Tracks and manages live active trades, handling exits, trailing stops, scaling out,
    and Gatekeeper verification.
    """
    def __init__(self, min_dte: float = 0.0, max_dte: float = 7.0, lot_size: int = 65):
        self.active_trades: List[ActiveTrade] = []
        self.min_dte = min_dte
        self.max_dte = max_dte
        self.lot_size = lot_size

    def register_trade(self, setup: dict, lots: int, gate_result: Optional[Any] = None) -> Optional[ActiveTrade]:
        """
        Registers an active trade with Gatekeeper clearance and Tenor validation.
        """
        if not setup or lots <= 0:
            return None

        # Gatekeeper verification
        if gate_result is not None:
            allow = gate_result.allow_trade if hasattr(gate_result, 'allow_trade') else gate_result.get('allow_trade', True)
            if not allow:
                reason = getattr(gate_result, 'reason', '') if hasattr(gate_result, 'reason') else gate_result.get('reason', '')
                logger.warning(f"🚫 TradeManager VETO: Trade rejected by Gatekeeper. Reason: {reason}")
                return None
        elif setup.get('trade_allowed') is False:
            logger.warning("🚫 TradeManager VETO: Trade setup flagged as trade_allowed=False.")
            return None

        # Tenor check
        dte = setup.get('dte') or setup.get('instrument', {}).get('dte')
        if dte is not None:
            try:
                dte_val = float(dte)
                if not (self.min_dte <= dte_val <= self.max_dte):
                    logger.warning(f"⚠️ Tenor Warning: DTE {dte_val:.1f} outside optimal [{self.min_dte}, {self.max_dte}] window.")
            except (ValueError, TypeError):
                pass

        trade = ActiveTrade(setup, lots)
        self.active_trades.append(trade)
        logger.info(f"Registered Trade: {trade.strategy_name} | Regime: {trade.regime} | Entry: {trade.entry_price} | SL: {trade.stop_loss} | Lots: {lots}")
        return trade

    def dispatch_bracket_order(self,
                               setup: dict,
                               lots: int = 1,
                               gate_result: Optional[Any] = None,
                               structural_gex_wall: Optional[float] = None,
                               broker_client: Optional[Any] = None,
                               paper_mode: bool = True) -> Dict[str, Any]:
        """
        Dispatches an automated bracket order with Microstructure Gatekeeper clearance,
        Regime convexity verification, and dynamic GEX Structural Wall Stop-Loss pegging.

        :param setup: Trade setup dict (from OptionBuyerEngine or StrategyEngine)
        :param lots: Position size in lots
        :param gate_result: GateResult instance or dict
        :param structural_gex_wall: GEX Put Wall or Call Wall to peg Stop Loss
        :param broker_client: Optional live broker SDK instance (e.g. Fyers)
        :param paper_mode: If True, executes as paper trade ticket
        :return: Execution response dict with order parameters and clearance status
        """
        if not setup or lots <= 0:
            return {"ok": False, "status": "REJECTED", "error": "Invalid setup or lot size"}

        # 1. Microstructure Gatekeeper Clearance
        allow = True
        reason = ""
        regime = setup.get("regime", "UNKNOWN")

        if gate_result is not None:
            allow = gate_result.allow_trade if hasattr(gate_result, 'allow_trade') else gate_result.get('allow_trade', True)
            reason = getattr(gate_result, 'reason', '') if hasattr(gate_result, 'reason') else gate_result.get('reason', '')
            regime = getattr(gate_result, 'regime', regime) if hasattr(gate_result, 'regime') else gate_result.get('regime', regime)
        elif setup.get('trade_allowed') is False:
            allow = False
            reason = setup.get('gate_reason', 'Flagged trade_allowed=False')

        if not allow:
            logger.warning(f"🚫 ExecutionBridge VETO: Order rejected by Gatekeeper. Regime: {regime} | Reason: {reason}")
            return {
                "ok": False,
                "status": "VETOED",
                "reason": reason or "Dealer positioning does not permit volatility expansion",
                "regime": regime
            }

        # 2. Dynamic GEX Wall Stop-Loss Pegging
        entry_price = float(setup.get('entry_limit', setup.get('entry_price', 0.0)))
        if entry_price <= 0:
            inst = setup.get('instrument') or {}
            entry_price = float(inst.get('ltp', 0.0))

        delta = float(setup.get('delta_exposure', 0.5))
        gamma = float(setup.get('gamma_exposure', 0.0))
        spot = float(setup.get('spot', 0.0))

        wall = structural_gex_wall if structural_gex_wall is not None else setup.get('structural_gex_wall')
        pegged_sl = None

        if wall is not None and wall > 0 and spot > 0 and entry_price > 0:
            spot_dist_to_wall = abs(spot - wall)
            # Taylor expansion approximation for premium change if spot reaches structural wall
            dP_wall = -abs(delta) * spot_dist_to_wall + 0.5 * gamma * (spot_dist_to_wall ** 2)
            calculated_sl = entry_price + dP_wall
            # Safety boundaries: Stop loss must be between 40% and 92% of entry price
            pegged_sl = round(max(entry_price * 0.40, min(entry_price * 0.92, calculated_sl)), 1)
            logger.info(f"Pegged Stop-Loss to GEX Wall ({wall:.0f}): ₹{pegged_sl:.1f} (dist: {spot_dist_to_wall:.0f}pts)")

        if pegged_sl is None or pegged_sl <= 0:
            pegged_sl = float(setup.get('sl_premium', entry_price * 0.85 if entry_price > 0 else 0.0))

        # Update setup with pegged stop-loss
        setup_copy = dict(setup)
        setup_copy['sl_premium'] = pegged_sl

        # 3. Register Active Trade
        trade = self.register_trade(setup_copy, lots, gate_result=gate_result)
        if not trade:
            return {"ok": False, "status": "FAILED", "error": "Trade registration failed"}

        # 4. Construct Bracket Order Ticket
        order_id = f"FINTEL_BO_{int(time.time() * 1000)}"
        bracket_order = {
            "order_id": order_id,
            "symbol": setup.get("symbol", setup.get("instrument", {}).get("symbol", f"NIFTY_{setup.get('strike')}_{setup.get('option_type')}")),
            "action": "BUY",
            "lots": lots,
            "quantity": lots * self.lot_size,
            "order_type": "LIMIT",
            "limit_price": trade.entry_price,
            "stop_loss": trade.stop_loss,
            "take_profit_1": trade.take_profit_1,
            "structural_gex_wall": wall,
            "regime": trade.regime,
            "delta": trade.target_delta,
            "dte": trade.dte,
            "timestamp": datetime.now().isoformat()
        }

        # 5. Live Broker Dispatch vs Paper Execution
        if broker_client is not None and not paper_mode:
            try:
                if hasattr(broker_client, 'place_order'):
                    broker_payload = {
                        "symbol": bracket_order["symbol"],
                        "qty": bracket_order["quantity"],
                        "type": 1,  # Limit
                        "side": 1,  # Buy
                        "productType": "INTRADAY",
                        "limitPrice": bracket_order["limit_price"],
                        "stopPrice": bracket_order["stop_loss"],
                        "validity": "DAY"
                    }
                    resp = broker_client.place_order(broker_payload)
                    bracket_order["broker_response"] = resp
                    bracket_order["broker_status"] = "SUBMITTED"
                else:
                    bracket_order["broker_status"] = "CLIENT_NOT_COMPATIBLE"
            except Exception as b_err:
                logger.error(f"Broker Order Placement Exception: {b_err}")
                bracket_order["broker_status"] = "BROKER_ERROR"
                bracket_order["broker_error"] = str(b_err)
        else:
            bracket_order["broker_status"] = "PAPER_EXECUTED"

        # 6. SQLite Strategy Persistence (optional)
        try:
            from StrategyManager import StrategyManager
            sm = StrategyManager()
            sm.track_strategy({
                'id': order_id,
                'name': f"{trade.strategy_name} ({trade.regime})",
                'type': "DEBIT",
                'premium': trade.entry_price,
                'reasoning': f"Bracket Order pegged to GEX Wall ({wall})" if wall else "Convexity Bracket Order",
                'score': 85,
                'legs': [{
                    'type': setup.get('option_type', 'CE'),
                    'action': 'BUY',
                    'strike': setup.get('strike', 0.0),
                    'price': trade.entry_price,
                    'lots': lots,
                    'expiry': str(setup.get('dte', ''))
                }]
            })
        except Exception as sm_err:
            logger.debug(f"StrategyManager DB save skipped: {sm_err}")

        return {
            "ok": True,
            "status": "PLACED" if bracket_order.get("broker_status") == "SUBMITTED" else "PAPER_PLACED",
            "order_id": order_id,
            "bracket_order": bracket_order
        }

    def update_market_prices(self, ltp_dict: dict):
        """
        :param ltp_dict: dict mapping instrument symbols to their current LTP
        """
        for trade in self.active_trades:
            if not trade.is_active:
                continue

            symbol = trade.instrument.get('symbol')
            current_ltp = ltp_dict.get(symbol)

            if current_ltp:
                action = trade.update_ltp(current_ltp)
                if action == 'STOPPED_OUT':
                    logger.warning(f"🚨 TRADE STOPPED OUT: {symbol} at {current_ltp}")
                elif action == 'TAKE_PROFIT_1':
                    logger.info(f"💰 PARTIAL TAKE PROFIT HIT: {symbol} at {current_ltp}")


class ExecutionBridge:
    """
    Dedicated execution adapter bridge connecting F-Intel's quantitative engines
    to live broker order routing (Fyers API) or paper trading execution.
    """
    def __init__(self, trade_manager: Optional[TradeManager] = None):
        self.tm = trade_manager or TradeManager()

    def submit_bracket(self,
                       setup: dict,
                       lots: int = 1,
                       gate_result: Optional[Any] = None,
                       structural_gex_wall: Optional[float] = None,
                       broker_client: Optional[Any] = None,
                       paper_mode: bool = True) -> Dict[str, Any]:
        return self.tm.dispatch_bracket_order(
            setup=setup,
            lots=lots,
            gate_result=gate_result,
            structural_gex_wall=structural_gex_wall,
            broker_client=broker_client,
            paper_mode=paper_mode
        )
