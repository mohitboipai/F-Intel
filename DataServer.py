import sys

# Ensure stdout can print Unicode (like ✓) on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')  # type: ignore
    except AttributeError:
        pass
        
import os
import time
import json
import threading
import gzip
import re
import pandas as pd
from flask import Flask, jsonify, send_file, request, render_template, make_response, redirect
from flask_cors import CORS
from flask_sock import Sock
from datetime import datetime
from typing import Any, Optional, Dict, List, Tuple
from fyers_auth_manager import get_fyers_instance, get_access_token
from fyers_apiv3.FyersWebsocket import data_ws
from OptionAnalytics import OptionAnalytics
try:
    import config
except ImportError:
    config = None

# Get risk-free rate from config for consistent pricing
_RISK_FREE = float(config.get("risk_free_rate", 0.051274)) if config else 0.051274

# --- CONFIG ---
from dotenv import load_dotenv
load_dotenv()

# Hardcoded secrets removed to .env
APP_ID = os.getenv("FYERS_APP_ID")
SYMBOL = "NSE:NIFTY50-INDEX"
PORT = int(os.getenv("PORT", "8082"))
HOST = os.getenv("HOST", "0.0.0.0")
BROADCAST_MODE = os.getenv("BROADCAST_MODE", "true").lower() in ("true", "1")
CHAIN_REFRESH_INTERVAL = 5 # Seconds (Safe high-speed poll with 429 backoff guard)

def _get_request_user_id() -> str:
    """Extracts and sanitizes the workspace user ID from the request."""
    uid = request.headers.get('X-User-Id') or request.headers.get('Cf-Access-Authenticated-User-Email')
    if not uid:
        uid = request.args.get('user_id') or request.args.get('user')
    if not uid and request.is_json:
        try:
            body = request.get_json(silent=True) or {}
            uid = body.get('user_id') or body.get('user')
        except Exception:
            pass
    raw_uid = str(uid or "default").strip()
    safe_uid = re.sub(r'[^a-zA-Z0-9_@.-]', '_', raw_uid)
    return safe_uid or "default"

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.jinja_env.auto_reload = True
CORS(app)  # type: ignore
sock = Sock(app)

# ── Playback & Historical Writer Integration ──────────────────────────────────
try:
    from PlaybackEngine import playback_bp
    app.register_blueprint(playback_bp)
except Exception as _e:
    print(f"DataServer: Warning registering playback_bp: {_e}")

try:
    from HistoricalDataWriter import get_writer
except ImportError:
    get_writer = None

@app.after_request
def add_no_cache_headers(response):
    if request.path.startswith('/static/') or request.path.startswith('/fragment'):
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response

class DataHub:
    def __init__(self):
        self.fyers = None
        self.fyers_ws = None
        self.access_token = None
        self.latest_data: dict[str, Any] = {
            "spot": 0.0,
            "chain": {},
            "options": [],
            "last_update": "",
            "status": "Initializing",
            "tick_count": 0
        }
        self.clients = set()
        self.lock = threading.Lock()
        self._stop_event = threading.Event()

    def authenticate(self):
        print("DataHub: Authenticating...")
        self.fyers = get_fyers_instance()
        if self.fyers:
            self.access_token = get_access_token()
            print("DataHub: Authentication Successful.")
            return True
        return False

    def broadcast(self, data):
        """Send data to all connected WebSocket clients (thread-safe)."""
        msg = json.dumps(data)
        dead = []
        # Snapshot clients without holding lock during send
        with self.lock:
            clients_snapshot = list(self.clients)
        for client in clients_snapshot:
            try:
                client.send(msg)
            except Exception:
                dead.append(client)
        # Remove dead clients under lock using set arithmetic
        if dead:
            with self.lock:
                self.clients -= set(dead)

    # --- Fyers WebSocket (Real-time Ticks) ---
    def on_ticks(self, ticks):
        ticks_list = ticks if isinstance(ticks, list) else [ticks]
        for tick in ticks_list:
            if not isinstance(tick, dict):
                continue
            if tick.get('symbol') == SYMBOL:
                lp = tick.get('ltp') or tick.get('lp')
                if lp and float(lp) > 0:
                    lp_val = float(lp)
                    now_str = datetime.now().strftime("%H:%M:%S")
                    with self.lock:
                        self.latest_data["spot"] = lp_val
                        self.latest_data["tick_count"] += 1
                        self.latest_data["last_update"] = now_str
                    if get_writer:
                        try:
                            get_writer().push_spot_tick(lp_val, self.latest_data["tick_count"])
                        except Exception:
                            pass
                    try:
                        if 'hub_cache' in globals() and hub_cache is not None:
                            hub_cache.update_spot_tick(lp_val)
                    except Exception:
                        pass
                    # Push spot update to UI immediately (support both tick and spot_tick types, and server_time)
                    self.broadcast({
                        "type": "tick",
                        "spot_type": "spot_tick",
                        "spot": lp_val,
                        "time": now_str,
                        "server_time": now_str
                    })

    def start_fyers_ws(self):
        while not self._stop_event.is_set():
            try:
                print("DataHub: Starting Fyers WebSocket...")
                app_id = APP_ID or os.getenv("FYERS_APP_ID", "")
                if not self.access_token:
                    print("DataHub: No access token available for WebSocket. Retrying in 5s...")
                    time.sleep(5)
                    continue

                full_token = self.access_token if ":" in str(self.access_token) else f"{app_id}:{self.access_token}"

                def on_conn():
                    print(f"DataHub: Fyers WebSocket connected, subscribing to {SYMBOL}...")
                    try:
                        if self.fyers_ws:
                            self.fyers_ws.subscribe(symbols=[SYMBOL], data_type="symbolData")
                            print(f"DataHub: Subscribed to {SYMBOL}")
                    except Exception as sub_err:
                        print(f"DataHub: WS subscribe error: {sub_err}")

                def on_err(err):
                    print(f"DataHub: Fyers WebSocket error: {err}")

                def on_close(msg):
                    print(f"DataHub: Fyers WebSocket connection closed: {msg}")

                self.fyers_ws = data_ws.FyersDataSocket(
                    access_token=full_token,
                    log_path=".",
                    litemode=True,
                    on_message=self.on_ticks,
                    on_error=on_err,
                    on_connect=on_conn,
                    on_close=on_close,
                    reconnect=True,
                    reconnect_retry=50
                )
                self.fyers_ws.connect()

                # Keep thread alive to monitor WebSocket and stop gracefully on shutdown
                while not self._stop_event.is_set():
                    time.sleep(1)

                try:
                    if self.fyers_ws:
                        self.fyers_ws.close_connection()
                except Exception:
                    pass
                break
            except Exception as e:
                print(f"DataHub: Fyers WebSocket fatal error: {e}")
                time.sleep(5)

    # --- Option Chain Polling ---
    def chain_loop(self):
        while not self._stop_event.is_set():
            try:
                if self.fyers:
                    # REST Fallback for Spot Price if WebSocket is silent or as a backup
                    try:
                        q_res = self.fyers.quotes({"symbols": SYMBOL})
                        if q_res and q_res.get('s') == 'ok' and q_res.get('d'):
                            lp = q_res['d'][0]['v'].get('lp')
                            if lp and float(lp) > 0:
                                lp_val = float(lp)
                                now_str = datetime.now().strftime("%H:%M:%S")
                                with self.lock:
                                    self.latest_data["spot"] = lp_val
                                    self.latest_data["last_update"] = now_str
                                try:
                                    if 'hub_cache' in globals() and hub_cache is not None:
                                        hub_cache.update_spot_tick(lp_val)
                                except Exception:
                                    pass
                                self.broadcast({
                                    "type": "tick",
                                    "spot_type": "spot_tick",
                                    "spot": lp_val,
                                    "time": now_str,
                                    "server_time": now_str
                                })
                    except Exception as e:
                        print(f"DataHub: Spot Fallback Error: {e}")

                    c_res = self.fyers.optionchain({"symbol": SYMBOL, "strikecount": 50})
                    if c_res and c_res.get('s') == 'ok':
                        chain = c_res.get('data', {})
                        opts = chain.get("optionsChain", [])

                        # Secondary fallback: extract spot from option chain index row (strike_price == -1)
                        for opt in opts[:3]:
                            if opt.get("symbol") == SYMBOL or opt.get("strike_price") == -1:
                                cand = opt.get("ltp")
                                if cand and float(cand) > 0:
                                    cand_val = float(cand)
                                    with self.lock:
                                        if self.latest_data.get("spot", 0) <= 0:
                                            self.latest_data["spot"] = cand_val
                                            self.latest_data["last_update"] = datetime.now().strftime("%H:%M:%S")
                                    break

                        with self.lock:
                            self.latest_data["chain"] = chain
                            self.latest_data["status"] = "Live"
                        # Push chain snapshot to historical DB
                        if get_writer:
                            try:
                                if opts:
                                    exp = str(chain.get("expiry", ""))
                                    norm_opts = []
                                    for o in opts:
                                        stk = o.get("strike_price", 0)
                                        if stk <= 0:
                                            continue  # Filter out index header row from option records
                                        norm_opts.append({
                                            "strike": stk,
                                            "opt_type": o.get("option_type", "CE"),
                                            "ltp": o.get("ltp", 0),
                                            "iv": o.get("iv", 0),
                                            "oi": o.get("oi", 0),
                                            "volume": o.get("volume", 0),
                                            "delta": o.get("delta", 0),
                                            "gamma": o.get("gamma", 0),
                                            "theta": o.get("theta", 0),
                                            "vega": o.get("vega", 0)
                                        })
                                    get_writer().push_chain_snapshot(norm_opts, exp)
                            except Exception:
                                pass
                        # Push chain update to UI
                        self.broadcast({"type": "chain", "chain": chain})
                    elif c_res and (c_res.get('code') == 429 or 'limit' in str(c_res).lower()):
                        print("DataHub: Rate limit encountered on optionchain, backing off for 10s...")
                        time.sleep(10)
            except Exception as e:
                print(f"DataHub: Chain Error: {e}")
            time.sleep(CHAIN_REFRESH_INTERVAL)

    def start(self):
        if not self.authenticate(): return
        
        # Start Chain Poller
        threading.Thread(target=self.chain_loop, daemon=True).start()
        
        # Start Fyers WS
        threading.Thread(target=self.start_fyers_ws, daemon=True).start()

hub = DataHub()

# ── SharedDataCache bridge ────────────────────────────────────────────────────
# A lightweight adapter so HestonCalibrator / PricingRouter can read the live
# spot and chain from DataHub without an extra Fyers API call.
from SharedDataCache import SharedDataCache as _SDC

import collections

class _DataHubCacheAdapter:
    """
    Thin adapter exposing the SharedDataCache interface on top of DataHub.
    Implements spot, raw_chain, T, heston_params, 1-min candles, and OI velocity tracking.
    """
    HESTON_TTL = 300

    def __init__(self, hub_ref):
        self._hub           = hub_ref
        self._heston_params = None
        self._heston_ts     = 0.0
        self._T             = 7 / 365   # default
        self._oi_ring       = collections.deque(maxlen=1500)
        self._candle_ring   = collections.deque(maxlen=375)
        self._current_candle = None
        self._rv_data: dict = {}

    # ── Spot ─────────────────────────────────────────────────────────
    @property
    def _spot(self) -> float:
        return self._hub.latest_data.get('spot', 0.0)

    def get_spot(self) -> float:
        return self._spot

    # ── Raw chain ──────────────────────────────────────────────────────
    def set_raw_chain(self, chain_dict: dict):
        """Called by chain_loop after a successful chain fetch."""
        pass   # data lives in hub.latest_data['chain'] — get_raw_chain reads it

    def get_raw_chain(self) -> dict | None:
        chain = self._hub.latest_data.get('chain', {})
        return chain if chain else None

    # ── T (DTE in years) ───────────────────────────────────────────────
    def set_T(self, T: float):
        self._T = max(0.0, T)

    def get_T(self) -> float:
        return self._T

    # ── Heston params (5-min TTL) ──────────────────────────────────────
    def get_heston_params(self) -> dict | None:
        if self._heston_params is None:
            return None
        if time.time() - self._heston_ts > self.HESTON_TTL:
            return None
        return self._heston_params

    def set_heston_params(self, params: dict):
        self._heston_params = params
        self._heston_ts     = time.time()
        if get_writer and params:
            try:
                get_writer().push_heston_params(params)
            except Exception:
                pass

    # ── OI Snapshot & Velocity Ring ────────────────────────────────────
    def push_oi_snapshot(self, chain_df: pd.DataFrame, spot: float = 0.0):
        if chain_df is None or chain_df.empty:
            return
        try:
            now_ts = time.time()
            spot_val = float(spot) if spot else self.get_spot()

            # Throttling: If last snapshot was recorded < 8s ago and spot hasn't moved noticeably, avoid duplicate
            if self._oi_ring:
                last_snap = self._oi_ring[-1]
                if (now_ts - last_snap['ts'] < 8.0) and abs(spot_val - last_snap.get('spot', 0.0)) < 3.0:
                    return

            oi_map = {}
            price_map = {}
            has_price = 'price' in chain_df.columns or 'ltp' in chain_df.columns
            p_col = 'price' if 'price' in chain_df.columns else ('ltp' if 'ltp' in chain_df.columns else None)
            for _, row in chain_df.iterrows():
                key = (float(row['strike']), str(row['type']))
                oi_map[key] = int(row.get('oi', 0) or 0)
                if p_col:
                    price_map[key] = float(row.get(p_col, 0.0) or 0.0)
            now_time_str = datetime.now().strftime('%H:%M:%S')
            self._oi_ring.append({
                'ts': now_ts,
                'time_str': now_time_str,
                'spot': spot_val,
                'oi_map': oi_map,
                'price_map': price_map
            })
        except Exception:
            pass

    def get_oi_velocity_data(self, window_secs: int = 900, fast_window_secs: int = 300) -> dict:
        snaps = list(self._oi_ring)
        if len(snaps) < 2:
            return {}

        latest = snaps[-1]
        now = latest['ts']

        target_15m = now - window_secs
        target_5m = now - fast_window_secs

        candidates = snaps[:-1]
        baseline_15m = min(candidates, key=lambda s: abs(s['ts'] - target_15m))
        baseline_5m = min(candidates, key=lambda s: abs(s['ts'] - target_5m))

        latest = snaps[-1]
        elapsed_min_15m = max((latest['ts'] - baseline_15m['ts']) / 60.0, 0.01)
        elapsed_min_5m = max((latest['ts'] - baseline_5m['ts']) / 60.0, 0.01)

        vel_by_strike = {}
        fast_vel_by_strike = {}
        accel_by_strike = {}
        pct_vel_by_strike = {}

        for key, oi_now in latest['oi_map'].items():
            oi_base_15m = baseline_15m['oi_map'].get(key, oi_now)
            delta_15m = oi_now - oi_base_15m
            v_15m = round(delta_15m / elapsed_min_15m, 0)
            vel_by_strike[key] = v_15m

            oi_base_5m = baseline_5m['oi_map'].get(key, oi_now)
            delta_5m = oi_now - oi_base_5m
            v_5m = round(delta_5m / elapsed_min_5m, 0)
            fast_vel_by_strike[key] = v_5m

            accel = round((v_5m - v_15m) / max(elapsed_min_15m - elapsed_min_5m, 1.0), 1)
            accel_by_strike[key] = accel

            base_ref = max(oi_base_15m, 1000)
            pct_vel_by_strike[key] = round((delta_15m / base_ref) * 100.0, 2)

        violently_unwinding = [
            k for k, v in vel_by_strike.items() if v < -100_000
        ]
        accelerating_unwind = [
            k for k, v in vel_by_strike.items() if v < -40_000 and accel_by_strike.get(k, 0) < -5_000
        ]
        exhausting_unwind = [
            k for k, v in vel_by_strike.items() if v < -40_000 and accel_by_strike.get(k, 0) > 5_000
        ]
        fortress_building = [
            k for k, v in vel_by_strike.items() if (v > 30_000 or fast_vel_by_strike.get(k, 0) > 40_000) and accel_by_strike.get(k, 0) >= 0
        ]

        is_warmed_up = elapsed_min_15m >= 8.0

        return {
            'vel_by_strike': vel_by_strike,
            'fast_vel_by_strike': fast_vel_by_strike,
            'accel_by_strike': accel_by_strike,
            'pct_vel_by_strike': pct_vel_by_strike,
            'violently_unwinding': violently_unwinding,
            'accelerating_unwind': accelerating_unwind,
            'exhausting_unwind': exhausting_unwind,
            'fortress_building': fortress_building,
            'window_secs': window_secs,
            'elapsed_min': round(elapsed_min_15m, 2),
            'is_warmed_up': is_warmed_up,
            'snapshot_count': len(snaps)
        }

    # ── 1-Min Candle Ring & Momentum Context ───────────────────────────
    def push_candle(self, candle: list):
        if candle and len(candle) >= 6:
            if self._candle_ring and self._candle_ring[-1][0] == candle[0]:
                self._candle_ring[-1] = candle
            else:
                self._candle_ring.append(candle)

    def update_spot_tick(self, spot: float, volume: float = 0.0):
        """Update live synthetic 1-min candle bar from streaming spot ticks."""
        if spot <= 0:
            return
        now_ts = int(time.time() // 60) * 60
        if not hasattr(self, '_current_candle') or self._current_candle is None:
            self._current_candle = [now_ts, spot, spot, spot, spot, max(volume, 100.0)]
        elif self._current_candle[0] == now_ts:
            self._current_candle[2] = max(self._current_candle[2], spot)
            self._current_candle[3] = min(self._current_candle[3], spot)
            self._current_candle[4] = spot
            self._current_candle[5] += max(volume, 50.0)
        else:
            self.push_candle(self._current_candle)
            self._current_candle = [now_ts, spot, spot, spot, spot, max(volume, 100.0)]

    def _backfill_candles_from_db(self):
        """Backfills 1-minute bars from today's spot ticks in intraday_chain.db if candle ring is empty."""
        try:
            import sqlite3
            today_str = datetime.now().strftime("%Y-%m-%d")
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intraday_chain.db")
            if not os.path.exists(db_path):
                return
            conn = sqlite3.connect(db_path, timeout=5.0)
            cur = conn.cursor()
            cur.execute(
                "SELECT timestamp_str, price FROM option_ticks WHERE strike = -1.0 AND timestamp_str LIKE ? ORDER BY timestamp_str ASC",
                (f"{today_str}%",)
            )
            rows = cur.fetchall()
            conn.close()
            if not rows:
                return

            bars_by_min = {}
            for ts_str, p in rows:
                if p <= 0:
                    continue
                min_key = ts_str[:16]
                if min_key not in bars_by_min:
                    bars_by_min[min_key] = [p, p, p, p, 500.0]
                else:
                    bar = bars_by_min[min_key]
                    bar[1] = max(bar[1], p)
                    bar[2] = min(bar[2], p)
                    bar[3] = p
                    bar[4] += 100.0

            for min_key, (o, h, l, c, vol) in sorted(bars_by_min.items()):
                try:
                    dt = datetime.strptime(min_key, "%Y-%m-%d %H:%M")
                    unix_ts = int(dt.timestamp())
                    self.push_candle([unix_ts, o, h, l, c, vol])
                except Exception:
                    pass
        except Exception:
            pass

    def get_recent_candles(self, n: int = 60) -> list:
        if not self._candle_ring:
            self._backfill_candles_from_db()
        return list(self._candle_ring)[-n:]

    def get_momentum_data(self) -> dict:
        """
        Return intraday momentum and VWAP context derived from 1-min candles.
        Computes VWAP as sum(typical_price * volume) / sum(volume).
        """
        if not self._candle_ring:
            self._backfill_candles_from_db()
        candles = list(self._candle_ring)
        spot_ref = float(self._spot or 0.0)
        if not candles:
            return {'vwap': spot_ref, 'status': 'NEUTRAL', 'volume': 0, 'total_volume': 0, 'candle_count': 0}

        total_pv = 0.0
        total_vol = 0.0
        for c in candles:
            if len(c) >= 6:
                h, l, cl, vol = float(c[2]), float(c[3]), float(c[4]), float(c[5])
                tp = (h + l + cl) / 3.0
                eff_v = max(vol, 1.0)
                total_pv += tp * eff_v
                total_vol += eff_v

        vwap = (total_pv / total_vol) if total_vol > 0 else (float(candles[-1][4]) if len(candles[-1]) >= 5 else spot_ref)
        if vwap <= 0:
            vwap = spot_ref

        status = 'NEUTRAL'
        if candles and len(candles[-1]) >= 5:
            last_c = float(candles[-1][4])
            if last_c > vwap:
                status = 'LONG'
            elif last_c < vwap:
                status = 'SHORT'

        return {
            'vwap': round(vwap, 2),
            'status': status,
            'total_volume': int(total_vol),
            'candle_count': len(candles)
        }

    # ── Realized Volatility / OHLC Data ────────────────────────────────
    def get_rv_data(self, force: bool = False) -> dict:
        """Returns cached Realized Volatility / OHLC data if available."""
        if self._rv_data and not force:
            return self._rv_data
        return self._rv_data or {}

    def set_rv_data(self, rv_dict: dict):
        if rv_dict and isinstance(rv_dict, dict):
            self._rv_data = rv_dict
            if get_writer:
                try:
                    get_writer().push_vol_snapshot(rv_dict)
                except Exception:
                    pass

    def get_rv(self) -> float:
        """Returns consensus or 20d realized volatility as a float."""
        rv_dict = self.get_rv_data()
        if rv_dict and isinstance(rv_dict, dict):
            return float(rv_dict.get('consensus_rv') or rv_dict.get('rv_20d') or 13.0)
        return 13.0


hub_cache = _DataHubCacheAdapter(hub)

# Register hub_cache with PricingRouter so it can find Heston params without Fyers
try:
    from PricingRouter import register_shared_cache
    register_shared_cache(hub_cache)
except Exception:
    pass



@sock.route('/stream')
def stream(ws):
    with hub.lock:
        hub.clients.add(ws)
    # Send initial state
    with hub.lock:
        ws.send(json.dumps({"type": "init", "data": hub.latest_data}))
    
    try:
        while True:
            data = ws.receive() # Keep connection alive
            if data is None: break
    finally:
        with hub.lock:
            hub.clients.discard(ws)

@app.route('/get_data', methods=['GET'])
def get_data():
    with hub.lock:
        return jsonify(hub.latest_data)

@app.route('/status', methods=['GET'])
def status():
    """Health check endpoint for DataClient.is_alive()."""
    with hub.lock:
        spot = hub.latest_data.get('spot', 0.0)
        status_val = hub.latest_data.get('status', 'Initializing')
    return jsonify({
        'ok': True,
        'status': status_val,
        'spot': spot,
        'time': datetime.now().strftime('%H:%M:%S')
    })

def _ensure_positions_terminal(content: str) -> str:
    """Ensure positions terminal tab, badges, and scripts are present in dashboard HTML."""
    if 'id="tab-positions"' in content and 'positions_terminal.js' in content:
        return content

    pos_shell_path = os.path.join(os.path.dirname(__file__), 'templates', 'positions_shell.html')
    pos_shell = ""
    if os.path.exists(pos_shell_path):
        try:
            with open(pos_shell_path, 'r', encoding='utf-8') as f:
                pos_shell = f.read()
        except Exception:
            pass

    # 1. Header pill
    if 'id="top-pos-pill"' not in content:
        pos_pill_html = '<span id="top-pos-pill" class="status-indicator" style="background:rgba(0,229,255,0.08); color:var(--text-main, #d1d4dc); border:1px solid rgba(0,229,255,0.25); font-size:11px; font-weight:700; cursor:pointer;" title="Active Positions &amp; Strategy Radar"><span id="top-pos-dot" style="display:inline-block; width:6px; height:6px; border-radius:50%; background:#00e5ff; margin-right:5px;"></span><span id="top-pos-text">POS: 0 (₹0)</span></span>\n                '
        if '<span id="ws-status-badge"' in content:
            content = content.replace('<span id="ws-status-badge"', pos_pill_html + '<span id="ws-status-badge"')
        elif '<div class="system-badges">' in content:
            content = content.replace('<div class="system-badges">', '<div class="system-badges">\n' + pos_pill_html)

    # 2. Tab button
    if 'data-tab="positions"' not in content:
        tab_btn_html = '        <button class="tab-btn" data-tab="positions">\n            <svg class="tab-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>\n            <span>POSITIONS &amp; SIGNALS</span>\n        </button>\n    </nav>'
        content = content.replace('</nav>', tab_btn_html)

    # 3. Workspace tab panel
    if 'id="tab-positions"' not in content and pos_shell:
        tab_panel_html = f'        <section id="tab-positions" class="tab-content">{pos_shell}</section>\n    </main>'
        content = content.replace('</main>', tab_panel_html)

    # 4. Client script
    if 'positions_terminal.js' not in content:
        script_tag = '    <script src="/static/js/positions_terminal.js?v=20261015_v2_regime"></script>\n</body>'
        content = content.replace('</body>', script_tag)

    return content

def _sanitize_dashboard_html(content: str) -> str:
    """Strip removed UI radar cards and ensure historical signals table is fully equipped."""
    if not content:
        return content

    # 1. Remove Option Buyer Radar and Gamma Cascade UI cards if present
    content = re.sub(r'<!--\s*5\.\s*OPTION BUYER RADAR\s*-->.*?<!--\s*3\.\s*REAL-TIME OI DYNAMICS', '<!-- 3. REAL-TIME OI DYNAMICS', content, flags=re.DOTALL)
    content = re.sub(r'<div id="gex-rebalance-card".*?<!--\s*3\.\s*REAL-TIME OI DYNAMICS', '<!-- 3. REAL-TIME OI DYNAMICS', content, flags=re.DOTALL)
    content = re.sub(r'<div id="gamma-cascade-card".*?<!--\s*3\.\s*REAL-TIME OI DYNAMICS', '<!-- 3. REAL-TIME OI DYNAMICS', content, flags=re.DOTALL)

    # 2. Remove radar script tags
    content = content.replace('    <script src="/static/js/gex_rebalance_radar.js?v=20260918_v2"></script>\n', '')
    content = content.replace('    <script src="/static/js/gamma_cascade_radar.js?v=20260924_v1"></script>\n', '')

    # 3. Upgrade Section 4 in Positions Terminal to Historical Signals if legacy session header exists
    if 'SESSION RESOLVED SIGNALS' in content:
        pos_shell_path = os.path.join(os.path.dirname(__file__), 'templates', 'positions_shell.html')
        if os.path.exists(pos_shell_path):
            try:
                with open(pos_shell_path, 'r', encoding='utf-8') as pf:
                    ps = pf.read()
                idx = ps.find('<!-- 4. All Historical Signals')
                if idx != -1:
                    sec4_chunk = ps[idx:].rstrip()
                    if sec4_chunk.endswith('</div>'):
                        sec4_chunk = sec4_chunk[:-6].rstrip()
                    content = re.sub(
                        r'<!--\s*4\.\s*Session Resolved Signals.*?(?=</section>|</div>\s*</div>\s*<div id="frag-spot"|</div>\s*</section>|$)',
                        sec4_chunk + '\n',
                        content,
                        flags=re.DOTALL
                    )
            except Exception:
                pass

    return content

@app.route('/', methods=['GET'])
@app.route('/unified_dashboard.html', methods=['GET'])
def index():
    tpl_path = os.path.join(os.path.dirname(__file__), 'templates', 'unified_dashboard.html')
    if os.path.exists(tpl_path):
        with open(tpl_path, 'r', encoding='utf-8') as f:
            content = f.read()
        content = content.replace('backtest_studio.js?v=20260926_v2_strike_bhavcopy', 'backtest_studio.js?v=20260928_v3_robust_fix')
        content = _ensure_positions_terminal(content)
        content = _sanitize_dashboard_html(content)
        response = make_response(content)
        response.mimetype = 'text/html'
    else:
        raw = ""
        if os.path.exists('unified_dashboard.html'):
            with open('unified_dashboard.html', 'r', encoding='utf-8') as f:
                raw = f.read()
            raw = _ensure_positions_terminal(raw)
            raw = _sanitize_dashboard_html(raw)
            response = make_response(raw)
            response.mimetype = 'text/html'
        else:
            response = send_file('unified_dashboard.html')
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

class _FragmentCache:
    def __init__(self) -> None:
        self.mtime: float = 0.0
        self.content: str = ""
        self.gzip_content: bytes = b""
        self.etag: str = ""
        self.tabs: dict[str, str] = {}
        self.gzip_tabs: dict[str, bytes] = {}

_FRAG_CACHE = _FragmentCache()

@app.route('/fragment', methods=['GET'])
def serve_fragment():
    """Serve the latest pre-rendered dashboard fragment with Gzip, ETag, and tab targeting."""
    global _FRAG_CACHE
    frag_file = os.path.join(os.path.dirname(__file__), 'unified_dashboard_fragment.html')
    if not os.path.exists(frag_file):
        frag_file = 'unified_dashboard_fragment.html'

    try:
        if os.path.exists(frag_file):
            cur_mtime = float(os.path.getmtime(frag_file))
            if cur_mtime != _FRAG_CACHE.mtime or not _FRAG_CACHE.content:
                for _ in range(3):
                    try:
                        with open(frag_file, 'r', encoding='utf-8') as f:
                            raw = f.read()
                        if raw and len(raw) > 100:
                            raw = _sanitize_dashboard_html(raw)
                            _FRAG_CACHE.mtime = cur_mtime
                            _FRAG_CACHE.content = raw
                            _FRAG_CACHE.gzip_content = gzip.compress(raw.encode('utf-8'))
                            _FRAG_CACHE.etag = f'"{int(cur_mtime)}-{len(raw)}"'
                            _FRAG_CACHE.tabs = {}
                            _FRAG_CACHE.gzip_tabs = {}
                            break
                    except Exception:
                        time.sleep(0.05)
    except Exception:
        pass

    content: str = _FRAG_CACHE.content
    if not content:
        return '<div id="frag-regime"></div>', 200

    target_tab = request.args.get('tab', '').strip().lower()
    etag: str = _FRAG_CACHE.etag
    if target_tab:
        etag = f'{etag[:-1]}-{target_tab}"'

    # ETag / 304 Not Modified check
    if_none_match = request.headers.get('If-None-Match')
    if if_none_match and if_none_match == etag:
        res = make_response('', 304)
        res.headers['ETag'] = etag
        res.headers['Cache-Control'] = 'no-cache, must-revalidate'
        return res

    accept_gzip = 'gzip' in request.headers.get('Accept-Encoding', '').lower()

    # Tab targeting: if specific tab requested, extract it plus frag-spot
    if target_tab and target_tab in ['chain', 'regime', 'theta', 'mm', 'iv', 'builder', 'positions']:
        if target_tab not in _FRAG_CACHE.tabs:
            pattern = rf'(<div id="frag-{target_tab}">[\s\S]*?</div>\s*)(?=<div id="frag-|\Z)'
            m_tab = re.search(pattern, content)
            m_spot = re.search(r'(<div id="frag-spot"[\s\S]*?</div>)', content)
            tab_html = (m_tab.group(1) if m_tab else "") + (m_spot.group(1) if m_spot else "")
            if not m_tab and target_tab == 'positions':
                pos_shell_path = os.path.join(os.path.dirname(__file__), 'templates', 'positions_shell.html')
                pos_shell = ""
                if os.path.exists(pos_shell_path):
                    try:
                        with open(pos_shell_path, 'r', encoding='utf-8') as f:
                            pos_shell = f.read()
                    except Exception:
                        pass
                tab_html = f'<div id="frag-positions">{pos_shell}</div>' + (m_spot.group(1) if m_spot else "")
            elif not tab_html:
                tab_html = content
            _FRAG_CACHE.tabs[target_tab] = tab_html
            _FRAG_CACHE.gzip_tabs[target_tab] = gzip.compress(tab_html.encode('utf-8'))

        if accept_gzip and target_tab in _FRAG_CACHE.gzip_tabs:
            res = make_response(_FRAG_CACHE.gzip_tabs[target_tab])
            res.headers['Content-Encoding'] = 'gzip'
        else:
            res = make_response(_FRAG_CACHE.tabs[target_tab])
    else:
        # Full fragment
        if accept_gzip and _FRAG_CACHE.gzip_content:
            res = make_response(_FRAG_CACHE.gzip_content)
            res.headers['Content-Encoding'] = 'gzip'
        else:
            res = make_response(content)

    res.mimetype = 'text/html'
    res.headers['ETag'] = etag
    res.headers['Vary'] = 'Accept-Encoding'
    res.headers['Cache-Control'] = 'no-cache, must-revalidate, max-age=0'
    res.headers['Pragma'] = 'no-cache'
    return res

@app.route('/static/manifest.json', methods=['GET'])
def serve_manifest():
    return send_file('static/manifest.json')

@app.route('/static/sw.js', methods=['GET'])
def serve_sw():
    response = send_file('static/sw.js')
    response.headers['Cache-Control'] = 'no-cache'
    return response

@app.route('/static/icon.png', methods=['GET'])
def serve_icon():
    return send_file('static/icon.png')

# ─────────────────────────────────────────────
# Strategy Engine API Endpoints
# ─────────────────────────────────────────────

# Lazy imports (avoid circular/slow imports at module load)
_bt_cache = {}          # strategy_type → latest BacktestReport
_bt_running = {}        # strategy_type → True/False

# ─────────────────────────────────────────────────────────────────────────────
# Strategy Wizard API  (Enhancement 3A)
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# SENSIBULL BUILDER API (Enhancement 4)
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/chain/live', methods=['GET'])
def api_chain_live():
    """
    Returns the live option chain enriched with BSM Greeks.
    """
    try:
        from StrategyEngine import bsm_greeks, bsm_implied_volatility
        
        spot = hub.latest_data.get('spot', 0.0)
        chain_raw = hub.latest_data.get('chain', {})
        options = chain_raw.get('optionsChain', [])
        T = hub_cache.get_T()

        enriched_options = []
        for o in options:
            strike = float(o.get('strike_price', 0))
            opt_type = 'CE' if o.get('option_type', '') in ('CE', 'CALL') else 'PE'
            ltp = float(o.get('ltp', 0) or 0)
            iv = float(o.get('iv', 0) or 0)
            oi = int(o.get('oi', 0) or 0)
            
            if iv == 0 and ltp > 0 and spot > 0:
                iv = bsm_implied_volatility(ltp, spot, strike, T, _RISK_FREE, opt_type) * 100.0

            # Calculate Greeks if IV > 0
            greeks = {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}
            if iv > 0 and spot > 0:
                greeks = bsm_greeks(spot, strike, T, _RISK_FREE, iv/100.0, opt_type)
                
            enriched_options.append({
                'strike': strike,
                'type': opt_type,
                'ltp': ltp,
                'iv': iv,
                'oi': oi,
                'greeks': greeks
            })

        return jsonify({
            'ok': True,
            'spot': spot,
            'T': T,
            'expiry': chain_raw.get('expiry', 'Current'),
            'options': enriched_options
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/builder/analyze', methods=['POST'])
def api_builder_analyze():
    """
    Analyzes an arbitrary basket of option legs.
    Returns: Payload for chart (T+0, Expiry), Greeks, Summary Stats.
    """
    try:
        from StrategyEngine import OptionLeg, Strategy
        import numpy as np

        body = request.get_json(force=True) or {}
        legs_raw = body.get('legs', [])
        target_date_offset = float(body.get('target_days_offset') if body.get('target_days_offset') is not None else body.get('target_date_offset', 0)) # days from now
        target_spot_offset = float(body.get('spot_shift_pct') if body.get('spot_shift_pct') is not None else body.get('target_spot_offset', 0)) # percent (e.g. 2 for +2%)
        
        spot = float(body.get('spot') or hub.latest_data.get('spot', 0.0))
        if spot <= 0:
            strikes = [float(lg.get('strike', 0)) for lg in legs_raw if float(lg.get('strike', 0)) > 0]
            spot = float(np.mean(strikes)) if strikes else 0.0
        
        if spot <= 0:
            return jsonify({'ok': False, 'error': 'Spot not available'}), 503

        try:
            T_now = hub_cache.get_T()
            if not T_now or T_now <= 0:
                T_now = 7.0 / 365.0
        except Exception:
            T_now = 7.0 / 365.0

        # Parse Legs
        legs = []
        for lg in legs_raw:
            iv_raw = lg.get('iv', 15.0)
            adjusted_iv = max(0.01, iv_raw) / 100.0 if iv_raw > 1.0 else max(0.001, iv_raw)
            
            legs.append(OptionLeg(
                opt_type    = lg.get('opt_type') or lg.get('type', 'CE'),
                action      = lg.get('action', 'SELL'),
                strike      = float(lg.get('strike', 0)),
                entry_price = float(lg.get('price', 0)),
                iv          = adjusted_iv,
                lots        = int(lg.get('lots', 1)),
                expiry      = lg.get('expiry', ''),
            ))
            
        strategy = Strategy("Custom Builder", legs, "CUSTOM")
        
        if not legs:
            return jsonify({'ok': True, 'empty': True})

        # Base Analysis
        T_target = max(0.0, T_now - (target_date_offset / 365.0))
        
        # Spot Range (±10%) around the targeted offset
        grid_center = spot * (1 + target_spot_offset / 100.0)
        range_pct = 0.10
        spot_range = np.linspace(grid_center * (1 - range_pct), grid_center * (1 + range_pct), 50)
        
        from StrategyEngine import NIFTY_LOT

        # Payoffs in Rupee terms (lot_size=65 * lots)
        pnl_expiry = strategy.payoff_at_expiry_lots(spot_range, lot_size=NIFTY_LOT)
        pnl_target = strategy.payoff_now_bsm_lots(spot_range, T=T_target, lot_size=NIFTY_LOT)
        
        # Stats in Rupees
        max_profit = strategy.max_profit_lots(spot_range, lot_size=NIFTY_LOT)
        max_loss = strategy.max_loss_lots(spot_range, lot_size=NIFTY_LOT)
        breakevens = strategy.breakevens(spot_range)
        
        # Target Stats in Rupees
        projected_pnl = float(strategy.payoff_now_bsm_lots(np.array([grid_center]), T=T_target, lot_size=NIFTY_LOT)[0])
        
        # Calculate target breakevens (roots of pnl_target)
        target_breakevens = []
        for i in range(len(spot_range) - 1):
            if pnl_target[i] * pnl_target[i+1] < 0:
                # Linear interpolation
                x0, y0 = spot_range[i], pnl_target[i]
                x1, y1 = spot_range[i+1], pnl_target[i+1]
                be = x0 - y0 * (x1 - x0) / (y1 - y0)
                target_breakevens.append(float(be))
        
        # Find ATM IV for POP
        atm_iv = 15.0
        if legs:
            atm_iv = sum(l.iv for l in legs) / len(legs)
            
        pop = strategy.pop(spot, T_now, atm_iv) * 100
        net_premium = strategy.net_premium_lots
        
        # Serialize infinities to strings to prevent JS JSON.parse errors
        import math
        if math.isinf(max_profit): max_profit = "Infinity" if max_profit > 0 else "-Infinity"
        if math.isinf(max_loss): max_loss = "Infinity" if max_loss > 0 else "-Infinity"
        
        # Greeks
        net_greeks = strategy.net_greeks(spot, T_target)

        chart_payload = {
            'spots': spot_range.tolist(),
            'spot_prices': spot_range.tolist(),
            'pnl_expiry': pnl_expiry.tolist(),
            'pnl_target': pnl_target.tolist(),
            'breakevens': breakevens,
            'target_breakevens': target_breakevens,
            'T_target': T_target
        }

        return jsonify({
            'ok': True,
            'atm_iv': atm_iv,
            'projected_pnl': projected_pnl,
            'summary': {
                'max_profit': max_profit,
                'max_loss': max_loss,
                'breakevens': breakevens,
                'target_breakevens': target_breakevens,
                'projected_pnl': projected_pnl,
                'pop': pop,
                'net_premium': net_premium
            },
            'greeks': net_greeks,
            'chart': chart_payload,
            'chart_data': chart_payload
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/wizard', methods=['POST'])
def api_wizard():
    """
    POST /api/wizard
    """
    try:
        from StrategyWizard import StrategyWizard
        from StrategyEngine import OptionLeg, Strategy, PayoffEngine
        from WizardHistoryManager import WizardHistoryManager, get_user_wizard_manager
        history_mgr = get_user_wizard_manager(_get_request_user_id())
        import numpy as np
        
        body = request.get_json(force=True) or {}
        view       = body.get('view', 'NEUTRAL').upper()
        risk       = body.get('risk', 'MODERATE').upper()
        capital    = float(body.get('capital', 100000))
        conviction = body.get('conviction', 'MODERATE').upper()

        spot  = hub.latest_data.get('spot', 0.0)
        chain = hub.latest_data.get('chain', {})
        if spot <= 0:
            return jsonify({'ok': False, 'error': 'Spot price not available'}), 503

        import pandas as pd
        df_chain = pd.DataFrame([
            {
                'strike': float(o.get('strike_price', 0)),
                'type':   'CE' if o.get('option_type', '') in ('CE', 'CALL') else 'PE',
                'price':  float(o.get('ltp', 0) or 0),
                'iv':     float(o.get('iv', 0) or 0),
                'oi':     int(o.get('oi', 0) or 0),
            }
            for o in chain.get('optionsChain', [])
        ])

        atm_iv = 15.0
        skew_ratio = 1.0
        T = hub_cache.get_T()
        if not df_chain.empty:
            dist = abs(df_chain['strike'] - spot)
            atm_row = df_chain.loc[dist.idxmin()]
            atm_val = atm_row.get('iv')
            if hasattr(atm_val, 'iloc'): atm_val = atm_val.iloc[0]
            atm_iv  = float(str(atm_val)) if atm_val is not None else 15.0
            pe_ivs = df_chain[df_chain['type'] == 'PE']['iv'].replace(0, np.nan).dropna()
            skew_ratio = (pe_ivs.median() / atm_iv) if atm_iv > 0 and not pe_ivs.empty else 1.0

        expiry = chain.get('expiry', '')
        if not expiry:
            for o in chain.get('optionsChain', []):
                e = o.get('expiry', '')
                if e:
                    expiry = e
                    break
        
        from KeyLevelsEngine import KeyLevelsEngine
        kle = KeyLevelsEngine()
        walls = kle.calculate_oi_walls(df_chain, spot)
        
        gex_snap = _gex_snapshot
        oi_bias = gex_snap.get('oi_surge', {}).get('bias', 0.0)
        if oi_bias > 0.1:
            oi_pressure = 'BULLISH'
        elif oi_bias < -0.1:
            oi_pressure = 'BEARISH'
        else:
            oi_pressure = 'NEUTRAL'
            
        term_spread = 0.0 # TODO: compute from front vs next-expiry ATM IV

        market_context = {
            'T':              T,
            'iv':             atm_iv,
            'atm_iv':         atm_iv,
            'vrp':            0.0,
            'regime':         gex_snap.get('regime', 'COMPRESSION'),
            'call_wall':      walls.get('call_wall', 0),
            'put_wall':       walls.get('put_wall', 0),
            'em':             spot * (atm_iv / 100) * np.sqrt(T),
            'oi_pressure':    oi_pressure,
            'DTE':            max(1, int(T * 365)),
            'skew_ratio':     skew_ratio,
            'explosion_score': gex_snap.get('score', 0),
            'term_spread':    term_spread,
            'heston_params':  hub_cache.get_heston_params(),
        }

        wizard = StrategyWizard(spot, df_chain, market_context, expiry)
        recs   = wizard.recommend(view, risk, capital, conviction)

        results = []
        for rec in recs:
            strat = rec['strategy']
            d     = strat.to_dict()

            sigma = atm_iv / 100.0
            pop   = strat.pop(spot, T, sigma) * 100

            engine     = PayoffEngine(strat, spot, T, sigma)
            risk_dials = engine.build_risk_dial_data()

            results.append({
                'name':          strat.name,
                'score':         rec['score'],
                'view_match':    rec['view_match'],
                'max_loss_inr':  round(rec['max_loss_inr'], 0),
                'lots_possible': rec['lots_possible'],
                'reasoning':     rec['reasoning'],
                'legs':          d['legs'],
                'net_premium':   round(strat.net_premium, 2),
                'pop':           round(pop, 1),
                'risk_dials':    risk_dials,
            })

        # Add top recommendation to history if we have any
        if results:
            top = results[0]
            # rationale is a list of strings, join it
            rationale_str = " ".join(top['reasoning']) if isinstance(top['reasoning'], list) else str(top['reasoning'])
            # Create a more contextual rationale string based on the dashboard metrics
            regime_str = market_context.get('regime', 'UNKNOWN')
            cw = market_context.get('call_wall', 0)
            pw = market_context.get('put_wall', 0)
            full_rationale = f"Dashboard shows {regime_str} regime. Spot at {spot:.0f} (CW: {cw}, PW: {pw}). {rationale_str}"
            
            history_mgr.add_recommendation(top['name'], top['legs'], full_rationale, top['score'])

        return jsonify({'ok': True, 'strategies': results})

    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500

@app.route('/api/wizard/history', methods=['GET'])
def api_wizard_history():
    try:
        from WizardHistoryManager import WizardHistoryManager, get_user_wizard_manager
        mgr = get_user_wizard_manager(_get_request_user_id())
        return jsonify({'ok': True, 'history': mgr.get_today_history()})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/scenario', methods=['POST'])
def api_scenario():
    try:
        from ScenarioEngine import ScenarioEngine
        from StrategyEngine import OptionLeg, Strategy
        import numpy as np

        body         = request.get_json(force=True) or {}
        strat_dict   = body.get('strategy', {})
        range_pct    = float(body.get('spot_range_pct', 10)) / 100.0
        n_spot       = int(body.get('n_spot', 21))

        legs_raw = strat_dict.get('legs', [])
        if not legs_raw:
            return jsonify({'ok': False, 'error': 'No legs provided'}), 400

        legs = []
        for lg in legs_raw:
            iv_raw = lg.get('iv', 15.0)
            iv_dec = (iv_raw / 100.0) if iv_raw > 1 else float(iv_raw)
            legs.append(OptionLeg(
                opt_type    = lg.get('type', 'CE'),
                action      = lg.get('action', 'SELL'),
                strike      = float(lg.get('strike', 0)),
                entry_price = float(lg.get('price', 0)),
                iv          = iv_dec,
                lots        = int(lg.get('lots', 1)),
                expiry      = lg.get('expiry', ''),
            ))
        strat_type = strat_dict.get('type', 'CREDIT')
        strat_name = strat_dict.get('name', 'Custom')
        strategy   = Strategy(strat_name, legs, strat_type)

        spot  = hub.latest_data.get('spot', 0.0)
        T     = hub_cache.get_T()
        sigma = float(strat_dict.get('net_premium', 0)) / max(spot, 1) if spot > 0 else 0.15
        
        chain = hub.latest_data.get('chain', {})
        if chain.get('optionsChain'):
            import pandas as pd
            df_c = pd.DataFrame(chain.get('optionsChain', []))
            if not df_c.empty and 'iv' in df_c.columns and 'strike_price' in df_c.columns:
                df_c['dist'] = abs(df_c['strike_price'].astype(float) - spot)
                atm_val = df_c.loc[df_c['dist'].idxmin(), 'iv']
                if hasattr(atm_val, 'iloc'): atm_val = atm_val.iloc[0]
                atm_iv = float(str(atm_val)) if atm_val is not None else 15.0
                sigma  = atm_iv / 100.0

        engine = ScenarioEngine(strategy, spot, T, max(0.01, sigma))
        grid   = engine.compute_grid(spot_pct_range=(-range_pct, range_pct),
                                     n_spot=n_spot)
        ladder = engine.spot_ladder(spot_pct_range=(-range_pct, range_pct),
                                    n=n_spot)

        return jsonify({'ok': True, 'grid': grid, 'ladder': ladder})

    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500

# GEX / Signals / Regime / Dealer API
# ─────────────────────────────────────────────────────────────────────────────

_gex_snapshot: dict = {
    "score": 0, "regime": "UNKNOWN", "net_gex": 0,
    "strikes": [], "direction": "NEUTRAL", "last_update": "",
    # New fields from calculations/GexEngine
    "zero_gamma_level": 0, "dealer_long_pct": 0, "dealer_short_pct": 0,
    "spot_gamma": 0, "forward_gex": 0,
}
_gex_lock = threading.Lock()

# In-memory dealer snapshot (refreshed together with GEX)
_dealer_snapshot: dict = {
    "net_dex": 0, "net_gex_shares": 0, "net_vanna": 0, "net_charm": 0,
    "hedge_spot_up": 0, "hedge_iv_up": 0, "hedge_1day": 0,
    "strike_dex": [], "strike_gex": [], "last_update": "",
}
_dealer_lock = threading.Lock()

# In-memory Gamma Explosion & Absorption snapshot
_gamma_explosion_snapshot: dict = {
    "ok": True, "active_pins": [], "retest_absorptions": [], "explosion_targets": {}, "recent_history": []
}
_gamma_explosion_lock = threading.Lock()
try:
    from calculations.GammaExplosionEngine import GammaExplosionEngine
    _ge_lot = config.get("nifty_lot_size", 65) if config else 65
    _gamma_explosion_engine = GammaExplosionEngine(lot_size=_ge_lot)
except Exception as _ge_init_e:
    _gamma_explosion_engine = None
    print(f"[GAMMA_EXPLOSION] Init warning: {_ge_init_e}")

# In-memory GEX Rebalance & Option Buyer Radar snapshot
_gex_rebalance_snapshot: dict = {
    "ok": True, "status": "MONITORING", "action_summary": "Initializing Option Buyer Radar..."
}
_gex_rebalance_lock = threading.Lock()
try:
    from calculations.GexRebalanceEngine import GexRebalanceEngine
    _gr_lot = config.get("nifty_lot_size", 65) if config else 65
    _gex_rebalance_engine = GexRebalanceEngine(lot_size=_gr_lot)
except Exception as _gr_init_e:
    _gex_rebalance_engine = None
    print(f"[GEX_REBALANCE] Init warning: {_gr_init_e}")

# In-memory Intraday Signal Engine snapshot
_intraday_signal_snapshot: dict = {"ok": True, "score": 0.0, "actionable": False}
_intraday_signal_lock = threading.Lock()
try:
    from calculations.IntradayGammaSignalEngine import IntradayGammaSignalEngine
    _ids_lot = config.get("nifty_lot_size", 65) if config else 65
    _intraday_signal_engine = IntradayGammaSignalEngine(lot_size=_ids_lot)
except Exception as _ids_init_e:
    _intraday_signal_engine = None
# In-memory Microstructure Execution Gatekeeper snapshot
_gate_snapshot: dict = {
    "ok": True,
    "allow_trade": False,
    "regime": "UNKNOWN",
    "reason": "Initializing Gatekeeper...",
    "s_flip": 0.0,
    "s_flip_dist_pct": 0.0,
    "net_gex": 0.0,
    "net_vanna": 0.0,
    "net_charm": 0.0,
    "net_vanna_cr": 0.0,
    "net_charm_cr": 0.0,
    "last_update": "",
}
_gate_lock = threading.Lock()

# In-memory Zero-Lag DSP Signal Engine snapshot
_dsp_snapshot: dict = {
    "ok": True,
    "dominant_cycle": 20,
    "cutoff_period": 10,
    "super_smoother": 0.0,
    "ss_slope": 0.0,
    "cog": 0.0,
    "cog_signal": 0.0,
    "dsp_trigger": "NEUTRAL",
    "call_trigger": False,
    "put_trigger": False,
    "last_update": "",
}
_dsp_lock = threading.Lock()
_spot_buffer: collections.deque = collections.deque(maxlen=120)

# In-memory Multi-Timeframe OI Velocity Engine
try:
    from calculations.OiVelocityEngine import OiVelocityEngine
    _vel_lot = config.get("nifty_lot_size", 65) if config else 65
    _oi_velocity_engine = OiVelocityEngine(lot_size=_vel_lot)
except Exception as _vel_init_e:
    _oi_velocity_engine = None
    print(f"[OI_VELOCITY] Init warning: {_vel_init_e}")

# In-memory IV Surface & Real-Time Smile Engine
_iv_surface_snapshot: dict = {}
_iv_surface_lock = threading.Lock()
try:
    from calculations.IvSurfaceEngine import IvSurfaceEngine
    _iv_surface_engine = IvSurfaceEngine()
except Exception as _iv_init_e:
    _iv_surface_engine = None
    print(f"[IV_SURFACE] Init warning: {_iv_init_e}")

# In-memory 0DTE Gamma Ignition Scanner snapshot
_ignition_scanner_snapshot: dict = {
    "ok": True, "candidates": [], "scan_count": 0, "compressed_count": 0, "spot_compressed": False
}
_ignition_scanner_lock = threading.Lock()

# Per-strategy alert cooldown timestamps (Strategy Alert Engine)
_strat_alert_ts: dict = {}
try:
    from calculations.IgnitionScannerEngine import IgnitionScannerEngine
    _ise_lot = config.get("nifty_lot_size", 65) if config else 65
    _ignition_scanner_engine = IgnitionScannerEngine(lot_size=_ise_lot)
except Exception as _ise_init_e:
    _ignition_scanner_engine = None
    print(f"[IGNITION_SCANNER] Init warning: {_ise_init_e}")

# In-memory Independent Option Seller & Market Regime Engine
_last_option_seller_key: str = ""
_last_option_seller_alert_ts: float = 0.0

try:
    from OptionSellerEngine import OptionSellerEngine
    _option_seller_engine = OptionSellerEngine()
except Exception as _sel_init_e:
    _option_seller_engine = None
    print(f"[OPTION_SELLER] Init warning: {_sel_init_e}")


def _get_seller_regime_model() -> dict[str, Any]:
    if not _option_seller_engine:
        return {"ok": False, "error": "OptionSellerEngine not initialized"}
    try:
        spot = float(hub.latest_data.get('spot', 0.0) or 0.0)
        chain_raw = hub.latest_data.get('chain', {})
        options = chain_raw.get('optionsChain', [])
        T_now = hub_cache.get_T() if hub_cache else 7.0 / 365.0

        # Key levels
        kl_data = {}
        if options and spot > 0:
            try:
                import pandas as pd
                from KeyLevelsEngine import KeyLevelsEngine
                kle = KeyLevelsEngine()
                kle.fyers = hub.fyers
                records = []
                for o in options:
                    otype = 'CE' if o.get('option_type', '') in ('CE', 'CALL') else 'PE'
                    records.append({
                        'strike': float(o.get('strike_price', 0)),
                        'type': otype,
                        'oi': float(o.get('oi', 0) or 0),
                    })
                df_kl = pd.DataFrame(records)
                if not df_kl.empty:
                    kl_data['max_pain'] = kle.calculate_max_pain(df_kl)
                    kl_data['pcr'] = kle.calculate_pcr(df_kl)
                    walls = kle.calculate_oi_walls(df_kl, spot)
                    kl_data['call_wall'] = walls.get('call_wall', 0)
                    kl_data['put_wall'] = walls.get('put_wall', 0)
            except Exception:
                pass

        # GEX data
        gex_data = hub.latest_data.get('gex_summary', {}) or {}

        # RV data
        rv_data = {}
        try:
            from SignalMemory import SignalMemory
            ctx = SignalMemory()._data.get("context", {})
            rv_data = {
                'rv_5d': float(ctx.get('rv_5d') or 0.0),
                'rv_20d': float(ctx.get('rv_20d') or 0.0)
            }
        except Exception:
            pass

        now_time_str = datetime.now().strftime("%H:%M")
        return _option_seller_engine.evaluate_market(
            spot=spot,
            options_list=options,
            gex_data=gex_data,
            key_levels=kl_data,
            rv_data=rv_data,
            current_time_str=now_time_str,
            T=T_now
        )
    except Exception as e:
        return {"ok": False, "error": str(e)}

# In-memory 0DTE Dynamic Gamma Cascade snapshot
_gamma_cascade_snapshot: dict = {
    "ok": True, "status": "SUB_CRITICAL_RANGE", "action_summary": "Initializing Dynamic Gamma Cascade Engine..."
}
_gamma_cascade_lock = threading.Lock()
try:
    from calculations.DynamicGammaCascadeEngine import DynamicGammaCascadeEngine
    _gce_lot = config.get("nifty_lot_size", 65) if config else 65
    _gamma_cascade_engine = DynamicGammaCascadeEngine(lot_size=_gce_lot)
except Exception as _gce_init_e:
    _gamma_cascade_engine = None
    print(f"[GAMMA_CASCADE] Init warning: {_gce_init_e}")

# In-memory Daily Momentum Option Buyer Engine snapshot
_daily_buyer_snapshot: dict = {
    "ok": True,
    "strategy_id": "DAILY_MOMENTUM_BUYER",
    "strategy_name": "Daily Momentum Buyer",
    "status": "MONITORING",
    "trade_allowed": False,
    "action": "STAND_ASIDE",
    "session_window": "WAITING",
    "window_label": "Initializing...",
    "setup": None,
    "last_update": ""
}
_daily_buyer_lock = threading.Lock()
_last_daily_buyer_key: str = ""
_last_daily_buyer_alert_ts: float = 0.0
_last_daily_buyer_dir: str = ""
_last_daily_buyer_dir_ts: float = 0.0

try:
    from OptionBuyerEngine import OptionBuyerEngine
    _option_buyer_engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
except Exception as _obe_init_e:
    _option_buyer_engine = None
    print(f"[DAILY_BUYER] Init warning: {_obe_init_e}")

# In-memory Second-Order Derivatives Strategy snapshot & tracking
_second_order_snapshot: dict = {
    "ok": True,
    "strategy_id": "SECOND_ORDER_GREEKS",
    "strategy_name": "Second-Order Adaptive Greeks",
    "status": "MONITORING",
    "trade_allowed": False,
    "action": "STAND_ASIDE",
    "setup": None,
    "telemetry": None,
    "last_update": ""
}
_second_order_lock = threading.Lock()
_last_second_order_key: str = ""
_last_second_order_alert_ts: float = 0.0
_last_second_order_dir: str = ""
_last_second_order_dir_ts: float = 0.0
_second_order_prev_spot: float = 0.0
_second_order_prev_sigma: Optional[float] = None
_second_order_spot_history = collections.deque(maxlen=240)
_second_order_sigma_history = collections.deque(maxlen=240)

try:
    from SecondOrderDerivativeEngine import SecondOrderDerivativeEngine
    _so_lot = config.get("nifty_lot_size", 65) if config else 65
    _second_order_engine = SecondOrderDerivativeEngine(lot_size=_so_lot)
except Exception as _soe_init_e:
    _second_order_engine = None
    print(f"[SECOND_ORDER] Init warning: {_soe_init_e}")

_last_afternoon_coil_alert_ts: float = 0.0
_last_afternoon_coil_key: str = ""
_last_oi_velocity_alert_ts: float = 0.0
_last_oi_velocity_key: str = ""

try:
    from LiveStrategyEngines import AfternoonGammaCoilEngine, OIVelocitySurgeEngine
    _strat_lot = config.get("nifty_lot_size", 65) if config else 65
    _afternoon_coil_engine = AfternoonGammaCoilEngine(lot_size=_strat_lot)
    _oi_velocity_engine = OIVelocitySurgeEngine(lot_size=_strat_lot)
except Exception as _lse_init_e:
    _afternoon_coil_engine = None
    _oi_velocity_engine = None
    print(f"[LIVE_STRATEGY_ENGINES] Init warning: {_lse_init_e}")

try:
    from PortfolioManager import PortfolioManager, get_user_portfolio_manager
    portfolio_mgr = get_user_portfolio_manager("default")
except Exception:
    PortfolioManager = None
    get_user_portfolio_manager = None
    portfolio_mgr = None

try:
    from LiveTradeTracker import LiveTradeTracker
    live_tracker = LiveTradeTracker()
except Exception:
    live_tracker = None

try:
    from PositionGuardian import get_position_guardian
    _position_guardian = get_position_guardian()
except Exception as _pge_init:
    _position_guardian = None
    print(f"[POSITION_GUARDIAN] Init warning: {_pge_init}")

_gm_cached_model = None



def _clean_json_keys(obj: Any) -> Any:
    """Recursively convert tuple dict keys (e.g. from oi_velocity) to strings for JSON compliance."""
    if isinstance(obj, dict):
        return {f"{k[0]}_{k[1]}" if isinstance(k, tuple) else str(k): _clean_json_keys(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_clean_json_keys(x) for x in obj]
    return obj


def _parse_chain_to_df(chain: dict, spot: float = 0.0, T: float = 0.0) -> "pd.DataFrame":
    """Convert Fyers optionsChain dict to a clean DataFrame with resolved IVs for calculations/."""
    import pandas as pd
    import math
    rows = chain.get("optionsChain", [])
    if not rows:
        return pd.DataFrame()

    oa = None
    try:
        from OptionAnalytics import OptionAnalytics
        oa = OptionAnalytics()
    except Exception:
        pass

    eff_spot = spot if spot > 0 else float(chain.get("spot", 0) or 0)
    eff_T = T if T > 0 else (2.0 / 365.0)

    parsed_rows = []
    for r in rows:
        try:
            strike = float(r.get("strike_price", 0) or 0)
        except (ValueError, TypeError):
            continue
        if strike <= 0 or not math.isfinite(strike):
            continue
        otype = r.get("option_type", "CE")
        oi = float(r.get("oi", 0) or 0)
        volume = float(r.get("volume", 0) or 0)
        price = float(r.get("ltp", 0) or 0)
        dte = float(r.get("dte", 0) or 0)
        if dte <= 0:
            dte = max(1.0, eff_T * 365.0)
        row_T = max(dte / 365.0, 1.0 / 365.0)

        raw_iv = float(r.get("iv", 0) or 0)
        iv = raw_iv
        if (iv <= 1.0 or iv > 150.0) and eff_spot > 0 and strike > 0:
            if oa and price > 0.5:
                try:
                    calc_iv = oa.implied_volatility(price, eff_spot, strike, row_T, 0.051274, otype)
                    if 1.0 < calc_iv < 150.0:
                        iv = float(calc_iv)
                except Exception:
                    pass
            if iv <= 1.0 or iv > 150.0:
                k = math.log(strike / eff_spot)
                smile_iv = 13.5 - 15.0 * k + 25.0 * (k ** 2)
                iv = max(6.0, min(80.0, float(smile_iv)))

        parsed_rows.append({
            "strike": strike,
            "type":   otype,
            "oi":     oi,
            "volume": volume,
            "iv":     iv,
            "price":  price,
            "dte":    dte,
        })
    return pd.DataFrame(parsed_rows)


_candles_cache = []
_candles_last_fetch = 0.0
_candles_lock = threading.Lock()


def _get_recent_1min_candles():
    """Returns the last 60 1-minute candles from Fyers with thread-safe caching and local fallback."""
    global _candles_cache, _candles_last_fetch
    now = time.time()
    with _candles_lock:
        if now - _candles_last_fetch > 45.0 or not _candles_cache:
            if hub.fyers:
                try:
                    today_str = datetime.today().strftime("%Y-%m-%d")
                    res = hub.fyers.history({
                        "symbol": SYMBOL,
                        "resolution": "1",
                        "date_format": "1",
                        "range_from": today_str,
                        "range_to": today_str,
                        "cont_flag": "1"
                    })
                    if res and res.get('s') == 'ok':
                        candles = res.get('candles', [])
                        if candles:
                            _candles_cache = candles
                            _candles_last_fetch = now
                            for c in candles:
                                hub_cache.push_candle(c)
                except Exception as e:
                    print(f"[Candles] History fetch warning: {e}")
            if not _candles_cache:
                recent_ring = hub_cache.get_recent_candles(60)
                if recent_ring:
                    _candles_cache = recent_ring
                    _candles_last_fetch = now
        return list(_candles_cache)


def _gex_refresh_loop(interval: int = 3):
    """Background thread: refresh GEX + Dealer snapshots every `interval` seconds."""
    global _last_daily_buyer_key, _last_daily_buyer_alert_ts, _last_daily_buyer_dir, _last_daily_buyer_dir_ts, _gm_cached_model
    import pandas as pd
    from calculations.GexEngine import GexEngine
    from calculations.DealerPositionEngine import DealerPositionEngine

    _lot = config.get("nifty_lot_size", 65) if config else 65
    gex_eng = GexEngine(lot_size=_lot, positioning_model='standard')
    dep = DealerPositionEngine(lot_size=_lot)

    while True:
        try:
            spot  = hub.latest_data.get("spot", 0)
            chain = hub.latest_data.get("chain", {})
            if not spot or not chain:
                time.sleep(5)
                continue
            
            if spot > 0 and chain:
                try:
                    hub_cache.update_spot_tick(float(spot))
                except Exception:
                    pass
                _cur_lot = config.get("nifty_lot_size", 65) if config else 65
                if gex_eng.lot_size != _cur_lot:
                    gex_eng.lot_size = _cur_lot
                    dep.lot_size = _cur_lot

                T_gex = hub_cache.get_T()
                df = _parse_chain_to_df(chain, spot=float(spot), T=T_gex)
                if not df.empty:
                    # ── GEX via calculations/GexEngine ──────────────────────
                    gex_res = gex_eng.calculate_gex(df, spot)

                    profile   = gex_res.get("profile")
                    net_gex   = gex_res.get("net_gex", 0)
                    net_gex_crores = float(gex_res.get("net_gex_crores_100pt", net_gex / 1e7))
                    direction = "POSITIVE" if net_gex > 0 else "NEGATIVE"

                    strike_list = []
                    ce_sub = df[df['type'] == 'CE'] if 'type' in df.columns else None
                    pe_sub = df[df['type'] == 'PE'] if 'type' in df.columns else None
                    if profile is not None and not profile.empty:
                        ce_map = ce_sub.groupby('strike')['gex_oi'].sum() if (ce_sub is not None and 'gex_oi' in ce_sub.columns) else {}
                        pe_map = pe_sub.groupby('strike')['gex_oi'].sum() if (pe_sub is not None and 'gex_oi' in pe_sub.columns) else {}

                        for strike, gex_val in profile.items():
                            c_g = float(ce_map.get(strike, 0.0)) / 1e7 if hasattr(ce_map, 'get') else 0.0
                            p_g = float(pe_map.get(strike, 0.0)) / 1e7 if hasattr(pe_map, 'get') else 0.0
                            strike_list.append({
                                "strike": float(strike),
                                "gex": float(gex_val),
                                "gex_cr": round(float(gex_val) / 1e7, 2),
                                "call_gex_cr": round(c_g, 2),
                                "put_gex_cr": round(p_g, 2)
                            })

                    cw1 = float(gex_res.get("call_wall", 0))
                    pw1 = float(gex_res.get("put_wall", 0))
                    cw2 = 0.0
                    pw2 = 0.0
                    if ce_sub is not None and not ce_sub.empty:
                        ce_top = ce_sub.groupby('strike')['oi'].sum().nlargest(2).index.tolist()
                        if len(ce_top) > 1 and ce_top[0] == cw1:
                            cw2 = float(ce_top[1])
                        elif len(ce_top) > 0 and cw1 == 0:
                            cw1 = float(ce_top[0])
                    if pe_sub is not None and not pe_sub.empty:
                        pe_top = pe_sub.groupby('strike')['oi'].sum().nlargest(2).index.tolist()
                        if len(pe_top) > 1 and pe_top[0] == pw1:
                            pw2 = float(pe_top[1])
                        elif len(pe_top) > 0 and pw1 == 0:
                            pw1 = float(pe_top[0])

                    regime = "POSITIVE GEX" if net_gex > 0 else "NEGATIVE GEX"
                    score  = round(abs(net_gex) / 1e9, 2)

                    # ── Multi-Greek Microstructure Engine & Execution Gatekeeper ──
                    s_flip = float(gex_res.get("zero_gamma_level", 0.0))
                    net_vanna_val = 0.0
                    net_charm_val = 0.0
                    gate_allow_trade = (net_gex < 0)
                    gate_regime = "Short Gamma Expansion" if net_gex < 0 else "Positive GEX Pinning"
                    gate_reason = "Evaluated via GexEngine"
                    s_flip_dist_pct = 0.0

                    try:
                        from GEXEngine import GEXEngine as UnifiedGEXEngine
                        from ShiftEvaluator import evaluate_execution_gate
                        unified_gex = UnifiedGEXEngine.compute_gex(df=df, spot=float(spot), T=T_gex, lot_size=_cur_lot)
                        with _dsp_lock:
                            _d_snap = dict(_dsp_snapshot) if _dsp_snapshot else {}
                        if _d_snap.get('call_trigger') or _d_snap.get('put_trigger') or abs(float(_d_snap.get('ss_slope', 0.0))) >= 0.20:
                            unified_gex['breakout_momentum'] = True
                        gate_res = evaluate_execution_gate(float(spot), unified_gex)
                        s_flip = float(unified_gex.get('s_flip', s_flip) or s_flip)
                        net_vanna_val = float(unified_gex.get('net_vanna', 0.0) or 0.0)
                        net_charm_val = float(unified_gex.get('net_charm', 0.0) or 0.0)
                        gate_allow_trade = gate_res.allow_trade
                        gate_regime = gate_res.regime
                        gate_reason = gate_res.reason
                        if spot > 0 and s_flip > 0:
                            s_flip_dist_pct = round(abs(float(spot) - s_flip) / float(spot) * 100.0, 3)

                        with _gate_lock:
                            _gate_snapshot.update({
                                "ok": True,
                                "allow_trade": gate_allow_trade,
                                "regime": gate_regime,
                                "reason": gate_reason,
                                "s_flip": s_flip,
                                "s_flip_dist_pct": s_flip_dist_pct,
                                "net_gex": float(unified_gex.get('net_gex', net_gex)),
                                "net_vanna": net_vanna_val,
                                "net_charm": net_charm_val,
                                "net_vanna_cr": round(net_vanna_val / 1e7, 2),
                                "net_charm_cr": round(net_charm_val / 1e7, 2),
                                "last_update": datetime.now().strftime("%H:%M:%S")
                            })
                        v_prof = unified_gex.get('vanna_profile', {})
                        c_prof = unified_gex.get('charm_profile', {})
                        for st in strike_list:
                            k = st["strike"]
                            st["vanna_cr"] = round(float(v_prof.get(k, 0.0)) / 1e7, 2)
                            st["charm_cr"] = round(float(c_prof.get(k, 0.0)) / 1e7, 2)
                        hub.broadcast({"type": "gate_update", "payload": dict(_gate_snapshot)})
                    except Exception as _ge_gate:
                        print(f"[GATE] Microstructure evaluation warning: {_ge_gate}")

                    # Try GammaExplosionModel for full context (non-fatal, reuse instance to preserve rolling memory)
                    try:
                        from GammaExplosionModel import GammaExplosionModel
                        if _gm_cached_model is None:
                            _gm_cached_model = GammaExplosionModel(fyers_instance=hub.fyers)
                        gm = _gm_cached_model
                        gm.fyers = hub.fyers
                        gm.spot_price = spot
                        gm_df = gm.parse_chain(chain)
                        if not gm_df.empty:
                            T = hub_cache.get_T()
                            gm_res = gm.analyze(gm_df, spot, T)
                            
                            with _gex_lock:
                                _gex_snapshot.update(gm_res)
                    except Exception as e:
                        print(f"[GEX] GammaExplosionModel error: {e}")

                    with _gex_lock:
                        # Keep calculations/GexEngine fields as authoritative
                        if "score" not in _gex_snapshot:
                            _gex_snapshot["score"] = score
                        
                        _gex_snapshot.update({
                            "spot":             float(spot),
                            "net_gex":          float(net_gex),
                            "net_gex_cr":       round(net_gex_crores, 2),
                            "net_gex_lots":     float(gex_res.get("net_gex_lots_50pt", 0)),
                            "net_gex_crores":   round(net_gex_crores, 2),
                            "zero_gamma_level":   float(s_flip if s_flip > 0 else gex_res.get("zero_gamma_level", 0)),
                            "s_flip":             float(s_flip),
                            "s_flip_dist_pct":    float(s_flip_dist_pct),
                            "net_vanna_cr":       round(net_vanna_val / 1e7, 2),
                            "net_charm_cr":       round(net_charm_val / 1e7, 2),
                            "gate_allow_trade":   gate_allow_trade,
                            "gate_regime":        gate_regime,
                            "gate_reason":        gate_reason,
                            "local_net_gex":      float(gex_res.get("local_net_gex", net_gex)),
                            "local_net_gex_cr":   round(float(gex_res.get("local_net_gex", net_gex)) / 1e7, 2),
                            "local_net_gex_lots": float(gex_res.get("local_net_gex_lots", 0)),
                            "local_regime":       gex_res.get("local_regime", regime),
                            "call_wall":          cw1,
                            "call_wall_1":        cw1,
                            "call_wall_2":        cw2,
                            "put_wall":           pw1,
                            "put_wall_1":         pw1,
                            "put_wall_2":         pw2,
                            "strikes":            strike_list,
                            "direction":          direction,
                            "regime":             regime,
                            "dealer_long_pct":    round(gex_res.get("dealer_long_pct", 0), 1),
                            "dealer_short_pct":   round(gex_res.get("dealer_short_pct", 0), 1),
                            "spot_gamma":         gex_res.get("spot_gamma", 0),
                            "forward_gex":        gex_res.get("forward_gex", 0),
                            "last_update":        datetime.now().strftime("%H:%M:%S"),
                        })
                    with _gex_lock:
                        gex_bc_copy = dict(_gex_snapshot)
                    hub.broadcast({"type": "gex_update", "payload": gex_bc_copy})
                    if get_writer:
                        try:
                            get_writer().push_gex_snapshot(gex_bc_copy)
                        except Exception:
                            pass
                    print(f"[GEX] net={_gex_snapshot.get('net_gex_crores', 0):.1f} Cr (local={_gex_snapshot.get('local_net_gex_cr', 0):.1f} Cr), flip={s_flip:.0f} | GATE: {'ARMED' if gate_allow_trade else 'BLOCKED'} ({gate_regime})")

                    # ── Dealer Inventory via DealerPositionEngine ──────────
                    try:
                        d_res = dep.calculate_dealer_inventory(df, spot)
                        sp    = d_res.get("strike_profile", {})

                        def _to_list(s):
                            if s is None or (hasattr(s, "empty") and s.empty):
                                return []
                            return [{"strike": float(k), "value": float(v)} for k, v in s.items()]

                        _net_dex = round(d_res.get("net_delta_exposure", 0), 0)
                        _net_dex_cr = round((_net_dex * _lot * spot) / 1e7, 1)

                        with _dealer_lock:
                            _dealer_snapshot.update({
                                "spot":                     float(spot),
                                "net_dex":                  _net_dex,
                                "net_dex_cr":               _net_dex_cr,
                                "net_dex_crores":           _net_dex_cr,
                                "net_gex_shares":           round(d_res.get("net_gamma_shares", 0), 0),
                                "net_vanna":                round(d_res.get("net_vanna_exposure", 0), 0),
                                "net_charm":                round(d_res.get("net_charm_exposure", 0), 0),
                                "charm_lots_per_hour":      round(d_res.get("charm_lots_per_hour", 0), 1),
                                "vanna_lots_per_iv_point":  round(d_res.get("vanna_lots_per_iv_point", 0), 1),
                                "charm_bias":               d_res.get("charm_bias", "NEUTRAL"),
                                "hedge_spot_up":            round(d_res.get("projected_hedging", {}).get("buy_shares_if_spot_up_1pct", 0), 0),
                                "hedge_iv_up":              round(d_res.get("projected_hedging", {}).get("buy_shares_if_iv_up_1pct", 0), 0),
                                "hedge_1day":               round(d_res.get("projected_hedging", {}).get("buy_shares_if_1_day_passes", 0), 0),
                                "strike_dex":               _to_list(sp.get("dex")),
                                "strike_gex":               _to_list(sp.get("gex")),
                                "last_update":              datetime.now().strftime("%H:%M:%S"),
                            })
                        with _dealer_lock:
                            dealer_bc_copy = dict(_dealer_snapshot)
                        hub.broadcast({"type": "dealer_update", "payload": dealer_bc_copy})
                        print(f"[DEALER] DEX={_net_dex:.0f} (₹{_net_dex_cr:.1f} Cr)")
                    except Exception as _de:
                        print(f"[DEALER] Error (non-fatal): {_de}")

                    # ── Gamma Explosion & Pinning via calculations/GammaExplosionEngine ──
                    if _gamma_explosion_engine is not None:
                        try:
                            recent_c = _get_recent_1min_candles()
                            ge_payload = _gamma_explosion_engine.get_full_status_payload(df, spot, recent_candles=recent_c)
                            with _gamma_explosion_lock:
                                _gamma_explosion_snapshot.clear()
                                _gamma_explosion_snapshot.update(ge_payload)

                            # Broadcast real-time status to WebSocket clients
                            hub.broadcast({
                                "type": "gamma_explosion_update",
                                "payload": ge_payload
                            })
                            print(f"[GAMMA_EXPLOSION] Active pins: {len(ge_payload.get('active_pins', []))}, Absorptions: {len(ge_payload.get('retest_absorptions', []))}")
                        except Exception as _ge_e:
                            print(f"[GAMMA_EXPLOSION] Error (non-fatal): {_ge_e}")

                    # ── Push OI snapshot to hub_cache for velocity tracking ──
                    try:
                        hub_cache.push_oi_snapshot(df, spot=spot)
                        snaps_vel = list(hub_cache._oi_ring)
                        if len(snaps_vel) >= 2 and _oi_velocity_engine is not None:
                            vel_payload = _oi_velocity_engine.calculate_velocity(snaps_vel, timeframe='5m', spot=spot)
                            hub.broadcast({
                                "type": "oi_velocity_update",
                                "payload": vel_payload
                            })
                    except Exception:
                        pass

                    # ── Zero-Lag DSP Signal Evaluation ──────────────────────
                    try:
                        _spot_buffer.append(float(spot))
                        recent_candles = hub_cache.get_recent_candles(60)
                        if len(recent_candles) >= 5:
                            dsp_prices = [float(c[4]) for c in recent_candles]
                        elif len(_spot_buffer) >= 5:
                            dsp_prices = list(_spot_buffer)
                        else:
                            dsp_prices = []

                        if len(dsp_prices) >= 5:
                            from MasterSignalEngine import evaluate_dsp_signals
                            dsp_res = evaluate_dsp_signals(dsp_prices)
                            if len(dsp_prices) >= 9:
                                import pandas as pd
                                ema9_calc = float(pd.Series(dsp_prices).ewm(span=9, adjust=False).mean().iloc[-1])
                            else:
                                ema9_calc = float(spot)

                            with _dsp_lock:
                                _dsp_snapshot.update({
                                    "ok": True,
                                    "dominant_cycle": int(dsp_res.get('dominant_cycle', 20)),
                                    "cutoff_period": int(dsp_res.get('cutoff_period', 10)),
                                    "super_smoother": float(dsp_res.get('supersmoother', [spot])[-1] if len(dsp_res.get('supersmoother', [])) > 0 else spot),
                                    "ss_slope": float(dsp_res.get('ss_slope', 0.0)),
                                    "slope_accel": float(dsp_res.get('slope_accel', 0.0)),
                                    "cog": float(dsp_res.get('current_cog', 0.0)),
                                    "cog_signal": float(dsp_res.get('current_cog_signal', 0.0)),
                                    "dsp_trigger": str(dsp_res.get('trigger', 'NEUTRAL')),
                                    "call_trigger": bool(dsp_res.get('call_trigger', False)),
                                    "put_trigger": bool(dsp_res.get('put_trigger', False)),
                                    "call_invalidation": bool(dsp_res.get('call_invalidation', False)),
                                    "put_invalidation": bool(dsp_res.get('put_invalidation', False)),
                                    "momentum_state": str(dsp_res.get('momentum_state', 'CONVICTION')),
                                    "ema9": round(ema9_calc, 2),
                                    "last_update": datetime.now().strftime("%H:%M:%S")
                                })
                            hub.broadcast({"type": "dsp_update", "payload": dict(_dsp_snapshot)})
                    except Exception as _dsp_e:
                        print(f"[DSP] Signal evaluation warning: {_dsp_e}")

                    # ── IntradayGammaSignalEngine fusion update ──
                    if _intraday_signal_engine is not None:
                        try:
                            dte_val_ids  = hub_cache.get_T() * 365.0
                            oi_vel_ids   = hub_cache.get_oi_velocity_data(window_secs=900)
                            candles_ids  = hub_cache.get_recent_candles(n=60)
                            rv_ids       = hub_cache.get_rv_data() or {}
                            ohlc_ids     = rv_ids.get('ohlc_df', None)
                            ids_payload  = _intraday_signal_engine.update(
                                spot=spot,
                                chain_df=df,
                                oi_velocity_data=oi_vel_ids if oi_vel_ids else None,
                                candles=candles_ids,
                                ohlc_df=ohlc_ids,
                                dte=dte_val_ids
                            )
                            clean_ids: dict = dict(_clean_json_keys(ids_payload)) if isinstance(ids_payload, dict) else {}
                            with _intraday_signal_lock:
                                _intraday_signal_snapshot.clear()
                                _intraday_signal_snapshot.update(clean_ids)

                            # Broadcast to WebSocket hub
                            hub.broadcast({
                                "type":    "intraday_signal",
                                "payload": clean_ids
                            })

                            # Update SignalMemory context for MasterSignalEngine
                            try:
                                from SignalMemory import SignalMemory
                                mem = SignalMemory()
                                mem.update_context({
                                    'intraday_signal': clean_ids,
                                    'momentum_status': ids_payload.get('momentum_status', 'NEUTRAL'),
                                    'swing_quality': ids_payload.get('swing_quality', {}).get('quality', 'UNKNOWN'),
                                    'intraday_momentum': ids_payload.get('momentum_status', 'NEUTRAL')
                                })
                            except Exception:
                                pass

                            print(
                                f"[INTRADAY] score={ids_payload.get('score',0):.0f} "
                                f"quality={ids_payload.get('swing_quality',{}).get('quality','?')} "
                                f"phase={ids_payload.get('swing_quality',{}).get('session_phase','?')} "
                                f"actionable={ids_payload.get('actionable')}"
                            )
                        except Exception as _ids_e:
                            print(f"[INTRADAY_SIGNAL] Error (non-fatal): {_ids_e}")

                    # ── Option Buyer Radar via GexRebalanceEngine (with multi-module confluence) ──
                    if _gex_rebalance_engine is not None:
                        try:
                            dte_val      = hub_cache.get_T() * 365.0
                            # Feed live 15m OI velocity & acceleration to GexRebalanceEngine
                            oi_vel_data  = hub_cache.get_oi_velocity_data(window_secs=900)
                            oi_vel_arg   = oi_vel_data if oi_vel_data.get('vel_by_strike') else None

                            # Pull all available multi-module context
                            with _intraday_signal_lock:
                                ids_snap = dict(_intraday_signal_snapshot) if _intraday_signal_snapshot else None
                            with _gamma_explosion_lock:
                                ge_snap  = dict(_gamma_explosion_snapshot) if _gamma_explosion_snapshot else None
                            with _dealer_lock:
                                dl_snap  = dict(_dealer_snapshot) if _dealer_snapshot else None

                            econ_vol = None
                            try:
                                with _econ_vol_lock:
                                    econ_vol = _econ_vol_cache.get("data")
                            except Exception:
                                pass

                            mkt_ctx = hub.latest_data.get("market_context", {})
                            gr_payload   = _gex_rebalance_engine.evaluate(
                                df, spot,
                                oi_velocity_data=oi_vel_arg,
                                dte=dte_val,
                                gex_res=gex_res,
                                intraday_signal_data=ids_snap,
                                gamma_explosion_data=ge_snap,
                                dealer_data=dl_snap,
                                vol_data=econ_vol,
                                regime_data=mkt_ctx
                            )
                            try:
                                from GexMoveForecaster import GexMoveForecaster
                                _gmf = GexMoveForecaster()
                                gr_payload["expected_move"] = _gmf.analyze_gex_setup(spot, df)
                            except Exception:
                                pass
                            with _gex_rebalance_lock:
                                _gex_rebalance_snapshot.clear()
                                _gex_rebalance_snapshot.update(gr_payload)

                            hub.broadcast({
                                "type": "gex_rebalance_update",
                                "payload": gr_payload
                            })
                            print(f"[GEX_REBALANCE] Status: {gr_payload.get('status')} | Score: {gr_payload.get('confluence_score')}/100 | Tier: {gr_payload.get('active_tier')} | Ready: {gr_payload.get('trade_ready')}")
                        except Exception as _gr_e:
                            print(f"[GEX_REBALANCE] Error (non-fatal): {_gr_e}")

                    # ── 0DTE Gamma Ignition Scanner (Cross-Strike Compression → Ignition) ──
                    if _ignition_scanner_engine is not None:
                        try:
                            dte_val = hub_cache.get_T() * 365.0
                            oi_vel_data = hub_cache.get_oi_velocity_data(window_secs=900)
                            oi_vel_arg = oi_vel_data if oi_vel_data.get('vel_by_strike') else None

                            ignition_payload = _ignition_scanner_engine.scan(
                                chain_df=df,
                                spot=spot,
                                dte=dte_val,
                                gex_data=gex_res,
                                oi_vel_data=oi_vel_arg
                            )
                            with _ignition_scanner_lock:
                                _ignition_scanner_snapshot.clear()
                                _ignition_scanner_snapshot.update(ignition_payload)

                            hub.broadcast({
                                "type": "ignition_update",
                                "payload": ignition_payload
                            })
                            num_cand = len(ignition_payload.get('candidates', []))
                            if num_cand > 0:
                                top_c = ignition_payload['candidates'][0]
                                c_type = top_c.get('opt_type') or top_c.get('type', '')
                                print(f"[IGNITION_SCANNER] Scanned {ignition_payload.get('scan_count')} strikes | Candidates: {num_cand} | Top: {top_c['strike']} {c_type} (Score: {top_c['confluence_score']}/100 - {top_c['status']})")
                        except Exception as _ise_e:
                            print(f"[IGNITION_SCANNER] Error (non-fatal): {_ise_e}")

                    # ── 0DTE Dynamic Gamma Cascade & Supercriticality Engine ──
                    if _gamma_cascade_engine is not None:
                        try:
                            dte_val = hub_cache.get_T() * 365.0
                            cascade_payload = _gamma_cascade_engine.evaluate_cascade(
                                chain_df=df,
                                spot=spot,
                                dte=dte_val
                            )
                            with _gamma_cascade_lock:
                                _gamma_cascade_snapshot.clear()
                                _gamma_cascade_snapshot.update(cascade_payload)

                            hub.broadcast({
                                "type": "gamma_cascade_update",
                                "payload": cascade_payload
                            })
                            if cascade_payload.get("status") in ["SUPERCRITICAL_EXPLOSION", "CASCADE_IMMINENT"]:
                                print(f"[GAMMA_CASCADE] Status: {cascade_payload.get('status')} | Favored: {cascade_payload.get('favored_direction')} | Drift: {cascade_payload.get('max_induced_drift')}x | Ready: {cascade_payload.get('trade_ready')}")
                        except Exception as _gce_e:
                            print(f"[GAMMA_CASCADE] Error (non-fatal): {_gce_e}")

                    # ── Daily Momentum Option Buyer Engine (MasterSignalEngine + ShiftEvaluator + OptionBuyerEngine) ──
                    if _option_buyer_engine is not None:
                        try:
                            with _gate_lock:
                                gate_snap = dict(_gate_snapshot) if _gate_snapshot else {}
                            with _dsp_lock:
                                dsp_snap = dict(_dsp_snapshot) if _dsp_snapshot else {}

                            raw_slope = float(dsp_snap.get('ss_slope', 0.0))
                            abs_slope = abs(raw_slope)
                            dsp_trig = str(dsp_snap.get('dsp_trigger', 'NEUTRAL'))
                            call_trig = bool(dsp_snap.get('call_trigger', False))
                            put_trig = bool(dsp_snap.get('put_trigger', False))
                            ema9_val = float(dsp_snap.get('ema9', spot))

                            try:
                                curr_vwap = float(hub_cache.get_momentum_data().get('vwap', spot)) if (hub_cache and hasattr(hub_cache, 'get_momentum_data')) else spot
                            except Exception:
                                curr_vwap = spot
                            if curr_vwap <= 0:
                                curr_vwap = spot

                            current_time_str = datetime.now().strftime("%H:%M:%S")

                            # ── Backtested Strategy Confluence Filters ───────────────────────────
                            # 1. Slope Conviction: Threshold >= 0.12 for live 1-min SuperSmoother (suppresses chop/noise)
                            MIN_SLOPE_CONVICTION = 0.12
                            # 2. 9-EMA & VWAP Alignment (with 4.0pt Parity / Buffer Tolerance and strong momentum override):
                            #    Call (CE): spot >= ema9 AND spot >= vwap
                            #    Put  (PE): spot <= ema9 AND spot <= vwap
                            vwap_buf = 4.0 if abs_slope >= 0.18 else 2.0
                            mom_override = (abs_slope >= 0.25)
                            is_bullish_confluence = (
                                raw_slope >= MIN_SLOPE_CONVICTION
                                and (spot >= ema9_val - vwap_buf or mom_override)
                                and (spot >= curr_vwap - vwap_buf or mom_override or curr_vwap == spot)
                                and (call_trig or dsp_trig == 'LONG_CALL' or raw_slope >= 0.28)
                            )
                            is_bearish_confluence = (
                                raw_slope <= -MIN_SLOPE_CONVICTION
                                and (spot <= ema9_val + vwap_buf or mom_override)
                                and (spot <= curr_vwap + vwap_buf or mom_override or curr_vwap == spot)
                                and (put_trig or dsp_trig == 'LONG_PUT' or raw_slope <= -0.28)
                            )

                            # 3. Anti-Whipsaw Directional Latch:
                            #    Prevent flipping between CE and PE within 300 seconds (5 mins)
                            now_ts = time.time()
                            DIR_COOLDOWN_SECS = 300.0
                            if is_bullish_confluence:
                                if _last_daily_buyer_dir == 'BEARISH' and (now_ts - _last_daily_buyer_dir_ts < DIR_COOLDOWN_SECS):
                                    is_bullish_confluence = False
                            elif is_bearish_confluence:
                                if _last_daily_buyer_dir == 'BULLISH' and (now_ts - _last_daily_buyer_dir_ts < DIR_COOLDOWN_SECS):
                                    is_bearish_confluence = False

                            if is_bullish_confluence:
                                buyer_verdict = 'BULLISH'
                                buyer_score = 1.0
                                buyer_conf = min(0.65 + abs_slope * 0.4, 0.95)
                            elif is_bearish_confluence:
                                buyer_verdict = 'BEARISH'
                                buyer_score = -1.0
                                buyer_conf = min(0.65 + abs_slope * 0.4, 0.95)
                            else:
                                buyer_verdict = 'NEUTRAL'
                                buyer_score = 0.0
                                buyer_conf = 0.0

                            # Synthesize confluence verdict context for OptionBuyerEngine (preserve actual DSP trigger)
                            buyer_verdict_ctx = {
                                'verdict': buyer_verdict,
                                'score': buyer_score,
                                'confidence': buyer_conf,
                                'dsp_signals': {
                                    'trigger': dsp_trig,
                                    'call_trigger': call_trig,
                                    'put_trigger': put_trig,
                                    'ss_slope': raw_slope,
                                    'current_cog': dsp_snap.get('cog', 0.0),
                                    'current_cog_signal': dsp_snap.get('cog_signal', 0.0)
                                }
                            }

                            gex_accel = float(gex_res.get('gex_acceleration', 0.0)) if gex_res else 0.0

                            buyer_payload = _option_buyer_engine.generate_trade_setup(
                                confluence_verdict=buyer_verdict_ctx,
                                spot=spot,
                                vwap=curr_vwap,
                                df_chain=df,
                                gex_acceleration=gex_accel,
                                gate_result=gate_snap,
                                session_time=current_time_str,
                                enforce_session_window=True,
                                return_veto_payload=True,
                                ema9=ema9_val,
                                min_slope_conviction=MIN_SLOPE_CONVICTION
                            )

                            if buyer_payload:
                                buyer_payload['timestamp'] = current_time_str
                                with _daily_buyer_lock:
                                    _daily_buyer_snapshot.clear()
                                    _daily_buyer_snapshot.update(buyer_payload)

                                hub.broadcast({
                                    "type": "daily_buyer_update",
                                    "payload": buyer_payload
                                })

                                if buyer_payload.get('trade_allowed'):
                                    b_action = buyer_payload.get('action')
                                    b_stk = buyer_payload.get('strike')
                                    b_ltp = buyer_payload.get('entry_limit')
                                    b_t1 = buyer_payload.get('t1_premium')
                                    b_sl = buyer_payload.get('sl_premium')
                                    b_win = buyer_payload.get('window_label', '')
                                    b_dir = 'BULLISH' if 'CE' in str(b_action) else 'BEARISH'

                                    # Register into SignalMemory with conflict checking (deduplicated & updated in-place)
                                    try:
                                        from SignalMemory import SignalMemory
                                        dte_b = hub_cache.get_T() * 365.0 if hub_cache else 7.0
                                        SignalMemory().log_strategy_signal(
                                            strategy_id=buyer_payload.get('strategy_id', 'DAILY_MOMENTUM_BUYER'),
                                            strategy_name=buyer_payload.get('strategy_name', 'Daily Momentum Buyer'),
                                            action=str(b_action or ''),
                                            direction=b_dir,
                                            strike=float(b_stk or 0.0),
                                            option_type='CE' if 'CE' in str(b_action) else 'PE',
                                            entry_price=float(b_ltp or 0.0),
                                            sl_premium=float(b_sl or (float(b_ltp or 0.0) * 0.85)),
                                            t1_premium=float(b_t1 or (float(b_ltp or 0.0) * 1.22)),
                                            t2_premium=float(buyer_payload.get('t2_premium', float(b_ltp or 0.0) * 1.45)),
                                            confluence_score=float(buyer_conf * 100.0),
                                            spot=spot,
                                            expiry=str(round(dte_b, 1)),
                                            metadata=buyer_payload,
                                            trade_type="OPTION_BUY"
                                        )
                                    except Exception as _sm_buyer_err:
                                        pass

                                    # Enforce 300s alert cooldown per strategy and direction to eliminate noise
                                    should_alert = (
                                        (now_ts - _last_daily_buyer_alert_ts > 300)
                                        or (b_dir != _last_daily_buyer_dir and (now_ts - _last_daily_buyer_dir_ts > DIR_COOLDOWN_SECS))
                                    )
                                    if should_alert:
                                        print(f"[DAILY_BUYER] 🔥 ACTIONABLE BUY: {b_action} @ ₹{b_ltp} | T1: ₹{b_t1} (+22%) | SL: ₹{b_sl} | Window: {b_win}")
                                        from AlertDispatcher import fire as _buyer_ad_fire
                                        _buyer_ad_fire(
                                            "DailyMomentumBuyer", "CRITICAL",
                                            f"⚡ DAILY BUY SETUP: {b_action}",
                                            f"Entry: ₹{b_ltp} | Target 1 (+22%): ₹{b_t1} | SL (-15%): ₹{b_sl} | {b_win}",
                                            data=buyer_payload
                                        )
                                        _last_daily_buyer_key = f"{b_action}:{b_stk}"
                                        _last_daily_buyer_alert_ts = now_ts
                                        _last_daily_buyer_dir = b_dir
                                        _last_daily_buyer_dir_ts = now_ts
                        except Exception as _dbe_e:
                            print(f"[DAILY_BUYER] Error (non-fatal): {_dbe_e}")

                    # ── Second-Order Adaptive Greeks Strategy (Gamma Accel + Vanna Drift + Volga Sweet-Spot) ──
                    if _second_order_engine is not None and not df.empty:
                        try:
                            global _second_order_prev_spot, _second_order_prev_sigma
                            global _last_second_order_alert_ts, _last_second_order_key, _last_second_order_dir, _last_second_order_dir_ts

                            now_so_ts = time.time()
                            _second_order_spot_history.append((now_so_ts, spot))

                            # Rolling 60s lookback for spot to reflect true gamma acceleration (ds)
                            curr_prev_spot = 0.0
                            for _h_ts, _h_spot in _second_order_spot_history:
                                if now_so_ts - _h_ts >= 45.0:
                                    curr_prev_spot = _h_spot
                                else:
                                    break

                            candles_so = hub_cache.get_recent_candles(10) if (hub_cache and hasattr(hub_cache, 'get_recent_candles')) else []
                            if curr_prev_spot <= 0:
                                if len(candles_so) >= 2:
                                    curr_prev_spot = float(candles_so[-2][4])  # close of previous 1m candle
                                elif len(candles_so) >= 1:
                                    curr_prev_spot = float(candles_so[-1][1])  # open of current 1m candle
                                else:
                                    curr_prev_spot = _second_order_prev_spot if _second_order_prev_spot > 0 else spot

                            if len(candles_so) >= 5:
                                spot_slope_5m = (float(candles_so[-1][4]) - float(candles_so[-5][4])) / 5.0
                            elif len(candles_so) >= 2:
                                spot_slope_5m = (float(candles_so[-1][4]) - float(candles_so[0][4])) / float(max(1, len(candles_so) - 1))
                            else:
                                spot_slope_5m = (spot - curr_prev_spot)

                            dte_val_so = hub_cache.get_T() * 365.0 if hub_cache else 2.0

                            # Rolling 60s lookback for sigma to measure vanna drift
                            curr_prev_sigma = None
                            for _h_ts, _h_sig in _second_order_sigma_history:
                                if now_so_ts - _h_ts >= 45.0:
                                    curr_prev_sigma = _h_sig
                                else:
                                    break
                            if curr_prev_sigma is None:
                                curr_prev_sigma = _second_order_prev_sigma

                            # Safely extract VWAP and EMA9 independent of other engines
                            so_vwap = spot
                            try:
                                if hub_cache and hasattr(hub_cache, 'get_momentum_data'):
                                    so_vwap = float(hub_cache.get_momentum_data().get('vwap', spot) or spot)
                            except Exception:
                                so_vwap = spot
                            if so_vwap <= 0:
                                so_vwap = spot

                            so_ema9 = spot
                            with _dsp_lock:
                                if _dsp_snapshot:
                                    so_ema9 = float(_dsp_snapshot.get('ema9', spot) or spot)

                            so_res = _second_order_engine.evaluate_live(
                                spot=spot,
                                prev_spot=curr_prev_spot,
                                df_chain=df,
                                vwap=so_vwap,
                                ema9=so_ema9,
                                spot_slope_5m=spot_slope_5m,
                                prev_sigma=curr_prev_sigma,
                                dte_days=dte_val_so
                            )

                            if so_res:
                                so_res['last_update'] = datetime.now().strftime("%H:%M:%S")
                                with _second_order_lock:
                                    _second_order_snapshot.clear()
                                    _second_order_snapshot.update(so_res)

                                hub.broadcast({
                                    "type": "second_order_update",
                                    "payload": so_res
                                })

                                # Update memory context with ATM sigma
                                if so_res.get('telemetry'):
                                    sigma_atm_val = (so_res['telemetry'].get('sigma_atm', 12.0) / 100.0)
                                    _second_order_prev_sigma = sigma_atm_val
                                    _second_order_sigma_history.append((now_so_ts, sigma_atm_val))

                                if so_res.get('trade_allowed'):
                                    so_act = str(so_res.get('action') or '')
                                    so_stk_raw = so_res.get('strike')
                                    so_ltp_raw = so_res.get('entry_price')
                                    so_t1_raw = so_res.get('t1_price')
                                    so_t2_raw = so_res.get('t2_price')
                                    so_sl_raw = so_res.get('sl_price')
                                    so_dir = str(so_res.get('direction') or 'BULLISH')
                                    so_eff = float(so_res.get('volga_efficiency') or 0.0)
                                    so_vanna = float(so_res.get('vanna_drift') or 0.0)
                                    so_cooldown_secs = 300.0

                                    if (
                                        so_act
                                        and so_stk_raw is not None
                                        and so_ltp_raw is not None
                                        and so_sl_raw is not None
                                        and so_t1_raw is not None
                                        and so_t2_raw is not None
                                    ):
                                        so_stk = float(so_stk_raw)
                                        so_ltp = float(so_ltp_raw)
                                        so_sl = float(so_sl_raw)
                                        so_t1 = float(so_t1_raw)
                                        so_t2 = float(so_t2_raw)

                                        # Register into SignalMemory with conflict checking (deduplicated & updated in-place)
                                        try:
                                            from SignalMemory import SignalMemory
                                            SignalMemory().log_strategy_signal(
                                                strategy_id="SECOND_ORDER_GREEKS",
                                                strategy_name="Second-Order Adaptive Greeks",
                                                action=so_act,
                                                direction=so_dir,
                                                strike=so_stk,
                                                option_type=str(so_res.get('option_type') or 'CE'),
                                                entry_price=so_ltp,
                                                sl_premium=so_sl,
                                                t1_premium=so_t1,
                                                t2_premium=so_t2,
                                                confluence_score=85.0,
                                                spot=spot,
                                                expiry=str(dte_val_so),
                                                metadata=so_res,
                                                trade_type="OPTION_BUY"
                                            )
                                        except Exception as _sm_e:
                                            pass

                                        so_should_alert = (
                                            (now_so_ts - _last_second_order_alert_ts > 300)
                                            or (so_dir != _last_second_order_dir and (now_so_ts - _last_second_order_dir_ts > so_cooldown_secs))
                                        )
                                        if so_should_alert:
                                            print(f"[SECOND_ORDER] 🌊⚡ ACTIONABLE TRIGGER: {so_act} @ ₹{so_ltp} | T1: ₹{so_t1} (+40%) | T2: ₹{so_t2} (+130%) | SL: ₹{so_sl} | VolgaEff: {so_eff:.2f}")
                                            from AlertDispatcher import fire as _so_ad_fire
                                            _so_ad_fire(
                                                "SecondOrderGreeks", "CRITICAL",
                                                f"🌊⚡ SECOND-ORDER CONVEXITY TRIGGER — {so_act}",
                                                f"Entry: ₹{so_ltp} | Target 1 (+40%): ₹{so_t1} | Target 2 (+130%): ₹{so_t2} | SL (-28%): ₹{so_sl} | "
                                                f"Vanna Drift: {so_vanna:+.5f} | Volga Eff: {so_eff:.2f} | Spot: {spot:.0f}",
                                                data=so_res
                                            )
                                            _last_second_order_key = f"{so_act}:{so_stk}"
                                            _last_second_order_alert_ts = now_so_ts
                                            _last_second_order_dir = so_dir
                                            _last_second_order_dir_ts = now_so_ts

                            _second_order_prev_spot = spot
                        except Exception as _soe_err:
                            print(f"[SECOND_ORDER] Error (non-fatal): {_soe_err}")

                    # ── Afternoon Gamma Coil Breakout Engine ──────────────────────
                    if _afternoon_coil_engine is not None and not df.empty:
                        try:
                            global _last_afternoon_coil_alert_ts, _last_afternoon_coil_key
                            spot_series = list(_spot_buffer) if len(_spot_buffer) >= 20 else []
                            if not spot_series and hub_cache:
                                rc = hub_cache.get_recent_candles(30)
                                if rc and len(rc) >= 20:
                                    spot_series = [float(c[4]) for c in rc]
                            if len(spot_series) >= 20:
                                coil_res = _afternoon_coil_engine.evaluate(
                                    spot=spot,
                                    spot_series=spot_series,
                                    df_chain=df,
                                    dsp_signals=dsp_snap,
                                    ema9=float(dsp_snap.get('ema9', spot) or spot),
                                    current_time_str=current_time_str
                                )
                                if coil_res:
                                    c_act = coil_res['action']
                                    c_stk = coil_res['strike']
                                    c_key = f"{c_act}:{c_stk}"
                                    now_c_ts = time.time()
                                    try:
                                        from SignalMemory import SignalMemory
                                        SignalMemory().log_strategy_signal(
                                            strategy_id=coil_res['strategy_id'],
                                            strategy_name=coil_res['strategy_name'],
                                            action=c_act,
                                            direction=coil_res['direction'],
                                            strike=c_stk,
                                            option_type=coil_res['option_type'],
                                            entry_price=coil_res['entry_price'],
                                            sl_premium=coil_res['sl_premium'],
                                            t1_premium=coil_res['t1_premium'],
                                            t2_premium=coil_res['t2_premium'],
                                            confluence_score=coil_res['confluence_score'],
                                            spot=spot,
                                            expiry=str(round(hub_cache.get_T() * 365.0, 1) if hub_cache else 7.0),
                                            metadata=coil_res,
                                            trade_type="OPTION_BUY"
                                        )
                                    except Exception:
                                        pass

                                    if c_key != _last_afternoon_coil_key or (now_c_ts - _last_afternoon_coil_alert_ts > 300):
                                        _last_afternoon_coil_key = c_key
                                        _last_afternoon_coil_alert_ts = now_c_ts
                                        print(f"[COIL_BREAKOUT] ⚡ ACTIONABLE TRIGGER: {c_act} @ ₹{coil_res['entry_price']}")
                                        from AlertDispatcher import fire as _coil_fire
                                        _coil_fire(
                                            "AfternoonGammaCoil", "CRITICAL",
                                            f"⚡ AFTERNOON GAMMA COIL BREAKOUT — {c_act}",
                                            f"Entry: ₹{coil_res['entry_price']} | T1: ₹{coil_res['t1_premium']} | SL: ₹{coil_res['sl_premium']} | {coil_res['reason']}",
                                            data=coil_res
                                        )
                        except Exception as _ce_err:
                            print(f"[COIL_ENGINE] Error (non-fatal): {_ce_err}")

                    # ── Institutional Velocity Surge Engine ───────────────────────
                    if _oi_velocity_engine is not None and not df.empty:
                        try:
                            global _last_oi_velocity_alert_ts, _last_oi_velocity_key
                            spot_series = list(_spot_buffer) if len(_spot_buffer) >= 21 else []
                            if not spot_series and hub_cache:
                                rc = hub_cache.get_recent_candles(30)
                                if rc and len(rc) >= 21:
                                    spot_series = [float(c[4]) for c in rc]
                            if len(spot_series) >= 21:
                                vel_res = _oi_velocity_engine.evaluate(
                                    spot=spot,
                                    spot_series=spot_series,
                                    df_chain=df,
                                    dsp_signals=dsp_snap,
                                    ema9=float(dsp_snap.get('ema9', spot) or spot),
                                    current_time_str=current_time_str
                                )
                                if vel_res:
                                    v_act = vel_res['action']
                                    v_stk = vel_res['strike']
                                    v_key = f"{v_act}:{v_stk}"
                                    now_v_ts = time.time()
                                    try:
                                        from SignalMemory import SignalMemory
                                        SignalMemory().log_strategy_signal(
                                            strategy_id=vel_res['strategy_id'],
                                            strategy_name=vel_res['strategy_name'],
                                            action=v_act,
                                            direction=vel_res['direction'],
                                            strike=v_stk,
                                            option_type=vel_res['option_type'],
                                            entry_price=vel_res['entry_price'],
                                            sl_premium=vel_res['sl_premium'],
                                            t1_premium=vel_res['t1_premium'],
                                            t2_premium=vel_res['t2_premium'],
                                            confluence_score=vel_res['confluence_score'],
                                            spot=spot,
                                            expiry=str(round(hub_cache.get_T() * 365.0, 1) if hub_cache else 7.0),
                                            metadata=vel_res,
                                            trade_type="OPTION_BUY"
                                        )
                                    except Exception:
                                        pass

                                    if v_key != _last_oi_velocity_key or (now_v_ts - _last_oi_velocity_alert_ts > 300):
                                        _last_oi_velocity_key = v_key
                                        _last_oi_velocity_alert_ts = now_v_ts
                                        print(f"[VELOCITY_SURGE] 🚀 ACTIONABLE TRIGGER: {v_act} @ ₹{vel_res['entry_price']}")
                                        from AlertDispatcher import fire as _vel_fire
                                        _vel_fire(
                                            "OIVelocitySurge", "CRITICAL",
                                            f"🚀 INSTITUTIONAL VELOCITY SURGE — {v_act}",
                                            f"Entry: ₹{vel_res['entry_price']} | T1: ₹{vel_res['t1_premium']} | SL: ₹{vel_res['sl_premium']} | {vel_res['reason']}",
                                            data=vel_res
                                        )
                        except Exception as _ve_err:
                            print(f"[VELOCITY_SURGE] Error (non-fatal): {_ve_err}")

                    # ── Option Seller & Market Regime Decision Engine ──────────────
                    if _option_seller_engine is not None and not df.empty:
                        try:
                            global _last_option_seller_alert_ts, _last_option_seller_key
                            seller_model = _get_seller_regime_model()
                            if isinstance(seller_model, dict) and seller_model.get("ok"):
                                hub.broadcast({
                                    "type": "option_seller_update",
                                    "payload": seller_model
                                })

                                regime_raw = seller_model.get("regime")
                                regime_info = regime_raw if isinstance(regime_raw, dict) else {}
                                mkt_type = str(regime_info.get("market_type", "NEUTRAL_WAIT"))
                                strikes_raw = seller_model.get("strikes")
                                strikes_data = strikes_raw if isinstance(strikes_raw, dict) else {}
                                safe_raw = strikes_data.get("safe")
                                safe_data = safe_raw if isinstance(safe_raw, dict) else {}

                                if mkt_type == "OPTION_SELLING" and safe_data.get("ce_strike"):
                                    now_s_ts = time.time()
                                    ce_k = float(safe_data.get("ce_strike", 0))
                                    pe_k = float(safe_data.get("pe_strike", 0))
                                    safe_cr = float(safe_data.get("total_credit", 0.0) or 0.0)
                                    s_key = f"{int(ce_k)}:{int(pe_k)}"

                                    # Cooldown 10 min (600s) for audio/desktop alert notification
                                    if s_key != _last_option_seller_key or (now_s_ts - _last_option_seller_alert_ts > 600):
                                        _last_option_seller_key = s_key
                                        _last_option_seller_alert_ts = now_s_ts

                                        from AlertDispatcher import fire as _seller_fire
                                        _seller_fire(
                                            "OptionSellerAdvisor", "INFO",
                                            f"🛡️ OPTION SELLING REGIME ({regime_info.get('sub_type', 'THETA_HARVEST')})",
                                            f"Prescription: Sell {int(pe_k)} PE & {int(ce_k)} CE | Net Credit: ₹{safe_cr:.1f} | POP: {safe_data.get('target_pop', '85%')}",
                                            data=seller_model
                                        )

                                    # Continuous Signal Memory registration/updating (in-place)
                                    try:
                                        from SignalMemory import SignalMemory
                                        dte_s = hub_cache.get_T() * 365.0 if hub_cache else 7.0
                                        SignalMemory().log_strategy_signal(
                                            strategy_id="OPTION_SELLER_REGIME",
                                            strategy_name="Option Seller Regime",
                                            action=f"SELL {int(ce_k)} CE / {int(pe_k)} PE (STRANGLE)",
                                            direction="NEUTRAL",
                                            strike=ce_k,
                                            option_type="STRANGLE",
                                            entry_price=safe_cr,
                                            sl_premium=round(safe_cr * 1.5, 1),
                                            t1_premium=round(safe_cr * 0.5, 1),
                                            t2_premium=round(safe_cr * 0.2, 1),
                                            confluence_score=float(regime_info.get("conviction", 80)),
                                            spot=spot,
                                            expiry=str(round(dte_s, 1)),
                                            metadata=dict(seller_model, ce_strike=ce_k, pe_strike=pe_k),
                                            trade_type="OPTION_SELL"
                                        )
                                    except Exception as _sm_s_e:
                                        pass
                                else:
                                    # Regime rotated away from Option Selling: retire active seller signal if any
                                    try:
                                        from SignalMemory import SignalMemory
                                        sm = SignalMemory()
                                        for asig in list(sm.get_active_signals()):
                                            if asig.get("signal", {}).get("strategy_id") == "OPTION_SELLER_REGIME":
                                                cur_p = float(asig["signal"].get("current_price", asig["signal"].get("entry_price", 0)))
                                                ent_p = float(asig["signal"].get("entry_price", 0))
                                                sm.resolve_signal(asig["id"], {
                                                    "hit_sl": False, "hit_t1": False, "hit_t2": False,
                                                    "exit_price": cur_p, "spot_at_exit": spot,
                                                    "pnl_pts": round(ent_p - cur_p, 2),
                                                    "status": "REGIME_ROTATION",
                                                    "reason": f"Market rotated to {mkt_type} ({regime_info.get('sub_type', 'MOMENTUM_EXPANSION')}). Short gamma closed to protect capital."
                                                })
                                    except Exception:
                                        pass
                        except Exception as _ose_e:
                            print(f"[OPTION_SELLER] Error (non-fatal): {_ose_e}")

                    # ── Continuous Signal Memory LTP & Outcome Tracking ───────────
                    try:
                        from SignalMemory import SignalMemory
                        _loop_live_chain = build_live_chain_map(chain)
                        SignalMemory().check_signal_outcomes(
                            spot=spot,
                            live_chain=_loop_live_chain,
                            dsp_signals=dsp_snap,
                            session_window=current_time_str
                        )
                    except Exception:
                        pass

                    # ── Position Guardian (Continuous Stop-Loss & Early Loss-Cutting Daemon) ──
                    if _position_guardian is not None and portfolio_mgr is not None and live_tracker is not None:
                        try:
                            _pos_live_chain = build_live_chain_map(chain)
                            _position_guardian.evaluate_active_positions(
                                portfolio_mgr=portfolio_mgr,
                                live_tracker=live_tracker,
                                spot=spot,
                                gate_res=gate_snap,
                                dsp_res=dsp_snap,
                                live_chain=_pos_live_chain,
                                session_window=current_time_str,
                                hub=hub
                            )
                        except Exception as _pge_err:
                            logger.error(f"[POSITION_GUARDIAN] Evaluation error: {_pge_err}")

                    # ── Strategy Alert Engine ─────────────────────────────────────────────────
                    # Fires AlertDispatcher pop-ups for user-selected buy strategies whenever
                    # their live signals cross the actionable threshold.  Each strategy has an
                    # independent cooldown so you never get spammed between cycles.
                    # Cooldown keys stored on the hub object to survive across loop iterations.
                    # ─────────────────────────────────────────────────────────────────────────
                    try:
                        from AlertDispatcher import fire as _strat_fire
                        _now_ts = time.time()

                        # Per-strategy cooldown registry (module-level dict)
                        _sal_ts = _strat_alert_ts
                        _COOL = 600  # 10 min cooldown between same-strategy alerts

                        def _strat_ready(key, cooldown=_COOL):
                            return (_now_ts - _sal_ts.get(key, 0.0)) >= cooldown

                        def _strat_fired(key):
                            _sal_ts[key] = _now_ts

                        # Read snapshots computed earlier in this same cycle
                        with _gex_rebalance_lock:
                            _gr = dict(_gex_rebalance_snapshot) if _gex_rebalance_snapshot else {}
                        with _intraday_signal_lock:
                            _ids = dict(_intraday_signal_snapshot) if _intraday_signal_snapshot else {}
                        with _ignition_scanner_lock:
                            _ign = dict(_ignition_scanner_snapshot) if _ignition_scanner_snapshot else {}

                        gr_score   = float(_gr.get('confluence_score', 0))
                        gr_status  = str(_gr.get('status', ''))
                        gr_tier    = str(_gr.get('active_tier', ''))
                        gr_ready   = bool(_gr.get('trade_ready', False))
                        gr_dir     = str(_gr.get('direction', ''))
                        ids_score  = float(_ids.get('score', 0))
                        ids_action = bool(_ids.get('actionable', False))
                        ids_mom    = str(_ids.get('momentum_status', 'NEUTRAL'))
                        ids_entry  = _ids.get('entry_signal') or {}
                        ids_dir    = str(ids_entry.get('direction', ''))
                        ign_cands  = _ign.get('candidates', [])

                        # ── 1. OI_VELOCITY_SURGE ──────────────────────────────────────────
                        # Fires when the GexRebalance score ≥ 70 with IGNITED/ARMED status,
                        # indicating a violent OI velocity surge that creates a rebalance wave.
                        if _strat_ready('OI_VELOCITY_SURGE'):
                            if gr_score >= 70 and gr_status in ('IGNITED', 'ARMED') and gr_ready:
                                rebalance_target = _gr.get('rebalance_target', spot)
                                tier_emoji = {'TIER_1_QUICK_MOMENTUM': '⚡', 'TIER_2_STANDARD': '🎯', 'TIER_3_AGGRESSIVE': '🚀'}.get(gr_tier, '📊')
                                _strat_fire(
                                    "OI_VELOCITY_SURGE", "CRITICAL",
                                    f"{tier_emoji} OI VELOCITY SURGE — {gr_status} ({gr_dir})",
                                    f"Score: {gr_score:.0f}/100 | Tier: {gr_tier} | Target: {rebalance_target:.0f} | "
                                    f"Spot: {spot:.0f}",
                                    data={'score': gr_score, 'status': gr_status, 'tier': gr_tier,
                                          'direction': gr_dir, 'target': rebalance_target, 'spot': spot}
                                )
                                _strat_fired('OI_VELOCITY_SURGE')

                        # ── 2. ROCKET_OTM ─────────────────────────────────────────────────
                        # Fires when the Ignition Scanner finds a HIGH-IGNITED OTM candidate
                        # with confluence score ≥ 75 (the OTM sweet spot: cheap + compressing).
                        if _strat_ready('ROCKET_OTM') and ign_cands:
                            top_cand = ign_cands[0]  # already sorted by score desc
                            cand_score  = float(top_cand.get('confluence_score', 0))
                            cand_status = str(top_cand.get('status', ''))
                            cand_strike = top_cand.get('strike', 0)
                            cand_type   = top_cand.get('opt_type') or top_cand.get('type', '')
                            cand_price  = top_cand.get('ltp', 0)
                            if cand_score >= 75 and cand_status in ('IGNITED', 'HIGH_IGNITED'):
                                _strat_fire(
                                    "ROCKET_OTM", "CRITICAL",
                                    f"🚀 ROCKET OTM — {cand_strike} {cand_type} [{cand_status}]",
                                    f"Score: {cand_score:.0f}/100 | LTP: ₹{cand_price:.0f} | Spot: {spot:.0f} | "
                                    f"Sweet spot: cheap OTM + vol compression igniting",
                                    data=top_cand
                                )
                                _strat_fired('ROCKET_OTM')

                        # ── 3. CONVEXITY_MAXIMIZER ────────────────────────────────────────
                        # Fires when GexRebalance score ≥ 65 AND Intraday score ≥ 60 in the
                        # same direction — multi-module confluence for a convexity setup.
                        if _strat_ready('CONVEXITY_MAXIMIZER'):
                            if gr_score >= 65 and ids_score >= 60 and gr_ready and ids_action:
                                if ids_dir and gr_dir and ids_dir.upper()[:4] == gr_dir.upper()[:4]:
                                    t1 = ids_entry.get('t1', 0)
                                    t2 = ids_entry.get('t2', 0)
                                    opt_strike = ids_entry.get('option_strike', 0)
                                    opt_type   = ids_entry.get('option_type', '')
                                    _strat_fire(
                                        "CONVEXITY_MAXIMIZER", "CRITICAL",
                                        f"🎯 CONVEXITY MAXIMIZER — {ids_dir} ({opt_strike} {opt_type})",
                                        f"GEX Score: {gr_score:.0f} | IDS Score: {ids_score:.0f} | "
                                        f"T1: {t1:.0f} | T2: {t2:.0f} | Spot: {spot:.0f}",
                                        data={'gr_score': gr_score, 'ids_score': ids_score,
                                              'direction': ids_dir, 'option_strike': opt_strike,
                                              'option_type': opt_type, 't1': t1, 't2': t2, 'spot': spot}
                                    )
                                    _strat_fired('CONVEXITY_MAXIMIZER')

                        # ── 4. INTRADAY_CONVEXITY_ROCKET ─────────────────────────────────
                        # Fires when Intraday score ≥ 70 with an entry signal confirmed AND
                        # a top Ignition candidate score ≥ 70 (buying ignition + cheap OTM).
                        if _strat_ready('INTRADAY_CONVEXITY_ROCKET'):
                            if ids_score >= 70 and ids_action and ids_entry and ign_cands:
                                top_r = ign_cands[0]
                                r_score = float(top_r.get('confluence_score', 0))
                                if r_score >= 70:
                                    sl_spot = ids_entry.get('sl_spot', 0)
                                    rr = ids_entry.get('rr_ratio', 0)
                                    _strat_fire(
                                        "INTRADAY_CONVEXITY_ROCKET", "CRITICAL",
                                        f"🚀⚡ INTRADAY CONVEXITY ROCKET — {ids_dir}",
                                        f"IDS: {ids_score:.0f}/100 | Ignition: {r_score:.0f}/100 | "
                                        f"OTM: {top_r.get('strike',0)} {top_r.get('opt_type','')} ₹{top_r.get('ltp',0):.0f} | "
                                        f"SL-spot: {sl_spot:.0f} | R/R: {rr:.1f}x",
                                        data={'ids_score': ids_score, 'ignition_score': r_score,
                                              'direction': ids_dir, 'candidate': top_r, 'rr': rr}
                                    )
                                    _strat_fired('INTRADAY_CONVEXITY_ROCKET')

                        # ── 5. GEX_MOVES ─────────────────────────────────────────────────
                        # Fires when GexRebalance emits a directional expected-move forecast
                        # with a ≥ ARMED status and score ≥ 60 (a structural GEX level shift).
                        if _strat_ready('GEX_MOVES', cooldown=900):   # 15-min cooldown
                            if gr_score >= 60 and gr_status in ('IGNITED', 'ARMED', 'COILING') and gr_dir:
                                expected_move = _gr.get('expected_move', {})
                                em_pts = expected_move.get('expected_move_pts', 0) if expected_move else 0
                                em_dir = expected_move.get('direction', gr_dir) if expected_move else gr_dir
                                _strat_fire(
                                    "GEX_MOVES", "WARNING",
                                    f"📊 GEX STRUCTURAL MOVE — {gr_status} ({em_dir})",
                                    f"Score: {gr_score:.0f}/100 | Expected move: ±{em_pts:.0f} pts | "
                                    f"Spot: {spot:.0f} | Status: {gr_status}",
                                    data={'score': gr_score, 'status': gr_status, 'direction': em_dir,
                                          'expected_move_pts': em_pts, 'spot': spot}
                                )
                                _strat_fired('GEX_MOVES')

                        # ── 6. INTRADAY_MOMENTUM_DSP ──────────────────────────────────────
                        # Fires when Intraday score ≥ 65 with momentum LONG/SHORT + actionable
                        # AND DSP SuperSmoother slope conviction ≥ 0.22 aligned with trend.
                        if _strat_ready('INTRADAY_MOMENTUM_DSP', cooldown=300):   # 5-min cooldown
                            curr_vwap = spot
                            try:
                                if hub_cache and hasattr(hub_cache, 'get_momentum_data'):
                                    _mom_dict = hub_cache.get_momentum_data()
                                    if isinstance(_mom_dict, dict):
                                        curr_vwap = float(_mom_dict.get('vwap', spot))
                            except Exception:
                                curr_vwap = spot
                            if curr_vwap <= 0:
                                curr_vwap = spot
                            with _dsp_lock:
                                _ds_m = dict(_dsp_snapshot) if _dsp_snapshot else {}
                            _ds_slope = float(_ds_m.get('ss_slope', 0.0))
                            _ds_ema9 = float(_ds_m.get('ema9', spot))
                            _slope_valid = (_ds_slope >= 0.22 and ids_mom == 'LONG' and (spot >= curr_vwap or abs(spot - curr_vwap) < 2.0 or curr_vwap == spot) and (spot >= _ds_ema9 or abs(spot - _ds_ema9) < 2.0)) or \
                                           (_ds_slope <= -0.22 and ids_mom == 'SHORT' and (spot <= curr_vwap or abs(spot - curr_vwap) < 2.0 or curr_vwap == spot) and (spot <= _ds_ema9 or abs(spot - _ds_ema9) < 2.0))

                            if ids_score >= 65 and ids_action and ids_mom in ('LONG', 'SHORT') and _slope_valid:
                                if ids_entry and ids_dir:
                                    entry_zone = ids_entry.get('entry_zone', 0)
                                    if isinstance(entry_zone, (list, tuple)) and len(entry_zone) >= 2:
                                        ez_str = f"{entry_zone[0]:.0f}–{entry_zone[1]:.0f}"
                                    elif isinstance(entry_zone, (int, float)):
                                        ez_str = f"{entry_zone:.0f}"
                                    else:
                                        ez_str = str(entry_zone)
                                    sl_s = float(ids_entry.get('sl_spot', 0) or 0)
                                    t1_s = float(ids_entry.get('t1', 0) or 0)
                                    t2_s = float(ids_entry.get('t2', 0) or 0)
                                    opt_s  = ids_entry.get('option_strike', 0)
                                    opt_tp = ids_entry.get('option_type', '')
                                    mom_emoji = '📈' if ids_mom == 'LONG' else '📉'
                                    _strat_fire(
                                        "INTRADAY_MOMENTUM_DSP", "CRITICAL",
                                        f"{mom_emoji} DSP MOMENTUM {ids_mom} — {opt_s} {opt_tp}",
                                        f"Score: {ids_score:.0f}/100 | Entry zone: {ez_str} | "
                                        f"SL: {sl_s:.0f} | T1: {t1_s:.0f} | T2: {t2_s:.0f} | Spot: {spot:.0f}",
                                        data={'score': ids_score, 'momentum': ids_mom, 'direction': ids_dir,
                                              'entry_zone': entry_zone, 'sl': sl_s, 't1': t1_s, 't2': t2_s,
                                              'option_strike': opt_s, 'option_type': opt_tp, 'spot': spot}
                                    )
                                    _strat_fired('INTRADAY_MOMENTUM_DSP')

                    except Exception as _sae:
                        print(f"[StrategyAlertEngine] Non-fatal: {_sae}")
                    # ─────────────────────────────────────────────────────────────────────────



                    # ── IV Surface & Real-Time Smile Engine ──
                    if _iv_surface_engine is not None:
                        try:
                            day_open = float(spot)
                            day_high = float(spot)
                            day_low = float(spot)
                            recent_c = _get_recent_1min_candles()
                            if recent_c:
                                day_open = float(recent_c[0][1])
                                day_high = max(float(c[2]) for c in recent_c)
                                day_low = min(float(c[3]) for c in recent_c)

                            week_open = day_open
                            week_high = day_high
                            week_low = day_low
                            try:
                                rv_ids = hub_cache.get_rv_data() or {}
                                ohlc_ids = rv_ids.get('ohlc_df', None)
                                if ohlc_ids is not None and len(ohlc_ids) >= 5:
                                    tail5 = ohlc_ids.tail(5)
                                    week_open = float(tail5['open'].iloc[0])
                                    week_high = float(max(tail5['high'].max(), spot, day_high))
                                    week_low = float(min(tail5['low'].min(), spot, day_low))
                            except Exception:
                                pass

                            iv_payload = _iv_surface_engine.push_snapshot(
                                df=df,
                                spot=spot,
                                day_open=day_open,
                                day_high=day_high,
                                day_low=day_low,
                                dte_years=T_gex,
                                week_open=week_open,
                                week_high=week_high,
                                week_low=week_low
                            )
                            if iv_payload:
                                with _iv_surface_lock:
                                    _iv_surface_snapshot.clear()
                                    _iv_surface_snapshot.update(iv_payload)

                                hub.broadcast({
                                    "type": "iv_surface_update",
                                    "payload": iv_payload
                                })
                                print(f"[IV_SURFACE] Snapshot pushed: ATM IV={iv_payload.get('atm_iv', 0):.2f}%, ExpMove=±{iv_payload.get('expected_move', {}).get('expected_move_pts', 0):.1f}pts")
                        except Exception as _iv_e:
                            print(f"[IV_SURFACE] Error (non-fatal): {_iv_e}")

        except Exception as _e:
            print(f"[GEX] Refresh error (non-fatal): {_e}")
        time.sleep(interval)


@app.route('/api/gex', methods=['GET'])
def api_gex():
    """
    GET /api/gex — GEX snapshot from calculations/GexEngine.
    { ok, net_gex, regime, direction, zero_gamma_level,
      dealer_long_pct, dealer_short_pct, spot_gamma,
      strikes:[{strike, gex}], last_update }
    """
    with _gex_lock:
        snap = dict(_gex_snapshot)
    return jsonify({"ok": True, **snap})


@app.route('/api/dealer', methods=['GET'])
def api_dealer():
    """
    GET /api/dealer — Dealer inventory snapshot from DealerPositionEngine.
    { ok, net_dex, net_gex_shares, net_vanna, net_charm,
      hedge_spot_up, hedge_iv_up, hedge_1day,
      strike_dex:[{strike,value}], strike_gex:[{strike,value}], last_update }
    """
    with _dealer_lock:
        snap = dict(_dealer_snapshot)
    return jsonify({"ok": True, **snap})


@app.route('/api/gate', methods=['GET'])
def api_gate():
    """
    GET /api/gate — Microstructure Execution Gatekeeper Status.
    { ok, allow_trade, regime, reason, s_flip, s_flip_dist_pct,
      net_gex, net_vanna, net_charm, net_vanna_cr, net_charm_cr, last_update }
    """
    with _gate_lock:
        snap = dict(_gate_snapshot)
    return jsonify(snap)


@app.route('/api/dsp', methods=['GET'])
def api_dsp():
    """
    GET /api/dsp — Zero-Lag DSP Signal Engine Status.
    { ok, dominant_cycle, cutoff_period, super_smoother, ss_slope,
      cog, cog_signal, dsp_trigger, call_trigger, put_trigger, last_update }
    """
    with _dsp_lock:
        snap = dict(_dsp_snapshot)
    return jsonify(snap)


try:
    from trade_manager import TradeManager
    _tm_lot = config.get("nifty_lot_size", 65) if config else 65
    _trade_manager_instance = TradeManager(lot_size=_tm_lot)
except Exception as _tm_init_err:
    _trade_manager_instance = None
    print(f"[TRADE_MANAGER] Init warning: {_tm_init_err}")


@app.route('/api/trade/status', methods=['GET'])
def api_trade_status():
    """
    GET /api/trade/status — Returns active managed trades and execution stats.
    """
    if _trade_manager_instance is None:
        return jsonify({"ok": True, "active_count": 0, "total_count": 0, "trades": []})

    trades = []
    for t in _trade_manager_instance.active_trades:
        trades.append({
            "strategy": t.strategy_name,
            "regime": t.regime,
            "entry_price": t.entry_price,
            "stop_loss": t.stop_loss,
            "take_profit_1": t.take_profit_1,
            "peak_price": t.peak_price,
            "is_active": t.is_active,
            "scaled_out": t.scaled_out,
            "lots": t.lots,
            "delta": t.target_delta,
            "dte": t.dte
        })
    return jsonify({
        "ok": True,
        "active_count": len([t for t in trades if t["is_active"]]),
        "total_count": len(trades),
        "trades": trades
    })


@app.route('/api/trade/bracket', methods=['POST'])
def api_trade_bracket():
    """
    POST /api/trade/bracket — Dispatches an automated bracket order with Gatekeeper clearance.
    Payload: { setup: {...}, lots: 1, structural_gex_wall: 24350.0, paper_mode: true }
    """
    if _trade_manager_instance is None:
        return jsonify({"ok": False, "error": "TradeManager unavailable"}), 503
    try:
        body = request.get_json(force=True) or {}
        setup = body.get('setup', {})
        lots = int(body.get('lots', 1))
        wall = body.get('structural_gex_wall')
        paper_mode = bool(body.get('paper_mode', True))
        if BROADCAST_MODE and not paper_mode:
            return jsonify({
                "ok": False,
                "error": "Live broker execution is disabled in Broadcast Mode. Please enable paper_mode for simulated execution."
            }), 403

        # Use caller-provided gate_result or pull latest from engine
        gate_arg = body.get('gate_result')
        if gate_arg is None:
            with _gate_lock:
                gate_arg = dict(_gate_snapshot)

        broker_client = getattr(hub, 'fyers', None) if not paper_mode else None

        res = _trade_manager_instance.dispatch_bracket_order(
            setup=setup,
            lots=lots,
            gate_result=gate_arg,
            structural_gex_wall=float(wall) if wall is not None else None,
            broker_client=broker_client,
            paper_mode=paper_mode
        )
        return jsonify(res)
    except Exception as e:
        import traceback
        return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 400


@app.route('/api/gamma/explosion', methods=['GET'])
def api_gamma_explosion():
    """
    GET /api/gamma/explosion — Strike GEX switch-on pins, retest absorption, and cascade targets.
    """
    with _gamma_explosion_lock:
        snap = dict(_gamma_explosion_snapshot)
    if not snap or not snap.get('active_pins'):
        spot = hub.latest_data.get("spot", 0)
        chain = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _gamma_explosion_engine is not None:
            try:
                df = _parse_chain_to_df(chain)
                if not df.empty:
                    recent_c = _get_recent_1min_candles()
                    snap = _gamma_explosion_engine.get_full_status_payload(df, spot, recent_candles=recent_c)
                    with _gamma_explosion_lock:
                        _gamma_explosion_snapshot.clear()
                        _gamma_explosion_snapshot.update(snap)
            except Exception:
                pass
    return jsonify(snap or {'ok': True, 'active_pins': [], 'retest_absorptions': [], 'explosion_targets': {}})


@app.route('/api/gex-rebalance', methods=['GET'])
def api_gex_rebalance():
    """
    GET /api/gex-rebalance — Option Buyer Radar & Spot Shift Rebalance Engine.
    Returns: status, trigger_strike, rebalance_target, terminal_fortress,
             primary_option, otm_gamma_rocket, runway_pts, progress_pct.
    """
    with _gex_rebalance_lock:
        snap = dict(_gex_rebalance_snapshot)
    if not snap or "trigger_strike" not in snap or snap.get("status") == "WAITING_FOR_DATA":
        spot = hub.latest_data.get("spot", 0)
        chain = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _gex_rebalance_engine is not None:
            try:
                df = _parse_chain_to_df(chain)
                if not df.empty:
                    dte_val = hub_cache.get_T() * 365.0
                    oi_vel_data = hub_cache.get_oi_velocity_data(window_secs=900)
                    oi_vel_arg  = oi_vel_data if oi_vel_data.get('vel_by_strike') else None
                    gex_res = None
                    try:
                        from calculations.GexEngine import GexEngine
                        _lot = config.get("nifty_lot_size", 65) if config else 65
                        gex_eng = GexEngine(lot_size=_lot, positioning_model='standard')
                        gex_res = gex_eng.calculate_gex(df, spot)
                    except Exception:
                        pass
                    # Pull all available multi-module context
                    with _intraday_signal_lock:
                        ids_snap = dict(_intraday_signal_snapshot) if _intraday_signal_snapshot else None
                    with _gamma_explosion_lock:
                        ge_snap  = dict(_gamma_explosion_snapshot) if _gamma_explosion_snapshot else None
                    with _dealer_lock:
                        dl_snap  = dict(_dealer_snapshot) if _dealer_snapshot else None

                    econ_vol = None
                    try:
                        with _econ_vol_lock:
                            econ_vol = _econ_vol_cache.get("data")
                    except Exception:
                        pass

                    mkt_ctx = hub.latest_data.get("market_context", {})
                    live_eval = _gex_rebalance_engine.evaluate(
                        df, spot,
                        oi_velocity_data=oi_vel_arg,
                        dte=dte_val,
                        gex_res=gex_res,
                        intraday_signal_data=ids_snap,
                        gamma_explosion_data=ge_snap,
                        dealer_data=dl_snap,
                        vol_data=econ_vol,
                        regime_data=mkt_ctx
                    )
                    try:
                        from GexMoveForecaster import GexMoveForecaster
                        _gmf = GexMoveForecaster()
                        live_eval["expected_move"] = _gmf.analyze_gex_setup(spot, df)
                    except Exception:
                        pass
                    try:
                        from SignalMemory import SignalMemory
                        mem = SignalMemory()
                        conf_score = float(live_eval.get('confluence_score', 0.0) or 0.0)
                        status_str = str(live_eval.get('status', ''))
                        if (live_eval.get('trade_ready') or status_str in ('IGNITED', 'ARMED', 'COILING')) and conf_score >= 50.0:
                            po = live_eval.get('primary_option')
                            if po and po.get('strike') and float(po.get('current_price', 0) or 0) > 1.0:
                                d_str = "BULLISH" if "CE" in str(po.get('type', '')) else "BEARISH"
                                s_val = float(po['strike'])
                                ep_val = float(po.get('current_price', po.get('entry_limit', 0)))
                                mem.log_strategy_signal(
                                    strategy_id="RADAR_ATM",
                                    strategy_name="Option Buyer Radar (ATM)",
                                    action=f"BUY {int(s_val)} {po.get('type', 'CE')}",
                                    direction=d_str,
                                    strike=s_val,
                                    option_type=str(po.get('type', 'CE')),
                                    entry_price=ep_val,
                                    sl_premium=float(po.get('stop', ep_val * 0.70)),
                                    t1_premium=float(po.get('target', ep_val * 1.50)),
                                    t2_premium=float(po.get('target_2', ep_val * 2.20)),
                                    confluence_score=conf_score,
                                    spot=spot,
                                    expiry=str(dte_val)
                                )
                            rkt = live_eval.get('otm_gamma_rocket')
                            if rkt and rkt.get('strike') and float(rkt.get('current_price', 0) or 0) > 1.0:
                                d_str = "BULLISH" if "CE" in str(rkt.get('type', '')) else "BEARISH"
                                s_val = float(rkt['strike'])
                                ep_val = float(rkt.get('current_price', rkt.get('entry_limit', 0)))
                                mem.log_strategy_signal(
                                    strategy_id="CONVEXITY_MAXIMIZER",
                                    strategy_name="Convexity Maximizer (Rocket)",
                                    action=f"BUY {int(s_val)} {rkt.get('type', 'CE')} (ROCKET)",
                                    direction=d_str,
                                    strike=s_val,
                                    option_type=str(rkt.get('type', 'CE')),
                                    entry_price=ep_val,
                                    sl_premium=float(rkt.get('stop', ep_val * 0.70)),
                                    t1_premium=float(rkt.get('target', ep_val * 1.60)),
                                    t2_premium=float(rkt.get('target_2', ep_val * 2.50)),
                                    confluence_score=conf_score,
                                    spot=spot,
                                    expiry=str(dte_val)
                                )
                    except Exception:
                        pass
                    with _gex_rebalance_lock:
                        _gex_rebalance_snapshot.clear()
                        _gex_rebalance_snapshot.update(live_eval)
                        snap = dict(_gex_rebalance_snapshot)
            except Exception as _e:
                print(f"[api_gex_rebalance] Evaluation error: {_e}")
    return jsonify(snap or {"ok": True, "status": "STAND_ASIDE", "trade_ready": False, "action_summary": "Awaiting market data..."})


@app.route('/api/daily-buyer', methods=['GET'])
def api_daily_buyer():
    """
    GET /api/daily-buyer — High-Win-Rate Daily Momentum Option Buyer Engine.
    Fuses MasterSignalEngine Zero-Lag DSP Core with ShiftEvaluator Microstructure Gatekeeper
    and OptionBuyerEngine ATM precision strikes across institutional trading session windows.
    """
    with _daily_buyer_lock:
        snap = dict(_daily_buyer_snapshot)
    if not snap or not snap.get("trade_allowed") or snap.get("status") in ("WAITING", "MONITORING", "NEUTRAL_MONITORING", "STAND_ASIDE", None):
        spot = hub.latest_data.get("spot", 0)
        chain = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _option_buyer_engine is not None:
            try:
                df = _parse_chain_to_df(chain)
                if not df.empty:
                    with _gate_lock:
                        gate_snap = dict(_gate_snapshot) if _gate_snapshot else {}
                    with _dsp_lock:
                        dsp_snap = dict(_dsp_snapshot) if _dsp_snapshot else {}

                    buyer_verdict_ctx = {
                        'verdict': 'BULLISH' if dsp_snap.get('call_trigger') else ('BEARISH' if dsp_snap.get('put_trigger') else 'NEUTRAL'),
                        'score': 1.0 if dsp_snap.get('call_trigger') else (-1.0 if dsp_snap.get('put_trigger') else 0.0),
                        'confidence': 0.85 if (dsp_snap.get('call_trigger') or dsp_snap.get('put_trigger')) else 0.0,
                        'dsp_signals': {
                            'trigger': dsp_snap.get('dsp_trigger', 'NEUTRAL'),
                            'ss_slope': dsp_snap.get('ss_slope', 0.0),
                            'current_cog': dsp_snap.get('cog', 0.0),
                            'current_cog_signal': dsp_snap.get('cog_signal', 0.0)
                        }
                    }

                    try:
                        curr_vwap = float(hub_cache.get_momentum_data().get('vwap', spot)) if (hub_cache and hasattr(hub_cache, 'get_momentum_data')) else spot
                    except Exception:
                        curr_vwap = spot
                    if curr_vwap <= 0:
                        curr_vwap = spot
                    current_time_str = datetime.now().strftime("%H:%M:%S")

                    buyer_payload = _option_buyer_engine.generate_trade_setup(
                        confluence_verdict=buyer_verdict_ctx,
                        spot=spot,
                        vwap=curr_vwap,
                        df_chain=df,
                        gate_result=gate_snap,
                        session_time=current_time_str,
                        enforce_session_window=True,
                        return_veto_payload=True,
                        ema9=float(dsp_snap.get('ema9', spot)),
                        min_slope_conviction=0.12
                    )
                    if buyer_payload:
                        buyer_payload['timestamp'] = current_time_str
                        if buyer_payload.get('trade_allowed'):
                            try:
                                from SignalMemory import SignalMemory
                                mem = SignalMemory()
                                act = buyer_payload.get('action', '')
                                if act and buyer_payload.get('strike'):
                                    d_str = "BULLISH" if "CE" in act else "BEARISH"
                                    s_val = float(buyer_payload.get('strike', 0))
                                    ep_val = float(buyer_payload.get('entry_limit', 0))
                                    mem.log_strategy_signal(
                                        strategy_id=buyer_payload.get('strategy_id', 'INTRADAY_MOMENTUM_DSP'),
                                        strategy_name=buyer_payload.get('strategy_name', 'Intraday Momentum DSP'),
                                        action=act,
                                        direction=d_str,
                                        strike=s_val,
                                        option_type=buyer_payload.get('option_type', 'CE'),
                                        entry_price=ep_val,
                                        sl_premium=float(buyer_payload.get('sl_premium', ep_val * 0.78)),
                                        t1_premium=float(buyer_payload.get('t1_premium', ep_val * 1.35)),
                                        t2_premium=float(buyer_payload.get('t2_premium', ep_val * 1.70)),
                                        confluence_score=float(buyer_payload.get('trigger_context', {}).get('verdict_score', 0.8) or 0.8) * 100,
                                        spot=spot,
                                        expiry=str(buyer_payload.get('dte', '')),
                                        trade_type="OPTION_BUY"
                                    )
                            except Exception:
                                pass
                        with _daily_buyer_lock:
                            _daily_buyer_snapshot.clear()
                            _daily_buyer_snapshot.update(buyer_payload)
                        snap = dict(_daily_buyer_snapshot)
            except Exception as _e:
                print(f"[api_daily_buyer] Evaluation error: {_e}")
    return jsonify(snap or {
        "ok": True,
        "strategy_id": "DAILY_MOMENTUM_BUYER",
        "trade_allowed": False,
        "status": "WAITING_FOR_DATA",
        "action": "STAND_ASIDE",
        "reason": "Awaiting market data..."
    })


@app.route('/api/second-order', methods=['GET'])
def api_second_order():
    """
    GET /api/second-order — Real-Time Second-Order Adaptive Greeks & Volga Convexity Strategy.
    Returns: telemetry (Gamma, Vanna drift, Charm, Volga efficiency), trigger status,
             active strike, entry price, targets (+40% T1, +130% T2), and stop loss (-28%).
    """
    with _second_order_lock:
        snap = dict(_second_order_snapshot)
    if not snap or snap.get("status") in ("WAITING", "MONITORING", None):
        spot = hub.latest_data.get("spot", 0)
        chain = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _second_order_engine is not None:
            try:
                df = _parse_chain_to_df(chain)
                if not df.empty:
                    with _dsp_lock:
                        dsp_snap = dict(_dsp_snapshot) if _dsp_snapshot else {}
                    ema9_val = float(dsp_snap.get('ema9', spot))
                    try:
                        curr_vwap = float(hub_cache.get_momentum_data().get('vwap', spot)) if (hub_cache and hasattr(hub_cache, 'get_momentum_data')) else spot
                    except Exception:
                        curr_vwap = spot
                    if curr_vwap <= 0:
                        curr_vwap = spot

                    candles_so = hub_cache.get_recent_candles(10) if (hub_cache and hasattr(hub_cache, 'get_recent_candles')) else []
                    if len(candles_so) >= 2:
                        curr_prev_spot = float(candles_so[-2][4])
                    elif len(candles_so) >= 1:
                        curr_prev_spot = float(candles_so[-1][1])
                    else:
                        curr_prev_spot = _second_order_prev_spot if _second_order_prev_spot > 0 else spot
                    if len(candles_so) >= 5:
                        spot_slope_5m = (float(candles_so[-1][4]) - float(candles_so[-5][4])) / 5.0
                    elif len(candles_so) >= 2:
                        spot_slope_5m = (float(candles_so[-1][4]) - float(candles_so[0][4])) / float(max(1, len(candles_so) - 1))
                    else:
                        spot_slope_5m = (spot - curr_prev_spot)

                    dte_val_so = hub_cache.get_T() * 365.0 if hub_cache else 2.0

                    so_res = _second_order_engine.evaluate_live(
                        spot=spot,
                        prev_spot=curr_prev_spot,
                        df_chain=df,
                        vwap=curr_vwap,
                        ema9=ema9_val,
                        spot_slope_5m=spot_slope_5m,
                        prev_sigma=_second_order_prev_sigma,
                        dte_days=dte_val_so
                    )
                    if so_res:
                        so_res['last_update'] = datetime.now().strftime("%H:%M:%S")
                        with _second_order_lock:
                            _second_order_snapshot.clear()
                            _second_order_snapshot.update(so_res)
                        snap = dict(_second_order_snapshot)
            except Exception as _e:
                print(f"[api_second_order] Evaluation error: {_e}")
    return jsonify(snap or {
        "ok": True,
        "strategy_id": "SECOND_ORDER_GREEKS",
        "trade_allowed": False,
        "status": "WAITING_FOR_DATA",
        "action": "STAND_ASIDE",
        "reason": "Awaiting market data..."
    })



@app.route('/api/gamma-cascade', methods=['GET'])
def api_gamma_cascade():
    """
    GET /api/gamma-cascade — Dynamic 0 DTE Gamma Cascade & Supercriticality Engine.
    Returns: status, criticality_score, favored_direction, tipping points,
             max_induced_drift, domino_pathway, option_rocket, grid_slice.
    """
    with _gamma_cascade_lock:
        snap = dict(_gamma_cascade_snapshot)
    if not snap or "status" not in snap or snap.get("status") == "INSUFFICIENT_DATA":
        spot = hub.latest_data.get("spot", 0)
        chain = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _gamma_cascade_engine is not None:
            try:
                df = _parse_chain_to_df(chain)
                if not df.empty:
                    dte_val = hub_cache.get_T() * 365.0
                    live_eval = _gamma_cascade_engine.evaluate_cascade(df, spot, dte=dte_val)
                    with _gamma_cascade_lock:
                        _gamma_cascade_snapshot.clear()
                        _gamma_cascade_snapshot.update(live_eval)
                        snap = dict(_gamma_cascade_snapshot)
            except Exception as _e:
                print(f"[api_gamma_cascade] Evaluation error: {_e}")
    return jsonify(snap or {"ok": True, "status": "SUB_CRITICAL_RANGE", "trade_ready": False, "action_summary": "Awaiting market data..."})


@app.route('/api/ignition-candidates', methods=['GET'])
def api_ignition_candidates():
    """
    GET /api/ignition-candidates — 0DTE Gamma Ignition Scanner.
    Returns ranked compression-to-ignition candidates across ATM ± N strikes
    with entry/exit levels, Greeks at entry, and confluence scoring.
    """
    with _ignition_scanner_lock:
        snap = dict(_ignition_scanner_snapshot)
    if not snap or not snap.get("candidates"):
        spot = hub.latest_data.get("spot", 0)
        chain = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _ignition_scanner_engine is not None:
            try:
                df = _parse_chain_to_df(chain)
                if not df.empty:
                    dte_val = hub_cache.get_T() * 365.0
                    oi_vel_data = hub_cache.get_oi_velocity_data(window_secs=900)
                    oi_vel_arg = oi_vel_data if oi_vel_data.get('vel_by_strike') else None
                    gex_res = None
                    try:
                        from calculations.GexEngine import GexEngine
                        _lot = config.get("nifty_lot_size", 65) if config else 65
                        gex_eng = GexEngine(lot_size=_lot, positioning_model='standard')
                        gex_res = gex_eng.calculate_gex(df, spot)
                    except Exception:
                        pass
                    live_eval = _ignition_scanner_engine.scan(
                        chain_df=df,
                        spot=spot,
                        dte=dte_val,
                        gex_data=gex_res,
                        oi_vel_data=oi_vel_arg
                    )
                    with _ignition_scanner_lock:
                        _ignition_scanner_snapshot.clear()
                        _ignition_scanner_snapshot.update(live_eval)
                        snap = dict(_ignition_scanner_snapshot)
            except Exception as _e:
                print(f"[api_ignition_candidates] Evaluation error: {_e}")
    return jsonify(snap or {"ok": True, "candidates": [], "scan_count": 0, "compressed_count": 0, "spot_compressed": False})


@app.route('/api/intraday-signal', methods=['GET'])
def api_intraday_signal():
    """
    GET /api/intraday-signal — Unified Intraday Gamma Signal.

    Fuses OI velocity + multi-candle absorption + swing quality + GexRebalance status
    into one actionable payload. Updated every 60s by the GEX refresh loop.

    Response fields:
      ok, score (0-100), actionable (bool),
      swing_quality: {quality, session_phase, adr_pct, rsi_5min},
      oi_velocity: {available, has_capitulation, violently_unwinding},
      absorption: {score, confirmed, setup_quality, wick_bars, vol_accel},
      pin_status: {strike, duration_str, unpinning_risk, ...},
      rebalance_radar: {status, rebalance_target, ...},
      gex_summary: {net_gex, call_wall, put_wall, gamma_flip},
      momentum_status: LONG|SHORT|NEUTRAL,
      rationale: [str, ...],
      entry_signal: {direction, entry_zone, sl_spot, t1, t2, option_strike, option_type, rr_ratio, rationale}
    """
    with _intraday_signal_lock:
        snap = dict(_intraday_signal_snapshot)
    if not snap or not snap.get('ok'):
        spot   = hub.latest_data.get("spot", 0)
        chain  = hub.latest_data.get("chain", {})
        if spot > 0 and chain and _intraday_signal_engine is not None:
            try:
                df       = _parse_chain_to_df(chain)
                candles  = hub_cache.get_recent_candles(n=60) or _get_recent_1min_candles()
                oi_vel   = hub_cache.get_oi_velocity_data(window_secs=300)
                rv_data  = hub_cache.get_rv_data() or {}
                ohlc_df  = rv_data.get('ohlc_df', None)
                dte_val  = hub_cache.get_T() * 365.0
                if not df.empty:
                    snap = _intraday_signal_engine.update(
                        spot=spot, chain_df=df,
                        oi_velocity_data=oi_vel or None,
                        candles=candles,
                        ohlc_df=ohlc_df,
                        dte=dte_val
                    )
                    with _intraday_signal_lock:
                        _intraday_signal_snapshot.clear()
                        _intraday_signal_snapshot.update(snap)
            except Exception:
                pass
    def _clean_json_keys(obj):
        if isinstance(obj, dict):
            return {f"{k[0]}_{k[1]}" if isinstance(k, tuple) else str(k): _clean_json_keys(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_clean_json_keys(x) for x in obj]
        return obj

    cleaned_snap = _clean_json_keys(snap) if snap else None
    return jsonify(cleaned_snap or {"ok": True, "score": 0.0, "actionable": False,
                                    "reason": "No data yet — waiting for first GEX cycle."})


@app.route('/api/oi-velocity', methods=['GET'])
@app.route('/api/oi_velocity', methods=['GET'])
def api_oi_velocity():
    """
    GET /api/oi-velocity?timeframe=5m&rewind_ts=1719283400
    Returns multi-timeframe OI velocity, bidirectional strikes data,
    dual ghost comparison bars (if rewound), and automated flow advisory.
    """
    try:
        timeframe = request.args.get('timeframe', '5m').lower()
        rewind_ts_arg = request.args.get('rewind_ts')
        rewind_ts = float(rewind_ts_arg) if rewind_ts_arg else None

        range_arg = (request.args.get('strike_range') or request.args.get('range') or '1000').lower()
        if range_arg in ('all', 'none', '0', 'false'):
            strike_range_pts = None
        else:
            try:
                strike_range_pts = int(range_arg)
            except (ValueError, TypeError):
                strike_range_pts = 1000

        spot = hub.latest_data.get("spot", 0.0)
        snaps = list(hub_cache._oi_ring) if hub_cache else []

        if not _oi_velocity_engine:
            return jsonify({'ok': False, 'error': 'OiVelocityEngine not loaded'}), 500

        result = _oi_velocity_engine.calculate_velocity(
            snaps,
            timeframe=timeframe,
            rewind_ts=rewind_ts,
            spot=spot,
            strike_range_pts=strike_range_pts
        )
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/iv-surface', methods=['GET'])
@app.route('/api/iv_surface', methods=['GET'])
def api_iv_surface():
    """
    GET /api/iv-surface?rewind_ts=1719283400&baseline=open
    Returns real-time 3D IV surface mesh, active vs baseline 2D smile with delta bars,
    non-directional Expected Move vs Day Open displacement & range consumption metrics,
    and total IV shifts across the session.
    """
    try:
        rewind_ts_arg = request.args.get('rewind_ts')
        rewind_ts = float(rewind_ts_arg) if rewind_ts_arg else None
        baseline_mode = request.args.get('baseline', 'open').lower()

        if not _iv_surface_engine:
            return jsonify({'ok': False, 'error': 'IvSurfaceEngine not loaded'}), 500

        with _iv_surface_lock:
            result = _iv_surface_engine.get_surface_data(
                rewind_ts=rewind_ts,
                baseline_mode=baseline_mode
            )
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


def build_live_chain_map(chain_raw: dict) -> dict:
    """
    Builds a comprehensive, normalized option chain price dictionary.
    Supports:
    - live_chain['CE'][float_strike]
    - live_chain['CE'][int_strike]
    - live_chain['CE'][str_strike]
    - live_chain['PE'][...]
    - live_chain['CALL'] = live_chain['CE'], live_chain['PUT'] = live_chain['PE']
    - live_chain[(float_strike, 'CE')]
    - live_chain[(int_strike, 'CE')]
    - live_chain[(float_strike, 'PE')]
    - live_chain[(int_strike, 'PE')]
    Filters out invalid strikes (<= 0 or -1 header row).
    """
    options = chain_raw.get('optionsChain', []) if isinstance(chain_raw, dict) else []
    ce_dict = {}
    pe_dict = {}
    tuple_map = {}

    for o in options:
        try:
            strike = float(o.get('strike_price', 0) or 0)
        except (ValueError, TypeError):
            continue
        if strike <= 0 or strike == -1.0:
            continue
        opt_type = 'CE' if str(o.get('option_type', '')).upper() in ('CE', 'CALL') else 'PE'
        try:
            ltp = float(o.get('ltp', o.get('price', o.get('last_price', o.get('close', 0)))) or 0)
        except (ValueError, TypeError):
            ltp = 0.0

        target_dict = ce_dict if opt_type == 'CE' else pe_dict
        stk_int = round(strike)
        target_dict[strike] = ltp
        target_dict[stk_int] = ltp
        target_dict[str(stk_int)] = ltp
        target_dict[str(strike)] = ltp
        target_dict[f"{strike:.1f}"] = ltp

        tuple_map[(strike, opt_type)] = ltp
        tuple_map[(stk_int, opt_type)] = ltp
        tuple_map[(str(stk_int), opt_type)] = ltp

    live_chain = {
        'CE': ce_dict,
        'PE': pe_dict,
        'CALL': ce_dict,
        'PUT': pe_dict
    }
    live_chain.update(tuple_map)
    return live_chain


@app.route('/api/signals', methods=['GET'])
def api_signals():
    """
    GET /api/signals
    Returns the full SignalMemory store: active signals, resolved signals, conflicts, summary.
    """
    try:
        from SignalMemory import SignalMemory
        mem = SignalMemory()

        spot = float(hub.latest_data.get('spot', 0.0) or 0.0)
        chain_raw = hub.latest_data.get('chain', {})
        live_chain = build_live_chain_map(chain_raw)

        mem.check_signal_outcomes(spot, live_chain=live_chain)

        data = mem._data
        return jsonify({
            "ok":        True,
            "active":    mem.get_active_signals(),
            "resolved":  mem.get_resolved_signals(limit=None),
            "conflicts": mem.get_conflicts(limit=30),
            "summary":   mem.get_signal_summary(),
            "context":   data.get("context", {}),
        })
    except Exception as e:
        import traceback
        return jsonify({"ok": False, "error": str(e),
                        "trace": traceback.format_exc()}), 500


@app.route('/api/signals/conflicts', methods=['GET'])
def api_signals_conflicts():
    """
    GET /api/signals/conflicts
    Returns full conflict prevention diagnostics, blocked signals, and active clashes.
    """
    try:
        from SignalMemory import SignalMemory
        mem = SignalMemory()
        return jsonify({
            'ok': True,
            'conflicts': mem.get_conflicts(limit=50),
            'clashes': mem.detect_clashes(),
            'active_signals': mem.get_active_signals(),
            'recommendation': mem.get_synthesized_recommendation(),
            'summary': mem.get_signal_summary()
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/signals/resolve', methods=['POST'])
def api_signals_resolve():
    """
    POST /api/signals/resolve
    Resolves/closes an active strategy signal in SignalMemory.
    """
    try:
        body = request.get_json(force=True) or {}
        sig_id = body.get('id') or body.get('signal_id')
        reason = body.get('reason', 'Manual Resolution from Dashboard')
        if not sig_id:
            return jsonify({'ok': False, 'error': 'Missing signal ID'}), 400

        from SignalMemory import SignalMemory
        mem = SignalMemory()
        mem.resolve_signal(sig_id, {'status': 'USER_RESOLVED', 'reason': reason})
        return jsonify({'ok': True, 'signal_id': sig_id})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/positions/summary', methods=['GET'])
def api_positions_summary():
    """
    GET /api/positions/summary
    Unified real-time positions & signals endpoint.
    Aggregates:
    - Active paper/platform positions from PortfolioManager
    - Live situational guidance from LiveTradeTracker
    - Active strategy signals from SignalMemory
    - Conflict audit status
    - Live Fyers broker positions (if authenticated)
    """
    try:
        user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
        from SignalMemory import SignalMemory
        mem = SignalMemory()

        spot = float(hub.latest_data.get('spot', 0.0) or 0.0)
        chain_raw = hub.latest_data.get('chain', {})
        options = chain_raw.get('optionsChain', []) if isinstance(chain_raw, dict) else []
        live_chain = build_live_chain_map(chain_raw)

        # 1. Auto-check outcomes in SignalMemory with live spot & chain
        mem.check_signal_outcomes(spot, live_chain=live_chain)

        # 2. PortfolioManager status & guidance
        T_now = hub_cache.get_T()
        atm_iv = 15.0
        if options:
            import pandas as pd
            df_c = pd.DataFrame(options)
            if not df_c.empty and 'iv' in df_c.columns and 'strike_price' in df_c.columns:
                df_c['dist'] = abs(df_c['strike_price'].astype(float) - spot)
                atm_val = df_c.loc[df_c['dist'].idxmin(), 'iv']
                if hasattr(atm_val, 'iloc'): atm_val = atm_val.iloc[0]
                atm_iv = float(str(atm_val)) if atm_val is not None else 15.0

        portfolio_data = user_mgr.get_status(live_chain, spot, T_now, atm_iv / 100.0) if user_mgr else {"active": [], "history": []}

        # 3. Guidance for active portfolio positions
        tracker_guidance = []
        if user_mgr and live_tracker:
            _, _, gate_res, dsp_res = _get_live_tracker_context()
            for pos in portfolio_data.get("active", []):
                analysis = live_tracker.evaluate_position(
                    position=pos,
                    spot=spot,
                    gate_result=gate_res,
                    dsp_signals=dsp_res,
                    live_chain=live_chain
                )
                tracker_guidance.append(analysis)

        # 4. Fyers Broker Live Net Positions (if authenticated)
        fyers_positions = []
        fyers_connected = False
        if hub.fyers:
            try:
                fyers_resp = hub.fyers.positions()
                if isinstance(fyers_resp, dict) and fyers_resp.get("netPositions"):
                    fyers_positions = fyers_resp.get("netPositions", [])
                    fyers_connected = True
                elif isinstance(fyers_resp, dict) and fyers_resp.get("code") == 200:
                    fyers_connected = True
            except Exception:
                pass

        # 5. Signal memory active signals & conflicts
        active_signals = mem.get_active_signals()
        conflicts = mem.get_conflicts(limit=20)
        signal_summary = mem.get_signal_summary()

        # Calculate totals
        active_pos_list = portfolio_data.get("active", [])
        total_pnl = sum(float(p.get("live_pnl", 0.0) or 0.0) for p in active_pos_list)
        total_margin = sum(float(p.get("estimated_margin", 0.0) or 0.0) for p in active_pos_list)

        summary_dict = {
            'net_unrealized_pnl': round(total_pnl, 2),
            'open_positions_count': len(active_pos_list),
            'total_margin_deployed': round(total_margin, 2),
            'active_signals_count': len(active_signals),
            'conflicts_count': len(conflicts),
            'resolved_signals_count': len(mem.get_resolved_signals(limit=None))
        }

        # Convert guidance list to dict keyed by pos_id for instant O(1) lookup
        guidance_map = {}
        for g in tracker_guidance:
            if isinstance(g, dict) and g.get('position_id'):
                guidance_map[g['position_id']] = g

        # 6. Independent Market Regime & Option Seller/Buyer Model
        seller_model = _get_seller_regime_model()

        return jsonify({
            'ok': True,
            'spot': spot,
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'summary': summary_dict,
            'active_positions': active_pos_list,
            'portfolio': portfolio_data,
            'guidance': guidance_map,
            'guidance_list': tracker_guidance,
            'active_signals': active_signals,
            'resolved_signals': mem.get_resolved_signals(limit=None),
            'conflicts': conflicts,
            'signal_summary': signal_summary,
            'fyers_positions': fyers_positions,
            'fyers_connected': fyers_connected,
            'total_open_pnl': round(total_pnl, 2),
            'active_count': len(active_pos_list),
            'regime_model': seller_model
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/positions/deploy-signal', methods=['POST'])
def api_positions_deploy_signal():
    """
    POST /api/positions/deploy-signal
    Deploys a recommended Strategy Signal directly into PortfolioManager
    as a tracked live paper position.
    """
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr:
        return jsonify({'ok': False, 'error': 'PortfolioManager not loaded'}), 500
    try:
        body = request.get_json(force=True) or {}
        sig_id = body.get('signal_id')

        from SignalMemory import SignalMemory
        mem = SignalMemory()

        target_sig = None
        for s in mem.get_active_signals():
            if s.get('id') == sig_id:
                target_sig = s
                break

        if not target_sig:
            target_sig = body.get('signal')

        if not target_sig:
            return jsonify({'ok': False, 'error': 'Signal not found'}), 404

        s_data = target_sig.get('signal', target_sig)
        name = s_data.get('strategy_name', s_data.get('action', 'Strategy Signal'))
        source = s_data.get('strategy_id', 'SIGNAL_ENGINE')
        strike = float(s_data.get('strike', 0.0))
        opt_type = str(s_data.get('option_type', 'CE')).upper()
        entry_p = float(s_data.get('entry_price', s_data.get('entry', 0.0)))
        sl_p = float(s_data.get('sl_premium', entry_p * 0.70))
        t1_p = float(s_data.get('t1_premium', entry_p * 1.50))
        t2_p = float(s_data.get('t2_premium', entry_p * 2.30))
        spot = float(hub.latest_data.get('spot', 0.0) or 0.0)
        lots = int(body.get('lots', 1))

        tt = str(s_data.get('trade_type', 'OPTION_BUY')).upper()
        if tt in ('OPTION_SELL', 'SPREAD') and (opt_type == 'STRANGLE' or 'SELL' in str(s_data.get('action', '')).upper()):
            meta = s_data.get('metadata', {})
            safe = meta.get('strikes', {}).get('safe', {}) if isinstance(meta, dict) else {}
            ce_k = float(safe.get('ce_strike', strike))
            pe_k = float(safe.get('pe_strike', strike - 400))
            ce_p = float(safe.get('ce_ltp', entry_p / 2.0))
            pe_p = float(safe.get('pe_ltp', entry_p / 2.0))
            legs = [
                {'strike': ce_k, 'opt_type': 'CE', 'type': 'CE', 'action': 'SELL', 'price': ce_p, 'entry_price': ce_p, 'lots': lots},
                {'strike': pe_k, 'opt_type': 'PE', 'type': 'PE', 'action': 'SELL', 'price': pe_p, 'entry_price': pe_p, 'lots': lots}
            ]
        else:
            legs = [{
                'strike': strike,
                'opt_type': opt_type,
                'type': opt_type,
                'action': 'BUY',
                'price': entry_p,
                'entry_price': entry_p,
                'lots': lots
            }]

        pos = user_mgr.deploy(
            strategy_name=name,
            legs=legs,
            spot=spot,
            source=source,
            sl_premium=sl_p,
            target_premiums=[t1_p, t2_p],
            trigger_context=s_data
        )
        return jsonify({'ok': True, 'position': pos})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/option-seller/radar', methods=['GET'])
@app.route('/api/regime/model', methods=['GET'])
def api_option_seller_radar():
    """
    GET /api/option-seller/radar
    Returns independent market regime classification (Option Selling vs Option Buying)
    and Safe vs Optimal strike selection.
    """
    try:
        model_res = _get_seller_regime_model()
        return jsonify(model_res)
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/option-seller/deploy', methods=['POST'])
def api_option_seller_deploy():
    """
    POST /api/option-seller/deploy
    Deploys a Safe or Optimal Strangle / Iron Condor directly into PortfolioManager
    as an independent tracked position without clashing with directional buyer signals.
    Payload: { 'style': 'safe' | 'optimal', 'strategy_type': 'STRANGLE' | 'CONDOR', 'lots': 1 }
    """
    try:
        user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
        if not user_mgr:
            return jsonify({'ok': False, 'error': 'PortfolioManager not initialized'}), 500

        raw_body = request.get_json(silent=True)
        body: dict = raw_body if isinstance(raw_body, dict) else {}
        style = str(body.get('style', 'safe')).lower()  # 'safe' or 'optimal'
        strat_type = str(body.get('strategy_type', 'STRANGLE')).upper()
        lots = int(body.get('lots', 1))

        seller_model = _get_seller_regime_model()
        if not isinstance(seller_model, dict) or not seller_model.get('ok'):
            return jsonify({'ok': False, 'error': 'Market regime model unavailable'}), 400

        strikes_data = seller_model.get('strikes')
        if not isinstance(strikes_data, dict):
            return jsonify({'ok': False, 'error': 'Invalid strikes payload in regime model'}), 400

        target_plan = strikes_data.get(style)
        if not isinstance(target_plan, dict) or not target_plan:
            return jsonify({'ok': False, 'error': f'Strike plan for style {style} not found'}), 400

        spot = float(seller_model.get('spot', 0.0) or 0.0)
        ce_k = float(target_plan.get('ce_strike', 0) or 0)
        pe_k = float(target_plan.get('pe_strike', 0) or 0)
        ce_p = float(target_plan.get('ce_ltp', 0) or 0)
        pe_p = float(target_plan.get('pe_ltp', 0) or 0)
        total_credit = float(target_plan.get('total_credit', ce_p + pe_p) or 0)

        legs = [
            {
                'strike': ce_k,
                'opt_type': 'CE',
                'type': 'CE',
                'action': 'SELL',
                'price': ce_p,
                'entry_price': ce_p,
                'lots': lots
            },
            {
                'strike': pe_k,
                'opt_type': 'PE',
                'type': 'PE',
                'action': 'SELL',
                'price': pe_p,
                'entry_price': pe_p,
                'lots': lots
            }
        ]

        # If Iron Condor requested, add long protection wings
        if strat_type == 'CONDOR' and 'wings' in target_plan:
            wings = target_plan['wings']
            ce_wing_k = float(wings.get('ce_long_wing', ce_k + 100))
            pe_wing_k = float(wings.get('pe_long_wing', pe_k - 100))
            legs.append({
                'strike': ce_wing_k,
                'opt_type': 'CE',
                'type': 'CE',
                'action': 'BUY',
                'price': 2.0,
                'entry_price': 2.0,
                'lots': lots
            })
            legs.append({
                'strike': pe_wing_k,
                'opt_type': 'PE',
                'type': 'PE',
                'action': 'BUY',
                'price': 2.0,
                'entry_price': 2.0,
                'lots': lots
            })

        strat_name = f"{style.upper()} SHORT {strat_type}"
        source_tag = f"SELLER_{style.upper()}"
        sl_premium = round(total_credit * float(target_plan.get('sl_mult', 1.8)), 1)
        target_decay_pct = float(target_plan.get('target_decay_pct', 70))
        target_premium = round(total_credit * (1.0 - (target_decay_pct / 100.0)), 1)

        pos = user_mgr.deploy(
            strategy_name=strat_name,
            legs=legs,
            spot=spot,
            source=source_tag,
            sl_premium=sl_premium,
            target_premiums=[target_premium],
            trigger_context={
                'regime': seller_model.get('regime', {}),
                'style': style,
                'target_pop': target_plan.get('target_pop')
            }
        )
        return jsonify({'ok': True, 'position': pos, 'style': style})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/regime', methods=['GET'])
def api_regime():
    """
    GET /api/regime
    Returns a snapshot of the current volatility regime, VRP, RV estimates,
    ATM IV, and cached Heston parameters.

    Response shape:
      { ok, regime, atm_iv, vrp, rv_5d, rv_20d, dte_days, heston:{...}, last_update }
    """
    try:
        import pandas as pd

        spot  = hub.latest_data.get("spot", 0.0)
        chain = hub.latest_data.get("chain", {})
        T     = hub_cache.get_T()
        dte_days = max(1, round(T * 365))

        # ── ATM IV from live chain ─────────────────────────────────────
        atm_iv = 0.0
        if chain.get("optionsChain") and spot > 0:
            df_c = pd.DataFrame(chain["optionsChain"])
            if not df_c.empty and "iv" in df_c.columns and "strike_price" in df_c.columns:
                df_c["dist"] = abs(df_c["strike_price"].astype(float) - spot)
                row = df_c.loc[df_c["dist"].idxmin()]
                iv_val = row.get("iv", 0)
                if isinstance(iv_val, pd.Series):
                    iv_val = iv_val.iloc[0]
                atm_iv = float(iv_val or 0)

        # ── RV estimates from SignalMemory context ─────────────────────
        rv_5d = rv_20d = vrp = 0.0
        regime_label = "UNKNOWN"
        try:
            from SignalMemory import SignalMemory
            ctx = SignalMemory()._data.get("context", {})
            rv_5d  = float(ctx.get("rv_5d")  or 0)
            rv_20d = float(ctx.get("rv_20d") or 0)
            vrp    = float(ctx.get("vrp")    or 0)
            regime_label = ctx.get("regime") or "UNKNOWN"
        except Exception:
            pass

        # ── Derive regime if still unknown ────────────────────────────
        if regime_label == "UNKNOWN" and atm_iv > 0:
            if vrp < -2:
                regime_label = "UNDERPRICED"
            elif vrp > 3:
                regime_label = "OVERPRICED"
            else:
                regime_label = "COMPRESSION"

        heston = hub_cache.get_heston_params() or {}

        return jsonify({
            "ok":          True,
            "regime":      regime_label,
            "atm_iv":      round(atm_iv, 2),
            "vrp":         round(vrp, 2),
            "rv_5d":       round(rv_5d, 2),
            "rv_20d":      round(rv_20d, 2),
            "dte_days":    dte_days,
            "spot":        spot,
            "heston":      heston,
            "last_update": hub.latest_data.get("last_update"),
        })

    except Exception as e:
        import traceback
        return jsonify({"ok": False, "error": str(e),
                        "trace": traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Backtesting & GEX Move Forecasting Endpoints
# ─────────────────────────────────────────────────────────────────────────────
_backtest_cache = {}

@app.route('/api/backtest/run', methods=['POST'])
def api_backtest_run():
    """
    POST /api/backtest/run
    Payload: { strategy: 'RADAR_ATM'|'RADAR_OTM'|'SHORT_STRADDLE', days: 365, sl: 0.40, target: 0.80, confluence: 50, lots: 1 }
    """
    try:
        from HistoricalDataManager import HistoricalDataManager
        from StrategyBacktestEngine import StrategyBacktestEngine, OptionBuyerRadarStrategy, ShortStraddleStrategy

        body = request.get_json(force=True) or {}
        strat_name = body.get('strategy', 'RADAR_ATM').upper()
        mode = str(body.get('mode', 'daily')).lower()
        days = int(body.get('days', 365))
        start_date = str(body.get('start_date', '')).strip()
        end_date = str(body.get('end_date', '')).strip()
        target_mode = str(body.get('target_mode', 'BOTH')).upper()
        book_pct_t1 = float(body.get('book_pct_t1', 0.50))
        lock_profit_pct = float(body.get('lock_profit_pct', 0.15))

        # Direct custom numeric inputs
        raw_sl = body.get('sl')
        raw_t1 = body.get('target')
        raw_t2 = body.get('target_2')

        # Capital & Dynamic Position Sizing
        raw_capital = body.get('capital')
        capital = float(raw_capital) if (raw_capital is not None and float(raw_capital) > 0) else 100_000.0
        raw_sizing = body.get('sizing_mode')
        sizing_mode = str(raw_sizing).upper() if raw_sizing else ('MAX_CAPITAL' if raw_capital is not None else 'FIXED_LOTS')

        sl = float(raw_sl) if raw_sl is not None else 0.40
        target = float(raw_t1) if raw_t1 is not None else 0.80
        target_2 = float(raw_t2) if (raw_t2 is not None and str(raw_t2).lower() != 'none') else (1.40 if ('ROCKET' in strat_name or 'CONVEXITY' in strat_name) else (target * 1.5))
        trailing_sl = str(body.get('trailing_sl', 'BREAKEVEN' if ('ROCKET' in strat_name or 'CONVEXITY' in strat_name) else 'FIXED')).upper()
        confluence = float(body.get('confluence', 50.0))
        lots = int(body.get('lots', 1))
        gatekeeper = bool(body.get('gatekeeper', True))
        trend_filter = bool(body.get('trend_filter', False))
        user_id = _get_request_user_id()

        def _make_job_id():
            import uuid
            return f"{user_id}_{strat_name}_{days}_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        hdm = HistoricalDataManager()
        engine = StrategyBacktestEngine(hdm)

        from UnifiedBacktestEngine import UnifiedBacktestEngine
        unified_engine = UnifiedBacktestEngine()
        avail_unified = unified_engine.get_available_dates()

        if avail_unified:
            res = unified_engine.run(
                strategy_name=strat_name,
                mode=mode,
                start_date=start_date,
                end_date=end_date,
                days=days,
                sl_pct=sl,
                t1_pct=target,
                t2_pct=target_2,
                custom_sl_pct=float(raw_sl) if raw_sl is not None else None,
                custom_t1_pct=float(raw_t1) if raw_t1 is not None else None,
                custom_t2_pct=float(raw_t2) if (raw_t2 is not None and str(raw_t2).lower() != 'none') else None,
                lots=lots,
                initial_capital=capital,
                sizing_mode=sizing_mode,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                min_confluence=confluence,
                align_macro_trend=trend_filter,
                use_gatekeeper=gatekeeper
            )
            if res.get('ok'):
                job_id = _make_job_id()
                _backtest_cache[job_id] = res
                res['job_id'] = job_id
            return jsonify(res)

        is_intraday = (mode == 'intraday') or strat_name.startswith('INTRADAY_') or (strat_name == 'CONVEXITY_MAXIMIZER' and mode == 'intraday') or (strat_name == 'INTRADAY_CONVEXITY_MAXIMIZER')

        if is_intraday or strat_name in ('INTRADAY_MOMENTUM_DSP', 'MOMENTUM_DSP', 'INTRADAY_CONVEXITY_ROCKET', 'INTRADAY_CONVEXITY_MAXIMIZER'):
            from IntradayBacktestEngine import IntradayBacktestEngine
            intra_engine = IntradayBacktestEngine()
            strike_mode = "CONVEXITY_MAXIMIZER" if (strat_name in ('CONVEXITY_MAXIMIZER', 'INTRADAY_CONVEXITY_MAXIMIZER', 'INTRADAY_CONVEXITY_ROCKET', 'ROCKET_OTM') or 'OTM' in strat_name) else "ATM"
            
            res = intra_engine.run(
                start_date=start_date,
                end_date=end_date,
                sl_pct=sl,
                t1_pct=target,
                t2_pct=target_2,
                custom_sl_pct=float(raw_sl) if raw_sl is not None else None,
                custom_t1_pct=float(raw_t1) if raw_t1 is not None else None,
                custom_t2_pct=float(raw_t2) if (raw_t2 is not None and str(raw_t2).lower() != 'none') else None,
                lots=lots,
                strike_mode=strike_mode,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                strategy_name=strat_name,
                initial_capital=capital,
                sizing_mode=sizing_mode
            )
            if res.get('ok'):
                job_id = _make_job_id()
                _backtest_cache[job_id] = res
                res['job_id'] = job_id
            return jsonify(res)
        elif strat_name == 'ROCKET_OTM':
            from StrategyBacktestEngine import OTMConvexityRocketStrategy
            strat = OTMConvexityRocketStrategy(
                stop_loss_pct=sl,
                target_pct=target,
                target_2_pct=target_2,
                min_confluence=confluence,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                use_gatekeeper=gatekeeper,
                align_macro_trend=trend_filter or True
            )
        elif strat_name == 'CONVEXITY_MAXIMIZER':
            from StrategyBacktestEngine import ConvexityProfitMaximizerStrategy
            strat = ConvexityProfitMaximizerStrategy(
                stop_loss_pct=sl,
                target_pct=target,
                target_2_pct=target_2,
                min_confluence=confluence,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                use_gatekeeper=gatekeeper,
                align_macro_trend=trend_filter or True
            )
        elif strat_name == 'RADAR_TREND':
            strat = OptionBuyerRadarStrategy(
                mode='ATM',
                stop_loss_pct=sl,
                target_pct=target,
                target_2_pct=target_2,
                min_confluence=confluence,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                use_gatekeeper=gatekeeper,
                align_macro_trend=True
            )
        elif strat_name == 'RADAR_ATM':
            strat = OptionBuyerRadarStrategy(
                mode='ATM',
                stop_loss_pct=sl,
                target_pct=target,
                target_2_pct=target_2,
                min_confluence=confluence,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                use_gatekeeper=gatekeeper,
                align_macro_trend=trend_filter
            )
        elif strat_name == 'RADAR_OTM':
            strat = OptionBuyerRadarStrategy(
                mode='OTM',
                stop_loss_pct=sl,
                target_pct=target,
                target_2_pct=target_2,
                min_confluence=confluence,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                use_gatekeeper=gatekeeper,
                align_macro_trend=trend_filter
            )
        elif strat_name in ('SHORT_STRADDLE', 'SHORT_STRANGLE', 'IRON_CONDOR', 'BULL_PUT_SPREAD', 'BEAR_CALL_SPREAD') or any(k in strat_name for k in ('STRADDLE', 'STRANGLE', 'CONDOR', 'SPREAD')):
            from StrategyBacktestEngine import MultiLegSellerStrategy
            strat = MultiLegSellerStrategy(strategy_name=strat_name, stop_loss_mult=1.5)
        else:
            strat = OptionBuyerRadarStrategy(
                mode='ATM',
                stop_loss_pct=sl,
                target_pct=target,
                target_2_pct=target_2,
                min_confluence=confluence,
                trailing_sl_mode=trailing_sl,
                target_mode=target_mode,
                book_pct_t1=book_pct_t1,
                lock_profit_pct=lock_profit_pct,
                use_gatekeeper=gatekeeper,
                align_macro_trend=trend_filter
            )

        res = engine.run(strat, days=days, start_date=start_date, end_date=end_date, lots=lots, initial_capital=capital, sizing_mode=sizing_mode)
        if res.get('ok'):
            job_id = _make_job_id()
            _backtest_cache[job_id] = res
            res['job_id'] = job_id
        return jsonify(res)
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/backtest/strategy-factors', methods=['GET'])
def api_backtest_strategy_factors():
    """
    GET /api/backtest/strategy-factors
    Returns the comprehensive confluence model, factors catalog, indicators, weights,
    and gatekeeper conditions for every strategy in the F-Intel terminal.
    """
    catalog = {
        'ok': True,
        'title': "F-Intel Quantitative Strategy Confluence & Factors Guide",
        'description': "Complete mathematical and quantitative factor specification for all active trading strategies.",
        'strategies': [
            {
                'id': 'AFTERNOON_GAMMA_COIL',
                'name': '⚡ Afternoon Gamma Coil Breakout',
                'category': 'Expiry-Afternoon Volatility Compression (Convexity Moonshot)',
                'timeframe': 'Intraday Afternoon (13:15 – 14:25 IST)',
                'strike_selection': 'OTM Convexity Sweet Spot (₹18 – ₹45 premium, ~0.25–0.35 Delta)',
                'default_t1_pct': 50.0,
                'default_t2_pct': 140.0,
                'default_sl_pct': 25.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '🕐 Afternoon trade — waits for NIFTY to go quiet & compress in a narrow range after 1 PM, then jumps on a sudden breakout. We buy OTM options (cheap lottery tickets) when the market looks like it is winding up like a coil before a big move. Works best on expiry days and volatile afternoons.',
                'description': 'Captures explosive afternoon short-covering rallies and dealer gamma cascades (like the 13:55 PM move). Identifies 20-minute volatility coils (BBW <= 0.10%, ATR compression) following defended support, triggering on 9-EMA reclaim and DSP slope acceleration into the VWAP vacuum.',
                'confluence_factors': [
                    {'factor': '20-Min Volatility Compression', 'weight': '30%', 'condition': 'Bollinger Band Width <= 0.10% and 20-min range <= 30 points', 'metric': 'Bollinger Band Width & 1-min ATR'},
                    {'factor': 'Structural Support Defense', 'weight': '25%', 'condition': 'Higher Low formed above Day Low or round psychological support', 'metric': 'Session Low vs Recent Swing Low'},
                    {'factor': 'DSP Momentum Ignition', 'weight': '20%', 'condition': 'Ehlers SuperSmoother slope >= +0.25 and 9-EMA reclaim', 'metric': 'MasterSignalEngine Digital Signal Processing'},
                    {'factor': 'VWAP Magnetic Vacuum', 'weight': '15%', 'condition': 'Spot sitting >= 15 pts below Session VWAP prior to breakout', 'metric': 'Volume Weighted Average Price'},
                    {'factor': 'Convexity Strike Optimization', 'weight': '10%', 'condition': 'OTM contract in ₹18–₹45 sweet spot for 2x–3x asymmetry', 'metric': 'Option Gamma-to-Premium Ratio'}
                ],
                'exit_rules': {
                    'target_1': 'Book 50% lots at +50% ROI.',
                    'trailing_sl': 'Upon T1, stop loss moves instantly to Breakeven (+2% buffer).',
                    'target_2': 'Remaining 50% runner held for +140% moonshot.',
                    'stop_loss': 'Fixed -25% stop loss before T1.'
                }
            },
            {
                'id': 'OI_VELOCITY_SURGE',
                'name': '🌊 OI Velocity Surge Squeeze',
                'category': 'Institutional Order Flow & Delta Hedging Cascade',
                'timeframe': 'Intraday Market Hours (09:30 – 14:45 IST)',
                'strike_selection': 'High-Responsiveness OTM/ATM (₹20 – ₹55 premium, ~0.35–0.45 Delta)',
                'default_t1_pct': 45.0,
                'default_t2_pct': 120.0,
                'default_sl_pct': 25.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '🌊 Watches for a sudden flood of fresh Open Interest — when big institutions start piling into one side (calls or puts) unusually fast, we follow them. Think of it like surfing: we wait for a big wave of institutional buying to form, then ride it with OTM options.',
                'description': 'Monitors institutional order flow velocity (dOI/dt and flow rate-of-change). When a massive surge (> 1.8x baseline velocity) occurs alongside structural 9-EMA alignment and DSP momentum, enters in the surge direction to ride the dealer delta re-hedging wave.',
                'confluence_factors': [
                    {'factor': 'Multi-Timeframe Velocity Acceleration', 'weight': '35%', 'condition': 'Flow velocity >= 1.8x rolling 20-bar baseline velocity', 'metric': 'OiVelocityEngine Surge Ratio'},
                    {'factor': 'Structural Flow Alignment', 'weight': '25%', 'condition': 'Spot > 9-EMA (Calls) or Spot < 9-EMA (Puts)', 'metric': '9-period Exponential Moving Average'},
                    {'factor': 'DSP Cycle Momentum Trigger', 'weight': '20%', 'condition': 'ss_slope >= +0.20 (Calls) / ss_slope <= -0.20 (Puts)', 'metric': 'MasterSignalEngine Digital Signal Processing'},
                    {'factor': 'Dealer Inventory Squeeze Pressure', 'weight': '10%', 'condition': 'Surge occurs near Call/Put Wall or GEX inflection point', 'metric': 'Institutional GEX Profile'},
                    {'factor': 'Execution Liquidity Gate', 'weight': '10%', 'condition': 'Option Bid-Ask spread < 1.5%, minimum volume threshold', 'metric': 'Microstructure Gatekeeper'}
                ],
                'exit_rules': {
                    'target_1': 'Book 50% lots at +45% ROI.',
                    'trailing_sl': 'Upon T1, stop loss moves instantly to Breakeven.',
                    'target_2': 'Remaining runner held for +120% target.',
                    'stop_loss': 'Fixed -25% stop loss before T1.'
                }
            },
            {
                'id': 'CONVEXITY_MAXIMIZER',
                'name': '💎 Convexity Profit Maximizer',
                'category': 'Asymmetric Options Buyer (High Gamma)',
                'timeframe': 'Intraday (1-min ticks) or Swing (1–2 Days)',
                'strike_selection': 'OTM Sweet Spot (₹18 – ₹45 premium, ~0.20 Delta, Peak Volga/Vanna)',
                'default_t1_pct': 50.0,
                'default_t2_pct': 140.0,
                'default_sl_pct': 30.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '💎 Our flagship trade. We buy cheap OTM options (₹18–₹45) when market makers are caught offside and forced to buy/sell rapidly — creating explosive moves. We book half at +50% profit to be risk-free, then let the rest run for a big jackpot (+140%). Risk is fully capped.',
                'description': 'Engineered to harvest explosive convex gamma expansions during dealer short-gamma states while eliminating downside tail risk by scaling out at T1 and moving stop loss directly to breakeven.',
                'confluence_factors': [
                    {'factor': 'Dealer GEX Regime', 'weight': '30%', 'condition': 'Dealer Short Gamma (Net GEX < 0) or Volatility Expansion Regime', 'metric': 'Total Net Gamma Exposure'},
                    {'factor': 'Directional Breakout / Wall Bounce', 'weight': '25%', 'condition': 'Spot breaks Day High / breaks down Day Low, OR tests Put/Call Wall with explosive rebound', 'metric': 'Spot vs High/Low & Key Levels'},
                    {'factor': 'DSP Cycle Momentum Slope', 'weight': '20%', 'condition': 'ss_slope >= +0.25 (Calls) / ss_slope <= -0.25 (Puts) on 40-bar SuperSmoother', 'metric': 'MasterSignalEngine Digital Signal Processing'},
                    {'factor': 'Intraday EMA9 & VWAP Confluence', 'weight': '15%', 'condition': 'Spot > 9-EMA and Spot > VWAP (Calls); Spot < 9-EMA and Spot < VWAP (Puts)', 'metric': 'Exponential Moving Average & Volume Weighted Price'},
                    {'factor': 'Microstructure Liquidity Gate', 'weight': '10%', 'condition': 'Option Bid-Ask spread < 1.5%, minimum 100 contracts volume, zero delta trap', 'metric': 'Execution Gatekeeper'}
                ],
                'exit_rules': {
                    'target_1': 'Book custom % (default 50% / booking half) at +50% ROI.',
                    'trailing_sl': 'Upon T1, stop loss moves instantly to Breakeven (0% risk) or locks +15% profit.',
                    'target_2': 'Remaining runner held for +140% to +200% moonshot.',
                    'stop_loss': 'Fixed -30% stop before T1.'
                }
            },
            {
                'id': 'ROCKET_OTM',
                'name': '🚀 OTM Convexity Rocket',
                'category': 'Momentum Volatility Explosion',
                'timeframe': 'Daily Macro Bhavcopy & Multi-Day Swing',
                'strike_selection': '1–2 Strikes OTM (₹15 – ₹48 premium)',
                'default_t1_pct': 50.0,
                'default_t2_pct': 130.0,
                'default_sl_pct': 30.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '🚀 Hunts for very cheap OTM options (₹15–₹48) when the overall market is trending clearly in one direction. We only enter when multiple signals agree: trend is up/down, market makers are under pressure, and momentum is strong. Think of it as a rocket that only launches with full clearance.',
                'description': 'Scans for cheap, highly convex OTM contracts when dealer gamma imbalances create rapid price cascades.',
                'confluence_factors': [
                    {'factor': 'GEX Rebalance Confluence Score', 'weight': '35%', 'condition': 'Confluence Score >= 50.0 with status IGNITED, ARMED, or COILING', 'metric': 'GexRebalanceEngine composite score'},
                    {'factor': 'Macro 20-EMA Trend Filter', 'weight': '25%', 'condition': 'Spot >= 0.998 * 20-EMA (BULLISH_CE); Spot <= 1.002 * 20-EMA (BEARISH_PE)', 'metric': '20-Day Exponential Moving Average'},
                    {'factor': 'Dealer Wall Proximity', 'weight': '20%', 'condition': 'Price breaking away from Call/Put walls or zero-gamma inflection line', 'metric': 'Strike-level GEX profiles'},
                    {'factor': 'Execution Gatekeeper', 'weight': '20%', 'condition': 'Gatekeeper validates no adverse pin risk or delta trap', 'metric': 'ShiftEvaluator & GEXEngine'}
                ],
                'exit_rules': {
                    'target_1': 'Book 50% at +50% ROI.',
                    'trailing_sl': 'Trail stop to Breakeven entry price upon T1.',
                    'target_2': 'Hold runner to +130% full target.',
                    'stop_loss': 'Initial -30% risk buffer.'
                }
            },
            {
                'id': 'INTRADAY_CONVEXITY_ROCKET',
                'name': '⚡ Intraday Convexity Rocket (0DTE/Tick Breakout)',
                'category': 'Intraday 1-Min Tick Scalper & Runner',
                'timeframe': 'Intraday (09:25 to 15:20 IST)',
                'strike_selection': 'Lowest friction OTM strike priced ₹18 – ₹38',
                'default_t1_pct': 50.0,
                'default_t2_pct': 140.0,
                'default_sl_pct': 30.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '⚡ Pure intraday scalp — waits for NIFTY to break above the day\'s high or below the day\'s low with strong momentum. The idea: when the market breaks a key level with conviction, it often runs another 50–100 points. We buy OTM options right at that breakout moment.',
                'description': 'Replays granular 1-minute orderflow ticks, executing entries precisely when day extremes break with high DSP slope velocity.',
                'confluence_factors': [
                    {'factor': 'Day High / Low Extreme Penetration', 'weight': '30%', 'condition': 'Spot <= DayLow + 3 pts (Puts) or Spot >= DayHigh - 2 pts (Calls)', 'metric': 'Session High/Low High-Water Mark'},
                    {'factor': 'DSP Cycle Slope Velocity', 'weight': '30%', 'condition': 'ss_slope >= +0.25 (Calls) or ss_slope <= -0.25 (Puts)', 'metric': 'MasterSignalEngine DSP SuperSmoother'},
                    {'factor': 'Fast Trend Alignment', 'weight': '20%', 'condition': 'Spot > 9-EMA and Spot > VWAP (Calls); Spot < 9-EMA and Spot < VWAP (Puts)', 'metric': '9-EMA & VWAP intraday indicators'},
                    {'factor': 'Cooldown Gatekeeper', 'weight': '20%', 'condition': '15-minute directional cooldown prevents whipsaw re-entry', 'metric': 'Execution Cooldown Timer'}
                ],
                'exit_rules': {
                    'target_1': 'Book custom % (default 50%) at +50% ROI.',
                    'trailing_sl': 'Breakeven or lock +15% profit trailing.',
                    'target_2': 'Hold runner for +140% target.',
                    'stop_loss': '-30% or intraday square-off at 15:20.'
                }
            },
            {
                'id': 'RADAR_TREND',
                'name': '🎯 All-Weather Trend-Aligned Radar',
                'category': 'Macro Trend & Gamma Confluence',
                'timeframe': 'Multi-Day Swing (1–3 Days)',
                'strike_selection': 'Primary ATM Delta (~0.45 – 0.50)',
                'default_t1_pct': 80.0,
                'default_t2_pct': 120.0,
                'default_sl_pct': 40.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '🎯 Swing trade (hold 1–3 days). Only trades WITH the major trend — if NIFTY is above its 20-day average, we only buy call options. If below, only puts. We also check that institutional positioning supports the direction. No fighting the trend, ever.',
                'description': 'Combines institutional 20-day macro trend direction with GEX Rebalance Radar to eliminate counter-trend chops.',
                'confluence_factors': [
                    {'factor': 'Macro 20-EMA Trend Filter', 'weight': '30%', 'condition': 'Spot > 0.998 * 20-EMA for Calls; Spot < 1.002 * 20-EMA for Puts', 'metric': '20-Day Daily EMA'},
                    {'factor': 'GEX Rebalance Confluence', 'weight': '30%', 'condition': 'Composite score >= 50.0 (IGNITED/ARMED)', 'metric': 'GexRebalanceEngine'},
                    {'factor': 'Dealer Delta Imbalance', 'weight': '20%', 'condition': 'Net Dealer Delta skew aligned with directional trade', 'metric': 'Dealer Positioning'},
                    {'factor': 'Microstructure Gatekeeper', 'weight': '20%', 'condition': 'Execution gatekeeper confirms wall safety', 'metric': 'ShiftEvaluator'}
                ],
                'exit_rules': {
                    'target_1': '+80% standard target.',
                    'target_2': '+120% runner extension.',
                    'stop_loss': '-40% risk allowance.'
                }
            },
            {
                'id': 'RADAR_ATM',
                'name': 'Option Buyer Radar (ATM Delta)',
                'category': 'Directional Delta Breakout',
                'timeframe': 'Multi-Day Swing (1–3 Days)',
                'strike_selection': 'Nearest ATM Strike (Delta ~0.50)',
                'default_t1_pct': 80.0,
                'default_t2_pct': 120.0,
                'default_sl_pct': 40.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'T1_ONLY',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '🎯 ATM swing trade (1–3 days). Buys at-the-money options — these move almost rupee for rupee with NIFTY. Entry triggered when institutional flow signals align. Simple: market going up → buy ATM call. Market going down → buy ATM put. Fast, high delta, responds immediately to moves.',
                'description': 'Pure ATM delta momentum system capitalizing on high delta sensitivity and low theta decay drag.',
                'confluence_factors': [
                    {'factor': 'GEX Rebalance Confluence', 'weight': '40%', 'condition': 'Confluence score >= 50.0', 'metric': 'GexRebalanceEngine'},
                    {'factor': 'Volatility State', 'weight': '30%', 'condition': 'Expanding IV and positive delta alignment', 'metric': 'OptionAnalytics Greeks'},
                    {'factor': 'Execution Gatekeeper', 'weight': '30%', 'condition': 'No adverse gamma walls within 50 index points', 'metric': 'Execution Gate'}
                ],
                'exit_rules': {
                    'target_1': '+80% target.',
                    'stop_loss': '-40% stop loss.'
                }
            },
            {
                'id': 'RADAR_OTM',
                'name': 'Option Buyer Radar (OTM Gamma)',
                'category': 'OTM Gamma Acceleration',
                'timeframe': 'Multi-Day Swing (1–2 Days)',
                'strike_selection': '1 Strike OTM (Delta ~0.25 – 0.35)',
                'default_t1_pct': 80.0,
                'default_t2_pct': 120.0,
                'default_sl_pct': 40.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '🚀 OTM swing trade (1–2 days). One strike OTM — cheaper than ATM but explodes faster when NIFTY breaks key levels. We look for the same institutional signals as the ATM radar, but go one step further out for higher reward potential. More aggressive, more upside.',
                'description': 'OTM gamma acceleration system seeking non-linear returns when spot penetrates key institutional levels.',
                'confluence_factors': [
                    {'factor': 'GEX Confluence Score', 'weight': '40%', 'condition': 'Confluence score >= 50.0', 'metric': 'GexRebalanceEngine'},
                    {'factor': 'OTM Rocket Candidate Check', 'weight': '30%', 'condition': 'OTM gamma candidate verified in active chain', 'metric': 'Chain Scanner'},
                    {'factor': 'Execution Gatekeeper', 'weight': '30%', 'condition': 'Breakout momentum confirmed', 'metric': 'ShiftEvaluator'}
                ],
                'exit_rules': {
                    'target_1': '+80% target.',
                    'target_2': '+120% runner.',
                    'stop_loss': '-40% stop loss.'
                }
            },
            {
                'id': 'INTRADAY_MOMENTUM_DSP',
                'name': '⚡ Intraday Momentum & DSP Breakout (ATM)',
                'category': 'Intraday ATM Momentum',
                'timeframe': 'Intraday (1-min ticks)',
                'strike_selection': 'ATM Strike (Nearest 50 multiple)',
                'default_t1_pct': 22.0,
                'default_t2_pct': 55.0,
                'default_sl_pct': 15.0,
                'default_book_pct': 60.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'PROGRESSIVE',
                'simple_summary': '⚡ Fast intraday scalp on ATM options. Uses DSP SuperSmoother and Center of Gravity filters to detect momentum ignition with smart early cuts on invalidation. Tight stops (-15%), quick achievable targets (+22% then +55%), and high-water mark profit protection.',
                'description': 'High-frequency intraday momentum scalper using Digital Signal Processing filters, fast moving averages, and smart momentum invalidation early cuts.',
                'confluence_factors': [
                    {'factor': 'MasterSignalEngine Trigger', 'weight': '35%', 'condition': 'LONG_CALL or LONG_PUT signal', 'metric': 'DSP Signal Engine'},
                    {'factor': 'SuperSmoother Slope', 'weight': '35%', 'condition': 'ss_slope exceeds threshold', 'metric': 'John Ehlers 2-pole SuperSmoother filter'},
                    {'factor': 'Intraday Trend Cross', 'weight': '30%', 'condition': 'Spot cross of 9-EMA and VWAP', 'metric': 'EMA9 / VWAP'}
                ],
                'exit_rules': {
                    'target_1': '+22% quick momentum impulse scalp (60% booked).',
                    'target_2': '+55% runner target extension.',
                    'stop_loss': '-15% hard stop, early smart cut on momentum invalidation, or high-water mark trailing.'
                }
            },
            {
                'id': 'SHORT_STRADDLE',
                'name': 'Short Straddle (Option Seller Mode)',
                'category': 'Delta-Neutral Theta Harvesting',
                'timeframe': 'Weekly (Monday Open to Expiry)',
                'strike_selection': 'Exact ATM Call and Put (Sold simultaneously)',
                'default_t1_pct': 0.0,
                'default_t2_pct': 0.0,
                'default_sl_pct': 50.0,
                'default_book_pct': 100.0,
                'target_mode_default': 'T1_ONLY',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '⚖️ Option SELLING strategy. We sell both a call and a put at the ATM strike on Monday morning and collect premium. We profit if NIFTY stays relatively flat through the week and the options decay to zero. Like collecting rent — we win if nothing dramatic happens.',
                'description': 'Harvests volatility risk premium (IV > Realized Volatility) and pure theta decay across the trading week.',
                'confluence_factors': [
                    {'factor': 'Weekly Monday Entry', 'weight': '50%', 'condition': 'Entry executed at 09:20 on weekly trading start', 'metric': 'Calendar Engine'},
                    {'factor': 'Delta Neutrality', 'weight': '50%', 'condition': 'Simultaneous sale of ATM CE and ATM PE at spot', 'metric': 'Black-Scholes Delta'}
                ],
                'exit_rules': {
                    'stop_loss': 'Combined stop loss at 1.5x initial total credit.',
                    'expiry': 'Settles at intrinsic value upon weekly contract expiration.'
                }
            },
            {
                'id': 'SHORT_STRANGLE',
                'name': 'Short Strangle (OTM Theta Decay)',
                'category': 'Delta-Neutral Multi-Leg Seller',
                'timeframe': 'Weekly (Monday Open to Expiry) or Intraday',
                'strike_selection': '1.5% OTM Call and 1.5% OTM Put (Sold simultaneously)',
                'default_t1_pct': 40.0,
                'default_t2_pct': 0.0,
                'default_sl_pct': 35.0,
                'default_book_pct': 100.0,
                'target_mode_default': 'T1_ONLY',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '⚖️ Option SELLING strategy. Like the straddle, but we sell slightly OTM — further from ATM, giving NIFTY more room to move without hurting us. We win as long as NIFTY stays inside the expected weekly range. Safer range, lower premium collected vs. straddle.',
                'description': 'Harvests out-of-the-money theta decay outside the 1.5% expected weekly move cone, capitalizing on low gamma risk.',
                'confluence_factors': [
                    {'factor': 'Weekly Monday Entry', 'weight': '40%', 'condition': 'Entry at 09:20 Monday or session open', 'metric': 'Calendar Engine'},
                    {'factor': '1.5% Strike Buffer', 'weight': '35%', 'condition': 'OTM strikes positioned beyond expected weekly move cone', 'metric': 'ATM Straddle IV Implied Cone'},
                    {'factor': 'Delta Neutrality', 'weight': '25%', 'condition': 'Balanced ~0.15 Delta Call and Put short positions', 'metric': 'Black-Scholes Delta'}
                ],
                'exit_rules': {
                    'target_1': 'Book profit when combined premium decays by 40%.',
                    'stop_loss': 'Exit if combined premium spikes +35% above entry.'
                }
            },
            {
                'id': 'IRON_CONDOR',
                'name': 'Iron Condor (Defined Risk Seller)',
                'category': 'Defined-Risk Multi-Leg Seller',
                'timeframe': 'Weekly (Monday Open to Expiry) or Intraday',
                'strike_selection': 'Short 1.5% OTM CE/PE + Long 100-pt Wings',
                'default_t1_pct': 45.0,
                'default_t2_pct': 0.0,
                'default_sl_pct': 35.0,
                'default_book_pct': 100.0,
                'target_mode_default': 'T1_ONLY',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '🛡️ Option SELLING with protection. We sell OTM calls AND OTM puts (like a strangle) but also buy further OTM options as insurance. This caps our maximum possible loss at a fixed amount. Best when NIFTY is rangebound. Lower reward than straddle/strangle, but completely defined risk.',
                'description': 'Four-leg market-neutral credit spread capturing rangebound decay while capping maximum tail drawdown with purchased outer wings.',
                'confluence_factors': [
                    {'factor': 'Defined Wing Protection', 'weight': '40%', 'condition': '100-point long wings eliminate catastrophic tail risk', 'metric': 'Defined Wing Risk Profile'},
                    {'factor': 'Rangebound Regime', 'weight': '35%', 'condition': 'High net positive gamma or neutral IV rank environment', 'metric': 'GEX Net Gamma & IV Rank'},
                    {'factor': 'Credit Margin Efficiency', 'weight': '25%', 'condition': 'Net credit >= 25% of wing width for optimal risk-reward', 'metric': 'Credit / Margin Ratio'}
                ],
                'exit_rules': {
                    'target_1': 'Take profit at +45% theta decay on net credit.',
                    'stop_loss': 'Exit on -35% adverse credit expansion or wing breach.'
                }
            },
            {
                'id': 'BULL_PUT_SPREAD',
                'name': 'Bull Put Credit Spread',
                'category': 'Directional Credit Seller',
                'timeframe': 'Weekly or Multi-Day Swing',
                'strike_selection': 'Short 1% OTM Put + Long 100-pt lower Put',
                'default_t1_pct': 50.0,
                'default_t2_pct': 0.0,
                'default_sl_pct': 40.0,
                'default_book_pct': 100.0,
                'target_mode_default': 'T1_ONLY',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '📈 Mildly BULLISH credit spread. We sell a put below the market and buy a further OTM put for protection. If NIFTY stays flat or goes up, both puts expire worthless and we keep the premium. We only need NIFTY NOT to crash. Maximum loss is fixed and known upfront.',
                'description': 'Directional credit spread profiting from bullish drift or consolidation above the short put strike.',
                'confluence_factors': [
                    {'factor': 'Bullish Trend Structure', 'weight': '40%', 'condition': 'Spot > 20-day EMA and rising DSP trend slope', 'metric': '20-EMA & DSP Slope'},
                    {'factor': 'Put Wall Support Buffer', 'weight': '35%', 'condition': 'Short put positioned directly at or below institutional Put Wall', 'metric': 'GEX Put Wall Strike'},
                    {'factor': 'Long Wing Hedge', 'weight': '25%', 'condition': 'Long put leg strictly caps tail drawdown', 'metric': 'Credit Spread Risk Bound'}
                ],
                'exit_rules': {
                    'target_1': 'Book full profit at +50% decay of net spread credit.',
                    'stop_loss': 'Stop loss triggers on -40% expansion in net spread price.'
                }
            },
            {
                'id': 'BEAR_CALL_SPREAD',
                'name': 'Bear Call Credit Spread',
                'category': 'Directional Credit Seller',
                'timeframe': 'Weekly or Multi-Day Swing',
                'strike_selection': 'Short 1% OTM Call + Long 100-pt higher Call',
                'default_t1_pct': 50.0,
                'default_t2_pct': 0.0,
                'default_sl_pct': 40.0,
                'default_book_pct': 100.0,
                'target_mode_default': 'T1_ONLY',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '📉 Mildly BEARISH credit spread. We sell a call above the market and buy a further OTM call for protection. If NIFTY stays flat or goes down, both calls expire worthless and we keep the premium. We only need NIFTY NOT to rally. Maximum loss is fixed and known upfront.',
                'description': 'Directional credit spread capitalizing on bearish resistance or downward momentum below the short call strike.',
                'confluence_factors': [
                    {'factor': 'Bearish Trend Structure', 'weight': '40%', 'condition': 'Spot < 20-day EMA and declining DSP trend slope', 'metric': '20-EMA & DSP Slope'},
                    {'factor': 'Call Wall Resistance Buffer', 'weight': '35%', 'condition': 'Short call positioned directly at or above institutional Call Wall', 'metric': 'GEX Call Wall Strike'},
                    {'factor': 'Long Wing Hedge', 'weight': '25%', 'condition': 'Long call leg strictly caps tail drawdown', 'metric': 'Credit Spread Risk Bound'}
                ],
                'exit_rules': {
                    'target_1': 'Book full profit at +50% decay of net spread credit.',
                    'stop_loss': 'Stop loss triggers on -40% expansion in net spread price.'
                }
            },
            {
                'id': 'INTRADAY_CONVEXITY_MAXIMIZER',
                'name': 'Intraday Convexity Maximizer (Sweet Spot)',
                'category': 'Intraday High-Gamma Asymmetric Buyer',
                'timeframe': 'Intraday 1-Min Ticks (09:25 to 15:20 IST)',
                'strike_selection': 'OTM Convexity Sweet Spot (₹18 – ₹45 premium, ~0.20 Delta)',
                'default_t1_pct': 50.0,
                'default_t2_pct': 140.0,
                'default_sl_pct': 30.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'BREAKEVEN',
                'simple_summary': '⚡ Intraday version of our flagship Convexity Maximizer. Same idea — buy cheap OTM options when a breakout happens — but this runs on 1-minute bars throughout the day (not just afternoon). Books half at +50%, lets the rest run. Risk goes to zero after T1 hit.',
                'description': 'Replays granular 1-minute orderflow, targeting high-gamma explosive breakouts with dynamic position scaling and breakeven trailing.',
                'confluence_factors': [
                    {'factor': 'Extreme Penetration Breakout', 'weight': '30%', 'condition': 'Spot breaks session extreme or rebounds off key institutional wall', 'metric': 'Session High/Low Mark'},
                    {'factor': 'DSP Momentum Velocity', 'weight': '30%', 'condition': 'SuperSmoother slope >= 0.25 on 40-bar tick window', 'metric': 'DSP SuperSmoother'},
                    {'factor': 'Trend Confluence', 'weight': '20%', 'condition': 'Spot aligned above/below 9-EMA and VWAP simultaneously', 'metric': 'Fast EMA & VWAP'},
                    {'factor': 'Microstructure Gatekeeper', 'weight': '20%', 'condition': 'Low bid-ask spread and no adverse dealer gamma trap', 'metric': 'Execution Gatekeeper'}
                ],
                'exit_rules': {
                    'target_1': 'Book 50% at +50% ROI.',
                    'trailing_sl': 'Move stop loss to Breakeven (+2% buffer) upon T1.',
                    'target_2': 'Hold runner for +140% moonshot.',
                    'stop_loss': '-30% fixed stop loss.'
                }
            },
            {
                'id': 'MOMENTUM_DSP',
                'name': 'Intraday DSP Momentum Scalper',
                'category': 'Intraday High-Frequency Momentum',
                'timeframe': 'Intraday 1-Min Ticks',
                'strike_selection': 'Nearest ATM Strike (Delta ~0.50)',
                'default_t1_pct': 35.0,
                'default_t2_pct': 70.0,
                'default_sl_pct': 20.0,
                'default_book_pct': 50.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'MOMENTUM_REVERSAL',
                'simple_summary': '⚡ Ultra-fast ATM scalper on 1-minute charts. Uses advanced signal filters to catch momentum turning points before most traders see them. Very tight stops, very quick exits. In and out in minutes. High frequency — many small trades.',
                'description': 'Ultra-fast momentum scalper exploiting cyclic turning points with John Ehlers SuperSmoother digital filters.',
                'confluence_factors': [
                    {'factor': 'DSP Cycle Trigger', 'weight': '40%', 'condition': 'Rapid cycle turnaround indicated by SuperSmoother slope', 'metric': 'DSP SuperSmoother Filter'},
                    {'factor': 'Moving Average Cross', 'weight': '35%', 'condition': 'Spot fast 9-EMA cross with volume alignment', 'metric': '9-period EMA'},
                    {'factor': 'Execution Gate', 'weight': '25%', 'condition': 'Tight bid-ask spread and active market depth', 'metric': 'Execution Gatekeeper'}
                ],
                'exit_rules': {
                    'target_1': '+35% quick scalp.',
                    'target_2': '+70% runner.',
                    'stop_loss': '-20% tight stop or momentum reversal.'
                }
            },
            {
                'id': 'GEX_MOVES',
                'name': 'GEX Expected Move & Volatility Forecaster',
                'category': 'Market Regime & Move Size Classifier',
                'timeframe': 'Next-Day Forecasting',
                'strike_selection': 'Full Option Chain Volatility Surface',
                'default_t1_pct': 0.0,
                'default_t2_pct': 0.0,
                'default_sl_pct': 0.0,
                'default_book_pct': 0.0,
                'target_mode_default': 'BOTH',
                'trailing_sl_default': 'FIXED',
                'simple_summary': '📊 This is NOT a trading strategy — it is a FORECAST TOOL. It predicts whether tomorrow will be a BIG move day or a SMALL/flat day. Green = expect volatility, buy options. Red = expect range, sell options. Use this to decide WHICH strategy to run tomorrow.',
                'description': 'Classifies next trading day as BIG MOVE or SMALL MOVE based on Net Gamma Exposure, Dealer Hedging pressures, and Wall Proximity.',
                'confluence_factors': [
                    {'factor': 'Net Gamma Exposure (Net GEX)', 'weight': '40%', 'condition': 'Net GEX < 0 => High Volatility / Trending; Net GEX > 0 => Low Volatility / Mean-Reverting', 'metric': 'GEXEngine Net Gamma'},
                    {'factor': 'Dealer Wall Proximity', 'weight': '30%', 'condition': 'Spot distance to Call Wall and Put Wall', 'metric': 'Gamma Concentration Strike'},
                    {'factor': 'Zero Gamma Flip Level', 'weight': '30%', 'condition': 'Spot above vs below Zero Gamma transition boundary', 'metric': 'Zero Gamma Point'}
                ],
                'exit_rules': {
                    'description': 'Forecasting system predicting next-day high-low range with 3-tier probability.'
                }
            }
        ]
    }
    return jsonify(catalog)


@app.route('/api/backtest/gex-moves', methods=['GET'])
def api_backtest_gex_moves():
    """
    GET /api/backtest/gex-moves?days=365
    Evaluates historical GEX metrics against realized next-day and expiry moves.
    """
    try:
        from GexMoveForecaster import GexBacktestEngine
        days = int(request.args.get('days', 365))
        engine = GexBacktestEngine()
        res = engine.run(days=days)
        return jsonify(res)
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/backtest/export', methods=['GET'])
def api_backtest_export():
    """
    GET /api/backtest/export?job_id=... OR ?strategy=RADAR_ATM&days=365
    Returns CSV file download of trade results.
    """
    try:
        from flask import Response
        import io
        job_id = request.args.get('job_id')
        res = _backtest_cache.get(job_id) if job_id else None

        if not res:
            # Generate fresh backtest on demand
            strat_name = request.args.get('strategy', 'RADAR_ATM').upper()
            days = int(request.args.get('days', 365))
            sl = float(request.args.get('sl', 0.40))
            target = float(request.args.get('target', 0.80))
            from HistoricalDataManager import HistoricalDataManager
            from StrategyBacktestEngine import StrategyBacktestEngine, OptionBuyerRadarStrategy
            hdm = HistoricalDataManager()
            engine = StrategyBacktestEngine(hdm)
            mode = 'OTM' if 'OTM' in strat_name else 'ATM'
            strat = OptionBuyerRadarStrategy(mode=mode, stop_loss_pct=sl, target_pct=target)
            res = engine.run(strat, days=days)

        trades = res.get('trades', [])
        if not trades:
            return "No trades to export", 404

        df = pd.DataFrame(trades)
        output = io.StringIO()
        df.to_csv(output, index=False)
        csv_data = output.getvalue()

        filename = f"{res.get('strategy_name', 'backtest')}_trades_{datetime.now().strftime('%Y%m%d')}.csv"
        return Response(
            csv_data,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except Exception as e:
        return f"Export error: {e}", 500



@app.route('/api/confluence', methods=['GET'])
def api_confluence():
    try:
        from MasterSignalEngine import MasterSignalEngine
        from SignalMemory import SignalMemory
        
        mem = SignalMemory()
        mse = MasterSignalEngine()
        verdict = mse.evaluate(mem)
        
        return jsonify({'ok': True, 'confluence': verdict})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/health/engines', methods=['GET'])
def health_engines():
    try:
        from SignalMemory import SignalMemory
        mem = SignalMemory()
        context = mem.get_context()
        
        chain = hub.latest_data.get('chain', {})
        chain_update = chain.get('last_update', 'Never')
        
        return jsonify({
            'ok': True,
            'gex_engine': _gex_snapshot.get('last_update', 'Never'),
            'dealer_engine': _dealer_snapshot.get('last_update', 'Never'),
            'signal_memory': context.get('last_updated', 'Never'),
            'chain_cache': chain_update,
            'ignition_scanner': _ignition_scanner_snapshot.get('timestamp', 'Never')
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500



# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO MANAGER API (Paper Trading)
# ─────────────────────────────────────────────────────────────────────────────
try:
    from PortfolioManager import PortfolioManager, get_user_portfolio_manager
    portfolio_mgr = get_user_portfolio_manager("default")
except ImportError:
    PortfolioManager = None
    get_user_portfolio_manager = None
    portfolio_mgr = None

@app.route('/api/portfolio/autopilot', methods=['GET', 'POST'])
def api_portfolio_autopilot():
    from PositionGuardian import get_position_guardian
    guardian = get_position_guardian()
    if request.method == 'POST':
        body = request.get_json(silent=True) or {}
        enabled = bool(body.get('enabled', True))
        guardian.set_auto_pilot(enabled)
        return jsonify({'ok': True, 'auto_pilot': guardian.get_auto_pilot()})
    return jsonify({'ok': True, 'auto_pilot': guardian.get_auto_pilot()})

@app.route('/api/portfolio/deploy', methods=['POST'])
def api_portfolio_deploy():
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr:
        return jsonify({'ok': False, 'error': 'PortfolioManager not loaded'}), 500
    try:
        body = request.get_json(force=True) or {}
        legs = body.get('legs', [])
        name = body.get('name', 'Custom Strategy')
        spot = hub.latest_data.get('spot', 0.0)
        
        if not legs:
            return jsonify({'ok': False, 'error': 'No legs provided'}), 400

        source = body.get('source', 'MANUAL')
        sl_premium = body.get('sl_premium', body.get('sl'))
        target_premiums = body.get('target_premiums')
        if not target_premiums:
            t1 = body.get('target_1')
            t2 = body.get('target_2')
            if t1 is not None:
                target_premiums = [t1]
                if t2 is not None:
                    target_premiums.append(t2)
        greeks_at_entry = body.get('greeks_at_entry')
        trigger_context = body.get('trigger_context')

        pos = user_mgr.deploy(
            name, legs, spot,
            source=source,
            sl_premium=sl_premium,
            target_premiums=target_premiums,
            greeks_at_entry=greeks_at_entry,
            trigger_context=trigger_context
        )
        return jsonify({'ok': True, 'position': pos})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/portfolio/status', methods=['GET'])
def api_portfolio_status():
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr:
        return jsonify({'ok': False, 'error': 'PortfolioManager not loaded'}), 500
    try:
        # Build live chain map: { 'CE': {strike: ltp}, 'PE': {strike: ltp} }
        chain_raw = hub.latest_data.get('chain', {})
        options = chain_raw.get('optionsChain', []) if isinstance(chain_raw, dict) else []
        live_chain = build_live_chain_map(chain_raw)
            
        spot = hub.latest_data.get('spot', 0.0)
        T_now = hub_cache.get_T()
        atm_iv = 15.0
        
        # Approximate ATM IV
        if options:
            import pandas as pd
            df_c = pd.DataFrame(options)
            if not df_c.empty and 'iv' in df_c.columns and 'strike_price' in df_c.columns:
                df_c['dist'] = abs(df_c['strike_price'].astype(float) - spot)
                atm_val = df_c.loc[df_c['dist'].idxmin(), 'iv']
                if hasattr(atm_val, 'iloc'): atm_val = atm_val.iloc[0]
                atm_iv = float(str(atm_val)) if atm_val is not None else 15.0
                
        status = user_mgr.get_status(live_chain, spot, T_now, atm_iv/100.0)
        return jsonify({'ok': True, 'portfolio': status})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/portfolio/exit', methods=['POST'])
def api_portfolio_exit():
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr:
        return jsonify({'ok': False, 'error': 'PortfolioManager not loaded'}), 500
    try:
        body = request.get_json(force=True) or {}
        pos_id = body.get('id')
        if not pos_id:
            return jsonify({'ok': False, 'error': 'No position ID provided'}), 400
            
        chain_raw = hub.latest_data.get('chain', {})
        live_chain = build_live_chain_map(chain_raw)
            
        pos = user_mgr.exit_position(pos_id, live_chain)
        if pos:
            return jsonify({'ok': True, 'position': pos})
        return jsonify({'ok': False, 'error': 'Position not found'}), 404
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


# ── LIVE TRADE TRACKER & GUIDANCE ENGINE ──────────────────────────────────────
try:
    from LiveTradeTracker import LiveTradeTracker
    live_tracker = LiveTradeTracker()
except ImportError:
    live_tracker = None


def _get_live_tracker_context():
    spot = float(hub.latest_data.get('spot', 0.0) or 0.0)
    chain_raw = hub.latest_data.get('chain', {})
    live_chain = build_live_chain_map(chain_raw)

    # Gate evaluation
    gate_res = None
    try:
        from ShiftEvaluator import evaluate_execution_gate
        ugex = hub.latest_data.get('gex_summary', {})
        gate_res = evaluate_execution_gate(spot, ugex)
    except Exception:
        pass

    # DSP evaluation
    dsp_res = None
    try:
        from MasterSignalEngine import evaluate_dsp_signals
        price_series = hub.latest_data.get('price_series') or hub.latest_data.get('intraday_closes', [])
        if price_series and len(price_series) >= 10:
            dsp_res = evaluate_dsp_signals(price_series)
    except Exception:
        pass

    return spot, live_chain, gate_res, dsp_res


@app.route('/api/live_tracker/<position_id>', methods=['GET'])
def api_live_tracker_position(position_id):
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr or not live_tracker:
        return jsonify({'ok': False, 'error': 'LiveTradeTracker or PortfolioManager not loaded'}), 500
    try:
        pos = next((p for p in user_mgr.data.get('active', []) if p.get('id') == position_id), None)
        if not pos:
            return jsonify({'ok': False, 'error': f'Position {position_id} not found in active portfolio'}), 404
        
        spot, live_chain, gate_res, dsp_res = _get_live_tracker_context()
        analysis = live_tracker.evaluate_position(
            position=pos,
            spot=spot,
            gate_result=gate_res,
            dsp_signals=dsp_res,
            live_chain=live_chain
        )
        return jsonify({'ok': True, 'tracker': analysis})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/live_tracker/all', methods=['GET'])
@app.route('/api/live-tracker/all', methods=['GET'])
def api_live_tracker_all():
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr or not live_tracker:
        return jsonify({'ok': False, 'error': 'LiveTradeTracker or PortfolioManager not loaded'}), 500
    try:
        spot, live_chain, gate_res, dsp_res = _get_live_tracker_context()
        active = user_mgr.data.get('active', [])
        results = []
        for pos in active:
            analysis = live_tracker.evaluate_position(
                position=pos,
                spot=spot,
                gate_result=gate_res,
                dsp_signals=dsp_res,
                live_chain=live_chain
            )
            results.append(analysis)
        return jsonify({'ok': True, 'count': len(results), 'positions': results})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/live_tracker/action', methods=['POST'])
@app.route('/api/live-tracker/action', methods=['POST'])
def api_live_tracker_action():
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr:
        return jsonify({'ok': False, 'error': 'PortfolioManager not loaded'}), 500
    try:
        body = request.get_json(force=True) or {}
        pos_id = body.get('id')
        action_type = body.get('action')  # 'tighten_be', 'mark_t1', 'exit'
        target_sl = body.get('target_sl')

        if not pos_id:
            return jsonify({'ok': False, 'error': 'Missing position ID'}), 400

        if action_type == 'tighten_be':
            if target_sl is not None:
                updated = user_mgr.update_sl(pos_id, target_sl)
            else:
                pos = next((p for p in user_mgr.data.get('active', []) if p.get('id') == pos_id), None)
                if pos and pos.get('legs'):
                    entry_p = float(pos['legs'][0].get('price', 0))
                    updated = user_mgr.update_sl(pos_id, entry_p * 1.02)
                else:
                    return jsonify({'ok': False, 'error': 'Position or legs not found'}), 404
            return jsonify({'ok': True, 'action': 'tighten_be', 'position': updated})

        elif action_type == 'mark_t1':
            trail = float(target_sl) if target_sl is not None else None
            updated = user_mgr.mark_target_hit(pos_id, target_index=1, trail_sl=trail)
            return jsonify({'ok': True, 'action': 'mark_t1', 'position': updated})

        elif action_type == 'exit':
            spot, live_chain, _, _ = _get_live_tracker_context()
            exited = user_mgr.exit_position(pos_id, live_chain)
            return jsonify({'ok': True, 'action': 'exit', 'position': exited})

        else:
            return jsonify({'ok': False, 'error': f'Unknown action: {action_type}'}), 400

    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL TOKEN AUTHENTICATION MIDDLEWARE
# Set FINTEL_TOKEN in .env to enable.  The dashboard passes it via
# X-FIntel-Token header or ?token= query param.
# Skip /health and /ready to allow liveness probes without auth.
# ─────────────────────────────────────────────────────────────────────────────
_FINTEL_TOKEN = os.getenv("FINTEL_TOKEN", "").strip()
_AUTH_EXEMPT  = {"/", "/fragment", "/builder", "/health", "/ready",
                 "/api/gamma/explosion", "/api/gex", "/api/dealer",
                 "/api/oi-velocity", "/api/oi_velocity",
                 "/api/iv-surface", "/api/iv_surface",
                 "/api/ignition-candidates",
                 "/static/manifest.json", "/static/sw.js", "/static/icon.png"}

@app.before_request
def _check_token():
    if not _FINTEL_TOKEN:
        return  # Auth disabled — no token configured
    from flask import abort
    path = request.path
    if path in _AUTH_EXEMPT or path.startswith(("/api/live_tracker", "/api/portfolio", "/api/positions", "/api/signals")):
        return  # Skip auth for dashboard APIs
    # WebSocket upgrade requests skip REST auth
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return
    token = (request.headers.get("X-FIntel-Token", "")
             or request.args.get("token", ""))
    if token != _FINTEL_TOKEN:
        abort(401)


# ─────────────────────────────────────────────────────────────────────────────
# KEY LEVELS ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/key_levels', methods=['GET'])
def api_key_levels():
    """
    GET /api/key_levels
    Returns Max Pain, PCR, OI walls (call_wall, put_wall x2) from live chain.
    { ok, max_pain, pcr, call_wall, call_wall_2, put_wall, put_wall_2,
      total_call_oi, total_put_oi, last_update }
    """
    try:
        import pandas as pd
        from KeyLevelsEngine import KeyLevelsEngine

        chain = hub.latest_data.get('chain', {})
        spot  = hub.latest_data.get('spot', 0.0)
        options = chain.get('optionsChain', [])
        if not options or not spot:
            return jsonify({'ok': True, 'max_pain': 0, 'pcr': 0,
                            'call_wall': 0, 'put_wall': 0,
                            'call_wall_2': 0, 'put_wall_2': 0,
                            'total_call_oi': 0, 'total_put_oi': 0,
                            'last_update': hub.latest_data.get('last_update', '')})

        # Build lightweight KLE and reuse existing chain data
        kle = KeyLevelsEngine()
        kle.fyers = hub.fyers
        # Parse chain into the KLE-compatible DataFrame
        records = []
        for o in options:
            otype = 'CE' if o.get('option_type', '') in ('CE', 'CALL') else 'PE'
            records.append({
                'strike': float(o.get('strike_price', 0)),
                'type':   otype,
                'ltp':    float(o.get('ltp', 0) or 0),
                'oi':     float(o.get('oi', 0) or 0),
                'iv':     float(o.get('iv', 0) or 0),
                'delta':  float(o.get('delta', 0) or 0),
                'gamma':  float(o.get('gamma', 0) or 0),
            })
        df = pd.DataFrame(records)

        max_pain  = kle.calculate_max_pain(df) if not df.empty else 0
        pcr       = kle.calculate_pcr(df) if not df.empty else 0
        walls     = kle.calculate_oi_walls(df, spot)

        total_call_oi = int(df[df['type'] == 'CE']['oi'].sum()) if not df.empty else 0
        total_put_oi  = int(df[df['type'] == 'PE']['oi'].sum()) if not df.empty else 0

        return jsonify({
            'ok':            True,
            'max_pain':      float(max_pain),
            'pcr':           round(float(pcr), 3),
            'call_wall':     walls.get('call_wall', 0),
            'call_wall_2':   walls.get('call_wall_2', 0),
            'put_wall':      walls.get('put_wall', 0),
            'put_wall_2':    walls.get('put_wall_2', 0),
            'total_call_oi': total_call_oi,
            'total_put_oi':  total_put_oi,
            'last_update':   hub.latest_data.get('last_update', ''),
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────────────────────
# REALIZED VOLATILITY ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/rv', methods=['GET'])
def api_rv():
    """
    GET /api/rv
    Returns RV estimates from SignalMemory context + ATM IV.
    { ok, rv_5d, rv_20d, atm_iv, vrp, regime, last_update }
    """
    try:
        import pandas as pd
        from SignalMemory import SignalMemory

        ctx = SignalMemory()._data.get('context', {})
        spot  = hub.latest_data.get('spot', 0.0)
        chain = hub.latest_data.get('chain', {})

        atm_iv = 0.0
        if chain.get('optionsChain') and spot > 0:
            df_c = pd.DataFrame(chain['optionsChain'])
            if not df_c.empty and 'iv' in df_c.columns and 'strike_price' in df_c.columns:
                df_c['dist'] = abs(df_c['strike_price'].astype(float) - spot)
                row = df_c.loc[df_c['dist'].idxmin()]
                iv_val = row.get('iv', 0)
                if isinstance(iv_val, pd.Series): iv_val = iv_val.iloc[0]
                atm_iv = float(iv_val or 0)

        return jsonify({
            'ok':          True,
            'rv_5d':       round(float(ctx.get('rv_5d') or 0), 2),
            'rv_20d':      round(float(ctx.get('rv_20d') or 0), 2),
            'atm_iv':      round(atm_iv, 2),
            'vrp':         round(float(ctx.get('vrp') or 0), 2),
            'regime':      ctx.get('regime', 'UNKNOWN'),
            'last_update': ctx.get('last_updated', hub.latest_data.get('last_update', '')),
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────────────────────
# CONSOLIDATED CHAIN STRIKES ENDPOINT (one row per strike for Builder tab)
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/chain/strikes', methods=['GET'])
def api_chain_strikes():
    """
    GET /api/chain/strikes
    Returns one-row-per-strike format for the Strategy Builder table.
    Each row: { strike, ce: {ltp,iv,oi,delta,gamma,theta,vega}, pe: {...} }
    Optional ?range_pct=10  (default 10 -- +/-10% from spot)
    { ok, spot, strikes: [...], last_update }
    """
    try:
        from StrategyEngine import bsm_greeks, bsm_implied_volatility
        import pandas as pd

        range_pct = float(request.args.get('range_pct', 10)) / 100.0
        spot      = hub.latest_data.get('spot', 0.0)
        chain_raw = hub.latest_data.get('chain', {})
        options   = chain_raw.get('optionsChain', [])
        T         = hub_cache.get_T()

        if not spot or not options:
            return jsonify({'ok': True, 'spot': spot, 'strikes': [],
                            'last_update': hub.latest_data.get('last_update', '')})

        # Build lookup: { (strike, type) -> option_dict }
        lookup = {}
        for o in options:
            s  = float(o.get('strike_price', 0))
            ot = 'CE' if o.get('option_type', '') in ('CE', 'CALL') else 'PE'
            lookup[(s, ot)] = o

        # Find strikes within range
        lo, hi = spot * (1 - range_pct), spot * (1 + range_pct)
        strikes_in_range = sorted({s for (s, _) in lookup.keys() if lo <= s <= hi})

        def _enrich(o, otype):
            if o is None:
                return {'ltp': 0, 'iv': 0, 'oi': 0, 'delta': 0,
                        'gamma': 0, 'theta': 0, 'vega': 0}
            ltp  = float(o.get('ltp', 0) or 0)
            iv   = float(o.get('iv', 0) or 0)
            oi   = int(o.get('oi', 0) or 0)
            strike = float(o.get('strike_price', 0))
            if iv == 0 and ltp > 0 and spot > 0:
                iv = bsm_implied_volatility(ltp, spot, strike, T, 0.07, otype) * 100.0
            greeks = {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}
            if iv > 0 and spot > 0:
                greeks = bsm_greeks(spot, strike, T, 0.07, iv / 100.0, otype)
            return {'ltp': ltp, 'iv': round(float(iv), 2), 'oi': oi,
                    'delta': round(float(greeks['delta']), 4),
                    'gamma': round(float(greeks['gamma']), 6),
                    'theta': round(float(greeks['theta']), 4),
                    'vega':  round(float(greeks['vega']), 4)}

        result = []
        for s in strikes_in_range:
            result.append({
                'strike': s,
                'is_atm': abs(s - spot) == min(abs(k - spot) for k in strikes_in_range),
                'ce': _enrich(lookup.get((s, 'CE')), 'CE'),
                'pe': _enrich(lookup.get((s, 'PE')), 'PE'),
            })

        return jsonify({
            'ok':          True,
            'spot':        spot,
            'T':           T,
            'strikes':     result,
            'last_update': hub.latest_data.get('last_update', ''),
        })
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────────────────────
# SESSION METADATA ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/session', methods=['GET'])
def api_session():
    """
    GET /api/session
    Returns current session metadata: tunnel URL, expiries, session start time.
    """
    try:
        import pathlib
        session_path = pathlib.Path(__file__).parent / 'fintel_session.json'
        session_data = {}
        if session_path.exists():
            try:
                session_data = json.loads(session_path.read_text(encoding='utf-8'))
            except Exception:
                pass
        return jsonify({'ok': True, **session_data,
                        'server_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# READINESS PROBE — 503 until spot + chain are populated
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/ready', methods=['GET'])
def ready():
    """Startup readiness gate for deployment health checks."""
    spot  = hub.latest_data.get('spot', 0)
    chain = hub.latest_data.get('chain', {})
    if spot > 0 and chain.get('optionsChain'):
        return jsonify({'ok': True, 'spot': spot,
                        'status': hub.latest_data.get('status', 'Live')}), 200
    return jsonify({'ok': False, 'reason': 'Waiting for data',
                    'spot': spot, 'chain_populated': bool(chain.get('optionsChain'))}), 503


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO HISTORY ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/portfolio/history', methods=['GET'])
def api_portfolio_history():
    """GET /api/portfolio/history — closed position history."""
    user_mgr = get_user_portfolio_manager(_get_request_user_id()) if get_user_portfolio_manager else portfolio_mgr
    if not user_mgr:
        return jsonify({'ok': False, 'error': 'PortfolioManager not loaded'}), 500
    try:
        history = user_mgr.data.get('history', [])
        return jsonify({'ok': True, 'history': history[-50:]})
    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500


@app.route('/api/workspace/info', methods=['GET'])
def api_workspace_info():
    """Returns the caller's active workspace and server broadcast mode."""
    uid = _get_request_user_id()
    return jsonify({
        "ok": True,
        "user_id": uid,
        "broadcast_mode": BROADCAST_MODE,
        "host": HOST,
        "port": PORT
    })


@app.route('/strategy_builder.html')
@app.route('/builder')
def builder_page():
    if os.path.exists('strategy_builder.html'):
        return send_file('strategy_builder.html')
    return redirect('/#builder')


# ─────────────────────────────────────────────────────────────────────────────
# THETA DECAY EXPLORER  —  /api/theta_decay
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/theta_decay', methods=['GET'])
def api_theta_decay():
    """
    GET /api/theta_decay
    Computes a Strike × DTE grid of BSM and/or Heston Greeks (Θ, Δ, Γ, V).

    Query params:
        iv        – implied volatility % (default: from ATM chain or 15)
        r         – risk-free rate       (default: 0.07)
        q         – dividend yield       (default: 0.0122)
        opt_type  – CE or PE             (default: CE)
        model     – bsm | heston | both  (default: both)
        range_pct – strike band ±%       (default: 10)
        dte_steps – comma-sep DTE list   (default: 7,6,5,4,3,2,1,0.5,0.25,0.1)

    Response:
        { ok, spot, strikes:[float], dte_steps:[float],
          series: { bsm: { theta, delta, gamma, vega }, heston: {...} } }
        Each series key is a 2-D list [strike_idx][dte_idx].
    """
    try:
        from OptionAnalytics import OptionAnalytics
        from scipy.stats import norm
        import numpy as np

        # ── Read params ──────────────────────────────────────────────────────
        spot       = float(request.args.get('spot', 0) or hub.latest_data.get('spot', 0) or 24000)
        iv_pct     = float(request.args.get('iv', 0) or 15)
        r          = float(request.args.get('r', 0.07))
        q          = float(request.args.get('q', 0.0122))
        opt_type   = request.args.get('opt_type', 'CE').upper()
        model_req  = request.args.get('model', 'both').lower()   # bsm | heston | both
        range_pct  = float(request.args.get('range_pct', 10)) / 100.0
        dt_min     = float(request.args.get('dt_min', 0) or 0)
        dt_days    = float(request.args.get('dt_days', 0) or 0)
        d_spot     = float(request.args.get('d_spot', 0) or 0)
        d_iv       = float(request.args.get('d_iv', 0) or 0)
        lot_size   = 65.0

        raw_dte    = request.args.get('dte_steps', '7,6,5,4,3,2,1,0.5,0.25,0.1')
        dte_steps  = [float(x) for x in raw_dte.split(',') if x.strip()]

        # ── Option chain from live feed / cache ──────────────────────────────
        chain_raw = hub.latest_data.get('chain', {})
        options   = chain_raw.get('optionsChain', [])
        if not options and hub_cache:
            try:
                cached_chain = hub_cache.get_raw_chain() or {}
                options = cached_chain.get('optionsChain', [])
            except Exception:
                pass

        # Time to expiry (current) for IV inversion
        T_current = 7.0 / 365.0
        if hub_cache:
            try:
                T_val = hub_cache.get_T()
                if T_val and T_val > 0:
                    T_current = T_val
            except Exception:
                pass

        # ── Strikes selection (within ±range_pct of spot) ───────────────────
        lo, hi = spot * (1.0 - range_pct), spot * (1.0 + range_pct)
        if options:
            all_chain_strikes = sorted({
                float(o.get('strike_price', 0))
                for o in options
                if lo <= float(o.get('strike_price', 0) or 0) <= hi
            })
            atm_strike = min(all_chain_strikes, key=lambda s: abs(s - spot)) if all_chain_strikes else round(spot / 50.0) * 50.0

            # Cap strikes to ~25 for high performance while guaranteeing ATM strike
            if len(all_chain_strikes) > 25:
                step = max(1, len(all_chain_strikes) // 25)
                selected = all_chain_strikes[::step]
                if atm_strike not in selected:
                    selected.append(atm_strike)
                raw_strikes = sorted(selected)
            else:
                raw_strikes = all_chain_strikes
        else:
            # Fallback synthetic grid
            atm_strike = round(spot / 50.0) * 50.0
            raw_strikes = [atm_strike + i * 50 for i in range(-12, 13)]
            raw_strikes = [s for s in raw_strikes if lo <= s <= hi]

        strikes = sorted(raw_strikes)
        if not strikes:
            strikes = [round(spot / 50.0) * 50.0]
        atm_strike = min(strikes, key=lambda s: abs(s - spot))

        # ── Build fast lookup dict: (strike, type) -> option row ─────────────
        lookup = {}
        for o in options:
            try:
                s_val = float(o.get('strike_price', 0) or 0)
                ot_val = 'CE' if o.get('option_type', '') in ('CE', 'CALL') else 'PE'
                lookup[(s_val, ot_val)] = o
            except Exception:
                pass

        # ATM chain IV as baseline fallback
        atm_opt = lookup.get((atm_strike, opt_type)) or lookup.get((atm_strike, 'CE')) or {}
        chain_atm_iv = float(atm_opt.get('iv', 0) or 0)
        default_iv = chain_atm_iv if chain_atm_iv > 0.5 else (iv_pct if iv_pct > 0.5 else 15.0)

        # ── Resolve Live IV & LTP per strike (Chain -> Parity -> BSM -> Fallback) ──
        analytics = OptionAnalytics()
        iv_per_strike = {}
        iv_source_per_strike = {}
        ltp_per_strike = {}

        for K in strikes:
            if opt_type == 'STRADDLE':
                ce_opt = lookup.get((K, 'CE')) or {}
                pe_opt = lookup.get((K, 'PE')) or {}
                ltp_ce = float(ce_opt.get('ltp', 0) or 0)
                ltp_pe = float(pe_opt.get('ltp', 0) or 0)
                ltp_per_strike[K] = round(ltp_ce + ltp_pe, 2)

                iv_ce = float(ce_opt.get('iv', 0) or 0)
                iv_pe = float(pe_opt.get('iv', 0) or 0)
                if iv_ce > 0.5 and iv_pe > 0.5:
                    iv_per_strike[K] = round((iv_ce + iv_pe) / 2.0, 2)
                    iv_source_per_strike[K] = 'chain'
                elif iv_ce > 0.5:
                    iv_per_strike[K] = round(iv_ce, 2)
                    iv_source_per_strike[K] = 'chain'
                elif iv_pe > 0.5:
                    iv_per_strike[K] = round(iv_pe, 2)
                    iv_source_per_strike[K] = 'chain'
                else:
                    iv_per_strike[K] = round(default_iv, 2)
                    iv_source_per_strike[K] = 'fallback'
            else:
                opt = lookup.get((K, opt_type))
                opp_type = 'PE' if opt_type == 'CE' else 'CE'
                opp_opt = lookup.get((K, opp_type))

                ltp = float(opt.get('ltp', 0) or 0) if opt else 0.0
                iv_chain = float(opt.get('iv', 0) or 0) if opt else 0.0
                opp_iv = float(opp_opt.get('iv', 0) or 0) if opp_opt else 0.0
                opp_ltp = float(opp_opt.get('ltp', 0) or 0) if opp_opt else 0.0

                ltp_per_strike[K] = ltp

                # 1. Primary: Direct IV shown in option chain for this strike
                if iv_chain > 0.5:
                    iv_per_strike[K] = round(iv_chain, 2)
                    iv_source_per_strike[K] = 'chain'
                # 2. Put-Call Parity: In broker feeds (e.g. Fyers/NSE), ITM options often
                # report IV=0; by put-call parity, ITM IV == OTM IV at same strike
                elif opp_iv > 0.5:
                    iv_per_strike[K] = round(opp_iv, 2)
                    iv_source_per_strike[K] = 'parity'
                # 3. Fallback calculation using BSM implied volatility from live price (LTP)
                elif ltp > 0 and spot > 0:
                    T_calc = max(float(T_current or 0), 1e-4)
                    calc_iv = analytics.implied_volatility(ltp, spot, K, T_calc, r, opt_type, q=q)
                    if calc_iv and 0.5 < calc_iv < 250.0:
                        iv_per_strike[K] = round(float(calc_iv), 2)
                        iv_source_per_strike[K] = 'bsm_calc'
                    elif opp_ltp > 0:
                        opp_calc = analytics.implied_volatility(opp_ltp, spot, K, T_calc, r, opp_type, q=q)
                        if opp_calc and 0.5 < opp_calc < 250.0:
                            iv_per_strike[K] = round(float(opp_calc), 2)
                            iv_source_per_strike[K] = 'bsm_calc'
                        else:
                            iv_per_strike[K] = round(default_iv, 2)
                            iv_source_per_strike[K] = 'fallback'
                    else:
                        iv_per_strike[K] = round(default_iv, 2)
                        iv_source_per_strike[K] = 'fallback'
                else:
                    iv_per_strike[K] = round(default_iv, 2)
                    iv_source_per_strike[K] = 'fallback'

        # ── Greeks & Pricing Calculation Helper (Merton 1973 BS with continuous div yield) ──
        def _bsm_calc_price(spot_val, K_val, T_val, r_val, sig_val, otype, q=0.0):
            if T_val <= 0 or spot_val <= 0 or K_val <= 0:
                return max(0.0, spot_val - K_val) if otype == 'CE' else max(0.0, K_val - spot_val)
            d1 = (np.log(spot_val / K_val) + (r_val - q + 0.5 * sig_val ** 2) * T_val) / (sig_val * np.sqrt(T_val))
            d2 = d1 - sig_val * np.sqrt(T_val)
            if otype == 'CE':
                return spot_val * np.exp(-q * T_val) * norm.cdf(d1) - K_val * np.exp(-r_val * T_val) * norm.cdf(d2)
            else:
                return K_val * np.exp(-r_val * T_val) * norm.cdf(-d2) - spot_val * np.exp(-q * T_val) * norm.cdf(-d1)

        def _bsm_calc_greeks(spot_val, K_val, T_val, r_val, sig_val, otype, q=0.0):
            if T_val <= 0 or sig_val <= 0 or K_val <= 0 or spot_val <= 0:
                return {'delta': 0.0, 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0}
            d1 = (np.log(spot_val / K_val) + (r_val - q + 0.5 * sig_val ** 2) * T_val) / (sig_val * np.sqrt(T_val))
            d2 = d1 - sig_val * np.sqrt(T_val)
            pdf_d1 = norm.pdf(d1)
            exp_qT = np.exp(-q * T_val)
            exp_rT = np.exp(-r_val * T_val)
            gamma_val = exp_qT * pdf_d1 / (spot_val * sig_val * np.sqrt(T_val))
            vega_val  = (spot_val * exp_qT * pdf_d1 * np.sqrt(T_val)) / 100.0  # per 1% vol
            if otype == 'CE':
                delta_val = exp_qT * norm.cdf(d1)
                theta_val = (-spot_val * exp_qT * pdf_d1 * sig_val / (2.0 * np.sqrt(T_val))
                             - r_val * K_val * exp_rT * norm.cdf(d2)
                             + q * spot_val * exp_qT * norm.cdf(d1)) / 365.0
            else:
                delta_val = exp_qT * (norm.cdf(d1) - 1.0)
                theta_val = (-spot_val * exp_qT * pdf_d1 * sig_val / (2.0 * np.sqrt(T_val))
                             + r_val * K_val * exp_rT * norm.cdf(-d2)
                             - q * spot_val * exp_qT * norm.cdf(-d1)) / 365.0
            return {
                'delta': round(float(delta_val), 4),
                'gamma': round(float(gamma_val), 6),
                'vega':  round(float(vega_val),  4),
                'theta': round(float(theta_val), 4)
            }

        # ── BSM Greeks Computation Grid across Strikes & DTE ─────────────────
        bsm_series = {'theta': [], 'delta': [], 'gamma': [], 'vega': []}
        for K in strikes:
            sig = iv_per_strike[K] / 100.0
            row = {'theta': [], 'delta': [], 'gamma': [], 'vega': []}
            for dte in dte_steps:
                T_dte = max(dte / 365.0, 1e-5)
                if opt_type == 'STRADDLE':
                    g_ce = _bsm_calc_greeks(spot, K, T_dte, r, sig, 'CE', q=q)
                    g_pe = _bsm_calc_greeks(spot, K, T_dte, r, sig, 'PE', q=q)
                    row['theta'].append(round(g_ce['theta'] + g_pe['theta'], 4))
                    row['delta'].append(round(g_ce['delta'] + g_pe['delta'], 4))
                    row['gamma'].append(round(g_ce['gamma'] + g_pe['gamma'], 6))
                    row['vega'].append(round(g_ce['vega'] + g_pe['vega'], 4))
                else:
                    g = _bsm_calc_greeks(spot, K, T_dte, r, sig, opt_type, q=q)
                    for key in row:
                        row[key].append(g[key])
            for key in bsm_series:
                bsm_series[key].append(row[key])

        # ── Heston Model Computation Grid (optional / live calibrated) ───────
        heston_series = None
        if model_req in ('heston', 'both'):
            try:
                from NiftyHestonMC import HestonMath
                heston_params = None

                # Try SharedDataCache first
                try:
                    sc = hub_cache
                    heston_params = sc.get_heston_params() if sc else None
                except Exception:
                    pass

                # Fallback: lightweight defaults (calibrated typical NSE Nifty)
                if not heston_params:
                    atm_sig = default_iv / 100.0
                    heston_params = {
                        'kappa': 2.0, 'theta': atm_sig ** 2,
                        'v0': atm_sig ** 2, 'rho': -0.7, 'xi': 0.5
                    }

                h_series = {'theta': [], 'delta': [], 'gamma': [], 'vega': []}
                bump = spot * 0.001   # 0.1% spot bump for finite-diff Greeks

                kp      = float(heston_params['kappa'])
                th      = float(heston_params['theta'])
                v0_base = float(heston_params['v0'])
                rho     = float(heston_params['rho'])
                xi      = float(heston_params['xi'])

                for K in strikes:
                    strike_sig = iv_per_strike[K] / 100.0
                    row = {'theta': [], 'delta': [], 'gamma': [], 'vega': []}
                    for dte in dte_steps:
                        T  = max(dte / 365.0, 1e-5)
                        dT = min(1e-4, T * 0.2)
                        T_plus  = T + dT
                        T_minus = max(T - dT, 1e-6)

                        try:
                            sub_types = ['CE', 'PE'] if opt_type == 'STRADDLE' else [opt_type]
                            t_th, t_del, t_gam, t_veg = 0.0, 0.0, 0.0, 0.0
                            for st in sub_types:
                                parity       = 0.0
                                ce       = max(HestonMath.price_vanilla_call(spot, K, T, r, kp, th, v0_base, rho, xi), 0.0)
                                ceU      = max(HestonMath.price_vanilla_call(spot + bump, K, T, r, kp, th, v0_base, rho, xi), 0.0)
                                ceD      = max(HestonMath.price_vanilla_call(spot - bump, K, T, r, kp, th, v0_base, rho, xi), 0.0)
                                ce_plus  = max(HestonMath.price_vanilla_call(spot, K, T_plus, r, kp, th, v0_base, rho, xi), 0.0)
                                ce_minus = max(HestonMath.price_vanilla_call(spot, K, T_minus, r, kp, th, v0_base, rho, xi), 0.0)

                                if st == 'PE':
                                    parity       = K * np.exp(-r * T) - spot * np.exp(-q * T)
                                    parity_plus  = K * np.exp(-r * T_plus) - spot * np.exp(-q * T_plus)
                                    parity_minus = K * np.exp(-r * T_minus) - spot * np.exp(-q * T_minus)
                                    ce       = ce + parity
                                    ceU      = ceU + parity
                                    ceD      = ceD + parity
                                    ce_plus  = ce_plus + parity_plus
                                    ce_minus = ce_minus + parity_minus

                                d_val = (ceU - ceD) / (2.0 * bump)
                                g_val = (ceU - 2.0 * ce + ceD) / (bump ** 2)
                                th_val = -(ce_plus - ce_minus) / (2.0 * dT * 365.0)

                                v0_up = (np.sqrt(max(v0_base, 1e-6)) + 0.01) ** 2
                                ceV = max(HestonMath.price_vanilla_call(spot, K, T, r, kp, th, v0_up, rho, xi), 0.0)
                                if st == 'PE':
                                    ceV = ceV + parity
                                v_val = (ceV - ce) / 100.0

                                t_del += d_val
                                t_gam += g_val
                                t_th  += th_val
                                t_veg += v_val

                            row['theta'].append(round(float(t_th), 4))
                            row['delta'].append(round(float(t_del), 4))
                            row['gamma'].append(round(float(t_gam), 6))
                            row['vega'].append(round(float(t_veg), 4))
                        except Exception:
                            if opt_type == 'STRADDLE':
                                g_ce = _bsm_calc_greeks(spot, K, T, r, strike_sig, 'CE', q=q)
                                g_pe = _bsm_calc_greeks(spot, K, T, r, strike_sig, 'PE', q=q)
                                row['theta'].append(round(g_ce['theta'] + g_pe['theta'], 4))
                                row['delta'].append(round(g_ce['delta'] + g_pe['delta'], 4))
                                row['gamma'].append(round(g_ce['gamma'] + g_pe['gamma'], 6))
                                row['vega'].append(round(g_ce['vega'] + g_pe['vega'], 4))
                            else:
                                g = _bsm_calc_greeks(spot, K, T, r, strike_sig, opt_type, q=q)
                                for key in row:
                                    row[key].append(g[key])

                    for key in h_series:
                        h_series[key].append(row[key])

                heston_series = h_series
            except Exception as he:
                print(f"[theta_decay] Heston branch failed (non-fatal): {he}")

        # ── Extended Decision, Straddle & Forward Simulation Analytics ────────
        strikes_analytics = {}
        target_dT = (dt_days + (dt_min / 375.0)) / 365.0
        T_proj = max((T_current or (7.0 / 365.0)) - target_dT, 1e-6)
        spot_proj = max(spot + d_spot, 10.0)

        # Baseline RV for edge assessment
        rv_consensus = 13.0
        try:
            if hub_cache and hasattr(hub_cache, 'get_rv'):
                r_val = hub_cache.get_rv()
                if r_val and r_val > 1.0:
                    rv_consensus = float(r_val)
        except Exception:
            pass

        # Expected Move (1 standard deviation move based on ATM IV and DTE)
        atm_dte_years = max(T_current or (7.0 / 365.0), 1e-4)
        atm_iv_dec = (default_iv / 100.0)
        expected_move_pts = round(float(spot * atm_iv_dec * np.sqrt(atm_dte_years)), 1)
        if expected_move_pts < 10.0:
            expected_move_pts = round(spot * 0.008, 1)

        for i, K in enumerate(strikes):
            ce_o = lookup.get((K, 'CE')) or {}
            pe_o = lookup.get((K, 'PE')) or {}
            c_ltp = float(ce_o.get('ltp', 0) or 0)
            p_ltp = float(pe_o.get('ltp', 0) or 0)
            st_ltp = round(c_ltp + p_ltp, 2)

            # Active LTP according to opt_type
            active_ltp = st_ltp if opt_type == 'STRADDLE' else (c_ltp if opt_type == 'CE' else p_ltp)
            
            # Intrinsic & Extrinsic time value
            if opt_type == 'STRADDLE':
                intr = abs(spot - K)
            elif opt_type == 'CE':
                intr = max(0.0, spot - K)
            else:
                intr = max(0.0, K - spot)
            
            extrinsic_decay_pts = round(max(0.0, active_ltp - intr), 2)
            extrinsic_decay_inr = round(extrinsic_decay_pts * lot_size, 0)
            extrinsic_pct = round((extrinsic_decay_pts / max(active_ltp, 0.1)) * 100.0, 1)

            # Greeks at current market
            th_day_pts = abs(bsm_series['theta'][i][0]) if bsm_series['theta'][i] else 0.0
            # Boundary Clamping: Daily decay cannot exceed remaining extrinsic value
            if extrinsic_decay_pts > 0:
                th_day_pts = min(th_day_pts, extrinsic_decay_pts)

            gamma_val = bsm_series['gamma'][i][0] if bsm_series['gamma'][i] else 1e-6
            delta_val = bsm_series['delta'][i][0] if bsm_series['delta'][i] else 0.0
            vega_val = bsm_series['vega'][i][0] if bsm_series['vega'][i] else 0.0

            # Spot Breakeven Move required to offset theta decay (Breakeven Velocity)
            spot_be_move_pts = round(th_day_pts / max(abs(delta_val), 0.05), 1)

            # Daily Breakeven Cushion Move (pts)
            cushion_pts = round(float(np.sqrt(max(2.0 * th_day_pts / max(gamma_val, 1e-7), 0.0))), 1)
            decay_yield = round((th_day_pts / max(active_ltp, 0.1)) * 100.0, 1)

            # Forward Simulation Pricing (at T_proj, spot_proj, sig_proj)
            k_sig_base = iv_per_strike[K] / 100.0
            k_sig_proj = max(0.02, (iv_per_strike[K] + d_iv) / 100.0)
            
            if opt_type == 'STRADDLE':
                p_curr_model = _bsm_calc_price(spot, K, max(T_current or 0.01, 1e-5), r, k_sig_base, 'CE', q) + \
                               _bsm_calc_price(spot, K, max(T_current or 0.01, 1e-5), r, k_sig_base, 'PE', q)
                p_proj_model = _bsm_calc_price(spot_proj, K, T_proj, r, k_sig_proj, 'CE', q) + \
                               _bsm_calc_price(spot_proj, K, T_proj, r, k_sig_proj, 'PE', q)
            else:
                p_curr_model = _bsm_calc_price(spot, K, max(T_current or 0.01, 1e-5), r, k_sig_base, opt_type, q)
                p_proj_model = _bsm_calc_price(spot_proj, K, T_proj, r, k_sig_proj, opt_type, q)

            model_dp = round(p_proj_model - p_curr_model, 2)
            model_dp_inr = round(model_dp * lot_size, 0)
            proj_ltp = round(max(0.05, active_ltp + model_dp), 2)

            # Greek Attribution for this strike
            th_attr_pts = round(-th_day_pts * (dt_days + (dt_min / 375.0)), 2)
            del_attr_pts = round(delta_val * d_spot, 2)
            gam_attr_pts = round(0.5 * gamma_val * (d_spot ** 2), 2)
            veg_attr_pts = round(vega_val * d_iv, 2)
            taylor_dp_pts = round(th_attr_pts + del_attr_pts + gam_attr_pts + veg_attr_pts, 2)

            # Granular Call & Put Greeks and Decays
            g_ce = _bsm_calc_greeks(spot, K, max(T_current or 0.01, 1e-5), r, k_sig_base, 'CE', q)
            g_pe = _bsm_calc_greeks(spot, K, max(T_current or 0.01, 1e-5), r, k_sig_base, 'PE', q)

            ce_intr = max(0.0, spot - K)
            pe_intr = max(0.0, K - spot)
            ce_ext = max(0.0, c_ltp - ce_intr)
            pe_ext = max(0.0, p_ltp - pe_intr)
            st_ext = ce_ext + pe_ext

            ce_th_day = min(abs(g_ce['theta']), ce_ext) if ce_ext > 0 else abs(g_ce['theta'])
            pe_th_day = min(abs(g_pe['theta']), pe_ext) if pe_ext > 0 else abs(g_pe['theta'])
            strad_th_day = round(ce_th_day + pe_th_day, 2)

            ce_decay = {
                'per_day_pts': round(ce_th_day, 2),
                'per_day_inr': round(ce_th_day * lot_size, 0),
                'per_hour_inr': round((ce_th_day * lot_size) / 6.25, 1),
                'per_min_inr': round((ce_th_day * lot_size) / 375.0, 2),
                'till_expiry_pts': round(ce_ext, 1),
                'till_expiry_inr': round(ce_ext * lot_size, 0),
                'yield_pct': round((ce_th_day / max(c_ltp, 0.1)) * 100.0, 1),
                'delta': g_ce['delta'],
                'gamma': g_ce['gamma'],
                'vega': g_ce['vega']
            }

            pe_decay = {
                'per_day_pts': round(pe_th_day, 2),
                'per_day_inr': round(pe_th_day * lot_size, 0),
                'per_hour_inr': round((pe_th_day * lot_size) / 6.25, 1),
                'per_min_inr': round((pe_th_day * lot_size) / 375.0, 2),
                'till_expiry_pts': round(pe_ext, 1),
                'till_expiry_inr': round(pe_ext * lot_size, 0),
                'yield_pct': round((pe_th_day / max(p_ltp, 0.1)) * 100.0, 1),
                'delta': g_pe['delta'],
                'gamma': g_pe['gamma'],
                'vega': g_pe['vega']
            }

            straddle_decay = {
                'per_day_pts': strad_th_day,
                'per_day_inr': round(strad_th_day * lot_size, 0),
                'per_hour_inr': round((strad_th_day * lot_size) / 6.25, 1),
                'per_min_inr': round((strad_th_day * lot_size) / 375.0, 2),
                'till_expiry_pts': round(st_ext, 1),
                'till_expiry_inr': round(st_ext * lot_size, 0),
                'yield_pct': round((strad_th_day / max(st_ltp, 0.1)) * 100.0, 1),
                'delta': round(g_ce['delta'] + g_pe['delta'], 4),
                'gamma': round(g_ce['gamma'] + g_pe['gamma'], 6),
                'vega': round(g_ce['vega'] + g_pe['vega'], 4)
            }

            # Renormalized Alpha Metric (Theta / 1-sigma Gamma Risk)
            gamma_hazard_inr = 0.5 * straddle_decay['gamma'] * (expected_move_pts ** 2) * lot_size
            renorm_alpha = round(straddle_decay['per_day_inr'] / max(gamma_hazard_inr, 1.0), 2)

            # Buy vs Sell Edge Scoring
            s_yield_score = min(40.0, decay_yield * 2.5)
            s_cushion_score = min(35.0, (cushion_pts / max(spot * 0.008, 1.0)) * 25.0)
            s_vol_score = min(25.0, max(0.0, (iv_per_strike[K] - rv_consensus) * 6.0))
            sell_edge_score = round(s_yield_score + s_cushion_score + s_vol_score)

            convexity = (gamma_val / max(active_ltp, 0.5)) * 1000.0
            b_conv_score = min(45.0, convexity * 15.0)
            vel_req = th_day_pts / (max(abs(delta_val), 0.08) * 6.25)
            b_vel_score = max(0.0, 35.0 - vel_req * 1.2)
            b_vol_score = min(20.0, max(0.0, (rv_consensus - iv_per_strike[K]) * 5.0))
            buy_edge_score = round(b_conv_score + b_vel_score + b_vol_score)

            if sell_edge_score >= 70:
                trade_verdict = 'STRONG SELL'
                trade_color = '#10b981'
            elif buy_edge_score >= 70:
                trade_verdict = 'PRIME BUY'
                trade_color = '#4fc3f7'
            elif cushion_pts < 60 and float(T_current or 0) < 1.0 / 365.0:
                trade_verdict = 'GAMMA HAZARD'
                trade_color = '#ef5350'
            elif sell_edge_score >= 55:
                trade_verdict = 'FAIR SELL'
                trade_color = '#66bb6a'
            elif buy_edge_score >= 55:
                trade_verdict = 'RUNNER BUY'
                trade_color = '#29b6f6'
            else:
                trade_verdict = 'NEUTRAL'
                trade_color = '#888888'

            if extrinsic_pct <= 25.0:
                retention_status = 'TAKE PROFIT'
                retention_reason = f'{100-extrinsic_pct:.0f}% decay captured; tail risk remaining'
                retention_color = '#ffd54f'
            elif cushion_pts < 75 and float(T_current or 0) < 1.0 / 365.0:
                retention_status = 'EXIT / ROLL'
                retention_reason = 'Gamma explosion risk outweighs theta'
                retention_color = '#ef5350'
            elif abs(spot - K) > 0.75 * cushion_pts:
                retention_status = 'DEFEND / HEDGE'
                retention_reason = 'Spot near breakeven limit; adjust or cut'
                retention_color = '#ff9800'
            else:
                retention_status = 'STAY (OPTIMAL)'
                retention_reason = 'Healthy theta harvest with safe cushion'
                retention_color = '#10b981'

            _dte_val = max(float(T_current or 0) * 365.0, 0.25)
            _decomp_th_pts = round(min(extrinsic_decay_pts, th_day_pts * _dte_val), 2)
            _decomp_veg_pts = round(min(max(0.0, extrinsic_decay_pts - _decomp_th_pts), vega_val * max(0.0, (iv_per_strike[K] - rv_consensus) / 10.0)), 2)
            _decomp_gam_pts = round(max(0.0, extrinsic_decay_pts - _decomp_th_pts - _decomp_veg_pts), 2)
            _decomp_intr_pts = round(intr, 2)
            _decomp_tot = max(active_ltp, 0.01)

            strikes_analytics[str(K)] = {
                'ce_ltp': c_ltp,
                'pe_ltp': p_ltp,
                'straddle_ltp': st_ltp,
                'active_ltp': active_ltp,
                'intrinsic_pts': round(intr, 2),
                'extrinsic_pts': extrinsic_decay_pts,
                'extrinsic_inr': extrinsic_decay_inr,
                'extrinsic_pct': extrinsic_pct,
                'ltp_decomposition': {
                    'intrinsic_pts': _decomp_intr_pts,
                    'intrinsic_inr': round(_decomp_intr_pts * lot_size, 0),
                    'intrinsic_pct': round((_decomp_intr_pts / _decomp_tot) * 100.0, 1),
                    'theta_pts': _decomp_th_pts,
                    'theta_inr': round(_decomp_th_pts * lot_size, 0),
                    'theta_pct': round((_decomp_th_pts / _decomp_tot) * 100.0, 1),
                    'vega_pts': _decomp_veg_pts,
                    'vega_inr': round(_decomp_veg_pts * lot_size, 0),
                    'vega_pct': round((_decomp_veg_pts / _decomp_tot) * 100.0, 1),
                    'gamma_pts': _decomp_gam_pts,
                    'gamma_inr': round(_decomp_gam_pts * lot_size, 0),
                    'gamma_pct': round((_decomp_gam_pts / _decomp_tot) * 100.0, 1),
                },
                'th_day_pts': th_day_pts,
                'th_day_inr': round(th_day_pts * lot_size, 0),
                'th_1h_inr': round((th_day_pts * lot_size) / 6.25, 1),
                'spot_be_move_pts': spot_be_move_pts,
                'gamma': gamma_val,
                'delta': delta_val,
                'vega': vega_val,
                'cushion_pts': cushion_pts,
                'decay_yield': decay_yield,
                'ce_decay': ce_decay,
                'pe_decay': pe_decay,
                'straddle_decay': straddle_decay,
                'renorm_alpha': renorm_alpha,
                'normalized_moneyness': round((K - spot) / max(expected_move_pts, 1.0), 2),
                'proj_ltp': proj_ltp,
                'model_dp_pts': model_dp,
                'model_dp_inr': model_dp_inr,
                'attribution': {
                    'theta_pts': th_attr_pts,
                    'delta_pts': del_attr_pts,
                    'gamma_pts': gam_attr_pts,
                    'vega_pts': veg_attr_pts,
                    'sum_pts': taylor_dp_pts,
                    'theta_inr': round(th_attr_pts * lot_size, 0),
                    'delta_inr': round(del_attr_pts * lot_size, 0),
                    'gamma_inr': round(gam_attr_pts * lot_size, 0),
                    'vega_inr': round(veg_attr_pts * lot_size, 0),
                    'sum_inr': round(taylor_dp_pts * lot_size, 0),
                },
                'sell_edge_score': sell_edge_score,
                'buy_edge_score': buy_edge_score,
                'trade_verdict': trade_verdict,
                'trade_color': trade_color,
                'retention_status': retention_status,
                'retention_reason': retention_reason,
                'retention_color': retention_color
            }

        atm_str = str(atm_strike)
        atm_analytics = strikes_analytics.get(atm_str, {})

        # ── 9-Step Normalized Scenario Matrix (Z in [-2.0 to +2.0] Standard Deviations) ──
        normalized_scenarios = []
        atm_opt_ce = lookup.get((atm_strike, 'CE')) or {}
        atm_opt_pe = lookup.get((atm_strike, 'PE')) or {}
        atm_ce_ltp = float(atm_opt_ce.get('ltp', 0) or 0)
        atm_pe_ltp = float(atm_opt_pe.get('ltp', 0) or 0)
        atm_strad_base = atm_ce_ltp + atm_pe_ltp
        atm_sig = iv_per_strike.get(atm_strike, default_iv) / 100.0
        atm_sig_proj = max(0.02, (iv_per_strike.get(atm_strike, default_iv) + d_iv) / 100.0)

        base_ce_m = _bsm_calc_price(spot, atm_strike, atm_dte_years, r, atm_sig, 'CE', q)
        base_pe_m = _bsm_calc_price(spot, atm_strike, atm_dte_years, r, atm_sig, 'PE', q)

        for z in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
            ds_sim = round(z * expected_move_pts, 1)
            s_sim = max(spot + ds_sim, 10.0)
            p_ce_sim = _bsm_calc_price(s_sim, atm_strike, T_proj, r, atm_sig_proj, 'CE', q)
            p_pe_sim = _bsm_calc_price(s_sim, atm_strike, T_proj, r, atm_sig_proj, 'PE', q)

            d_ce = p_ce_sim - base_ce_m
            d_pe = p_pe_sim - base_pe_m

            proj_ce = round(max(0.05, atm_ce_ltp + d_ce), 1)
            proj_pe = round(max(0.05, atm_pe_ltp + d_pe), 1)
            proj_st = round(proj_ce + proj_pe, 1)

            pnl_seller_pts = round(atm_strad_base - proj_st, 1)
            pnl_seller_inr = round(pnl_seller_pts * lot_size, 0)
            pnl_seller_pct = round((pnl_seller_pts / max(atm_strad_base, 0.1)) * 100.0, 1)

            pnl_buyer_inr = -pnl_seller_inr
            pnl_buyer_pct = -pnl_seller_pct

            if abs(z) >= 1.5:
                dom_cause = 'Gamma Hazard (Curvature Loss)'
                scen_status = 'DANGER / DEFEND'
                scen_color = '#ef5350'
            elif abs(z) >= 1.0:
                dom_cause = 'Spot at Breakeven Edge'
                scen_status = 'BREAKEVEN EDGE'
                scen_color = '#ffd54f'
            elif abs(z) >= 0.5:
                dom_cause = 'Theta Buffering Spot Move'
                scen_status = 'SAFE / HARVEST'
                scen_color = '#10b981'
            else:
                dom_cause = 'Pure Calendar Bleed'
                scen_status = 'MAXIMUM HARVEST'
                scen_color = '#10b981'

            normalized_scenarios.append({
                'z_score': z,
                'spot_shift': ds_sim,
                'spot_level': round(s_sim, 1),
                'ce_ltp': proj_ce,
                'pe_ltp': proj_pe,
                'straddle_ltp': proj_st,
                'seller_pnl_inr': pnl_seller_inr,
                'seller_pnl_pct': pnl_seller_pct,
                'buyer_pnl_inr': pnl_buyer_inr,
                'buyer_pnl_pct': pnl_buyer_pct,
                'dominant_cause': dom_cause,
                'status': scen_status,
                'color': scen_color
            })

        # ── Compute Theta Asymmetry & Chain Totals ─────────────────────────
        c_day_inr = atm_analytics['ce_decay']['per_day_inr']
        p_day_inr = atm_analytics['pe_decay']['per_day_inr']
        tot_th_inr = c_day_inr + p_day_inr
        c_pct = round((c_day_inr / max(tot_th_inr, 1.0)) * 100.0, 1)
        p_pct = round((p_day_inr / max(tot_th_inr, 1.0)) * 100.0, 1)
        th_ratio = round(c_day_inr / max(p_day_inr, 1.0), 2)
        diff_inr = abs(p_day_inr - c_day_inr)
        diff_pct = round((diff_inr / max(min(c_day_inr, p_day_inr), 1.0)) * 100.0, 1)

        if p_day_inr > c_day_inr * 1.02:
            th_leader = 'PUTS'
            th_verdict = f'PUT THETA IS HIGHER (+{diff_pct:.1f}% vs Calls)'
            th_insight = f'Put buyers bleeding faster (-₹{diff_inr:,.0f}/d more). Put writing offers higher time-decay harvest than Call writing.'
        elif c_day_inr > p_day_inr * 1.02:
            th_leader = 'CALLS'
            th_verdict = f'CALL THETA IS HIGHER (+{diff_pct:.1f}% vs Puts)'
            th_insight = f'Call buyers bleeding faster (-₹{diff_inr:,.0f}/d more). Call writing offers higher time-decay harvest than Put writing.'
        else:
            th_leader = 'BALANCED'
            th_verdict = 'THETA DECAY IS SYMMETRICAL'
            th_insight = 'Time bleed is evenly matched between Calls and Puts.'

        chain_ce_tot = sum([sa['ce_decay']['per_day_inr'] for sa in strikes_analytics.values()])
        chain_pe_tot = sum([sa['pe_decay']['per_day_inr'] for sa in strikes_analytics.values()])
        chain_tot = chain_ce_tot + chain_pe_tot
        chain_ce_pct = round((chain_ce_tot / max(chain_tot, 1.0)) * 100.0, 1)
        chain_pe_pct = round((chain_pe_tot / max(chain_tot, 1.0)) * 100.0, 1)

        theta_asymmetry = {
            'leader': th_leader,
            'verdict': th_verdict,
            'insight': th_insight,
            'ce_pct': c_pct,
            'pe_pct': p_pct,
            'ce_day_inr': c_day_inr,
            'pe_day_inr': p_day_inr,
            'ratio': th_ratio,
            'diff_inr': diff_inr,
            'diff_pct': diff_pct,
            'chain_totals': {
                'ce_total_inr': chain_ce_tot,
                'pe_total_inr': chain_pe_tot,
                'ce_pct': chain_ce_pct,
                'pe_pct': chain_pe_pct,
            }
        }

        # ── Build response payload ───────────────────────────────────────────
        series_out = {'bsm': bsm_series}
        if heston_series is not None:
            series_out['heston'] = heston_series

        return jsonify({
            'ok':                   True,
            'spot':                 spot,
            'atm_strike':           atm_strike,
            'expected_move':        expected_move_pts,
            'iv_used':              round(default_iv, 2),
            'opt_type':             opt_type,
            'model':                model_req,
            'strikes':              strikes,
            'dte_steps':            dte_steps,
            'iv_per_strike':        {str(K): iv_per_strike[K] for K in strikes},
            'iv_source_per_strike': {str(K): iv_source_per_strike[K] for K in strikes},
            'ltp_per_strike':       {str(K): ltp_per_strike[K] for K in strikes},
            'series':               series_out,
            'strikes_analytics':    strikes_analytics,
            'atm_analytics':        atm_analytics,
            'theta_asymmetry':      theta_asymmetry,
            'normalized_scenarios': normalized_scenarios,
            'simulation_params': {
                'dt_min':   dt_min,
                'dt_days':  dt_days,
                'd_spot':   d_spot,
                'd_iv':     d_iv,
            }
        })


    except Exception as e:
        import traceback
        return jsonify({'ok': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500


@app.route('/health', methods=['GET'])
def health():
    """Quick liveness probe — returns spot, status, last tick time, and server time."""
    return jsonify({
        'ok':          True,
        'spot':        hub.latest_data.get('spot', 0),
        'status':      hub.latest_data.get('status', 'Unknown'),
        'last_update': hub.latest_data.get('last_update'),          # last Fyers tick HH:MM:SS
        'tick_count':  hub.latest_data.get('tick_count', 0),
        'server_time': datetime.now().strftime('%H:%M:%S'),          # live server clock
    })


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & PROFILES ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/config', methods=['GET'])
def get_config():
    """GET /api/config — returns active configuration and available profiles."""
    if not config:
        return jsonify({'ok': False, 'error': 'config module not loaded'}), 500
    try:
        active_cfg = dict(config._active)
        profiles = []
        try:
            cfg_file = config._CONFIG_PATH
            if cfg_file.exists():
                with open(cfg_file, 'r') as f:
                    raw = json.load(f)
                profiles = list(raw.get("profiles", {}).keys())
        except Exception:
            pass
        return jsonify({
            'ok': True,
            'config': active_cfg,
            'profiles': profiles,
            'active_profile': getattr(config, '_active_profile', 'default')
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500

@app.route('/api/config', methods=['PATCH', 'POST'])
def update_config():
    """PATCH/POST /api/config — update configuration values."""
    if not config:
        return jsonify({'ok': False, 'error': 'config module not loaded'}), 500
    try:
        data = request.get_json() or {}
        if not data:
            return jsonify({'ok': False, 'error': 'No data provided'}), 400
        config.save_config(data)
        return jsonify({
            'ok': True,
            'message': 'Configuration updated',
            'config': dict(config._active)
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500

@app.route('/api/config/profile/<profile_name>', methods=['POST'])
def switch_profile(profile_name):
    """POST /api/config/profile/<profile_name> — switch active profile (in-memory)."""
    if not config:
        return jsonify({'ok': False, 'error': 'config module not loaded'}), 500
    try:
        success = config.load_profile(profile_name)
        if success:
            return jsonify({
                'ok': True,
                'message': f'Switched to profile {profile_name}',
                'profile': profile_name,
                'config': dict(config._active)
            })
        else:
            return jsonify({
                'ok': False,
                'error': f'Profile "{profile_name}" not found or failed to load'
            }), 404
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# ADVANCED ECONOMETRIC VOLATILITY & STRANGLE SIZING ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

_econ_vol_cache: dict[str, Any] = {"data": None, "ts": 0.0}
_econ_vol_lock = threading.Lock()

def _get_cached_econometric_vol():
    """Returns cached econometric volatility metrics or recalculates if expired (>15s)."""
    global _econ_vol_cache
    now = time.time()
    with _econ_vol_lock:
        if _econ_vol_cache["data"] is not None and (now - _econ_vol_cache["ts"]) < 15.0:
            return _econ_vol_cache["data"]

    try:
        from RealizedVolEngine import RealizedVolEngine
        from calculations.AdvancedVolEngine import AdvancedVolEngine
        
        rv_engine = RealizedVolEngine()
        df_daily = rv_engine._fetch_daily_history(365)
        df_intraday = rv_engine._fetch_intraday_history()
        
        with hub.lock:
            spot = hub.latest_data.get("spot", 0.0)
        if spot <= 0:
            spot = rv_engine._get_spot()
            
        atm_iv = 0.0
        chain_opts: list[dict[str, Any]] = []
        with hub.lock:
            raw_opts = hub.latest_data.get("options", [])
            if isinstance(raw_opts, list):
                chain_opts = raw_opts
        if chain_opts and spot > 0:
            best_d = float('inf')
            for opt in chain_opts:
                if isinstance(opt, dict):
                    k = opt.get('strike_price', 0)
                    iv = opt.get('iv', 0)
                    if abs(k - spot) < best_d and iv > 0:
                        best_d = abs(k - spot)
                        atm_iv = iv * 100.0 if iv < 1.0 else iv
        if atm_iv <= 0:
            atm_iv = 13.5

        adv_engine = AdvancedVolEngine()
        res = adv_engine.analyze(df_daily, atm_iv=atm_iv, df_intraday=df_intraday)
        if not res or "semi_variance" not in res:
            raise ValueError("Insufficient daily history for econometric analysis")
        res["spot"] = spot
        res["atm_iv"] = atm_iv

        with _econ_vol_lock:
            _econ_vol_cache["data"] = res
            _econ_vol_cache["ts"] = now
        return res
    except Exception as e:
        return {
            "spot": 23300.0,
            "atm_iv": 13.5,
            "semi_variance": {"total_rv": 12.0, "rv_plus": 11.5, "rv_minus": 12.5, "rv_plus_pct": 46.0, "rv_minus_pct": 54.0, "vai": 0.08, "bias": "BALANCED", "interpretation": "Symmetric volatility"},
            "har_forecast": {"forecast_1d": 11.8, "forecast_5d": 11.2, "weights": {"beta_0": 2.1, "beta_d": 0.45, "beta_w": 0.25, "beta_m": 0.15}, "r_squared": 0.42, "residual_se": 1.8},
            "jump_decomposition": {"jump_ratio": 0.12, "jump_ratio_pct": 12.0, "jump_regime": "CONTINUOUS_FLOW", "action_badge": "STRUCTURAL_FLOW", "description": "Continuous volatility flow"},
            "forward_vrp": {"vrp_5d": 2.3, "verdict": "FAVORABLE_PREMIUM", "action": "NORMAL_STRANGLE_WRITING", "description": "Positive forward volatility risk premium"},
            "higher_moments": {"realized_skew": -0.15, "realized_kurtosis": 0.85, "tail_risk": "MESOKURTIC_NORMAL"},
            "error": str(e)
        }

@app.route('/api/volatility/econometric', methods=['GET'])
def api_volatility_econometric():
    """
    GET /api/volatility/econometric
    Returns Realized Semi-Variance (RV+, RV-), Corsi (2009) HAR forward forecast,
    Bipower jump decomposition, and Forward VRP.
    """
    try:
        data = _get_cached_econometric_vol()
        return jsonify({"ok": True, "data": data})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route('/api/strangle/sizing', methods=['GET'])
def api_strangle_sizing():
    """
    GET /api/strangle/sizing?capital=2000000
    Computes optimal strangle lot allocation, sizing multiplier, and leg distribution.
    """
    try:
        from calculations.StranglePositionSizer import StranglePositionSizer
        capital = float(request.args.get('capital', 2_000_000.0))
        vol_data = _get_cached_econometric_vol()

        spot = float(vol_data.get("spot", 23300.0))
        atm_iv = float(vol_data.get("atm_iv", 13.5))
        _fvrp_obj = vol_data.get("forward_vrp")
        forward_vrp = float(_fvrp_obj.get("vrp_5d", 2.0) if isinstance(_fvrp_obj, dict) else 2.0)
        _jump_obj = vol_data.get("jump_decomposition")
        jump_ratio = float(_jump_obj.get("jump_ratio", 0.10) if isinstance(_jump_obj, dict) else 0.10)
        _semi_obj = vol_data.get("semi_variance")
        vai = float(_semi_obj.get("vai", 0.0) if isinstance(_semi_obj, dict) else 0.0)

        gamma_flip: float | None = None
        try:
            with hub.lock:
                gf_raw = hub.latest_data.get("zero_gamma_level")
                if gf_raw is not None:
                    gamma_flip = float(gf_raw)
        except Exception:
            pass

        sizer = StranglePositionSizer()
        sizing = sizer.calculate_sizing(
            capital=capital,
            atm_iv=atm_iv,
            forward_vrp=forward_vrp,
            jump_ratio=jump_ratio,
            vai=vai,
            spot=spot,
            gamma_flip=gamma_flip
        )
        return jsonify({"ok": True, "sizing": sizing})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    hub.start()
    print(f"DataHub Real-Time server starting on {HOST}:{PORT} (Broadcast Mode: {BROADCAST_MODE})...")

    # ── Background Heston Calibrator ──────────────────────────────────
    try:
        from HestonCalibrator import HestonCalibrator
        _calibrator = HestonCalibrator(hub_cache, hub.fyers)
        _calibrator.start()
    except Exception as _e:
        print(f"[DataServer] HestonCalibrator could not start (non-fatal): {_e}")

    # ── Background GEX Refresher ───────────────────────────────────────
    threading.Thread(target=_gex_refresh_loop, args=(3,),
                     daemon=True, name="GEXRefresher").start()
    print("[DataServer] GEX refresh thread started (interval=3s).")

    app.run(host=HOST, port=PORT, debug=False, use_reloader=False)

