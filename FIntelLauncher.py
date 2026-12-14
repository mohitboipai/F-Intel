"""
FIntelLauncher.py — Single entry point for the F-Intel Options Intelligence Platform.

Replaces start_analyzer.ps1.

Launch order:
  1. Splash screen + logger init
  2. Expiry input → fintel_session.json
  3. DataServer.py   (piped, background daemon thread reads stdout)
  4. start_tunnel.py (piped, background daemon thread extracts URL)
  5. VolatilityAnalyzer.py (interactive — NOT piped)
  6. Process-monitor daemon loop
  7. Graceful shutdown + session summary

PyInstaller notes
-----------------
When packaged as a .exe via PyInstaller (--onefile), __file__ may point inside a
temporary extraction directory (_MEIPASS).  The *project root* (where DataServer.py
lives) is the directory that contains the .exe, i.e. the parent of sys.executable.
We detect this at runtime and set PROJECT_ROOT accordingly.
"""
import sys

# Ensure stdout can print Unicode (like ✓) on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')  # type: ignore
    except AttributeError:
        pass
import os
import subprocess
import threading
import json
import datetime
import time
import re
import pathlib
import socket
import urllib.request

import colorama
from colorama import Fore, Style

import FIntelLogger

# ──────────────────────────────────────────────────────────────────────────────
# COLORAMA INIT
# ──────────────────────────────────────────────────────────────────────────────
colorama.init(autoreset=True)

# ──────────────────────────────────────────────────────────────────────────────
# PROJECT ROOT RESOLUTION
# When running as a .py script: parent of this file.
# When running as a PyInstaller .exe (--onefile): parent of sys.executable,
# because __file__ points into _MEIPASS (temp extraction dir).
# ──────────────────────────────────────────────────────────────────────────────
if getattr(sys, "frozen", False):
    # Packaged .exe — project root is the folder containing the .exe
    PROJECT_ROOT: pathlib.Path = pathlib.Path(sys.executable).parent.resolve()
else:
    PROJECT_ROOT = pathlib.Path(__file__).parent.resolve()

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _resolve_python_exe() -> pathlib.Path:
    """Resolve the project virtualenv Python interpreter with safe fallbacks."""
    candidates = [
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    if not getattr(sys, "frozen", False) and sys.executable:
        return pathlib.Path(sys.executable)
    return candidates[0]


PYTHON_EXE: pathlib.Path = _resolve_python_exe()

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS — coloured printing
# ──────────────────────────────────────────────────────────────────────────────

def _cyan(text: str) -> str:
    return f"{Style.BRIGHT}{Fore.CYAN}{text}{Style.RESET_ALL}"

def _yellow(text: str) -> str:
    return f"{Style.BRIGHT}{Fore.YELLOW}{text}{Style.RESET_ALL}"

def _green(text: str) -> str:
    return f"{Style.BRIGHT}{Fore.GREEN}{text}{Style.RESET_ALL}"

def _red(text: str) -> str:
    return f"{Style.BRIGHT}{Fore.RED}{text}{Style.RESET_ALL}"

def _white(text: str) -> str:
    return f"{Style.BRIGHT}{Fore.WHITE}{text}{Style.RESET_ALL}"

def _dim(text: str) -> str:
    return f"{Style.DIM}{Fore.WHITE}{text}{Style.RESET_ALL}"

def _bright_yellow(text: str) -> str:
    return f"{Style.BRIGHT}{Fore.YELLOW}{text}{Style.RESET_ALL}"


def _popen(script_name: str) -> subprocess.Popen:
    """Launch a script with piped stdout/stderr, UTF-8, line-buffered."""
    return subprocess.Popen(
        [str(PYTHON_EXE), "-u", script_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=str(PROJECT_ROOT),
        bufsize=1,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _start_stream_thread(process: subprocess.Popen, source: str,
                          url_callback=None) -> threading.Thread:
    t = threading.Thread(
        target=FIntelLogger.stream_to_log,
        args=(process, source),
        kwargs={"url_callback": url_callback},
        daemon=True,
    )
    t.start()
    return t


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — SPLASH SCREEN
# ──────────────────────────────────────────────────────────────────────────────

def _step1_splash(session_ts: str):
    os.system("cls" if os.name == "nt" else "clear")

    banner = (
        "╔═══════════════════════════════════════════════════╗\n"
        "║          F-INTEL  ◆  OPTIONS INTELLIGENCE         ║\n"
        "║             NIFTY Real-Time Platform              ║\n"
        "╚═══════════════════════════════════════════════════╝"
    )
    print(_cyan(banner))
    print(_cyan(f"  Session: {session_ts}"))
    print()

    local_url = "http://127.0.0.1:8082/"
    inner = local_url.center(58)
    box = (
        "╔══════════════════════════════════════════════════════════╗\n"
        "║             LOCAL DASHBOARD URL                          ║\n"
        "╠══════════════════════════════════════════════════════════╣\n"
        f"║   {inner}   ║\n"
        "╚══════════════════════════════════════════════════════════╝"
    )
    print(_cyan(box))
    print(_bright_yellow(f"  ► Live Dashboard : {local_url}"))
    print(_bright_yellow(f"  ► Backtest Studio: {local_url}builder"))
    print()

    print(_dim("  Initializing logger and log directory..."))

    FIntelLogger.cleanup_old_logs(7)

    launcher_log = FIntelLogger.get_logger("Launcher")
    launcher_log.info("Launcher started")
    return launcher_log


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — EXPIRY INPUT
# ──────────────────────────────────────────────────────────────────────────────

_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def _prompt_date(label: str, default: str = "", min_date: datetime.date | None = None) -> str:
    """Loop until a valid YYYY-MM-DD date is entered. Pressing Enter accepts default if provided."""
    prompt_suffix = f" [{default}]" if default else ""
    while True:
        try:
            raw = input(f"  {label}{prompt_suffix}: ").strip()
        except EOFError:
            if default:
                return default
            raise
        if not raw and default:
            candidate = default
        elif _DATE_RE.match(raw):
            candidate = raw
        else:
            print(_red("  Invalid date. Use YYYY-MM-DD format."))
            continue

        try:
            parsed = datetime.date.fromisoformat(candidate)
        except ValueError:
            print(_red("  Invalid calendar date. Use YYYY-MM-DD format."))
            continue

        if min_date and parsed < min_date:
            print(_red(f"  Date {candidate} is earlier than {min_date.isoformat()}. Please enter a valid date."))
            if not raw:
                default = ""
                prompt_suffix = ""
            continue
        return candidate


def _step2_expiry(launcher_log) -> tuple[str, str]:
    print()
    print(_white("─── Session Configuration ───"))
    print()

    today = datetime.date.today()
    def_near, def_far = "", ""
    try:
        session_path = PROJECT_ROOT / "fintel_session.json"
        if session_path.exists():
            saved = json.loads(session_path.read_text(encoding="utf-8"))
            saved_near = saved.get("near_expiry", "")
            saved_far = saved.get("far_expiry", "")
            if _DATE_RE.match(saved_near) and datetime.date.fromisoformat(saved_near) >= today:
                def_near = saved_near
            elif saved_near:
                print(_yellow(f"  ⚠ Saved Near Expiry ({saved_near}) has already passed — please enter a new one."))
            if _DATE_RE.match(saved_far) and datetime.date.fromisoformat(saved_far) >= today:
                def_far = saved_far
            elif saved_far:
                print(_yellow(f"  ⚠ Saved Far Expiry ({saved_far}) has already passed — please enter a new one."))
    except Exception:
        pass

    near_env = os.getenv("NEAR_EXPIRY", "").strip()
    far_env  = os.getenv("FAR_EXPIRY", "").strip()
    if near_env and far_env:
        near, far = near_env, far_env
        print(_dim(f"  Loaded expiries from environment variables (headless VPS mode)."))
    else:
        near = _prompt_date("Near Expiry (weekly,  YYYY-MM-DD)", default=def_near, min_date=today)
        near_date = datetime.date.fromisoformat(near)
        far  = _prompt_date("Far  Expiry (monthly, YYYY-MM-DD)", default=def_far, min_date=near_date)

    print()
    print(_green(f"  ✓ Expiries set — Near: {near}  Far: {far}"))

    session_data = {
        "near_expiry":   near,
        "far_expiry":    far,
        "session_start": datetime.datetime.now().isoformat(),
        "tunnel_url":    None,
    }
    session_path = PROJECT_ROOT / "fintel_session.json"
    session_path.write_text(json.dumps(session_data, indent=2), encoding="utf-8")

    launcher_log.info(f"Near expiry: {near}")
    launcher_log.info(f"Far expiry:  {far}")
    launcher_log.info("fintel_session.json written")

    return near, far


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2.5 — FYERS MARKET AUTHENTICATION
# ──────────────────────────────────────────────────────────────────────────────

def _is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0
    except Exception:
        return False


def _free_port(port: int, launcher_log) -> None:
    """If port is occupied by an orphaned process, terminate it to ensure clean binding."""
    if not _is_port_in_use(port):
        return
    launcher_log.warning(f"Port {port} is occupied. Cleaning up orphaned process...")
    print(_bright_yellow(f"  ⚠ Port {port} is active. Terminating orphaned process..."))
    try:
        if os.name == "nt":
            res = subprocess.run(
                f'netstat -ano | findstr :{port}',
                shell=True,
                capture_output=True,
                text=True,
                errors='replace',
            )
            if res.returncode != 0 or not res.stdout.strip():
                return
            pids = set()
            for line in res.stdout.strip().splitlines():
                parts = line.strip().split()
                if len(parts) >= 5 and "LISTENING" in parts[3].upper() and parts[1].endswith(f":{port}"):
                    try:
                        pids.add(int(parts[4]))
                    except ValueError:
                        pass
            current_pid = os.getpid()
            for pid in pids:
                if pid != current_pid and pid > 0:
                    launcher_log.info(f"Terminating orphaned process tree PID={pid} holding port {port}")
                    subprocess.run(f"taskkill /F /T /PID {pid}", shell=True, capture_output=True)
            time.sleep(1)
        else:
            subprocess.run(f"fuser -k {port}/tcp", shell=True, capture_output=True)
            time.sleep(1)
    except Exception as e:
        launcher_log.error(f"Error freeing port {port}: {e}")


def _step_auth(launcher_log) -> bool:
    """Validate or perform Fyers OAuth authentication BEFORE launching child processes."""
    print()
    print(_white("─── Fyers Market Authentication ───"))

    _free_port(3000, launcher_log)

    try:
        from fyers_auth_manager import is_token_valid, get_fyers_instance
        print(_dim("  Checking Fyers API access token..."))
        if is_token_valid():
            print(_green("  ✓ Fyers access token is active and valid."))
            launcher_log.info("Fyers token is active and valid.")
            return True

        print(_bright_yellow("  ⚠ Fyers token is expired or missing."))
        print(_yellow("  Launching browser for daily Fyers OAuth authentication..."))
        print(_dim("  Complete login in your browser; token will be captured automatically."))

        fyers = get_fyers_instance(force_new=True)
        if fyers:
            print(_green("  ✓ Fyers authentication successful! Token saved."))
            launcher_log.info("Fyers authenticated successfully via OAuth.")
            return True
        else:
            print(_red("  ✗ Fyers authentication was not completed."))
            launcher_log.error("Fyers authentication failed.")
            return False
    except Exception as e:
        print(_red(f"  ✗ Error during Fyers authentication: {e}"))
        launcher_log.error(f"Fyers authentication exception: {e}")
        return False


def _wait_for_dataserver(timeout: int = 15) -> bool:
    """Wait for DataHub to respond on /status."""
    start_t = time.time()
    while time.time() - start_t < timeout:
        try:
            req = urllib.request.Request("http://127.0.0.1:8082/status", headers={"User-Agent": "FIntelLauncher"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — DATASERVER
# ──────────────────────────────────────────────────────────────────────────────

def _step3_dataserver(launcher_log) -> subprocess.Popen:
    print()
    print(_yellow("  [1/2] Starting DataHub (DataServer.py)..."))

    if _is_port_in_use(8082):
        _free_port(8082, launcher_log)

    ds = _popen("DataServer.py")
    _start_stream_thread(ds, "DataServer")

    print(_green(f"  ✓ DataHub launched (PID: {ds.pid})"))
    launcher_log.info(f"DataServer launched PID={ds.pid}")

    print(_dim("  Waiting for DataHub to initialize and start streaming..."))
    if _wait_for_dataserver(15):
        print(_green("  ✓ DataHub online and streaming on http://127.0.0.1:8082/"))
    else:
        print(_dim("  DataHub initializing in background..."))

    return ds


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — VOLATILITY ANALYZER (interactive — no stdout pipe)
# ──────────────────────────────────────────────────────────────────────────────

def _step4_analyzer(launcher_log) -> subprocess.Popen:
    print()
    print(_yellow("  [2/2] Starting Volatility Analyzer (VolatilityAnalyzer.py)..."))
    print(_dim("  " + "─" * 55))
    print(_green("  ✓ Expiries synchronized automatically from fintel_session.json"))
    print()

    if _is_port_in_use(8081):
        _free_port(8081, launcher_log)

    va = subprocess.Popen(
        [str(PYTHON_EXE), "VolatilityAnalyzer.py"],
        cwd=str(PROJECT_ROOT),
    )
    launcher_log.info(f"VolatilityAnalyzer launched PID={va.pid}")
    return va


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — PROCESS MONITOR LOOP
# ──────────────────────────────────────────────────────────────────────────────

def _step5_monitor(ds_proc_ref: list, va_proc: subprocess.Popen, launcher_log) -> None:
    """Run in a daemon thread. Monitors process health every 5 s.

    ds_proc_ref is a mutable list [ds_process] so we can update the reference
    inside the thread when DataServer is restarted.
    """
    restart_timestamps: list[float] = []
    max_restarts_window = 3
    window_secs = 300.0  # 5 minutes

    while not _shutdown_event.wait(5):
        # ── VolatilityAnalyzer exit → clean shutdown ──────────────────────────
        code = va_proc.poll()
        if code is not None:
            if code != 0:
                launcher_log.warning(f"VolatilityAnalyzer exited with code {code}")
                print(_red(f"\n  ✗ Volatility Analyzer terminated (exit code {code})."))
            _shutdown_event.set()
            break

        # ── DataServer health ─────────────────────────────────────────────────
        ds = ds_proc_ref[0]
        if ds.poll() is not None and not _shutdown_event.is_set():
            now = time.time()
            restart_timestamps = [t for t in restart_timestamps if now - t < window_secs]

            if len(restart_timestamps) < max_restarts_window:
                launcher_log.critical("DataServer exited unexpectedly. Attempting restart.")
                print(_red("  ✗ DataHub crashed! Restarting..."))
                if _is_port_in_use(8082):
                    _free_port(8082, launcher_log)
                new_ds = _popen("DataServer.py")
                _start_stream_thread(new_ds, "DataServer")
                ds_proc_ref[0] = new_ds
                restart_timestamps.append(now)
                print(_green(f"  ✓ DataHub restarted (PID: {new_ds.pid})"))
                launcher_log.info(f"DataServer restarted PID={new_ds.pid}")
            else:
                launcher_log.critical("DataServer crashed repeatedly within 5 minutes. Manual intervention required.")
                print(_red("  ✗ DataHub crashed repeatedly. Manual intervention required."))
                _shutdown_event.set()
                break


# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 — GRACEFUL SHUTDOWN
# ──────────────────────────────────────────────────────────────────────────────

def _terminate_proc(proc: subprocess.Popen | None, label: str, launcher_log) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(f"taskkill /F /T /PID {proc.pid}", shell=True, capture_output=True)
        else:
            proc.terminate()
            proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        launcher_log.warning(f"{label} did not terminate in 3 s — killing.")
        proc.kill()
    except Exception as e:
        launcher_log.warning(f"Error terminating {label}: {e}")


def _step6_shutdown(ds_proc_ref: list, va_proc: subprocess.Popen | None, launcher_log) -> None:
    _shutdown_event.set()
    print()
    print(_cyan("─── Shutting down F-Intel... ───"))

    _terminate_proc(va_proc, "VolatilityAnalyzer", launcher_log)
    _terminate_proc(ds_proc_ref[0], "DataServer", launcher_log)

    summary = FIntelLogger.get_session_summary()
    lc = summary["lines_logged"]

    w = 46
    row = lambda s: f"║  {s:<{w - 2}}║"
    box = "\n".join([
        "╔" + "═" * w + "╗",
        "║" + "SESSION SUMMARY".center(w) + "║",
        "╠" + "═" * w + "╣",
        row(f"Started : {summary['session_start'][:19]}"),
        row(f"Log Dir : {str(summary['log_dir'])[-32:]}"),
        row(f"Lines   : DataServer: {lc.get('DataServer', 0)}"),
        row(f"          Analyzer  : {lc.get('Analyzer', 0)}"),
        row(f"Metrics : {summary['metrics_captured']} captured"),
        "╚" + "═" * w + "╝",
    ])
    print()
    print(_cyan(box))
    print()

    launcher_log.info("Launcher shutdown complete.")


# ──────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL SHUTDOWN EVENT (set by monitor thread when VA exits)
# ──────────────────────────────────────────────────────────────────────────────
_shutdown_event = threading.Event()


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    session_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Step 1 — splash
    launcher_log = _step1_splash(session_ts)

    # Initial port cleanup for platform ports
    for p in (3000, 8081, 8082):
        if _is_port_in_use(p):
            _free_port(p, launcher_log)

    # Step 2 — expiry input
    _step2_expiry(launcher_log)

    # Step 2.5 — Fyers Authentication
    if not _step_auth(launcher_log):
        print(_red("\n  Aborting startup: Fyers authentication is required to stream live market data."))
        sys.exit(1)

    # Step 3 — DataServer
    ds_proc = _step3_dataserver(launcher_log)
    ds_proc_ref: list = [ds_proc]  # mutable ref for monitor thread

    # Step 4 — VolatilityAnalyzer (interactive)
    va_proc = _step4_analyzer(launcher_log)

    # Step 5 — Monitor (daemon thread)
    monitor_thread = threading.Thread(
        target=_step5_monitor,
        args=(ds_proc_ref, va_proc, launcher_log),
        daemon=True,
    )
    monitor_thread.start()

    try:
        # Wait until VolatilityAnalyzer exits (signalled by monitor thread)
        _shutdown_event.wait()
    except KeyboardInterrupt:
        print("\n  Shutdown requested by user (Ctrl+C).")
        launcher_log.info("Shutdown requested via KeyboardInterrupt.")

    # Step 6 — Graceful shutdown
    _step6_shutdown(ds_proc_ref, va_proc, launcher_log)

    sys.exit(0)


if __name__ == "__main__":
    main()
