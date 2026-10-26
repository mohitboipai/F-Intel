import os
from dotenv import load_dotenv
from FyersAuth import FyersAuthenticator

load_dotenv()

TOKEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "access_token.txt")
_fyers_instance = None

def is_token_valid() -> bool:
    """Quick validation check against Fyers API."""
    token = get_access_token()
    if not token:
        return False
    app_id = os.getenv("FYERS_APP_ID")
    if not app_id:
        return False
    try:
        from fyers_apiv3 import fyersModel
        fyers = fyersModel.FyersModel(client_id=app_id, token=token, log_path=".")
        res = fyers.get_profile()
        if isinstance(res, dict) and res.get('s') == 'ok':
            return True
        return False
    except Exception:
        return False

def get_fyers_instance(force_new=False):
    global _fyers_instance
    if _fyers_instance is not None and not force_new:
        return _fyers_instance

    app_id = os.getenv("FYERS_APP_ID")
    secret_id = os.getenv("FYERS_SECRET_ID")
    redirect_uri = os.getenv("FYERS_REDIRECT_URI", "http://127.0.0.1:3000/callback")
    
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("CI"):
        return None

    if not app_id or not secret_id:
        print("Error: Missing FYERS_APP_ID or FYERS_SECRET_ID in .env file.")
        return None

    if force_new and os.path.exists(TOKEN_FILE):
        try:
            os.remove(TOKEN_FILE)
        except Exception:
            pass

    try:
        auth = FyersAuthenticator(app_id, secret_id, redirect_uri, token_file=TOKEN_FILE)
        _fyers_instance = auth.get_fyers_instance()
        if not _fyers_instance:
            print("Authentication Failed: Could not get Fyers instance.")
        return _fyers_instance
    except Exception as e:
        print(f"Error initializing FyersAuthenticator: {e}")
        return None

def get_access_token():
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    return None

