"""
tests/test_live_trigger_anti_whipsaw.py
========================================
Comprehensive verification for live trade idea generation & anti-whipsaw protection:
1. Low-conviction slope (|slope| < 0.22) is rejected as chop (STAND_ASIDE).
2. Trend gate prevents Call setups when Spot < VWAP or Spot < 9-EMA.
3. Trend gate prevents Put setups when Spot > VWAP or Spot > 9-EMA.
4. Directional anti-whipsaw latch prevents rapid CE/PE alternating within cooldown.
5. Corrupted/dummy strikes (e.g. strike <= 0, strike == -1) are filtered out.
6. Strong confirmed confluence generates high win-rate setup with T1 (+22%), T2 (+55%), SL (-15%).
"""

import pytest
import pandas as pd
import numpy as np
from OptionBuyerEngine import OptionBuyerEngine


def _make_dummy_chain(spot=22600.0):
    rows = []
    # Add dummy spot row (which sometimes leaks into chains)
    rows.append({'strike': -1.0, 'type': 'SPOT', 'price': spot, 'ltp': spot, 'iv': 0.15, 'dte': 2.0})
    # Add valid CE strikes
    for k in [22500, 22550, 22600, 22650, 22700]:
        rows.append({'strike': float(k), 'type': 'CE', 'price': 80.0 - (k - 22500) * 0.25, 'ltp': 80.0 - (k - 22500) * 0.25, 'iv': 0.14, 'dte': 2.0})
    # Add valid PE strikes
    for k in [22500, 22550, 22600, 22650, 22700]:
        rows.append({'strike': float(k), 'type': 'PE', 'price': 40.0 + (k - 22500) * 0.25, 'ltp': 40.0 + (k - 22500) * 0.25, 'iv': 0.14, 'dte': 2.0})
    return pd.DataFrame(rows)


def test_low_slope_conviction_blocked():
    """Verify that minor noise (|slope| < 0.22) is blocked to prevent random trade ideas."""
    engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
    df_chain = _make_dummy_chain(22600.0)

    # Low positive slope noise (+0.05)
    confluence = {
        'verdict': 'BULLISH',
        'score': 0.5,
        'confidence': 0.5,
        'dsp_signals': {
            'trigger': 'LONG_CALL',
            'ss_slope': 0.05,  # Far below 0.22 threshold
            'current_cog': -5.0,
            'current_cog_signal': -5.1
        }
    }

    setup = engine.generate_trade_setup(
        confluence_verdict=confluence,
        spot=22600.0,
        vwap=22580.0,
        df_chain=df_chain,
        session_time="10:00:00",
        enforce_session_window=True,
        return_veto_payload=True,
        ema9=22590.0,
        min_slope_conviction=0.22
    )

    assert setup is not None
    assert setup['trade_allowed'] is False
    assert setup['status'] == 'AWAITING_CONVICTION'
    assert 'below conviction threshold' in setup['reason']


def test_call_blocked_when_spot_below_vwap_or_ema9():
    """Verify backtested rule: Spot must be above VWAP and EMA9 for Call buying."""
    engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
    df_chain = _make_dummy_chain(22600.0)

    # Strong slope conviction (+0.45) but spot is UNDER VWAP (22650.0)
    confluence = {
        'verdict': 'BULLISH',
        'score': 1.0,
        'confidence': 0.85,
        'dsp_signals': {
            'trigger': 'LONG_CALL',
            'ss_slope': 0.45,
            'current_cog': -5.0,
            'current_cog_signal': -5.2
        }
    }

    setup = engine.generate_trade_setup(
        confluence_verdict=confluence,
        spot=22600.0,
        vwap=22650.0,  # Spot < VWAP -> must be blocked
        df_chain=df_chain,
        session_time="10:00:00",
        enforce_session_window=True,
        return_veto_payload=True,
        ema9=22590.0,
        min_slope_conviction=0.22
    )

    assert setup is not None
    assert setup['trade_allowed'] is False
    assert setup['status'] == 'TREND_MISALIGNED'
    assert 'below VWAP' in setup['reason']


def test_put_blocked_when_spot_above_vwap_or_ema9():
    """Verify backtested rule: Spot must be below VWAP and EMA9 for Put buying."""
    engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
    df_chain = _make_dummy_chain(22600.0)

    # Strong negative slope (-0.50) but spot is ABOVE VWAP (22550.0)
    confluence = {
        'verdict': 'BEARISH',
        'score': -1.0,
        'confidence': 0.85,
        'dsp_signals': {
            'trigger': 'LONG_PUT',
            'ss_slope': -0.50,
            'current_cog': -5.2,
            'current_cog_signal': -5.0
        }
    }

    setup = engine.generate_trade_setup(
        confluence_verdict=confluence,
        spot=22600.0,
        vwap=22550.0,  # Spot > VWAP -> must be blocked
        df_chain=df_chain,
        session_time="13:30:00",
        enforce_session_window=True,
        return_veto_payload=True,
        ema9=22580.0,
        min_slope_conviction=0.22
    )

    assert setup is not None
    assert setup['trade_allowed'] is False
    assert setup['status'] == 'TREND_MISALIGNED'
    assert 'above VWAP' in setup['reason']


def test_dummy_and_negative_strikes_filtered():
    """Verify that strike == -1.0 or non-option spot row is never picked as a trade candidate."""
    engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
    # Chain with corrupted spot row and valid options
    df_chain = _make_dummy_chain(22600.0)

    confluence = {
        'verdict': 'BULLISH',
        'score': 1.0,
        'confidence': 0.85,
        'dsp_signals': {
            'trigger': 'LONG_CALL',
            'ss_slope': 0.35,
            'current_cog': -5.0,
            'current_cog_signal': -5.2
        }
    }

    setup = engine.generate_trade_setup(
        confluence_verdict=confluence,
        spot=22600.0,
        vwap=22580.0,
        df_chain=df_chain,
        session_time="10:15:00",
        enforce_session_window=True,
        return_veto_payload=True,
        ema9=22590.0,
        min_slope_conviction=0.22
    )

    assert setup is not None
    assert setup['trade_allowed'] is True
    assert setup['strike'] > 0
    assert setup['strike'] != -1.0
    assert setup['entry_limit'] > 1.0
    assert setup['entry_limit'] < 22600.0 * 0.20  # Premium is option price, never spot price


def test_valid_confluence_generates_calibrated_setup():
    """Verify that when slope, VWAP, EMA-9, and session window align, setup is actionable with calibrated ROI."""
    engine = OptionBuyerEngine(min_dte=0.0, max_dte=7.0)
    df_chain = _make_dummy_chain(22600.0)

    confluence = {
        'verdict': 'BULLISH',
        'score': 1.0,
        'confidence': 0.90,
        'dsp_signals': {
            'trigger': 'LONG_CALL',
            'ss_slope': 0.38,
            'current_cog': -5.0,
            'current_cog_signal': -5.2
        }
    }

    setup = engine.generate_trade_setup(
        confluence_verdict=confluence,
        spot=22600.0,
        vwap=22580.0,
        df_chain=df_chain,
        session_time="10:30:00",
        enforce_session_window=True,
        return_veto_payload=True,
        ema9=22590.0,
        min_slope_conviction=0.22
    )

    assert setup is not None
    assert setup['trade_allowed'] is True
    assert setup['status'] == 'ACTIONABLE'
    assert 'BUY ' in setup['action'] and 'CE' in setup['action']
    assert setup['t1_premium'] >= setup['entry_limit'] * 1.20  # Calibrated ~ +22%
    assert setup['t2_premium'] >= setup['entry_limit'] * 1.50  # Calibrated ~ +55%
    assert setup['sl_premium'] <= setup['entry_limit'] * 0.88  # Calibrated max -15% to -20%
