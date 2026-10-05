import pytest
from unittest.mock import MagicMock
from datetime import datetime
import DataServer
from DataServer import DataHub, SYMBOL

def test_on_ticks_single_dict_fyers_payload():
    hub = DataHub()
    hub.broadcast = MagicMock()
    
    # Payload as received directly from FyersDataSocket on_message callback
    tick = {'ltp': 23071.8, 'symbol': SYMBOL, 'type': 'if'}
    hub.on_ticks(tick)
    
    assert hub.latest_data['spot'] == 23071.8
    assert hub.latest_data['tick_count'] == 1
    assert hub.latest_data['last_update'] != ''
    assert hub.broadcast.called
    broadcast_arg = hub.broadcast.call_args[0][0]
    assert broadcast_arg['type'] == 'tick'
    assert broadcast_arg['spot'] == 23071.8

def test_on_ticks_list_payload():
    hub = DataHub()
    hub.broadcast = MagicMock()
    
    ticks = [
        {'ltp': 23072.5, 'symbol': SYMBOL, 'type': 'if'},
        {'ltp': 23073.0, 'symbol': SYMBOL, 'type': 'if'}
    ]
    hub.on_ticks(ticks)
    
    assert hub.latest_data['spot'] == 23073.0
    assert hub.latest_data['tick_count'] == 2
    assert hub.broadcast.call_count == 2

def test_on_ticks_ignores_auth_and_non_symbol_messages():
    hub = DataHub()
    hub.broadcast = MagicMock()
    
    # Auth message
    hub.on_ticks({'type': 'cn', 'code': 200, 'message': 'Authentication done', 's': 'ok'})
    assert hub.latest_data['tick_count'] == 0
    assert hub.latest_data['spot'] == 0.0
    
    # Lite mode message
    hub.on_ticks({'type': 'lit', 'code': 200, 'message': 'Lite Mode On', 's': 'ok'})
    assert hub.latest_data['tick_count'] == 0
    
    # Different symbol
    hub.on_ticks({'ltp': 500.0, 'symbol': 'NSE:SBIN-EQ', 'type': 'sf'})
    assert hub.latest_data['tick_count'] == 0
    assert hub.latest_data['spot'] == 0.0
    assert not hub.broadcast.called

def test_on_ticks_supports_lp_fallback():
    hub = DataHub()
    hub.broadcast = MagicMock()
    
    hub.on_ticks({'lp': 23080.0, 'symbol': SYMBOL})
    assert hub.latest_data['spot'] == 23080.0
    assert hub.latest_data['tick_count'] == 1

def test_on_ticks_guards_zero_and_negative():
    hub = DataHub()
    hub.latest_data['spot'] = 23000.0
    hub.broadcast = MagicMock()
    
    hub.on_ticks({'ltp': 0.0, 'symbol': SYMBOL})
    assert hub.latest_data['spot'] == 23000.0
    assert hub.latest_data['tick_count'] == 0
    
    hub.on_ticks({'ltp': -10.0, 'symbol': SYMBOL})
    assert hub.latest_data['spot'] == 23000.0
    assert hub.latest_data['tick_count'] == 0
    assert not hub.broadcast.called

def test_on_ticks_resilient_to_malformed_inputs():
    hub = DataHub()
    hub.broadcast = MagicMock()
    
    # String or unexpected types
    hub.on_ticks("unexpected string")
    assert hub.latest_data['tick_count'] == 0
    
    hub.on_ticks([None, 12345, "invalid", {'ltp': 23090.0, 'symbol': SYMBOL}])
    assert hub.latest_data['spot'] == 23090.0
    assert hub.latest_data['tick_count'] == 1

def test_chain_index_row_spot_fallback():
    # Verify option chain response structure fallback
    chain = {
        'optionsChain': [
            {'symbol': SYMBOL, 'strike_price': -1, 'ltp': 23095.5},
            {'symbol': 'NSE:NIFTY26SEP23000CE', 'strike_price': 23000, 'ltp': 150.0, 'option_type': 'CE'}
        ]
    }
    opts = chain.get("optionsChain", [])
    
    # Extract index row
    extracted_spot = None
    for opt in opts[:3]:
        if opt.get("symbol") == SYMBOL or opt.get("strike_price") == -1:
            cand = opt.get("ltp")
            if cand and float(cand) > 0:
                extracted_spot = float(cand)
                break
    assert extracted_spot == 23095.5
    
    # Verify normalization excludes strike <= 0
    norm_opts = []
    for o in opts:
        stk = int(o.get("strike_price", 0))
        if stk <= 0:
            continue
        norm_opts.append({'strike': stk, 'ltp': o.get('ltp')})
    assert len(norm_opts) == 1
    assert norm_opts[0]['strike'] == 23000
