"""
test_multi_user_isolation.py
─────────────────────────────
Verifies that:
  1. Different users have completely isolated paper portfolios.
  2. One user's deployed trade is not visible or editable by another user.
  3. Wizard recommendations are partitioned by user.
  4. /api/workspace/info correctly returns the caller's workspace identity.
  5. Live order execution (/api/trade/bracket) is blocked in BROADCAST_MODE.
"""

import pytest
import json
import os
import shutil
from DataServer import app
from PortfolioManager import get_user_portfolio_manager
from WizardHistoryManager import get_user_wizard_manager


@pytest.fixture(autouse=True)
def clean_test_users():
    from PortfolioManager import _portfolio_instances
    from WizardHistoryManager import _wizard_instances
    _portfolio_instances.clear()
    _wizard_instances.clear()
    test_dirs = [
        os.path.join("data", "users", "test_alice"),
        os.path.join("data", "users", "test_bob")
    ]
    for d in test_dirs:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)
    yield
    _portfolio_instances.clear()
    _wizard_instances.clear()
    for d in test_dirs:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)


def test_portfolio_manager_user_isolation():
    mgr_alice = get_user_portfolio_manager("test_alice")
    mgr_bob = get_user_portfolio_manager("test_bob")

    assert mgr_alice is not mgr_bob

    # Alice deploys an Iron Condor
    legs_alice = [
        {"action": "SELL", "opt_type": "CE", "strike": 24500, "price": 50.0, "lots": 1, "iv": 0.15},
        {"action": "BUY", "opt_type": "CE", "strike": 24600, "price": 20.0, "lots": 1, "iv": 0.15}
    ]
    pos_alice = mgr_alice.deploy("Alice Iron Condor", legs_alice, 24400.0)

    # Bob's active portfolio should be empty
    assert len(mgr_bob.data["active"]) == 0
    assert len(mgr_alice.data["active"]) == 1
    assert mgr_alice.data["active"][0]["id"] == pos_alice["id"]

    # Bob deploys a Bull Put Spread
    legs_bob = [
        {"action": "SELL", "opt_type": "PE", "strike": 24200, "price": 40.0, "lots": 1, "iv": 0.15},
        {"action": "BUY", "opt_type": "PE", "strike": 24100, "price": 15.0, "lots": 1, "iv": 0.15}
    ]
    pos_bob = mgr_bob.deploy("Bob Bull Put Spread", legs_bob, 24400.0)

    # Verify each has only their own position
    assert len(mgr_alice.data["active"]) == 1
    assert mgr_alice.data["active"][0]["name"] == "Alice Iron Condor"

    assert len(mgr_bob.data["active"]) == 1
    assert mgr_bob.data["active"][0]["name"] == "Bob Bull Put Spread"


def test_api_portfolio_http_isolation():
    client = app.test_client()

    # 1. Alice deploys trade via HTTP
    res_deploy_a = client.post(
        '/api/portfolio/deploy',
        headers={'X-User-Id': 'test_alice'},
        json={
            'name': 'Alice HTTP Strat',
            'legs': [{'action': 'BUY', 'opt_type': 'CE', 'strike': 24400, 'price': 100, 'lots': 1, 'iv': 0.15}]
        }
    )
    assert res_deploy_a.status_code == 200
    data_a = res_deploy_a.get_json()
    assert data_a['ok'] is True
    pos_id_a = data_a['position']['id']

    # 2. Bob checks status via HTTP -> must see 0 active positions
    res_status_b = client.get('/api/portfolio/status', headers={'X-User-Id': 'test_bob'})
    assert res_status_b.status_code == 200
    data_b = res_status_b.get_json()
    assert len(data_b['portfolio']['active']) == 0

    # 3. Alice checks status via HTTP -> must see her 1 position
    res_status_a = client.get('/api/portfolio/status', headers={'X-User-Id': 'test_alice'})
    assert res_status_a.status_code == 200
    data_a_status = res_status_a.get_json()
    assert len(data_a_status['portfolio']['active']) == 1
    assert data_a_status['portfolio']['active'][0]['id'] == pos_id_a

    # 4. Bob tries to exit Alice's position -> must return 404 (Position not found)
    res_exit_b = client.post(
        '/api/portfolio/exit',
        headers={'X-User-Id': 'test_bob'},
        json={'id': pos_id_a}
    )
    assert res_exit_b.status_code == 404

    # 5. Alice exits her own position -> must succeed
    res_exit_a = client.post(
        '/api/portfolio/exit',
        headers={'X-User-Id': 'test_alice'},
        json={'id': pos_id_a}
    )
    assert res_exit_a.status_code == 200
    assert res_exit_a.get_json()['ok'] is True


def test_wizard_history_user_isolation():
    client = app.test_client()

    wiz_a = get_user_wizard_manager("test_alice")
    wiz_b = get_user_wizard_manager("test_bob")

    wiz_a.add_recommendation("Alice Custom Strat", [], "Alice Rationale", 88.5)

    res_a = client.get('/api/wizard/history', headers={'X-User-Id': 'test_alice'})
    res_b = client.get('/api/wizard/history', headers={'X-User-Id': 'test_bob'})

    data_a = res_a.get_json()
    data_b = res_b.get_json()

    assert len(data_a['history']) >= 1
    assert data_a['history'][-1]['strategy'] == "Alice Custom Strat"
    assert len(data_b['history']) == 0


def test_workspace_info_endpoint():
    client = app.test_client()

    res = client.get('/api/workspace/info', headers={'X-User-Id': 'desk_alpha'})
    assert res.status_code == 200
    data = res.get_json()
    assert data['ok'] is True
    assert data['user_id'] == 'desk_alpha'
    assert 'broadcast_mode' in data
    assert 'port' in data


def test_broadcast_mode_blocks_live_orders():
    client = app.test_client()

    # Try to dispatch a real money bracket order (paper_mode=False)
    res = client.post(
        '/api/trade/bracket',
        headers={'X-User-Id': 'test_alice'},
        json={'setup': {}, 'lots': 1, 'paper_mode': False}
    )
    # In BROADCAST_MODE=True, must be rejected with 403 Forbidden
    assert res.status_code == 403
    data = res.get_json()
    assert data['ok'] is False
    assert "Live broker execution is disabled in Broadcast Mode" in data['error']
