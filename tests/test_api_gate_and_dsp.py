import unittest
import json

class TestDataServerGateAndDspAPI(unittest.TestCase):
    def setUp(self):
        import DataServer
        DataServer.app.testing = True
        self.app = DataServer.app.test_client()

    def test_api_gate_endpoint(self):
        res = self.app.get('/api/gate')
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertIn('ok', data)
        self.assertIn('allow_trade', data)
        self.assertIn('regime', data)
        self.assertIn('reason', data)
        self.assertIn('s_flip', data)
        self.assertIn('net_vanna_cr', data)
        self.assertIn('net_charm_cr', data)

    def test_api_dsp_endpoint(self):
        res = self.app.get('/api/dsp')
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertIn('ok', data)
        self.assertIn('dominant_cycle', data)
        self.assertIn('cutoff_period', data)
        self.assertIn('super_smoother', data)
        self.assertIn('cog', data)
        self.assertIn('cog_signal', data)
        self.assertIn('dsp_trigger', data)

    def test_api_trade_status_endpoint(self):
        res = self.app.get('/api/trade/status')
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertTrue(data.get('ok'))
        self.assertIn('active_count', data)
        self.assertIn('trades', data)

    def test_api_trade_bracket_dispatch(self):
        # 1. Test VETO on Positive GEX Pinning
        veto_payload = {
            "setup": {
                "action": "BUY 24600 CE",
                "strike": 24600.0,
                "option_type": "CE",
                "entry_limit": 110.0,
                "sl_premium": 80.0,
                "t1_premium": 150.0,
                "dte": 35.0,
                "trade_allowed": False,
                "gate_reason": "Positive GEX Pinning"
            },
            "lots": 2,
            "paper_mode": True
        }
        res_v = self.app.post('/api/trade/bracket', json=veto_payload)
        self.assertEqual(res_v.status_code, 200)
        data_v = json.loads(res_v.data)
        self.assertFalse(data_v['ok'])
        self.assertEqual(data_v['status'], 'VETOED')

        # 2. Test Execution on Allowed Trade with GEX Wall Pegging
        ok_payload = {
            "setup": {
                "action": "BUY 24600 CE",
                "strike": 24600.0,
                "option_type": "CE",
                "entry_limit": 120.0,
                "sl_premium": 85.0,
                "t1_premium": 160.0,
                "dte": 35.0,
                "regime": "Short Gamma Expansion",
                "delta_exposure": 0.32,
                "gamma_exposure": 0.0003,
                "spot": 24500.0,
                "trade_allowed": True
            },
            "lots": 2,
            "structural_gex_wall": 24350.0,
            "gate_result": {"allow_trade": True, "regime": "Short Gamma Expansion"},
            "paper_mode": True
        }
        res_ok = self.app.post('/api/trade/bracket', json=ok_payload)
        self.assertEqual(res_ok.status_code, 200)
        data_ok = json.loads(res_ok.data)
        self.assertTrue(data_ok['ok'])
        self.assertEqual(data_ok['status'], 'PAPER_PLACED')
        self.assertIn('bracket_order', data_ok)
        bo = data_ok['bracket_order']
        self.assertEqual(bo['lots'], 2)
        self.assertEqual(bo['structural_gex_wall'], 24350.0)
        self.assertLess(bo['stop_loss'], 120.0)

if __name__ == '__main__':
    unittest.main()
