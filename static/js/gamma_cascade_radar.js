/**
 * static/js/gamma_cascade_radar.js
 * ═══════════════════════════════════════════════════════════════════════════
 * F-INTEL: DYNAMIC 0 DTE GAMMA CASCADE & RUNAWAY RADAR CONTROLLER
 * ═══════════════════════════════════════════════════════════════════════════
 * Renders the Spot → Gamma → Rebalance feedback loop:
 * 1. Supercriticality & Runaway Status Badge
 * 2. Tipping Points & Induced Drift Multiplier (Kyle's Lambda Impact)
 * 3. Domino Strike Chain-Reaction Roadmap
 * 4. Asymmetric 0 DTE Option Rocket Card (₹10–₹35 sweet spot)
 */

(function () {
    'use strict';

    let _lastCascadeData = null;
    let _pollTimer = null;

    async function fetchCascadeData() {
        try {
            const res = await fetch('/api/gamma-cascade?t=' + Date.now());
            if (!res.ok) return null;
            return await res.json();
        } catch (e) {
            console.warn('[GammaCascadeRadar] Fetch error:', e);
            return null;
        }
    }

    function updateCascadeUI(data) {
        if (!data || !data.ok) return;
        _lastCascadeData = data;

        // 1. Status & Badges
        const statusEl = document.getElementById('gc-status-badge');
        const dirEl = document.getElementById('gc-direction-badge');
        const scoreEl = document.getElementById('gc-score-badge');
        const actionEl = document.getElementById('gc-action-text');

        if (statusEl) {
            statusEl.textContent = (data.status || 'SUB_CRITICAL_RANGE').replace(/_/g, ' ');
            statusEl.style.color = data.badge_color || '#6b7280';
            statusEl.style.borderColor = (data.badge_color || '#6b7280') + '44';
            statusEl.style.background = (data.badge_color || '#6b7280') + '15';
        }

        if (dirEl) {
            const dir = data.favored_direction || 'NEUTRAL_EXPANSION';
            dirEl.textContent = dir.replace(/_/g, ' ');
            if (dir.includes('BULL')) {
                dirEl.style.color = '#10b981';
                dirEl.style.background = 'rgba(16, 185, 129, 0.15)';
                dirEl.style.borderColor = 'rgba(16, 185, 129, 0.35)';
            } else if (dir.includes('BEAR')) {
                dirEl.style.color = '#ef4444';
                dirEl.style.background = 'rgba(239, 68, 68, 0.15)';
                dirEl.style.borderColor = 'rgba(239, 68, 68, 0.35)';
            } else {
                dirEl.style.color = '#38bdf8';
                dirEl.style.background = '#171d30';
                dirEl.style.borderColor = '#232b45';
            }
        }

        if (scoreEl) {
            scoreEl.textContent = `CRITICALITY: ${data.criticality_score || 0}/100`;
            scoreEl.style.color = (data.criticality_score || 0) >= 70 ? '#f59e0b' : '#94a3b8';
        }

        if (actionEl && data.action_summary) {
            actionEl.textContent = data.action_summary;
        }

        // 2. Metrics Strip
        const spotEl = document.getElementById('gc-spot-val');
        const tipUpEl = document.getElementById('gc-tipping-up');
        const tipDownEl = document.getElementById('gc-tipping-down');
        const driftEl = document.getElementById('gc-drift-val');
        const gradEl = document.getElementById('gc-gradient-val');

        if (spotEl && data.spot) spotEl.textContent = data.spot.toLocaleString('en-IN', { minimumFractionDigits: 1 });
        if (tipUpEl) tipUpEl.textContent = data.tipping_point_up ? `${data.tipping_point_up}` : '--';
        if (tipDownEl) tipDownEl.textContent = data.tipping_point_down ? `${data.tipping_point_down}` : '--';
        if (driftEl) {
            const drift = data.max_induced_drift || 0;
            driftEl.textContent = `${drift.toFixed(2)}x`;
            driftEl.style.color = drift >= 1.0 ? '#ef4444' : (drift >= 0.65 ? '#f59e0b' : '#10b981');
        }
        if (gradEl) {
            const grad = data.hedging_gradient || 0;
            gradEl.textContent = `${grad >= 0 ? '+' : ''}${Math.round(grad).toLocaleString('en-IN')} lots/pt`;
        }

        // 3. Domino Strike Chain Reaction Map
        const dominoContainer = document.getElementById('gc-domino-container');
        if (dominoContainer && data.domino_pathway && data.domino_pathway.length > 0) {
            let html = '';
            data.domino_pathway.forEach((dm, idx) => {
                const isIgnited = dm.status === 'IGNITED';
                const isNext = dm.status === 'NEXT_TRIGGER';
                const isExhaust = dm.is_exhaustion_wall;

                const borderCol = isIgnited ? '#10b981' : (isNext ? '#f59e0b' : (isExhaust ? '#ef4444' : '#1e2438'));
                const bgCol = isIgnited ? 'rgba(16, 185, 129, 0.1)' : (isNext ? 'rgba(245, 158, 11, 0.1)' : '#0e1322');
                const badgeText = isIgnited ? 'IGNITED' : (isNext ? 'TRIGGER' : (isExhaust ? 'EXHAUSTION' : 'QUEUED'));
                const badgeCol = isIgnited ? '#10b981' : (isNext ? '#f59e0b' : (isExhaust ? '#ef4444' : '#64748b'));

                html += `
                    <div style="flex:1;min-width:140px;background:${bgCol};border:1px solid ${borderCol};border-radius:8px;padding:12px 10px;text-align:center;position:relative;">
                        <div style="display:flex;justify-content:space-between;align-items:center;font-size:10px;font-weight:700;margin-bottom:6px;">
                            <span style="color:#64748b;">#${dm.sequence}</span>
                            <span style="color:${badgeCol};background:${badgeCol}18;padding:2px 6px;border-radius:4px;">${badgeText}</span>
                        </div>
                        <div style="font-size:16px;font-weight:800;color:#ffffff;font-family:'JetBrains Mono',monospace;">
                            ${dm.strike} ${dm.type}
                        </div>
                        <div style="font-size:11px;color:#94a3b8;margin-top:4px;">
                            LTP: ₹${dm.ltp} &bull; Dist: ${dm.dist_pts}p
                        </div>
                        <div style="font-size:10px;color:#64748b;margin-top:4px;">
                            Fuel: ${dm.fuel_lots.toLocaleString('en-IN')} lots
                        </div>
                    </div>
                `;
                if (idx < data.domino_pathway.length - 1) {
                    html += `<div style="display:flex;align-items:center;color:#3b82f6;font-size:14px;padding:0 2px;">➔</div>`;
                }
            });
            dominoContainer.innerHTML = html;
        }

        // 4. Asymmetric Option Rocket Card
        const rk = data.option_rocket;
        const rocketCard = document.getElementById('gc-rocket-card');
        if (rocketCard) {
            if (rk) {
                rocketCard.style.display = 'block';
                const strikeEl = document.getElementById('gc-rk-strike');
                const ltpEl = document.getElementById('gc-rk-ltp');
                const levEl = document.getElementById('gc-rk-leverage');
                const buyEl = document.getElementById('gc-rk-buy');
                const t1El = document.getElementById('gc-rk-t1');
                const t2El = document.getElementById('gc-rk-t2');
                const slEl = document.getElementById('gc-rk-sl');
                const rrEl = document.getElementById('gc-rk-rr');
                const ratEl = document.getElementById('gc-rk-rationale');

                if (strikeEl) strikeEl.textContent = rk.symbol_tag || '--';
                if (ltpEl) ltpEl.textContent = `₹${rk.ltp || '--'}`;
                if (levEl) levEl.textContent = `${rk.gamma_leverage_score || '--'}x`;
                if (buyEl) buyEl.textContent = rk.buy_zone || '--';
                if (t1El) t1El.textContent = rk.target_1 || '--';
                if (t2El) t2El.textContent = rk.target_2 || '--';
                if (slEl) slEl.textContent = rk.stop_loss || '--';
                if (rrEl) rrEl.textContent = rk.risk_reward || '--';
                if (ratEl) ratEl.textContent = rk.rationale || '';
            } else {
                rocketCard.style.display = 'none';
            }
        }
    }

    // Attach to window for external / WebSocket updates
    window.updateGammaCascadeRadar = function (payload) {
        if (payload) updateCascadeUI(payload);
    };

    function startPolling() {
        if (_pollTimer) clearInterval(_pollTimer);
        fetchCascadeData().then(updateCascadeUI);
        _pollTimer = setInterval(async () => {
            const data = await fetchCascadeData();
            if (data) updateCascadeUI(data);
        }, 3000);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', startPolling);
    } else {
        startPolling();
    }
})();
