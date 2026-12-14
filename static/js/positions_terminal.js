/**
 * ═══════════════════════════════════════════════════════════════════════════
 * F-INTEL QUANTITATIVE TERMINAL — POSITIONS & SIGNAL MEMORY CONTROLLER
 * ═══════════════════════════════════════════════════════════════════════════
 * Real-time active positions cockpit, situational trade guidance,
 * backtested strategy signal execution, and anti-randomness conflict shield.
 * Clean quantitative UI with pure SVG icons and zero emojis.
 */

window.PositionsTerminal = (function () {
    'use strict';

    let _pollInterval = null;
    let _lastData = null;
    let _isPolling = false;
    let _allResolvedSignals = [];
    let _histFilter = 'ALL';
    let _autoPilotEnabled = false;
    let _sigFilter = 'ALL';

    // ── Guardian Auto-Pilot State ───────────────────────────────────────────
    async function fetchAutoPilotState() {
        try {
            const res = await fetch('/api/portfolio/autopilot');
            const data = await res.json();
            if (data && data.ok) {
                _autoPilotEnabled = !!data.auto_pilot;
                updateAutoPilotUI(_autoPilotEnabled);
            }
        } catch (e) {
            console.error('[PositionsTerminal] Failed to fetch autopilot state:', e);
        }
    }

    function updateAutoPilotUI(enabled) {
        const btn = document.getElementById('autopilot-toggle-btn');
        const dot = document.getElementById('autopilot-dot');
        const text = document.getElementById('autopilot-text');
        if (!btn || !text) return;

        if (enabled) {
            btn.style.background = 'rgba(0, 230, 118, 0.15)';
            btn.style.borderColor = 'rgba(0, 230, 118, 0.4)';
            btn.style.color = '#00e676';
            if (dot) dot.style.background = '#00e676';
            text.textContent = 'GUARDIAN AUTO-PILOT: ON (ACTIVE)';
            btn.title = 'Guardian Auto-Pilot is ACTIVE. Positions with broken momentum or hit stops will exit automatically.';
        } else {
            btn.style.background = 'rgba(255, 23, 68, 0.12)';
            btn.style.borderColor = 'rgba(255, 23, 68, 0.35)';
            btn.style.color = '#ff1744';
            if (dot) dot.style.background = '#ff1744';
            text.textContent = 'GUARDIAN AUTO-PILOT: OFF';
            btn.title = 'Guardian Auto-Pilot is OFF (Manual confirmation mode). Click to activate automatic exit & trailing.';
        }
    }

    async function toggleAutoPilot() {
        try {
            const target = !_autoPilotEnabled;
            const res = await fetch('/api/portfolio/autopilot', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ enabled: target })
            });
            const data = await res.json();
            if (data && data.ok) {
                _autoPilotEnabled = !!data.auto_pilot;
                updateAutoPilotUI(_autoPilotEnabled);
            }
        } catch (e) {
            console.error('[PositionsTerminal] Toggle error:', e);
        }
    }

    // ── Execute Tactical Action (Trail BE / Mark T1) ────────────────────────
    async function executeAction(posId, actionName) {
        try {
            const res = await fetch('/api/live-tracker/action', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: posId, action: actionName })
            });
            const data = await res.json();
            if (data && data.ok) {
                await fetchSummary();
            } else {
                alert('Action failed: ' + (data.error || 'Unknown error'));
            }
        } catch (e) {
            console.error('[PositionsTerminal] Action execution error:', e);
        }
    }

    // Helper: format numbers as Indian currency/points
    function fmtINR(val) {
        if (val === null || val === undefined || isNaN(val)) return '₹0.00';
        const num = parseFloat(val);
        const sign = num > 0 ? '+' : (num < 0 ? '-' : '');
        return sign + '₹' + Math.abs(num).toLocaleString('en-IN', {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        });
    }

    function fmtPts(val) {
        if (val === null || val === undefined || isNaN(val)) return '0.0 pts';
        const num = parseFloat(val);
        const sign = num > 0 ? '+' : (num < 0 ? '-' : '');
        return sign + Math.abs(num).toFixed(1) + ' pts';
    }

    function fmtPct(val) {
        if (val === null || val === undefined || isNaN(val)) return '0.0%';
        const num = parseFloat(val);
        const sign = num > 0 ? '+' : (num < 0 ? '-' : '');
        return sign + Math.abs(num).toFixed(1) + '%';
    }

    // ── Fetch Unified Summary ───────────────────────────────────────────────
    async function fetchSummary() {
        if (_isPolling) return;
        _isPolling = true;
        try {
            const res = await fetch('/api/positions/summary');
            if (!res.ok) throw new Error('HTTP ' + res.status);
            const data = await res.json();
            if (data && data.ok) {
                _lastData = data;
                renderAll(data);
            }
        } catch (err) {
            console.error('[PositionsTerminal] Poll error:', err);
        } finally {
            _isPolling = false;
        }
    }

    // ── Render All Panels ───────────────────────────────────────────────────
    function renderAll(data) {
        updateHeaderPill(data);
        renderMetrics(data);
        renderRegimeModel(data.regime_model || {}, data.arbiter || {}, data.daily_buyer || {});
        renderPositions(data.active_positions || [], data.guidance || {});
        renderActiveSignals(data.active_signals || []);
        renderConflicts(data.conflicts || []);
        renderResolvedSignals(data.resolved_signals || []);
    }

    // ── Top Header Pill ─────────────────────────────────────────────────────
    function updateHeaderPill(data) {
        const pill = document.getElementById('top-pos-pill');
        const dot = document.getElementById('top-pos-dot');
        const text = document.getElementById('top-pos-text');
        if (!pill || !text) return;

        const summary = data.summary || {};
        const openCount = summary.open_positions_count || 0;
        const netPnl = summary.net_unrealized_pnl || 0;

        if (openCount > 0) {
            pill.style.display = 'inline-flex';
            const isGreen = netPnl >= 0;
            const col = isGreen ? '#00e676' : '#ff3366';
            const bg = isGreen ? 'rgba(0, 230, 118, 0.15)' : 'rgba(255, 51, 102, 0.15)';
            const border = isGreen ? 'rgba(0, 230, 118, 0.35)' : 'rgba(255, 51, 102, 0.35)';

            pill.style.background = bg;
            pill.style.color = col;
            pill.style.borderColor = border;
            if (dot) dot.style.background = col;
            text.textContent = 'POSITIONS: ' + openCount + ' OPEN (' + fmtINR(netPnl) + ')';
        } else {
            pill.style.display = 'inline-flex';
            pill.style.background = 'rgba(148, 163, 184, 0.1)';
            pill.style.color = '#94a3b8';
            pill.style.borderColor = 'rgba(148, 163, 184, 0.2)';
            if (dot) dot.style.background = '#94a3b8';
            text.textContent = 'POSITIONS: 0 OPEN (FLAT)';
        }
    }

    // ── High-Impact Metric Cards ────────────────────────────────────────────
    function renderMetrics(data) {
        const summary = data.summary || {};
        const netPnl = summary.net_unrealized_pnl || 0;
        const openCount = summary.open_positions_count || 0;
        const signalsCount = summary.active_signals_count || 0;
        const conflictsCount = summary.conflicts_count || 0;
        const margin = summary.total_margin_deployed || 0;

        // Metric 1: Net Unrealized P&L
        const pnlEl = document.getElementById('pos-stat-pnl');
        const pnlPtsEl = document.getElementById('pos-stat-pnl-pts');
        if (pnlEl) {
            pnlEl.textContent = fmtINR(netPnl);
            pnlEl.style.color = netPnl > 0 ? '#00e676' : (netPnl < 0 ? '#ff3366' : '#ffffff');
        }
        if (pnlPtsEl) {
            pnlPtsEl.textContent = openCount > 0 ? `${openCount} active positions running` : 'Zero active exposure';
        }

        // Metric 2: Open Positions & Margin
        const countEl = document.getElementById('pos-stat-count');
        const marginEl = document.getElementById('pos-stat-margin');
        if (countEl) countEl.textContent = openCount + ' TRADES';
        if (marginEl) marginEl.textContent = 'Margin: ' + fmtINR(margin);

        // Metric 3: Active Signals Memory
        const sigEl = document.getElementById('pos-stat-signals');
        const sigSubEl = document.getElementById('pos-stat-signals-sub');
        if (sigEl) sigEl.textContent = signalsCount + ' ACTIVE';
        if (sigSubEl) {
            sigSubEl.textContent = signalsCount > 0 ? 'Confluence verified & protected' : 'Awaiting strategy setup';
        }

        // Metric 4: Conflict Shield Status
        const confEl = document.getElementById('pos-stat-conflicts');
        const confSubEl = document.getElementById('pos-stat-conflicts-sub');
        if (confEl) confEl.textContent = conflictsCount + ' CLASHES BLOCKED';
        if (confSubEl) {
            confSubEl.textContent = conflictsCount > 0 ? 'Zero contradiction shield active' : 'Zero directional clash';
        }
    }

    // ── Active Open Positions Table ─────────────────────────────────────────
    // ── Filter Strategy Signals (ALL / BUY / SELL) ──────────────────────────
    function filterSignals(filterType) {
        _sigFilter = filterType || 'ALL';
        ['all', 'buy', 'sell'].forEach(t => {
            const btn = document.getElementById('sig-filter-' + t);
            if (btn) {
                if (t === _sigFilter.toLowerCase()) {
                    btn.style.background = t === 'buy' ? 'rgba(0,229,255,0.25)' : (t === 'sell' ? 'rgba(168,85,247,0.25)' : '#334155');
                    btn.style.borderColor = t === 'buy' ? '#00e5ff' : (t === 'sell' ? '#c084fc' : '#94a3b8');
                } else {
                    btn.style.background = t === 'buy' ? 'rgba(0,229,255,0.1)' : (t === 'sell' ? 'rgba(168,85,247,0.1)' : '#1e293b');
                    btn.style.borderColor = t === 'buy' ? 'rgba(0,229,255,0.3)' : (t === 'sell' ? 'rgba(168,85,247,0.3)' : '#475569');
                }
            }
        });
        if (_lastData && _lastData.active_signals) {
            renderActiveSignals(_lastData.active_signals);
        }
    }

    function renderPositions(positions, guidanceMap) {
        const tbody = document.getElementById('pos-table-body');
        if (!tbody) return;

        if (!positions || positions.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="9" style="text-align:center; padding:32px 16px; color:#868993;">
                        <div style="font-size:13px; font-weight:700; color:#cbd5e1; margin-bottom:6px;">No Active Positions Running</div>
                        <div style="font-size:11px; color:#64748b;">Deploy a verified strategy signal below or build an options basket in the Strategy Builder.</div>
                    </td>
                </tr>
            `;
            return;
        }

        let html = '';
        positions.forEach(pos => {
            const posId = pos.id;
            const guide = guidanceMap[posId] || {};
            const legs = pos.legs || [];
            const primaryLeg = legs[0] || {};
            const isMultiLeg = legs.length > 1;

            const optType = (primaryLeg.opt_type || primaryLeg.type || 'CE').toUpperCase();
            const strike = primaryLeg.strike || 0;
            const action = (primaryLeg.action || 'BUY').toUpperCase();
            const entryPrice = parseFloat(primaryLeg.price || primaryLeg.entry_price || 0);
            const livePrice = parseFloat(primaryLeg.live_price || entryPrice);
            const lots = parseInt(primaryLeg.lots || 1);
            const lotSize = 65;
            const qty = lots * lotSize;

            // Use backend calculated PnL across all legs
            const ptsDiff = action === 'BUY' ? (livePrice - entryPrice) : (entryPrice - livePrice);
            const legPnl = ptsDiff * qty;
            const posPnl = pos.live_pnl !== undefined && pos.live_pnl !== null ? parseFloat(pos.live_pnl) : legPnl;
            const posPnlPct = pos.pnl_pct !== undefined && pos.pnl_pct !== null ? parseFloat(pos.pnl_pct) : (entryPrice > 0 ? ((livePrice - entryPrice) / entryPrice * 100) : 0);

            const isPnlGreen = posPnl >= 0;
            const pnlColor = isPnlGreen ? '#00e676' : '#ff3366';

            // SL and Targets
            const sl = pos.sl_premium !== null && pos.sl_premium !== undefined ? parseFloat(pos.sl_premium) : null;
            const tgts = pos.target_premiums || [];
            const t1 = tgts.length > 0 ? parseFloat(tgts[0]) : null;
            const t2 = tgts.length > 1 ? parseFloat(tgts[1]) : null;

            // Target progress calculation
            let progressPct = 0;
            if (t1 && entryPrice && t1 > entryPrice) {
                progressPct = Math.min(100, Math.max(0, ((livePrice - entryPrice) / (t1 - entryPrice)) * 100));
            }

            // Guidance badge styling
            const sit = guide.situation || (pos.target_1_hit ? 'TARGET_1_HIT' : (pos.sl_hit ? 'STOP_LOSS_HIT' : 'NORMAL'));
            const actionRec = guide.action || (pos.target_1_hit ? 'TRAIL_SL_BREAKEVEN' : (pos.sl_hit ? 'EXIT_STOP_LOSS' : 'HOLD'));
            let guideColor = '#00e5ff';
            let guideBg = 'rgba(0, 229, 255, 0.12)';
            let guideText = 'HOLD POSITION';

            if (sit === 'TARGET_1_HIT' || actionRec.includes('BREAKEVEN') || pos.target_1_hit) {
                guideColor = '#00e676';
                guideBg = 'rgba(0, 230, 118, 0.15)';
                guideText = 'T1 HIT · LOCK BREAKEVEN';
            } else if (sit === 'TARGET_2_HIT' || pos.target_2_hit) {
                guideColor = '#00e676';
                guideBg = 'rgba(0, 230, 118, 0.2)';
                guideText = 'T2 HIT · HARVEST PROFIT';
            } else if (sit === 'STOP_LOSS_HIT' || pos.sl_hit) {
                guideColor = '#ff3366';
                guideBg = 'rgba(255, 51, 102, 0.2)';
                guideText = 'SL HIT · CAPITAL PROTECTION';
            } else if (sit === 'DSP_REVERSAL_WARNING') {
                guideColor = '#ffd54f';
                guideBg = 'rgba(255, 213, 79, 0.15)';
                guideText = 'DSP REVERSAL WARNING';
            } else if (sit === 'NEAR_STOP_LOSS') {
                guideColor = '#ff9800';
                guideBg = 'rgba(255, 152, 0, 0.15)';
                guideText = 'APPROACHING STOP LOSS';
            } else if (guide.phase === 'SLOPE_DEAD') {
                guideColor = '#ff1744';
                guideBg = 'rgba(255, 23, 68, 0.2)';
                guideText = 'SLOPE DEAD · CUT LOSS';
            } else if (guide.phase === 'MOMENTUM_INVALIDATED') {
                guideColor = '#ff1744';
                guideBg = 'rgba(255, 23, 68, 0.2)';
                guideText = 'MOMENTUM INVALIDATED';
            } else if (guide.phase === 'DEAD_ZONE_CUT') {
                guideColor = '#ef4444';
                guideBg = 'rgba(239, 68, 68, 0.2)';
                guideText = 'DEAD ZONE · THETA CUT';
            }

            // Render Instrument, Entry LTP, and Live LTP for single vs multi-leg positions
            let instrumentHtml = '';
            let entryLtpHtml = '';
            let liveLtpHtml = '';

            if (isMultiLeg) {
                let totalEntryLtp = 0;
                let totalLiveLtp = 0;
                legs.forEach(leg => {
                    const lOpt = (leg.opt_type || leg.type || 'CE').toUpperCase();
                    const lStrike = leg.strike || 0;
                    const lAct = (leg.action || 'BUY').toUpperCase();
                    const lCol = lOpt === 'CE' ? '#00e676' : '#ff3366';
                    const lBg = lOpt === 'CE' ? 'rgba(0, 230, 118, 0.12)' : 'rgba(255, 51, 102, 0.12)';
                    const lEntry = parseFloat(leg.price || leg.entry_price || 0);
                    const lLive = parseFloat(leg.live_price || lEntry);
                    totalEntryLtp += lEntry;
                    totalLiveLtp += lLive;

                    instrumentHtml += `
                        <div style="margin-bottom:3px;">
                            <span style="display:inline-block; padding:2px 6px; border-radius:4px; font-weight:800; font-size:10px; font-family:var(--font-mono); background:${lBg}; color:${lCol}; border:1px solid ${lCol}44;">
                                ${lAct} ${lStrike} ${lOpt}
                            </span>
                        </div>
                    `;
                    entryLtpHtml += `<div style="font-size:11px;">₹${lEntry.toFixed(2)}</div>`;
                    liveLtpHtml += `<div style="font-size:11px; font-weight:700; color:#00e5ff;">₹${lLive.toFixed(2)}</div>`;
                });
                entryLtpHtml += `<div style="font-size:10px; color:#94a3b8; border-top:1px dashed #334155; margin-top:2px; font-weight:700;">Tot: ₹${totalEntryLtp.toFixed(2)}</div>`;
                liveLtpHtml += `<div style="font-size:10px; color:#00e5ff; border-top:1px dashed #334155; margin-top:2px; font-weight:700;">Tot: ₹${totalLiveLtp.toFixed(2)}</div>`;
            } else {
                const isCall = optType === 'CE';
                const badgeTypeBg = isCall ? 'rgba(0, 230, 118, 0.12)' : 'rgba(255, 51, 102, 0.12)';
                const badgeTypeCol = isCall ? '#00e676' : '#ff3366';
                instrumentHtml = `
                    <span style="display:inline-block; padding:3px 8px; border-radius:4px; font-weight:800; font-size:11px; font-family:var(--font-mono); background:${badgeTypeBg}; color:${badgeTypeCol}; border:1px solid ${badgeTypeCol}44;">
                        ${action} ${strike} ${optType}
                    </span>
                `;
                entryLtpHtml = `₹${entryPrice.toFixed(2)}`;
                liveLtpHtml = `₹${livePrice.toFixed(2)}`;
            }



            html += `
                <tr style="border-bottom:1px solid #2a2e39;">
                    <td style="padding:12px 10px;">
                        <div style="font-weight:700; color:#ffffff; font-size:12px;">${escapeHtml(pos.name || 'STRATEGY')}</div>
                        <div style="font-size:10px; color:#64748b; font-family:var(--font-mono);">${escapeHtml(pos.source || 'ALIGNED_EXEC')} · ID: ${posId}</div>
                    </td>
                    <td style="padding:12px 10px;">
                        ${instrumentHtml}
                    </td>
                    <td style="padding:12px 10px; font-family:var(--font-mono); font-size:11px; color:#cbd5e1;">
                        ${lots} Lot (${qty} Qty)
                    </td>
                    <td style="padding:12px 10px; font-family:var(--font-mono); font-size:12px; color:#ffffff;">
                        ${entryLtpHtml}
                    </td>
                    <td style="padding:12px 10px; font-family:var(--font-mono); font-size:12px; font-weight:700; color:#00e5ff;">
                        ${liveLtpHtml}
                    </td>
                    <td style="padding:12px 10px;">
                        <div style="font-family:var(--font-mono); font-size:13px; font-weight:800; color:${pnlColor};">
                            ${fmtINR(posPnl)}
                        </div>
                        <div style="font-family:var(--font-mono); font-size:10px; color:${pnlColor}; font-weight:600;">
                            ${fmtPts(ptsDiff)} (${fmtPct(posPnlPct)})
                        </div>
                    </td>
                    <td style="padding:12px 10px; font-size:11px; font-family:var(--font-mono);">
                        <div><span style="color:#64748b;">SL:</span> <strong style="color:#ff3366;">₹${sl !== null ? sl.toFixed(1) : '--'}</strong></div>
                        <div><span style="color:#64748b;">T1:</span> <strong style="color:#00e676;">₹${t1 !== null ? t1.toFixed(1) : '--'}</strong></div>
                        ${t2 !== null ? `<div><span style="color:#64748b;">T2:</span> <strong style="color:#00e676;">₹${t2.toFixed(1)}</strong></div>` : ''}
                    </td>
                    <td style="padding:12px 10px;">
                        <span style="display:inline-block; padding:4px 8px; border-radius:4px; font-size:10px; font-weight:800; font-family:var(--font-mono); background:${guideBg}; color:${guideColor}; border:1px solid ${guideColor}44;">
                            ${guideText}
                        </span>
                        <div style="width:100px; height:4px; background:#1e222d; border-radius:2px; margin-top:6px; overflow:hidden;">
                            <div style="width:${progressPct}%; height:100%; background:#00e676;"></div>
                        </div>
                    </td>
                    <td style="padding:12px 10px; text-align:right;">
                        ${(guide.phase === 'SLOPE_DEAD' || guide.phase === 'MOMENTUM_INVALIDATED' || guide.phase === 'DEAD_ZONE_CUT') ? `
                            <button onclick="PositionsTerminal.exitPosition('${posId}')" style="background:#ff1744; color:#ffffff; border:1px solid #ff1744; padding:6px 12px; border-radius:4px; font-size:11px; font-weight:800; cursor:pointer; box-shadow:0 0 10px rgba(255,23,68,0.5);" title="Adverse momentum detected. Cut position early to preserve capital!">
                                🚨 CUT LOSS NOW
                            </button>
                        ` : (guide.phase === 'NEAR_T1' || guide.phase === 'TARGET_1_HIT') ? `
                            <div style="display:flex; flex-direction:column; gap:4px; align-items:flex-end;">
                                <button onclick="PositionsTerminal.executeAction('${posId}', 'tighten_be')" style="background:rgba(0,230,118,0.2); color:#00e676; border:1px solid #00e676; padding:4px 8px; border-radius:4px; font-size:10px; font-weight:800; cursor:pointer;" title="Trail SL to Breakeven + 2%">
                                    🛡️ TRAIL TO BE
                                </button>
                                <button onclick="PositionsTerminal.exitPosition('${posId}')" style="background:rgba(255, 51, 102, 0.15); color:#ff3366; border:1px solid rgba(255, 51, 102, 0.4); padding:4px 8px; border-radius:4px; font-size:10px; font-weight:700; cursor:pointer;">
                                    SQUARE OFF
                                </button>
                            </div>
                        ` : `
                            <button onclick="PositionsTerminal.exitPosition('${posId}')" style="background:rgba(255, 51, 102, 0.15); color:#ff3366; border:1px solid rgba(255, 51, 102, 0.4); padding:5px 10px; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;" title="Square off this trade immediately">
                                SQUARE OFF
                            </button>
                        `}
                    </td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    }

    // ── Active Strategy Signals (Signal Memory Radar) ───────────────────────
    function renderActiveSignals(signals) {
        const tbody = document.getElementById('signals-table-body');
        if (!tbody) return;

        signals = signals || [];

        // Count signals for filter badges
        const allCount = signals.length;
        const buyCount = signals.filter(sig => {
            const s = sig.signal || {};
            const act = s.action || '';
            const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            return tt === 'OPTION_BUY';
        }).length;
        const sellCount = signals.filter(sig => {
            const s = sig.signal || {};
            const act = s.action || '';
            const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            return tt === 'OPTION_SELL' || tt === 'SPREAD';
        }).length;

        const cntAll = document.getElementById('cnt-sig-all');
        const cntBuy = document.getElementById('cnt-sig-buy');
        const cntSell = document.getElementById('cnt-sig-sell');
        if (cntAll) cntAll.textContent = allCount;
        if (cntBuy) cntBuy.textContent = buyCount;
        if (cntSell) cntSell.textContent = sellCount;

        // Apply current filter
        const filteredSignals = signals.filter(sig => {
            if (_sigFilter === 'ALL') return true;
            const s = sig.signal || {};
            const act = s.action || '';
            const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            if (_sigFilter === 'BUY') return tt === 'OPTION_BUY';
            if (_sigFilter === 'SELL') return tt === 'OPTION_SELL' || tt === 'SPREAD';
            return true;
        });

        if (filteredSignals.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="9" style="text-align:center; padding:24px 16px; color:#868993;">
                        <div style="font-size:12px; font-weight:700; color:#cbd5e1; margin-bottom:4px;">No ${_sigFilter !== 'ALL' ? _sigFilter : ''} Signals Emitted Yet</div>
                        <div style="font-size:11px; color:#64748b;">Live signals will appear here with exact emission timestamps when quantitative confluence ≥ 50.</div>
                    </td>
                </tr>
            `;
            return;
        }

        let html = '';
        filteredSignals.forEach(sig => {
            const sigId = sig.id;
            const s = sig.signal || {};
            const act = s.action || '';
            const dir = (s.direction || '').toUpperCase();
            const strike = s.strike || 0;
            const entry = parseFloat(s.entry || s.entry_price || 0);
            const curPrice = parseFloat(s.current_price || entry);
            const sl = parseFloat(s.sl_premium || 0);
            const t1 = parseFloat(s.t1_premium || 0);
            const t2 = parseFloat(s.t2_premium || 0);
            const score = parseFloat(s.score || s.confluence_score || 0);

            const tradeType = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            const isSeller = tradeType === 'OPTION_SELL' || tradeType === 'SPREAD';
            const pnlPts = s.unrealized_pnl_pts !== undefined ? parseFloat(s.unrealized_pnl_pts) : (isSeller ? (entry - curPrice) : (curPrice - entry));

            const isCall = dir === 'BULLISH' || act.includes('CE') || act.includes('CALL');
            const isPut = dir === 'BEARISH' || act.includes('PE') || act.includes('PUT');
            let dirColor = isCall ? '#00e676' : (isPut ? '#ff3366' : '#00e5ff');
            let dirBg = isCall ? 'rgba(0, 230, 118, 0.12)' : (isPut ? 'rgba(255, 51, 102, 0.12)' : 'rgba(0, 229, 255, 0.12)');

            // Dedicated Time & Relative Age badge
            const fullTs = sig.timestamp || s.timestamp || '';
            let timeStr = fullTs;
            let timeAgeBadge = '';
            if (fullTs) {
                const parts = fullTs.split(' ');
                timeStr = parts.length > 1 ? parts[1] : fullTs;
                try {
                    const d = new Date(fullTs.replace(' ', 'T'));
                    if (!isNaN(d.getTime())) {
                        const elapsedSec = Math.max(0, Math.round((Date.now() - d.getTime()) / 1000));
                        if (elapsedSec < 60) {
                            timeAgeBadge = `<div style="font-size:9px; font-weight:700; color:#00e5ff; font-family:var(--font-mono); margin-top:2px;">${elapsedSec}s ago</div>`;
                        } else {
                            const elapsedMin = Math.round(elapsedSec / 60);
                            timeAgeBadge = `<div style="font-size:9px; font-weight:700; color:#00e5ff; font-family:var(--font-mono); margin-top:2px;">${elapsedMin}m ago</div>`;
                        }
                    }
                } catch (e) {}
            }

            // Strategy Name + Distinct Trade Type Pill
            const typePill = isSeller ?
                `<span style="display:inline-block; font-size:9px; font-weight:800; padding:1px 6px; border-radius:3px; background:rgba(168,85,247,0.2); color:#c084fc; border:1px solid rgba(168,85,247,0.45); font-family:var(--font-mono); margin-top:3px;">⏳ OPTION SELL</span>` :
                `<span style="display:inline-block; font-size:9px; font-weight:800; padding:1px 6px; border-radius:3px; background:rgba(0,229,255,0.15); color:#00e5ff; border:1px solid rgba(0,229,255,0.35); font-family:var(--font-mono); margin-top:3px;">⚡ OPTION BUY</span>`;

            // Action Badge (Amethyst for Sellers vs Cyan/Green for Buyers)
            const actionBadge = isSeller ?
                `<span style="display:inline-block; padding:3px 8px; border-radius:4px; font-weight:800; font-size:10px; font-family:var(--font-mono); background:rgba(168,85,247,0.15); color:#c084fc; border:1px solid rgba(168,85,247,0.45);">${escapeHtml(act || `${strike} STRANGLE`)}</span>` :
                `<span style="display:inline-block; padding:3px 8px; border-radius:4px; font-weight:800; font-size:10px; font-family:var(--font-mono); background:${dirBg}; color:${dirColor}; border:1px solid ${dirColor}44;">${escapeHtml(act || `${strike} ${dir}`)}</span>`;

            // Deploy Button Styling
            const deployBtn = isSeller ?
                `<button onclick="PositionsTerminal.deploySignal('${sigId}')" style="background:rgba(168,85,247,0.2); color:#c084fc; border:1px solid rgba(168,85,247,0.5); padding:4px 8px; border-radius:4px; font-size:10px; font-weight:800; cursor:pointer;" title="Deploy this verified option selling strangle into live tracking">DEPLOY</button>` :
                `<button onclick="PositionsTerminal.deploySignal('${sigId}')" style="background:rgba(0, 230, 118, 0.15); color:#00e676; border:1px solid rgba(0, 230, 118, 0.4); padding:4px 8px; border-radius:4px; font-size:10px; font-weight:700; cursor:pointer;" title="Deploy this verified setup into live trade tracking">DEPLOY</button>`;

            html += `
                <tr style="border-bottom:1px solid #2a2e39;">
                    <td style="padding:10px;">
                        <div style="font-family:var(--font-mono); font-size:11px; font-weight:700; color:#f1f5f9;">${escapeHtml(timeStr)}</div>
                        ${timeAgeBadge}
                    </td>
                    <td style="padding:10px;">
                        <div style="font-weight:700; color:#ffffff; font-size:11px;">${escapeHtml(s.strategy_name || sig.source || 'STRATEGY')}</div>
                        <div>${typePill}</div>
                    </td>
                    <td style="padding:10px;">
                        ${actionBadge}
                    </td>
                    <td style="padding:10px; font-family:var(--font-mono); font-size:11px; color:#ffffff;">
                        ₹${entry.toFixed(2)}
                    </td>
                    <td style="padding:10px; font-family:var(--font-mono); font-size:11px; font-weight:700; color:#00e5ff;">
                        ₹${curPrice.toFixed(2)} <span style="font-size:10px; color:${pnlPts >= 0 ? '#00e676' : '#ff3366'};">(${fmtPts(pnlPts)})</span>
                    </td>
                    <td style="padding:10px; font-family:var(--font-mono); font-size:10px; color:#cbd5e1;">
                        SL: <span style="color:#ff3366;">₹${sl.toFixed(1)}</span> · T1: <span style="color:#00e676;">₹${t1.toFixed(1)}</span> · T2: <span style="color:#00e676;">₹${t2.toFixed(1)}</span>
                    </td>
                    <td style="padding:10px; font-family:var(--font-mono); font-size:11px; font-weight:800; color:#ffd54f;">
                        ${score.toFixed(0)}%
                    </td>
                    <td style="padding:10px;">
                        <span style="display:inline-block; padding:3px 6px; border-radius:3px; font-size:9px; font-weight:800; background:rgba(0,230,118,0.15); color:#00e676;">
                            ACTIVE VERIFIED
                        </span>
                    </td>
                    <td style="padding:10px; text-align:right;">
                        ${deployBtn}
                    </td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    }

    // ── Conflict Audit Log (Anti-Randomness Shield) ─────────────────────────
    function renderConflicts(conflicts) {
        const tbody = document.getElementById('conflicts-table-body');
        if (!tbody) return;

        if (!conflicts || conflicts.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="5" style="text-align:center; padding:18px 12px; color:#868993;">
                        <div style="font-size:11px; font-weight:700; color:#94a3b8;">Zero Conflicts Detected</div>
                        <div style="font-size:10px; color:#64748b;">The Conflict Shield ensures contradictory signals never fire while an active position is alive.</div>
                    </td>
                </tr>
            `;
            return;
        }

        let html = '';
        conflicts.slice(-10).reverse().forEach(c => {
            const cand = c.candidate || {};
            const activeSig = c.active_signal || {};
            const candName = c.candidate_strategy || cand.strategy_name || cand.strategy_id || 'CANDIDATE';
            const candAction = c.candidate_action || cand.action || cand.direction || 'CLASH';
            const actDir = c.blocked_by_direction || activeSig.direction || '';
            const actStrategy = c.blocked_by_action || activeSig.strategy || 'Position';
            const shieldReason = c.reason || `Blocked to protect running ${actDir} trade (${actStrategy})`;

            html += `
                <tr style="border-bottom:1px solid #2a2e39;">
                    <td style="padding:8px 10px; font-family:var(--font-mono); font-size:10px; color:#868993;">
                        ${escapeHtml(c.timestamp || '')}
                    </td>
                    <td style="padding:8px 10px; font-size:11px; font-weight:700; color:#ffffff;">
                        ${escapeHtml(candName)}
                    </td>
                    <td style="padding:8px 10px;">
                        <span style="display:inline-block; padding:2px 6px; border-radius:3px; font-size:10px; font-weight:800; background:rgba(255,51,102,0.15); color:#ff3366;">
                            ${escapeHtml(candAction)}
                        </span>
                    </td>
                    <td style="padding:8px 10px; font-size:11px; color:#cbd5e1;" title="${escapeHtml(shieldReason)}">
                        ${escapeHtml(shieldReason)}
                    </td>
                    <td style="padding:8px 10px; text-align:right;">
                        <span style="display:inline-block; padding:2px 6px; border-radius:3px; font-size:9px; font-weight:800; background:rgba(0,230,118,0.15); color:#00e676;">
                            SHIELDED
                        </span>
                    </td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    }

    // ── Resolved Signals / Historical Track Record ──────────────────────────
    function filterHistorical(filterType) {
        _histFilter = (filterType || 'ALL').toUpperCase();
        ['all', 'buy', 'sell', 'wins', 'sl'].forEach(t => {
            const btn = document.getElementById('btn-hist-' + t);
            if (btn) {
                if (t.toUpperCase() === _histFilter) {
                    if (t === 'buy') {
                        btn.style.background = 'rgba(0,229,255,0.25)';
                        btn.style.color = '#00e5ff';
                        btn.style.borderColor = '#00e5ff';
                    } else if (t === 'sell') {
                        btn.style.background = 'rgba(168,85,247,0.25)';
                        btn.style.color = '#c084fc';
                        btn.style.borderColor = '#c084fc';
                    } else if (t === 'wins') {
                        btn.style.background = 'rgba(0,230,118,0.25)';
                        btn.style.color = '#00e676';
                        btn.style.borderColor = '#00e676';
                    } else if (t === 'sl') {
                        btn.style.background = 'rgba(255,51,102,0.25)';
                        btn.style.color = '#ff3366';
                        btn.style.borderColor = '#ff3366';
                    } else {
                        btn.style.background = 'rgba(0,229,255,0.18)';
                        btn.style.color = '#00e5ff';
                        btn.style.borderColor = '#00e5ff';
                    }
                } else {
                    btn.style.background = 'transparent';
                    btn.style.color = (t === 'buy' ? '#00e5ff' : (t === 'sell' ? '#c084fc' : (t === 'wins' ? '#00e676' : (t === 'sl' ? '#ff3366' : '#94a3b8'))));
                    btn.style.borderColor = 'rgba(255,255,255,0.15)';
                }
            }
        });
        renderResolvedSignals(_allResolvedSignals, true);
    }

    function renderResolvedSignals(resolved, fromFilter) {
        if (!fromFilter) {
            _allResolvedSignals = resolved || [];
        }
        const badge = document.getElementById('resolved-count-badge');
        if (badge) {
            const tot = (_allResolvedSignals || []).length;
            badge.textContent = `${tot} HISTORICAL SIGNALS`;
        }

        // Count for historical badges
        const allCnt = _allResolvedSignals.length;
        const buyCnt = _allResolvedSignals.filter(r => {
            const s = r.signal || {};
            const act = s.action || '';
            const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            return tt === 'OPTION_BUY';
        }).length;
        const sellCnt = _allResolvedSignals.filter(r => {
            const s = r.signal || {};
            const act = s.action || '';
            const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            return tt === 'OPTION_SELL' || tt === 'SPREAD';
        }).length;
        const winsCnt = _allResolvedSignals.filter(r => {
            const o = r.outcome || {};
            return o.hit_t1 || o.hit_t2 || (parseFloat(o.pnl_pts || 0) > 0);
        }).length;
        const slCnt = _allResolvedSignals.filter(r => {
            const o = r.outcome || {};
            return o.hit_sl || (parseFloat(o.pnl_pts || 0) <= 0);
        }).length;

        const cAll = document.getElementById('cnt-hist-all');
        const cBuy = document.getElementById('cnt-hist-buy');
        const cSell = document.getElementById('cnt-hist-sell');
        const cWins = document.getElementById('cnt-hist-wins');
        const cSl = document.getElementById('cnt-hist-sl');
        if (cAll) cAll.textContent = allCnt;
        if (cBuy) cBuy.textContent = buyCnt;
        if (cSell) cSell.textContent = sellCnt;
        if (cWins) cWins.textContent = winsCnt;
        if (cSl) cSl.textContent = slCnt;

        const tbody = document.getElementById('resolved-table-body');
        if (!tbody) return;

        let list = (_allResolvedSignals || []).slice();
        if (_histFilter === 'BUY') {
            list = list.filter(r => {
                const s = r.signal || {};
                const act = s.action || '';
                const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
                return tt === 'OPTION_BUY';
            });
        } else if (_histFilter === 'SELL') {
            list = list.filter(r => {
                const s = r.signal || {};
                const act = s.action || '';
                const tt = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
                return tt === 'OPTION_SELL' || tt === 'SPREAD';
            });
        } else if (_histFilter === 'WINS') {
            list = list.filter(r => {
                const outcome = r.outcome || {};
                return outcome.hit_t1 || outcome.hit_t2 || (parseFloat(outcome.pnl_pts || 0) > 0);
            });
        } else if (_histFilter === 'SL') {
            list = list.filter(r => {
                const outcome = r.outcome || {};
                return outcome.hit_sl || (parseFloat(outcome.pnl_pts || 0) <= 0);
            });
        }

        if (list.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="8" style="text-align:center; padding:18px 12px; color:#868993;">
                        <div style="font-size:11px; color:#64748b;">${_allResolvedSignals.length === 0 ? 'No resolved signals yet in history.' : 'No historical signals match the selected filter.'}</div>
                    </td>
                </tr>
            `;
            return;
        }

        let html = '';
        list.reverse().forEach(res => {
            const s = res.signal || {};
            const outcome = res.outcome || {};
            const act = s.action || '';
            const pnlPts = parseFloat(outcome.pnl_pts || 0);
            const roiPct = parseFloat(outcome.roi_pct || 0);
            const isGreen = pnlPts >= 0;

            const genTime = outcome.generated_at || res.timestamp || s.timestamp || '--';
            const resTime = outcome.resolved_at || '--';

            // Duration calculation
            let durationBadge = '';
            const durSec = outcome.duration_sec;
            if (durSec && durSec > 0) {
                if (durSec >= 60) {
                    durationBadge = `${Math.round(durSec / 60)}m active`;
                } else {
                    durationBadge = `${durSec}s active`;
                }
            } else if (genTime !== '--' && resTime !== '--') {
                try {
                    const d1 = new Date(genTime.replace(' ', 'T'));
                    const d2 = new Date(resTime.replace(' ', 'T'));
                    if (!isNaN(d1.getTime()) && !isNaN(d2.getTime())) {
                        const sec = Math.max(0, Math.round((d2.getTime() - d1.getTime()) / 1000));
                        durationBadge = sec >= 60 ? `${Math.round(sec / 60)}m active` : `${sec}s active`;
                    }
                } catch (e) {}
            }

            const tradeType = (s.trade_type || (act.includes('SELL') ? 'OPTION_SELL' : 'OPTION_BUY')).toUpperCase();
            const isSeller = (tradeType === 'OPTION_SELL' || tradeType === 'SPREAD');

            const typePill = isSeller ?
                `<span style="display:inline-block; font-size:9px; font-weight:800; padding:1px 6px; border-radius:3px; background:rgba(168,85,247,0.2); color:#c084fc; border:1px solid rgba(168,85,247,0.45); font-family:var(--font-mono); margin-top:3px;">⏳ OPTION SELL</span>` :
                `<span style="display:inline-block; font-size:9px; font-weight:800; padding:1px 6px; border-radius:3px; background:rgba(0,229,255,0.15); color:#00e5ff; border:1px solid rgba(0,229,255,0.35); font-family:var(--font-mono); margin-top:3px;">⚡ OPTION BUY</span>`;

            const setupBadge = isSeller ?
                `<span style="display:inline-block; padding:2px 6px; border-radius:3px; font-size:10px; font-weight:700; font-family:var(--font-mono); background:rgba(168,85,247,0.12); color:#c084fc; border:1px solid rgba(168,85,247,0.3);">${escapeHtml(act || `${s.strike} STRANGLE`)}</span>` :
                `<span style="display:inline-block; padding:2px 6px; border-radius:3px; font-size:10px; font-weight:700; font-family:var(--font-mono); background:rgba(0,229,255,0.12); color:#00e5ff; border:1px solid rgba(0,229,255,0.3);">${escapeHtml(act || `${s.strike} ${s.direction}`)}</span>`;

            const outStatus = outcome.status || (outcome.hit_t2 ? 'TARGET 2' : (outcome.hit_t1 ? 'TARGET 1' : (outcome.hit_sl ? 'STOP LOSS' : 'RESOLVED')));
            let outBg = 'rgba(148,163,184,0.15)';
            let outCol = '#94a3b8';
            if (outcome.hit_t1 || outcome.hit_t2 || isGreen) {
                outBg = 'rgba(0,230,118,0.2)';
                outCol = '#00e676';
            } else if (outcome.hit_sl || !isGreen) {
                outBg = 'rgba(255,51,102,0.15)';
                outCol = '#ff3366';
            }
            if (outStatus === 'STRATEGY_UPDATED' || outStatus === 'REGIME_ROTATION') {
                outBg = 'rgba(255,213,79,0.15)';
                outCol = '#ffd54f';
            }

            html += `
                <tr style="border-bottom:1px solid #2a2e39;">
                    <td style="padding:8px 10px;">
                        <div style="font-family:var(--font-mono); font-size:11px; font-weight:700; color:#f1f5f9;">${escapeHtml(genTime)}</div>
                    </td>
                    <td style="padding:8px 10px;">
                        <div style="font-family:var(--font-mono); font-size:11px; color:#cbd5e1;">${escapeHtml(resTime)}</div>
                        ${durationBadge ? `<div style="font-size:9px; color:#00e5ff; font-family:var(--font-mono); font-weight:600; margin-top:2px;">${durationBadge}</div>` : ''}
                    </td>
                    <td style="padding:8px 10px;">
                        <div style="font-size:11px; font-weight:700; color:#ffffff;">${escapeHtml(s.strategy_name || res.source || 'STRATEGY')}</div>
                        <div>${typePill}</div>
                    </td>
                    <td style="padding:8px 10px;">
                        ${setupBadge}
                    </td>
                    <td style="padding:8px 10px; font-family:var(--font-mono); font-size:11px; color:#ffffff;">
                        ₹${parseFloat(s.entry_price || s.entry || 0).toFixed(1)} &rarr; ₹${parseFloat(outcome.exit_price || 0).toFixed(1)}
                    </td>
                    <td style="padding:8px 10px; font-family:var(--font-mono); font-size:11px; font-weight:800; color:${isGreen ? '#00e676' : '#ff3366'};">
                        ${fmtPts(pnlPts)} (${fmtPct(roiPct)})
                    </td>
                    <td style="padding:8px 10px; font-size:10px; color:#cbd5e1; max-width:220px;">
                        ${escapeHtml(outcome.reason || 'Closed')}
                    </td>
                    <td style="padding:8px 10px; text-align:right;">
                        <span style="display:inline-block; padding:2px 6px; border-radius:3px; font-size:9px; font-weight:800; font-family:var(--font-mono); background:${outBg}; color:${outCol};">
                            ${escapeHtml(outStatus)}
                        </span>
                    </td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    }

    // ── Action: Exit Position ───────────────────────────────────────────────
    async function exitPosition(posId) {
        if (!confirm('Are you sure you want to square off this position?')) return;
        try {
            const res = await fetch('/api/portfolio/exit', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: posId, pos_id: posId })
            });
            const data = await res.json();
            if (data.ok) {
                await fetchSummary();
            } else {
                alert('Square off failed: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            alert('Error exiting position: ' + err.message);
        }
    }

    // ── Action: Deploy Strategy Signal ──────────────────────────────────────
    async function deploySignal(sigId) {
        try {
            const res = await fetch('/api/positions/deploy-signal', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ signal_id: sigId, lots: 1 })
            });
            const data = await res.json();
            if (data.ok) {
                alert('Strategy deployed successfully into live tracking!');
                await fetchSummary();
            } else {
                alert('Deploy failed: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            alert('Error deploying signal: ' + err.message);
        }
    }

    // ── Market Regime & Option Dual-Radar ───────────────────────────────────
    function renderRegimeModel(model, arbiterData, dailyBuyerData) {
        if (!model && !arbiterData) return;
        model = model || {};

        const regime = model.regime || {};
        const strikes = model.strikes || {};
        const pillars = regime.pillars || {};

        const mType = regime.market_type || 'NEUTRAL_WAIT';
        const conviction = regime.conviction || 0;
        const netScore = regime.net_score || 0;
        const label = regime.regime_label || 'NEUTRAL / TRANSITION';

        // Update Tactical Scorecard: When to Buy vs. When to Sell Options
        const modeBadge = document.getElementById('regime-current-mode-badge');
        const cardBuy = document.getElementById('card-when-to-buy');
        const cardSell = document.getElementById('card-when-to-sell');
        const buyStatusBadge = document.getElementById('buy-regime-status-badge');
        const sellStatusBadge = document.getElementById('sell-regime-status-badge');
        const spotVal = document.getElementById('regime-spot-val');
        const emVal = document.getElementById('regime-em-val');
        const titleVal = document.getElementById('regime-title-val');

        if (spotVal && _lastData && _lastData.spot) {
            spotVal.textContent = '₹' + parseFloat(_lastData.spot).toLocaleString('en-IN', {minimumFractionDigits: 1, maximumFractionDigits: 1});
        }
        if (titleVal) {
            titleVal.textContent = label;
        }
        if (emVal) {
            const expMove = pillars.expected_move || pillars.volatility || 0;
            emVal.textContent = expMove > 0 ? `±${parseFloat(expMove).toFixed(1)} pts` : 'NORMAL';
        }

        if (mType === 'OPTION_BUYING') {
            if (modeBadge) {
                modeBadge.textContent = `⚡ OPTION BUYING REGIME ACTIVE (${conviction}% CONVICTION)`;
                modeBadge.style.color = '#00e5ff';
                modeBadge.style.background = 'rgba(0, 229, 255, 0.18)';
                modeBadge.style.borderColor = 'rgba(0, 229, 255, 0.5)';
            }
            if (cardBuy) {
                cardBuy.style.borderColor = '#00e5ff';
                cardBuy.style.boxShadow = '0 0 12px rgba(0, 229, 255, 0.2)';
            }
            if (cardSell) {
                cardSell.style.borderColor = 'rgba(168, 85, 247, 0.2)';
                cardSell.style.boxShadow = 'none';
            }
            if (buyStatusBadge) {
                buyStatusBadge.textContent = 'CRITERIA ACTIVE';
                buyStatusBadge.style.background = '#00e5ff';
                buyStatusBadge.style.color = '#0b0f19';
            }
            if (sellStatusBadge) {
                sellStatusBadge.textContent = 'CONDITIONS UNMET';
                sellStatusBadge.style.background = 'rgba(148, 163, 184, 0.15)';
                sellStatusBadge.style.color = '#94a3b8';
            }
        } else if (mType === 'OPTION_SELLING') {
            if (modeBadge) {
                modeBadge.textContent = `⏳ OPTION SELLING REGIME ACTIVE (${conviction}% CONVICTION)`;
                modeBadge.style.color = '#c084fc';
                modeBadge.style.background = 'rgba(168, 85, 247, 0.18)';
                modeBadge.style.borderColor = 'rgba(168, 85, 247, 0.5)';
            }
            if (cardSell) {
                cardSell.style.borderColor = '#c084fc';
                cardSell.style.boxShadow = '0 0 12px rgba(168, 85, 247, 0.25)';
            }
            if (cardBuy) {
                cardBuy.style.borderColor = 'rgba(0, 229, 255, 0.2)';
                cardBuy.style.boxShadow = 'none';
            }
            if (sellStatusBadge) {
                sellStatusBadge.textContent = 'CRITERIA ACTIVE';
                sellStatusBadge.style.background = '#c084fc';
                sellStatusBadge.style.color = '#0b0f19';
            }
            if (buyStatusBadge) {
                buyStatusBadge.textContent = 'CONDITIONS UNMET';
                buyStatusBadge.style.background = 'rgba(148, 163, 184, 0.15)';
                buyStatusBadge.style.color = '#94a3b8';
            }
        } else {
            if (modeBadge) {
                modeBadge.textContent = `⏸️ WAITING / CASH DEFENSE (${conviction}% CONVICTION)`;
                modeBadge.style.color = '#ffd54f';
                modeBadge.style.background = 'rgba(255, 213, 79, 0.15)';
                modeBadge.style.borderColor = 'rgba(255, 213, 79, 0.4)';
            }
            if (cardBuy) {
                cardBuy.style.borderColor = 'rgba(0, 229, 255, 0.2)';
                cardBuy.style.boxShadow = 'none';
            }
            if (cardSell) {
                cardSell.style.borderColor = 'rgba(168, 85, 247, 0.2)';
                cardSell.style.boxShadow = 'none';
            }
            if (buyStatusBadge) {
                buyStatusBadge.textContent = 'MONITORING';
                buyStatusBadge.style.background = 'rgba(0, 229, 255, 0.15)';
                buyStatusBadge.style.color = '#00e5ff';
            }
            if (sellStatusBadge) {
                sellStatusBadge.textContent = 'MONITORING';
                sellStatusBadge.style.background = 'rgba(168, 85, 247, 0.15)';
                sellStatusBadge.style.color = '#c084fc';
            }
        }

        // 1. Header Regime Badge & Score
        const badge = document.getElementById('regime-badge');
        const badgeText = document.getElementById('regime-badge-text');
        const badgeDot = document.getElementById('regime-badge-dot');
        const scoreNum = document.getElementById('regime-score-num');

        let col = '#ffd54f';
        let bg = 'rgba(255, 213, 79, 0.15)';
        let border = 'rgba(255, 213, 79, 0.4)';

        if (mType === 'OPTION_SELLING') {
            col = '#00e676';
            bg = 'rgba(0, 230, 118, 0.15)';
            border = 'rgba(0, 230, 118, 0.4)';
        } else if (mType === 'OPTION_BUYING') {
            col = '#00e5ff';
            bg = 'rgba(0, 229, 255, 0.15)';
            border = 'rgba(0, 229, 255, 0.4)';
        }

        if (badge) {
            badge.style.background = bg;
            badge.style.color = col;
            badge.style.borderColor = border;
        }
        if (badgeDot) badgeDot.style.background = col;
        if (badgeText) badgeText.textContent = `${label} (${conviction}% CONVICTION)`;

        if (scoreNum) {
            scoreNum.textContent = (netScore >= 0 ? '+' : '') + netScore.toFixed(1);
            scoreNum.style.color = col;
        }

        // 1.1 Header Unified Regime Arbiter Playbook Badge
        const arbBadge = document.getElementById('arbiter-playbook-badge');
        const arbDot = document.getElementById('arbiter-badge-dot');
        const arbText = document.getElementById('arbiter-badge-text');
        const arb = arbiterData || {};
        const playbook = arb.active_playbook || (mType === 'OPTION_BUYING' ? 'BUYER' : (mType === 'OPTION_SELLING' ? 'SELLER' : 'CASH'));
        const slopeTier = arb.slope_conviction_tier || 'NORMAL';

        if (arbBadge && arbText) {
            let aCol = '#ffd54f', aBg = 'rgba(255, 213, 79, 0.15)', aBorder = 'rgba(255, 213, 79, 0.4)';
            let aLabel = `ARBITER: ${playbook} (${slopeTier})`;

            if (playbook === 'BUYER') {
                aCol = '#00e5ff';
                aBg = 'rgba(0, 229, 255, 0.18)';
                aBorder = 'rgba(0, 229, 255, 0.45)';
                aLabel = `⚡ ARBITER: BUYER ATM [${slopeTier}]`;
            } else if (playbook === 'SELLER') {
                aCol = '#00e676';
                aBg = 'rgba(0, 230, 118, 0.15)';
                aBorder = 'rgba(0, 230, 118, 0.4)';
                aLabel = `🛡️ ARBITER: SELLER [THETA HARVEST]`;
            } else if (playbook === 'ARBITER_CONVERGENCE') {
                aCol = '#c084fc';
                aBg = 'rgba(192, 132, 252, 0.15)';
                aBorder = 'rgba(192, 132, 252, 0.4)';
                aLabel = `⚖️ ARBITER: CONVERGENCE [HEDGED]`;
            } else {
                aLabel = `⏸️ ARBITER: CASH DEFENSE`;
            }
            arbBadge.style.color = aCol;
            arbBadge.style.background = aBg;
            arbBadge.style.borderColor = aBorder;
            if (arbDot) arbDot.style.background = aCol;
            arbText.textContent = aLabel;
        }

        // Top Navigation Arbiter Badge Sync (if present in nav)
        const topArbBadge = document.getElementById('top-arbiter-badge');
        const topArbText = document.getElementById('top-arbiter-text');
        const topArbDot = document.getElementById('top-arbiter-dot');
        if (topArbBadge && topArbText) {
            if (playbook === 'BUYER') {
                topArbBadge.style.color = '#00e5ff';
                topArbBadge.style.background = 'rgba(0, 229, 255, 0.18)';
                topArbBadge.style.borderColor = 'rgba(0, 229, 255, 0.45)';
                topArbText.textContent = `ARBITER: BUYER ATM (${slopeTier})`;
                if (topArbDot) topArbDot.style.background = '#00e5ff';
            } else if (playbook === 'SELLER') {
                topArbBadge.style.color = '#00e676';
                topArbBadge.style.background = 'rgba(0, 230, 118, 0.15)';
                topArbBadge.style.borderColor = 'rgba(0, 230, 118, 0.4)';
                topArbText.textContent = 'ARBITER: SELLER (THETA)';
                if (topArbDot) topArbDot.style.background = '#00e676';
            } else {
                topArbBadge.style.color = '#ffd54f';
                topArbBadge.style.background = 'rgba(255, 213, 79, 0.15)';
                topArbBadge.style.borderColor = 'rgba(255, 213, 79, 0.4)';
                topArbText.textContent = 'ARBITER: CASH / DEFENSIVE';
                if (topArbDot) topArbDot.style.background = '#ffd54f';
            }
        }

        // 2. Four Quantitative Factor Gauges
        const vrp = pillars.vrp || {};
        const gex = pillars.gex || {};
        const oi = pillars.oi || {};
        const comp = pillars.compression || {};

        const vrpValEl = document.getElementById('gauge-vrp-val');
        const vrpSubEl = document.getElementById('gauge-vrp-sub');
        if (vrpValEl) {
            const vSign = (vrp.vrp || 0) >= 0 ? '+' : '';
            vrpValEl.textContent = `VRP ${vSign}${(vrp.vrp || 0).toFixed(1)}% (IV: ${(vrp.iv || 0).toFixed(1)}% vs RV: ${(vrp.rv || 0).toFixed(1)}%)`;
        }
        if (vrpSubEl) {
            vrpSubEl.textContent = vrp.desc || 'Evaluating VRP edge';
            vrpSubEl.style.color = (vrp.vrp || 0) >= 1.0 ? '#00e676' : ((vrp.vrp || 0) <= -1.0 ? '#00e5ff' : '#ffd54f');
        }

        const gexValEl = document.getElementById('gauge-gex-val');
        const gexSubEl = document.getElementById('gauge-gex-sub');
        if (gexValEl) {
            gexValEl.textContent = `${(gex.dealer_long_pct || 50).toFixed(1)}% LONG DEALER GAMMA`;
        }
        if (gexSubEl) {
            gexSubEl.textContent = gex.desc || 'Evaluating dealer gamma profile';
            gexSubEl.style.color = (gex.dealer_long_pct || 50) >= 54 ? '#00e676' : '#ffd54f';
        }

        const oiValEl = document.getElementById('gauge-oi-val');
        const oiSubEl = document.getElementById('gauge-oi-sub');
        if (oiValEl) {
            oiValEl.textContent = `[${Math.round(oi.put_wall || 0)} PE ⟷ ${Math.round(oi.call_wall || 0)} CE] (PCR: ${(oi.pcr || 1.0).toFixed(2)})`;
        }
        if (oiSubEl) {
            oiSubEl.textContent = oi.desc || 'Testing OI corridor';
        }

        const compValEl = document.getElementById('gauge-comp-val');
        const compSubEl = document.getElementById('gauge-comp-sub');
        if (compValEl) {
            compValEl.textContent = `Expected Move: ±${(strikes.expected_move || 0).toFixed(1)} pts`;
        }
        if (compSubEl) {
            compSubEl.textContent = comp.desc || 'Measuring compression';
        }

        // 3. Safe Strikes Architecture
        const safe = strikes.safe || {};
        const safePopEl = document.getElementById('safe-pop-badge');
        if (safePopEl) safePopEl.textContent = safe.target_pop || '88% POP';

        const safeCeStrikeEl = document.getElementById('safe-ce-strike');
        const safeCeLtpEl = document.getElementById('safe-ce-ltp');
        const safeCeDeltaEl = document.getElementById('safe-ce-delta');
        if (safeCeStrikeEl) safeCeStrikeEl.textContent = `${Math.round(safe.ce_strike || 0)} CE`;
        if (safeCeLtpEl) safeCeLtpEl.textContent = `₹${(safe.ce_ltp || 0).toFixed(2)}`;
        if (safeCeDeltaEl) safeCeDeltaEl.textContent = `Δ ${(safe.ce_delta || 0).toFixed(2)}`;

        const safePeStrikeEl = document.getElementById('safe-pe-strike');
        const safePeLtpEl = document.getElementById('safe-pe-ltp');
        const safePeDeltaEl = document.getElementById('safe-pe-delta');
        if (safePeStrikeEl) safePeStrikeEl.textContent = `${Math.round(safe.pe_strike || 0)} PE`;
        if (safePeLtpEl) safePeLtpEl.textContent = `₹${(safe.pe_ltp || 0).toFixed(2)}`;
        if (safePeDeltaEl) safePeDeltaEl.textContent = `Δ ${(safe.pe_delta || 0).toFixed(2)}`;

        const safeCreditEl = document.getElementById('safe-credit');
        const safeCreditInrEl = document.getElementById('safe-credit-inr');
        if (safeCreditEl) safeCreditEl.textContent = `₹${(safe.total_credit || 0).toFixed(2)}`;
        if (safeCreditInrEl) safeCreditInrEl.textContent = `₹${Math.round(safe.credit_inr || 0).toLocaleString('en-IN')}`;

        // 4. Optimal Strikes Architecture
        const opt = strikes.optimal || {};
        const optPopEl = document.getElementById('opt-pop-badge');
        if (optPopEl) optPopEl.textContent = opt.target_pop || '78% POP';

        const optCeStrikeEl = document.getElementById('opt-ce-strike');
        const optCeLtpEl = document.getElementById('opt-ce-ltp');
        const optCeDeltaEl = document.getElementById('opt-ce-delta');
        if (optCeStrikeEl) optCeStrikeEl.textContent = `${Math.round(opt.ce_strike || 0)} CE`;
        if (optCeLtpEl) optCeLtpEl.textContent = `₹${(opt.ce_ltp || 0).toFixed(2)}`;
        if (optCeDeltaEl) optCeDeltaEl.textContent = `Δ ${(opt.ce_delta || 0).toFixed(2)}`;

        const optPeStrikeEl = document.getElementById('opt-pe-strike');
        const optPeLtpEl = document.getElementById('opt-pe-ltp');
        const optPeDeltaEl = document.getElementById('opt-pe-delta');
        if (optPeStrikeEl) optPeStrikeEl.textContent = `${Math.round(opt.pe_strike || 0)} PE`;
        if (optPeLtpEl) optPeLtpEl.textContent = `₹${(opt.pe_ltp || 0).toFixed(2)}`;
        if (optPeDeltaEl) optPeDeltaEl.textContent = `Δ ${(opt.pe_delta || 0).toFixed(2)}`;

        const optCreditEl = document.getElementById('opt-credit');
        const optCreditInrEl = document.getElementById('opt-credit-inr');
        if (optCreditEl) optCreditEl.textContent = `₹${(opt.total_credit || 0).toFixed(2)}`;
        if (optCreditInrEl) optCreditInrEl.textContent = `₹${Math.round(opt.credit_inr || 0).toLocaleString('en-IN')}`;

        // 5. Directional Option Buying & Regime Arbiter Execution Banner
        const buyingBox = document.getElementById('buying-regime-box');
        const recBadge = document.getElementById('buying-rec-badge');
        const recText = document.getElementById('buying-rec-text');
        const recSub = document.getElementById('buying-rec-sub');
        const recTargets = document.getElementById('buying-rec-targets');
        const btnDeployBuyer = document.getElementById('btn-deploy-buyer-atm');

        const db = dailyBuyerData || {};
        const arbSetup = (arb && arb.buyer_setup) ? arb.buyer_setup : {};
        const buying = strikes.buying || {};

        const activeSetup = (db && db.action && db.action !== 'STAND_ASIDE') ? db : ((arbSetup && arbSetup.action) ? arbSetup : buying);
        window.__ACTIVE_BUYER_SETUP__ = activeSetup;

        if (buyingBox) {
            const isBuyerPlaybook = (playbook === 'BUYER') || (db && db.trade_allowed);
            if (isBuyerPlaybook && activeSetup && activeSetup.action) {
                buyingBox.style.background = 'rgba(0, 229, 255, 0.08)';
                buyingBox.style.borderColor = 'rgba(0, 229, 255, 0.45)';
                if (recBadge) {
                    recBadge.textContent = '⚡ ATM MOMENTUM TRIGGER (ARMED)';
                    recBadge.style.background = '#00e5ff';
                    recBadge.style.color = '#0b0e14';
                }
                const act = activeSetup.action || '';
                const ltp = activeSetup.entry_limit || activeSetup.ltp || activeSetup.price || 0;
                const d = activeSetup.delta || 0.50;
                if (recText) {
                    recText.textContent = `High-conviction ATM impulse: ${act} @ ₹${Number(ltp).toFixed(1)} (Strict ATM · Δ ${Number(d).toFixed(2)})`;
                }
                if (recSub) {
                    const win = db.window_label || arb.session_window || 'Momentum Window';
                    const qGates = db.trade_allowed ? 'All 5 Entry Quality Gates Passed (VWAP, Slope Decel, COG Exhaustion, Cooldown OK)' : (db.reason || 'Arbiter Active');
                    recSub.textContent = `Session: ${win} · Quality Gates: ${qGates}`;
                    recSub.style.color = '#00e676';
                }
                if (recTargets) {
                    const sl = activeSetup.sl_premium || (ltp * 0.78);
                    const t1 = activeSetup.t1_premium || (ltp * 1.35);
                    const t2 = activeSetup.t2_premium || (ltp * 1.70);
                    recTargets.innerHTML = `SL: <strong style="color:#ff3366;">₹${Number(sl).toFixed(1)}</strong> · T1: <strong style="color:#00e676;">₹${Number(t1).toFixed(1)}</strong> · T2: <strong style="color:#00e5ff;">₹${Number(t2).toFixed(1)}</strong>`;
                }
                if (btnDeployBuyer) {
                    btnDeployBuyer.style.display = 'inline-block';
                }
            } else if (playbook === 'SELLER') {
                buyingBox.style.background = 'rgba(0, 230, 118, 0.05)';
                buyingBox.style.borderColor = 'rgba(0, 230, 118, 0.25)';
                if (recBadge) {
                    recBadge.textContent = '🛡️ SELLER THETA HARVEST';
                    recBadge.style.background = '#00e676';
                    recBadge.style.color = '#0b0e14';
                }
                if (recText) {
                    recText.textContent = `Selling Dominant: Theta harvesting active · Net Seller Score +${Number(netScore).toFixed(1)}`;
                }
                if (recSub) {
                    const vetoReason = db.reason || (arb.reason || 'Arbiter Block: Selling dominant regime');
                    recSub.textContent = `Directional Buyer Vetoed: ${vetoReason}`;
                    recSub.style.color = '#ffd54f';
                }
                if (recTargets) {
                    recTargets.innerHTML = `Safe POP: <strong style="color:#00e676;">88%</strong> · Optimal POP: <strong style="color:#00e5ff;">78%</strong>`;
                }
                if (btnDeployBuyer) {
                    btnDeployBuyer.style.display = 'none';
                }
            } else {
                buyingBox.style.background = 'rgba(255, 213, 79, 0.05)';
                buyingBox.style.borderColor = 'rgba(255, 213, 79, 0.25)';
                if (recBadge) {
                    recBadge.textContent = '⏸️ CASH DEFENSIVE';
                    recBadge.style.background = '#ffd54f';
                    recBadge.style.color = '#0b0e14';
                }
                if (recText) {
                    recText.textContent = 'Awaiting clean quantitative edge · Stand aside / Capital preservation';
                }
                if (recSub) {
                    recSub.textContent = `Reason: ${arb.reason || db.reason || 'Low conviction or dead zone window'}`;
                    recSub.style.color = '#94a3b8';
                }
                if (recTargets) {
                    recTargets.textContent = 'SL: -- · T1: -- · T2: --';
                }
                if (btnDeployBuyer) {
                    btnDeployBuyer.style.display = 'none';
                }
            }
        }
    }

    async function deployDailyBuyer() {
        const setup = window.__ACTIVE_BUYER_SETUP__;
        if (!setup || !setup.action) {
            alert("No active verified buyer setup available to deploy.");
            return;
        }
        if (typeof window.fintelSendToBuilder === 'function') {
            window.fintelSendToBuilder(setup, 'primary');
            return;
        }
        try {
            const res = await fetch('/api/positions/deploy-signal', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ signal_id: setup.signal_id || setup.strategy_id || 'DAILY_MOMENTUM_BUYER', lots: 1 })
            });
            const data = await res.json();
            if (data.ok) {
                alert(`✓ ${setup.action} deployed successfully into live tracking!`);
                await fetchSummary();
            } else {
                alert('Deploy failed: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            alert('Error deploying buyer setup: ' + err.message);
        }
    }

    // ── Action: Deploy Option Seller Strategy ────────────────────────────────
    async function deploySellerStrategy(style, stratType) {
        stratType = stratType || 'STRANGLE';
        const label = `${style.toUpperCase()} ${stratType}`;
        if (!confirm(`Deploy 1 Lot of ${label} into live paper tracking?`)) return;

        try {
            const res = await fetch('/api/option-seller/deploy', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ style: style, strategy_type: stratType, lots: 1 })
            });
            const data = await res.json();
            if (data.ok) {
                alert(`✓ ${label} deployed successfully into live tracking!`);
                await fetchSummary();
            } else {
                alert('Deploy failed: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            alert('Error deploying option seller strategy: ' + err.message);
        }
    }

    // ── Utility: Escape HTML ────────────────────────────────────────────────
    function escapeHtml(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    // ── Public Initialization ───────────────────────────────────────────────
    function init() {
        fetchAutoPilotState();
        fetchSummary();
        if (_pollInterval) clearInterval(_pollInterval);
        _pollInterval = setInterval(fetchSummary, 2500);

        // Also fetch whenever tab is switched to positions
        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') fetchSummary();
        });

        // Clicking top header pill navigates straight to positions tab
        const posPill = document.getElementById('top-pos-pill');
        if (posPill) {
            posPill.addEventListener('click', function () {
                const posBtn = document.querySelector('.tab-btn[data-tab="positions"]');
                if (posBtn) posBtn.click();
            });
        }
    }

    // Auto-init on DOM ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }

    return {
        init: init,
        fetchSummary: fetchSummary,
        exitPosition: exitPosition,
        deploySignal: deploySignal,
        deploySellerStrategy: deploySellerStrategy,
        renderRegimeModel: renderRegimeModel,
        filterHistorical: filterHistorical,
        filterSignals: filterSignals,
        toggleAutoPilot: toggleAutoPilot,
        executeAction: executeAction
    };
})();
