/**
 * ═══════════════════════════════════════════════════════════════════════════
 * F-INTEL QUANTITATIVE TERMINAL — STRATEGY BUILDER & BACKTEST CONTROLLER
 * ═══════════════════════════════════════════════════════════════════════════
 * High-performance Sensibull-style Strategy Builder & Embedded Backtest Engine.
 * Self-contained & namespaced to prevent collisions with dashboard core.
 * Clean quantitative terminal UI with pure SVG icons and zero emojis.
 */

window.StrategyBuilder = (function () {
    'use strict';

    // ── MULTI-USER WORKSPACE & FETCH INTERCEPTOR ──────────────────────────
    (function installWorkspaceFetchInterceptor() {
        if (window._fintel_fetch_interceptor_installed) return;
        window._fintel_fetch_interceptor_installed = true;
        const _origFetch = window.fetch;
        window.fetch = function (input, init) {
            init = init || {};
            const headers = new Headers(init.headers || {});
            const uid = localStorage.getItem('fintel_user_id') || 'default';
            if (!headers.has('X-User-Id')) {
                headers.set('X-User-Id', uid);
            }
            init.headers = headers;
            return _origFetch.call(this, input, init);
        };
    })();

    function getWorkspaceUserId() {
        let uid = localStorage.getItem('fintel_user_id');
        if (!uid || uid === 'null' || uid === 'undefined') {
            uid = 'trader_' + Math.random().toString(36).substring(2, 6);
            localStorage.setItem('fintel_user_id', uid);
        }
        return uid;
    }

    function updateWorkspaceUI() {
        const el = document.getElementById('workspace-display');
        if (el) {
            el.innerText = getWorkspaceUserId();
        }
    }

    window.switchWorkspacePrompt = function () {
        const cur = getWorkspaceUserId();
        const next = prompt("Enter your personal Workspace Alias / Desk name:\n(e.g., Alex, Desk-1, Quant-Team)", cur);
        if (next && next.trim()) {
            const clean = next.trim().replace(/[^a-zA-Z0-9_@.-]/g, '_');
            localStorage.setItem('fintel_user_id', clean);
            updateWorkspaceUI();
            fetchPortfolio();
            fetchWizardHistory();
        }
    };

    // State Variables
    let currentSpot = 0;
    let optionChain = [];
    let strikesList = [];
    let activeLegs = [];
    let debounceTimer = null;
    let lastStrategyName = "Custom Strategy";
    let lastStrategySource = "MANUAL";
    let activePositionsDict = {};
    let currentSelectedPosId = null;
    let trackerPollTimer = null;
    let atmLockEnabled = true;
    let currentMainMode = 'studio'; // 'studio' | 'backtest'
    let initialized = false;

    // Base Chart Layout for Payoff Hero
    const chartLayout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#8b949e', family: 'JetBrains Mono, monospace', size: 10 },
        margin: { t: 28, r: 25, l: 65, b: 38 },
        xaxis: {
            title: { text: "NIFTY Index Spot", font: { color: "#8b949e", size: 10 } },
            gridcolor: 'rgba(255, 255, 255, 0.03)',
            zerolinecolor: 'rgba(255, 255, 255, 0.15)',
            tickfont: { color: '#8b949e', size: 10 }
        },
        yaxis: {
            title: { text: "Profit / Loss (₹) [Lot: 65]", font: { color: "#00e5ff", size: 10 } },
            gridcolor: 'rgba(255, 255, 255, 0.03)',
            zerolinecolor: 'rgba(255, 255, 255, 0.25)',
            tickfont: { color: '#8b949e', size: 10 }
        },
        showlegend: true,
        legend: {
            orientation: 'h',
            yanchor: 'bottom',
            y: 1.02,
            xanchor: 'right',
            x: 1,
            bgcolor: 'rgba(15, 18, 25, 0.85)',
            bordercolor: 'rgba(255, 255, 255, 0.08)',
            borderwidth: 1,
            font: { color: '#d1d4dc', size: 10 }
        },
        hovermode: 'x unified'
    };

    /**
     * Initialize Strategy Builder & Backtest Controller
     */
    function init() {
        if (initialized) return;
        initialized = true;

        const chartDiv = document.getElementById('sb-payoff-chart');
        if (chartDiv && window.Plotly) {
            Plotly.newPlot(chartDiv, [], chartLayout, { responsive: true, displayModeBar: false });
        }

        setupEventListeners();
        updateWorkspaceUI();
        fetchChain();
        fetchPortfolio();

        // Polling loop for active tab
        setInterval(function () {
            const tabSection = document.getElementById('tab-builder');
            if (tabSection && tabSection.classList.contains('active')) {
                if (currentMainMode === 'studio') {
                    fetchChain();
                    fetchPortfolio();
                }
            }
        }, 5000);
    }

    /**
     * Tab activation trigger (called by dashboard_core)
     */
    function onTabActivated() {
        if (!initialized) {
            init();
        }
        setTimeout(function () {
            resizeCharts();
            fetchChain();
            fetchPortfolio();
            if (currentSelectedPosId && currentMainMode === 'studio') {
                startTrackerPolling(currentSelectedPosId);
            }
        }, 60);
    }

    /**
     * Mode switcher: 'studio' vs 'backtest'
     */
    function switchMainMode(mode) {
        currentMainMode = mode;
        const studioBtn = document.getElementById('sb-nav-studio-btn');
        const backtestBtn = document.getElementById('sb-nav-backtest-btn');
        const studioView = document.getElementById('sb-studio-view');
        const backtestView = document.getElementById('sb-backtest-view');

        if (studioBtn) studioBtn.classList.toggle('active', mode === 'studio');
        if (backtestBtn) backtestBtn.classList.toggle('active', mode === 'backtest');

        if (studioView) studioView.style.display = mode === 'studio' ? 'block' : 'none';
        if (backtestView) backtestView.style.display = mode === 'backtest' ? 'block' : 'none';

        if (mode !== 'studio') {
            stopTrackerPolling();
        } else if (currentSelectedPosId) {
            startTrackerPolling(currentSelectedPosId);
        }

        setTimeout(resizeCharts, 60);
    }

    function resizeCharts() {
        if (currentMainMode === 'studio') {
            const chartDiv = document.getElementById('sb-payoff-chart');
            if (chartDiv && window.Plotly && typeof window.Plotly.Plots.resize === 'function') {
                window.Plotly.Plots.resize(chartDiv);
            }
        } else {
            const eqChart = document.getElementById('bt-equity-chart');
            if (eqChart && window.Plotly && typeof window.Plotly.Plots.resize === 'function') {
                window.Plotly.Plots.resize(eqChart);
            }
            const gexChart = document.getElementById('bt-gex-chart');
            if (gexChart && window.Plotly && typeof window.Plotly.Plots.resize === 'function') {
                window.Plotly.Plots.resize(gexChart);
            }
        }
    }

    /**
     * Event Listeners setup for sliders and chips
     */
    function setupEventListeners() {
        const slideSpot = document.getElementById('sb-slide-spot');
        if (slideSpot) {
            slideSpot.addEventListener('input', function (e) {
                const v = parseFloat(e.target.value);
                updateSpotShiftUI(v);
                triggerAnalyze();
            });
        }

        const slideDate = document.getElementById('sb-slide-date');
        if (slideDate) {
            slideDate.addEventListener('input', function (e) {
                const daysOffset = parseInt(e.target.value);
                const targetDate = new Date(Date.now() + daysOffset * 86400000);
                const options = { weekday: 'short', month: 'short', day: 'numeric' };
                const valEl = document.getElementById('sb-val-target-date');
                if (valEl) {
                    valEl.innerText = `T+${daysOffset}D | ` + targetDate.toLocaleDateString('en-US', options);
                }
                triggerAnalyze();
            });
        }

        const slideTime = document.getElementById('sb-slide-time');
        if (slideTime) {
            slideTime.addEventListener('input', function (e) {
                const valEl = document.getElementById('sb-val-target-time');
                if (valEl) {
                    valEl.innerText = getTimeString(parseInt(e.target.value));
                }
                triggerAnalyze();
            });
        }
    }

    function updateSpotShiftUI(v) {
        const tSpot = currentSpot > 0 ? currentSpot * (1 + v / 100) : 0;
        const valEl = document.getElementById('sb-val-target-spot');
        if (valEl) {
            valEl.innerText = (v > 0 ? '+' : '') + v.toFixed(1) + '% | ' + Math.round(tSpot).toLocaleString('en-IN');
            valEl.style.color = v > 0 ? '#00e676' : (v < 0 ? '#ff3366' : '#ffffff');
        }
    }

    function getTimeString(ticks) {
        const totalMinutes = 9 * 60 + 15 + ticks * 15;
        const h = Math.floor(totalMinutes / 60);
        const m = totalMinutes % 60;
        return `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}`;
    }

    /**
     * Quick Spot Shift Chips Handler
     */
    function setSpotShift(pct) {
        const slide = document.getElementById('sb-slide-spot');
        if (slide) slide.value = pct;
        updateSpotShiftUI(pct);

        document.querySelectorAll('.sb-quick-chips .sb-chip-btn').forEach(btn => btn.classList.remove('active'));
        const chip = document.getElementById(`sb-chip-spot-${pct}`);
        if (chip) chip.classList.add('active');

        triggerAnalyze();
    }

    function resetSimulation() {
        const slideSpot = document.getElementById('sb-slide-spot');
        if (slideSpot) slideSpot.value = 0;
        updateSpotShiftUI(0);

        const slideDate = document.getElementById('sb-slide-date');
        if (slideDate) {
            slideDate.value = 0;
            const valDate = document.getElementById('sb-val-target-date');
            if (valDate) valDate.innerText = 'T+0D';
        }

        const slideTime = document.getElementById('sb-slide-time');
        if (slideTime) {
            slideTime.value = 25;
            const valTime = document.getElementById('sb-val-target-time');
            if (valTime) valTime.innerText = '15:30';
        }

        document.querySelectorAll('.sb-quick-chips .sb-chip-btn').forEach(btn => btn.classList.remove('active'));
        const chip0 = document.getElementById('sb-chip-spot-0');
        if (chip0) chip0.classList.add('active');

        triggerAnalyze();
    }

    /**
     * ATM Lock & Center ATM Functionality (SVG Powered)
     */
    function toggleAtmLock() {
        atmLockEnabled = !atmLockEnabled;
        const btn = document.getElementById('sb-btn-atm-lock');
        if (btn) {
            btn.classList.toggle('active', atmLockEnabled);
            const lockSvg = atmLockEnabled
                ? `<svg class="sb-lock-svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>`
                : `<svg class="sb-lock-svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 9.9-1"/></svg>`;
            btn.innerHTML = `${lockSvg} <span class="sb-lock-label">ATM Lock: ${atmLockEnabled ? 'ON' : 'OFF'}</span>`;
        }
        if (atmLockEnabled) {
            centerAtm();
        }
    }

    function centerAtm() {
        const wrapper = document.querySelector('.sb-chain-wrapper');
        const atmRow = document.getElementById('sb-row-atm') || document.querySelector('.sb-chain-table tr.atm-row');
        if (wrapper && atmRow) {
            const targetScroll = atmRow.offsetTop - (wrapper.clientHeight / 2) + (atmRow.clientHeight / 2);
            wrapper.scrollTo({ top: Math.max(0, targetScroll), behavior: 'smooth' });
        }
    }

    /**
     * Fetch Live Option Chain
     */
    async function fetchChain() {
        try {
            const res = await fetch('/api/chain/live');
            const data = await res.json();
            if (data.ok) {
                currentSpot = data.spot || currentSpot;
                const spotEl = document.getElementById('sb-spot-display');
                if (spotEl) {
                    spotEl.innerText = currentSpot.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
                }

                optionChain = data.options || [];
                strikesList = [...new Set(optionChain.map(o => o.strike))].sort((a, b) => a - b);

                const expirySelect = document.getElementById('sb-expiry-select');
                if (expirySelect && (expirySelect.options.length === 0 || expirySelect.options[0].value !== data.expiry)) {
                    expirySelect.innerHTML = `<option value="${data.expiry}">${data.expiry}</option>`;
                }

                renderChain();

                if (atmLockEnabled) {
                    setTimeout(centerAtm, 60);
                }
            }
        } catch (e) {
            console.error("StrategyBuilder fetchChain error:", e);
        }
    }

    /**
     * Render Option Chain Greek Waterfall & IV Matrix (No OI columns, pure SVG)
     * Format: [Call Δ, θ, IV, LTP +B/+S] | STRIKE | [+B/+S Put LTP, IV, θ, Δ]
     */
    function renderChain() {
        const tbody = document.getElementById('sb-chain-body');
        if (!tbody) return;
        tbody.innerHTML = '';

        if (!strikesList.length) {
            tbody.innerHTML = '<tr><td colspan="9" class="sb-empty-cell">No option chain strikes found.</td></tr>';
            return;
        }

        // Find ATM strike closest to spot
        const atmStrike = strikesList.reduce((prev, curr) => Math.abs(curr - currentSpot) < Math.abs(prev - currentSpot) ? curr : prev);

        strikesList.forEach((strike) => {
            const isAtm = (strike === atmStrike);
            const call = optionChain.find(o => o.strike === strike && o.type === 'CE') || {};
            const put = optionChain.find(o => o.strike === strike && o.type === 'PE') || {};

            const callLtp = call.ltp || 0;
            const putLtp = put.ltp || 0;
            const callIv = call.iv || 15.0;
            const putIv = put.iv || 15.0;
            const callDelta = call.delta != null ? call.delta : 0.0;
            const putDelta = put.delta != null ? put.delta : 0.0;
            const callTheta = call.theta != null ? call.theta : 0.0;
            const putTheta = put.theta != null ? put.theta : 0.0;

            const tr = document.createElement('tr');
            if (isAtm) {
                tr.id = 'sb-row-atm';
                tr.className = 'atm-row';
            }

            tr.innerHTML = `
                <!-- Call Greeks & Pricing -->
                <td style="color:#00e676; font-weight:700;">${callDelta.toFixed(2)}</td>
                <td style="color:#8b949e;">${callTheta.toFixed(1)}</td>
                <td style="color:#ffd54f;">${callIv.toFixed(1)}%</td>
                <td>
                    <span style="font-weight:700; color:#ffffff; font-family:var(--font-mono); margin-right:4px;">₹${callLtp.toFixed(1)}</span>
                    <button class="sb-quick-btn sb-quick-buy" onclick="StrategyBuilder.addLeg('BUY', ${strike}, 'CE', ${callLtp}, ${callIv})">+B</button>
                    <button class="sb-quick-btn sb-quick-sell" onclick="StrategyBuilder.addLeg('SELL', ${strike}, 'CE', ${callLtp}, ${callIv})">+S</button>
                </td>

                <!-- Central Strike Column -->
                <td class="sb-strike-col">
                    <span style="font-weight:800; font-family:var(--font-mono);">${strike}</span>
                    ${isAtm ? '<span class="sb-atm-badge">ATM</span>' : ''}
                </td>

                <!-- Put Pricing & Greeks -->
                <td>
                    <span style="font-weight:700; color:#ffffff; font-family:var(--font-mono); margin-right:4px;">₹${putLtp.toFixed(1)}</span>
                    <button class="sb-quick-btn sb-quick-buy" onclick="StrategyBuilder.addLeg('BUY', ${strike}, 'PE', ${putLtp}, ${putIv})">+B</button>
                    <button class="sb-quick-btn sb-quick-sell" onclick="StrategyBuilder.addLeg('SELL', ${strike}, 'PE', ${putLtp}, ${putIv})">+S</button>
                </td>
                <td style="color:#ffd54f;">${putIv.toFixed(1)}%</td>
                <td style="color:#8b949e;">${putTheta.toFixed(1)}</td>
                <td style="color:#ff3366; font-weight:700;">${putDelta.toFixed(2)}</td>
            `;

            tbody.appendChild(tr);
        });
    }

    /**
     * Add Leg to Builder Basket
     */
    function addLeg(action, strike, optType, price, iv) {
        const expirySelect = document.getElementById('sb-expiry-select');
        const expiry = expirySelect ? expirySelect.value : 'LIVE';
        activeLegs.push({
            id: Date.now() + Math.random().toString(36).substr(2, 4),
            action: action,
            lots: 1,
            expiry: expiry,
            strike: strike,
            opt_type: optType,
            price: price || 100,
            iv: iv || 15
        });
        renderBasket();
        triggerAnalyze();
    }

    function removeLeg(index) {
        activeLegs.splice(index, 1);
        renderBasket();
        triggerAnalyze();
    }

    function toggleLegAction(index) {
        if (!activeLegs[index]) return;
        activeLegs[index].action = activeLegs[index].action === 'BUY' ? 'SELL' : 'BUY';
        renderBasket();
        triggerAnalyze();
    }

    function updateLegLots(index, delta) {
        if (!activeLegs[index]) return;
        activeLegs[index].lots = Math.max(1, activeLegs[index].lots + delta);
        renderBasket();
        triggerAnalyze();
    }

    function clearBasket() {
        activeLegs = [];
        lastStrategyName = "Custom Strategy";
        lastStrategySource = "MANUAL";
        const nameEl = document.getElementById('sb-summary-strategy-name');
        if (nameEl) nameEl.innerText = lastStrategyName;
        const tagEl = document.getElementById('sb-summary-type-badge');
        if (tagEl) {
            tagEl.innerText = "BSM MODEL";
            tagEl.className = "sb-badge-tag sb-tag-custom";
        }
        if (!currentSelectedPosId) {
            stopTrackerPolling();
            hideTrackerPanel();
        }
        renderBasket();
        triggerAnalyze();
    }

    function newCustomStrategy() {
        currentSelectedPosId = null;
        document.querySelectorAll('.sb-strat-item').forEach(el => el.classList.remove('active'));
        stopTrackerPolling();
        hideTrackerPanel();
        clearBasket();
        resetSimulation();
    }

    /**
     * Render Active Legs Basket
     */
    function renderBasket() {
        const tbody = document.getElementById('sb-basket-body');
        if (!tbody) return;
        tbody.innerHTML = '';

        if (activeLegs.length === 0) {
            tbody.innerHTML = '<tr><td colspan="8" class="sb-empty-cell">No active legs. Click an active strategy on the left or add legs (+B / +S) from the chain below.</td></tr>';
            return;
        }

        activeLegs.forEach((leg, index) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>
                    <div class="sb-action-btn-group">
                        <button class="${leg.action === 'BUY' ? 'active buy' : ''}" onclick="StrategyBuilder.toggleLegAction(${index})">BUY</button>
                        <button class="${leg.action === 'SELL' ? 'active sell' : ''}" onclick="StrategyBuilder.toggleLegAction(${index})">SELL</button>
                    </div>
                </td>
                <td>
                    <div style="display:inline-flex; align-items:center; gap:5px;">
                        <button style="background:#0f1219; border:1px solid #202433; color:#fff; width:20px; height:20px; border-radius:3px; cursor:pointer;" onclick="StrategyBuilder.updateLegLots(${index}, -1)">-</button>
                        <span style="font-family:var(--font-mono); font-weight:700;">${leg.lots}</span>
                        <button style="background:#0f1219; border:1px solid #202433; color:#fff; width:20px; height:20px; border-radius:3px; cursor:pointer;" onclick="StrategyBuilder.updateLegLots(${index}, 1)">+</button>
                    </div>
                </td>
                <td style="color:#8b949e;">${leg.expiry}</td>
                <td style="font-weight:800; color:#fff; font-family:var(--font-mono);">${leg.strike}</td>
                <td style="font-weight:700; color:${leg.opt_type === 'CE' ? '#00e676' : '#ff3366'}">${leg.opt_type}</td>
                <td style="font-family:var(--font-mono);">₹${leg.price.toFixed(2)}</td>
                <td style="color:#ffd54f;">${leg.iv.toFixed(1)}%</td>
                <td>
                    <button class="sb-leg-del-btn" onclick="StrategyBuilder.removeLeg(${index})" title="Remove Leg">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
                    </button>
                </td>
            `;
            tbody.appendChild(tr);
        });
    }

    /**
     * Debounced Analysis Trigger
     */
    function triggerAnalyze() {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(analyzeStrategy, 120);
    }

    /**
     * Analyze Strategy Payoff & Greeks via Server API
     */
    async function analyzeStrategy() {
        const slideSpot = document.getElementById('sb-slide-spot');
        const slideDate = document.getElementById('sb-slide-date');
        const slideTime = document.getElementById('sb-slide-time');

        const spotShift = slideSpot ? parseFloat(slideSpot.value) : 0;
        const daysOffset = slideDate ? parseFloat(slideDate.value) : 0;
        const timeTicks = slideTime ? parseInt(slideTime.value) : 25;

        const fraction = 1 - (timeTicks / 25.0);
        const totalFractionalDays = daysOffset + fraction;

        const chartDiv = document.getElementById('sb-payoff-chart');

        if (activeLegs.length === 0) {
            if (chartDiv && window.Plotly) {
                Plotly.react(chartDiv, [], chartLayout);
            }
            updateSummary({ max_profit: 0, max_loss: 0, breakevens: [], pop: 0, net_premium: 0 }, { delta: 0, gamma: 0, theta: 0, vega: 0 });
            const projEl = document.getElementById('sb-projected-profit');
            if (projEl) {
                projEl.innerText = "₹0";
                projEl.style.color = "#00e676";
            }
            return;
        }

        try {
            const res = await fetch('/api/builder/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    legs: activeLegs,
                    spot_shift_pct: spotShift,
                    target_days_offset: totalFractionalDays
                })
            });
            const data = await res.json();
            if (data.ok) {
                updateSummary(data.summary, data.greeks);
                const cData = data.chart_data || data.chart;
                renderChart(cData);
                const projEl = document.getElementById('sb-projected-profit');
                if (projEl && data.projected_pnl !== undefined) {
                    const sign = data.projected_pnl >= 0 ? '+' : '';
                    projEl.innerText = `${sign}₹${Math.round(data.projected_pnl).toLocaleString('en-IN')}`;
                    projEl.style.color = data.projected_pnl >= 0 ? '#00e676' : '#ff3366';
                }
            }
        } catch (e) {
            console.error("StrategyBuilder analyzeStrategy error:", e);
        }
    }

    /**
     * Update Metric Strip and Greeks Strip
     */
    function updateSummary(summary, greeks) {
        const maxP = document.getElementById('sb-stat-max-profit');
        const maxL = document.getElementById('sb-stat-max-loss');
        const popEl = document.getElementById('sb-stat-pop');
        const premEl = document.getElementById('sb-stat-premium');
        const beEl = document.getElementById('sb-stat-breakevens');

        if (maxP) {
            maxP.innerText = summary.max_profit > 1e7 ? 'Unlimited' : `₹${Math.round(summary.max_profit).toLocaleString('en-IN')}`;
            maxP.style.color = '#00e676';
        }
        if (maxL) {
            maxL.innerText = summary.max_loss < -1e7 ? 'Unlimited' : `₹${Math.round(Math.abs(summary.max_loss)).toLocaleString('en-IN')}`;
            maxL.style.color = '#ff3366';
        }
        if (popEl) popEl.innerText = `${(summary.pop || 0).toFixed(1)}%`;
        if (premEl) {
            const sign = summary.net_premium >= 0 ? '+' : '-';
            premEl.innerText = `${sign}₹${Math.round(Math.abs(summary.net_premium)).toLocaleString('en-IN')}`;
        }
        if (beEl) {
            beEl.innerText = (summary.breakevens && summary.breakevens.length)
                ? summary.breakevens.map(b => `₹${Math.round(b).toLocaleString('en-IN')}`).join(', ')
                : '-';
        }

        const dEl = document.getElementById('sb-greek-delta');
        const tEl = document.getElementById('sb-greek-theta');
        const gEl = document.getElementById('sb-greek-gamma');
        const vEl = document.getElementById('sb-greek-vega');

        if (dEl) dEl.innerText = (greeks.delta || 0).toFixed(2);
        if (tEl) tEl.innerText = (greeks.theta || 0).toFixed(2);
        if (gEl) gEl.innerText = (greeks.gamma || 0).toFixed(4);
        if (vEl) vEl.innerText = (greeks.vega || 0).toFixed(2);
    }

    /**
     * Render Hero Payoff Chart with Green/Red Shaded Zones and Pin Lines
     */
    function renderChart(cData) {
        const chartDiv = document.getElementById('sb-payoff-chart');
        if (!chartDiv || !window.Plotly || !cData || !cData.spots) return;

        // Dual Curves
        const traceExpiry = {
            x: cData.spots,
            y: cData.pnl_expiry,
            mode: 'lines',
            name: 'At Expiry P&L (₹)',
            line: { color: '#f59e0b', width: 2, dash: 'dot' }
        };

        const traceTarget = {
            x: cData.spots,
            y: cData.pnl_target,
            mode: 'lines',
            name: 'Target Date P&L (₹)',
            line: { color: '#00e5ff', width: 2.8 }
        };

        // Determine P&L Bounds for Shapes
        const allY = [...(cData.pnl_expiry || []), ...(cData.pnl_target || [])];
        const maxY = allY.length ? Math.max(...allY, 1000) : 10000;
        const minY = allY.length ? Math.min(...allY, -1000) : -10000;

        // 1 Standard Deviation Range
        const atmIv = 0.135;
        const sdDays = 7;
        const tAnnual = sdDays / 365.0;
        const sd1 = currentSpot * atmIv * Math.sqrt(tAnnual);

        const shapes = [
            // Shaded Profit Zone
            {
                type: 'rect',
                xref: 'paper',
                yref: 'y',
                x0: 0,
                x1: 1,
                y0: 0,
                y1: maxY * 1.1,
                fillcolor: 'rgba(0, 230, 118, 0.05)',
                line: { width: 0 }
            },
            // Shaded Loss Zone
            {
                type: 'rect',
                xref: 'paper',
                yref: 'y',
                x0: 0,
                x1: 1,
                y0: minY * 1.1,
                y1: 0,
                fillcolor: 'rgba(255, 51, 102, 0.05)',
                line: { width: 0 }
            },
            // Zero Line
            {
                type: 'line',
                xref: 'paper',
                yref: 'y',
                x0: 0,
                x1: 1,
                y0: 0,
                y1: 0,
                line: { color: 'rgba(255, 255, 255, 0.25)', width: 1.5 }
            },
            // Current Spot Pin
            {
                type: 'line',
                x0: currentSpot,
                x1: currentSpot,
                y0: 0,
                y1: 1,
                yref: 'paper',
                line: { color: '#00e5ff', width: 1.5, dash: 'dash' }
            },
            // -1 SD Line
            {
                type: 'line',
                x0: currentSpot - sd1,
                x1: currentSpot - sd1,
                y0: 0,
                y1: 1,
                yref: 'paper',
                line: { color: 'rgba(255, 255, 255, 0.15)', width: 1, dash: 'dot' }
            },
            // +1 SD Line
            {
                type: 'line',
                x0: currentSpot + sd1,
                x1: currentSpot + sd1,
                y0: 0,
                y1: 1,
                yref: 'paper',
                line: { color: 'rgba(255, 255, 255, 0.15)', width: 1, dash: 'dot' }
            }
        ];

        const annotations = [
            {
                x: currentSpot,
                y: 1.0,
                yanchor: 'bottom',
                yref: 'paper',
                text: `Spot ₹${Math.round(currentSpot).toLocaleString('en-IN')}`,
                showarrow: false,
                font: { size: 10, color: '#00e5ff', family: 'JetBrains Mono, monospace' },
                bgcolor: 'rgba(0, 229, 255, 0.15)',
                bordercolor: 'rgba(0, 229, 255, 0.4)',
                borderwidth: 1,
                borderpad: 3
            },
            {
                x: currentSpot - sd1,
                y: 0.05,
                yanchor: 'bottom',
                yref: 'paper',
                text: '-1σ',
                showarrow: false,
                font: { size: 9, color: '#8b949e' }
            },
            {
                x: currentSpot + sd1,
                y: 0.05,
                yanchor: 'bottom',
                yref: 'paper',
                text: '+1σ',
                showarrow: false,
                font: { size: 9, color: '#8b949e' }
            }
        ];

        // Add Breakeven Pins
        if (cData.breakevens && cData.breakevens.length) {
            cData.breakevens.forEach(be => {
                shapes.push({
                    type: 'line',
                    x0: be,
                    x1: be,
                    y0: 0,
                    y1: 1,
                    yref: 'paper',
                    line: { color: '#ffd54f', width: 1.2, dash: 'dashdot' }
                });
                annotations.push({
                    x: be,
                    y: 0.12,
                    yanchor: 'bottom',
                    yref: 'paper',
                    text: `BE ₹${Math.round(be)}`,
                    showarrow: false,
                    font: { size: 9, color: '#ffd54f', family: 'JetBrains Mono, monospace' },
                    bgcolor: 'rgba(255, 213, 79, 0.12)',
                    bordercolor: 'rgba(255, 213, 79, 0.3)',
                    borderwidth: 1,
                    borderpad: 2
                });
            });
        }

        const layout = { ...chartLayout, shapes: shapes, annotations: annotations };
        Plotly.react(chartDiv, [traceExpiry, traceTarget], layout);
    }

    /**
     * Fetch Active Paper Portfolio
     */
    async function fetchPortfolio() {
        try {
            const res = await fetch('/api/portfolio/status');
            const data = await res.json();
            if (data.ok) {
                const active = (data.portfolio && data.portfolio.active) ? data.portfolio.active : (data.active || []);
                activePositionsDict = {};
                active.forEach(p => {
                    activePositionsDict[p.id] = p;
                });
                renderPortfolio(active);
            }
        } catch (e) {
            console.error("StrategyBuilder fetchPortfolio error:", e);
        }
    }

    /**
     * Render Active Strategies List (Left Column, No Emojis)
     */
    function renderPortfolio(active) {
        const container = document.getElementById('sb-active-positions-container');
        const badge = document.getElementById('sb-pos-badge');
        if (badge) {
            badge.innerText = active.length;
            badge.style.display = active.length > 0 ? 'inline-block' : 'none';
        }
        if (!container) return;
        container.innerHTML = '';

        if (active.length === 0) {
            container.innerHTML = '<div class="sb-empty-state">No active paper positions.<br><span style="color:#00e5ff;">Deploy a strategy</span> or trigger from Live Radars.</div>';
            return;
        }

        active.forEach(pos => {
            const pnl = pos.live_pnl || 0;
            const pnlPct = pos.pnl_pct != null ? pos.pnl_pct.toFixed(1) : '0.0';
            const colorClass = pnl >= 0 ? '#00e676' : '#ff3366';
            const sign = pnl >= 0 ? '+' : '';

            // Source tag styling
            const src = (pos.source || 'MANUAL').replace('_', ' ');

            // Legs summary pills
            let legsSummaryHtml = '';
            if (pos.legs && pos.legs.length > 0) {
                legsSummaryHtml = pos.legs.map(l => {
                    const lColor = (l.opt_type || l.type) === 'CE' ? '#00e676' : '#ff3366';
                    return `<span class="sb-strat-leg-pill">${l.action} ${l.lots}× <b style="color:${lColor}">${l.strike} ${l.opt_type || l.type}</b></span>`;
                }).join(' ');
            }

            // Net Greeks
            const lg = pos.live_greeks || {};
            let greeksHtml = '';
            if (lg && (lg.delta !== undefined || lg.theta !== undefined)) {
                greeksHtml = `
                    <div class="sb-strat-greeks">
                        <span>Δ <b>${lg.delta ?? '--'}</b></span>
                        <span>θ <b>${lg.theta ?? '--'}</b></span>
                        <span>Γ <b>${lg.gamma ?? '--'}</b></span>
                    </div>
                `;
            }

            const item = document.createElement('div');
            item.className = 'sb-strat-item' + (currentSelectedPosId === pos.id ? ' active' : '');
            item.id = `sb-pos-item-${pos.id}`;
            item.onclick = () => StrategyBuilder.loadStrategyIntoBuilder(pos.id);

            item.innerHTML = `
                <div class="sb-strat-top">
                    <div>
                        <div class="sb-strat-name">${pos.name}</div>
                        <span class="sb-badge-tag sb-tag-custom">${src}</span>
                    </div>
                    <div style="text-align:right;">
                        <div class="sb-strat-pnl" style="color:${colorClass};">
                            ${sign}₹${Math.round(pnl).toLocaleString('en-IN')}
                        </div>
                        <div class="sb-strat-pnl-pct" style="color:${colorClass};">
                            ${sign}${pnlPct}%
                        </div>
                    </div>
                </div>

                <div class="sb-strat-legs">
                    ${legsSummaryHtml}
                </div>

                ${greeksHtml}

                <div class="sb-strat-footer">
                    <span class="sb-strat-time">Entered: ${(pos.entry_time || '').split(' ')[1] || (pos.entry_time || '')}</span>
                    <button class="sb-btn-exit" onclick="StrategyBuilder.exitPosition('${pos.id}', event)">
                        Exit
                    </button>
                </div>
            `;

            container.appendChild(item);
        });
    }

    /**
     * Load an active strategy's legs into the builder on click
     */
    function loadStrategyIntoBuilder(posId) {
        const pos = activePositionsDict[posId];
        if (!pos) return;

        currentSelectedPosId = posId;

        // Highlight selected in sidebar
        document.querySelectorAll('.sb-strat-item').forEach(el => el.classList.remove('active'));
        const itemEl = document.getElementById(`sb-pos-item-${posId}`);
        if (itemEl) itemEl.classList.add('active');

        // Update titles
        lastStrategyName = pos.name;
        lastStrategySource = pos.source || "ACTIVE PAPER";
        const nameEl = document.getElementById('sb-summary-strategy-name');
        if (nameEl) nameEl.innerText = pos.name;
        const tagEl = document.getElementById('sb-summary-type-badge');
        if (tagEl) {
            tagEl.innerText = lastStrategySource;
            tagEl.className = "sb-badge-tag sb-tag-custom";
        }

        // Map legs
        activeLegs = (pos.legs || []).map(l => ({
            id: l.id || (Date.now() + Math.random().toString(36).substr(2, 4)),
            action: l.action,
            lots: l.lots || 1,
            expiry: l.expiry || 'LIVE',
            strike: l.strike,
            opt_type: l.opt_type || l.type || 'CE',
            price: l.price || 100,
            iv: l.iv || 15
        }));

        renderBasket();
        triggerAnalyze();
        startTrackerPolling(posId);
    }

    /**
     * Deploy Strategy as Paper Trade
     */
    async function deployStrategy() {
        if (!activeLegs.length) {
            alert("No legs to deploy! Please add legs to basket first.");
            return;
        }
        try {
            const res = await fetch('/api/portfolio/deploy', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: lastStrategyName,
                    legs: activeLegs,
                    source: lastStrategySource
                })
            });
            const data = await res.json();
            if (data.ok) {
                alert(`Strategy '${lastStrategyName}' deployed successfully as paper trade!`);
                await fetchPortfolio();
                if (data.position && data.position.id) {
                    loadStrategyIntoBuilder(data.position.id);
                }
            } else {
                alert(`Deploy failed: ${data.error}`);
            }
        } catch (e) {
            alert(`Deploy error: ${e}`);
        }
    }

    /**
     * Exit Active Paper Position
     */
    async function exitPosition(id, event) {
        if (event && event.stopPropagation) {
            event.stopPropagation();
        }
        if (!confirm("Are you sure you want to exit this paper position?")) return;

        try {
            const res = await fetch('/api/portfolio/exit', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: id })
            });
            const data = await res.json();
            if (data.ok) {
                const pnl = data.position ? data.position.realized_pnl : 0;
                alert(`Position exited! Realized P&L: ₹${Math.round(pnl).toLocaleString('en-IN')}`);
                if (currentSelectedPosId === id) {
                    currentSelectedPosId = null;
                    stopTrackerPolling();
                    hideTrackerPanel();
                    clearBasket();
                }
                fetchPortfolio();
            }
        } catch (e) {
            console.error("StrategyBuilder exitPosition error:", e);
        }
    }

    // ── STRATEGY BUILDER BRIDGE METHODS (for Momentum Trigger & External Radars) ──

    function setStrategyName(name, source) {
        lastStrategyName = name || "Custom Strategy";
        lastStrategySource = source || "MANUAL";
        const nameEl = document.getElementById('sb-summary-strategy-name');
        if (nameEl) nameEl.innerText = lastStrategyName;
        const tagEl = document.getElementById('sb-summary-type-badge');
        if (tagEl) {
            tagEl.innerText = lastStrategySource;
            tagEl.className = "sb-badge-tag sb-tag-custom";
        }
    }

    function addLegDirect(legObj) {
        if (!legObj) return;
        if (!legObj.id) legObj.id = 'leg_' + Date.now() + Math.random().toString(36).substr(2, 4);
        activeLegs.push(legObj);
        renderBasket();
        triggerAnalyze();
    }

    async function deployStrategyDirect(name, legs, meta) {
        try {
            const payload = {
                name: name || lastStrategyName,
                legs: legs || activeLegs,
                source: (meta && meta.source) || lastStrategySource || 'MOMENTUM_TRIGGER',
                sl_premium: meta && meta.sl_premium,
                target_premiums: meta && meta.target_premiums,
                trigger_context: meta && meta.trigger_context
            };
            const res = await fetch('/api/portfolio/deploy', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (data.ok && data.position) {
                await fetchPortfolio();
                loadStrategyIntoBuilder(data.position.id);
                return data.position;
            }
        } catch (e) {
            console.error("StrategyBuilder deployStrategyDirect error:", e);
        }
        return null;
    }

    // ── LIVE TRADE TRACKER CONTROLLER & POLLER ──

    function startTrackerPolling(posId) {
        stopTrackerPolling();
        pollTracker(posId);
        trackerPollTimer = setInterval(() => {
            if (currentSelectedPosId === posId && currentMainMode === 'studio') {
                pollTracker(posId);
            } else {
                stopTrackerPolling();
            }
        }, 5000);
    }

    function stopTrackerPolling() {
        if (trackerPollTimer) {
            clearInterval(trackerPollTimer);
            trackerPollTimer = null;
        }
    }

    async function pollTracker(posId) {
        try {
            const res = await fetch(`/api/live_tracker/${posId}`);
            if (!res.ok) return;
            const data = await res.json();
            if (data.ok && data.tracker) {
                renderTrackerPanel(data.tracker);
            }
        } catch (e) {
            console.error("Tracker poll error:", e);
        }
    }

    function hideTrackerPanel() {
        const panel = document.getElementById('sb-live-guidance-panel');
        if (panel) panel.style.display = 'none';
    }

    function renderTrackerPanel(t) {
        const panel = document.getElementById('sb-live-guidance-panel');
        if (!panel) return;
        panel.style.display = 'block';

        const pnlSign = (t.total_pnl >= 0) ? '+' : '';
        const pnlColor = (t.total_pnl >= 0) ? '#00e676' : '#ff3366';
        const spotSign = (t.spot_move >= 0) ? '+' : '';

        const badgeColor = t.badge_color || '#00e5ff';
        const phaseLabel = (t.phase || 'DEVELOPING').replace('_', ' ');

        let actionsHtml = '';
        if (t.actions && t.actions.length > 0) {
            actionsHtml = t.actions.map(act => {
                let btnClass = 'sb-tracker-btn-be';
                if (act.action === 'tighten_be') btnClass = 'sb-tracker-btn-be';
                else if (act.action === 'mark_t1') btnClass = 'sb-tracker-btn-t1';
                else if (act.action === 'exit') btnClass = 'sb-tracker-btn-exit';

                const targetVal = act.target_sl !== undefined ? act.target_sl : 'null';
                return `<button class="sb-tracker-action-btn ${btnClass}" onclick="StrategyBuilder.executeTrackerAction('${act.action}', ${targetVal})" title="${act.description || ''}">
                    ${act.label}
                </button>`;
            }).join('');
        }

        panel.innerHTML = `
            <div class="sb-tracker-card" style="border: 1.5px solid ${badgeColor}44; box-shadow: 0 4px 20px rgba(0,0,0,0.6), 0 0 15px ${badgeColor}22;">
                <!-- Header -->
                <div class="sb-tracker-header">
                    <div class="sb-tracker-title-row">
                        <div class="sb-tracker-pulse-dot" style="background:${badgeColor}; box-shadow:0 0 8px ${badgeColor};"></div>
                        <span class="sb-tracker-strat-name">${t.strategy_name}</span>
                        <span class="sb-tracker-phase-badge" style="background:${badgeColor}22; color:${badgeColor}; border:1px solid ${badgeColor}66;">
                            ● ${phaseLabel}
                        </span>
                        <span class="sb-tracker-src-tag">${(t.source || 'LIVE').replace('_', ' ')}</span>
                    </div>
                    <div class="sb-tracker-pnl-block">
                        <span class="sb-tracker-pnl-val" style="color:${pnlColor};">${pnlSign}₹${Math.round(t.total_pnl).toLocaleString('en-IN')}</span>
                        <span class="sb-tracker-pnl-pct" style="color:${pnlColor};">(${pnlSign}${t.pnl_pct.toFixed(1)}%)</span>
                    </div>
                </div>

                <!-- 4 Diagnostics Tiles -->
                <div class="sb-tracker-metrics-grid">
                    <div class="sb-tracker-tile">
                        <div class="sb-tracker-tile-lbl">PRIMARY LEG &amp; LTP</div>
                        <div class="sb-tracker-tile-val text-white">
                            ${t.primary_leg.action} ${t.primary_leg.strike} ${t.primary_leg.opt_type}
                        </div>
                        <div class="sb-tracker-tile-sub">
                            Entry: <b>₹${t.primary_leg.entry_price.toFixed(1)}</b> → LTP: <b style="color:${t.primary_leg.leg_pnl >= 0 ? '#00e676':'#ff3366'}">₹${t.primary_leg.live_price.toFixed(1)}</b>
                        </div>
                    </div>

                    <div class="sb-tracker-tile">
                        <div class="sb-tracker-tile-lbl">TARGET 1 (₹${t.levels.target_1.toFixed(1)})</div>
                        <div class="sb-tracker-tile-val ${t.flags.target_1_hit ? 'text-green' : 'text-cyan'}">
                            ${t.flags.target_1_hit ? 'TARGET HIT ✓' : `${Math.abs(t.levels.dist_t1_pts).toFixed(1)} pts away`}
                        </div>
                        <div class="sb-tracker-tile-sub">
                            Target 2: <b>₹${t.levels.target_2.toFixed(1)}</b>
                        </div>
                    </div>

                    <div class="sb-tracker-tile">
                        <div class="sb-tracker-tile-lbl">STOP LOSS (₹${t.levels.stop_loss.toFixed(1)})</div>
                        <div class="sb-tracker-tile-val ${t.flags.sl_hit ? 'text-red' : 'text-yellow'}">
                            ${t.flags.sl_hit ? 'SL BREACHED ⚠️' : `+${t.levels.dist_sl_pts.toFixed(1)} pts cushion`}
                        </div>
                        <div class="sb-tracker-tile-sub">
                            (${t.levels.dist_sl_pct.toFixed(1)}% safe margin)
                        </div>
                    </div>

                    <div class="sb-tracker-tile">
                        <div class="sb-tracker-tile-lbl">GATE &amp; DSP MOMENTUM</div>
                        <div class="sb-tracker-tile-val" style="color:${t.gate.allowed ? '#00e676' : '#ff3366'}; font-size:11.5px;">
                            ${t.gate.allowed ? '🟢 GATE OPEN' : '🔴 GATE BLOCKED'}
                        </div>
                        <div class="sb-tracker-tile-sub">
                            Slope: <b style="color:${t.dsp.slope >= 0 ? '#00e676' : '#ff3366'}">${t.dsp.slope > 0 ? '+' : ''}${t.dsp.slope.toFixed(3)}</b> · Spot: <b>${spotSign}${t.spot_move.toFixed(0)} pt</b>
                        </div>
                    </div>
                </div>

                <!-- Tactical Guidance Banner -->
                <div class="sb-tracker-guidance-banner" style="background:${badgeColor}12; border:1px solid ${badgeColor}44;">
                    <div class="sb-tracker-guidance-icon">💡</div>
                    <div class="sb-tracker-guidance-text">${t.guidance_text}</div>
                </div>

                <!-- Quick Action Buttons -->
                <div class="sb-tracker-actions-bar">
                    ${actionsHtml}
                </div>
            </div>
        `;
    }

    async function executeTrackerAction(actionType, targetSl) {
        if (!currentSelectedPosId) return;
        try {
            if (actionType === 'exit') {
                await exitPosition(currentSelectedPosId);
                return;
            }
            const res = await fetch('/api/live_tracker/action', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    id: currentSelectedPosId,
                    action: actionType,
                    target_sl: targetSl
                })
            });
            const data = await res.json();
            if (data.ok) {
                await fetchPortfolio();
                await pollTracker(currentSelectedPosId);
            } else {
                alert(`Action failed: ${data.error}`);
            }
        } catch (e) {
            console.error("executeTrackerAction error:", e);
        }
    }

    /**
     * Orderbook / History Modal
     */
    function openOrderbook() {
        fetch('/api/portfolio/history')
            .then(res => res.json())
            .then(data => {
                if (data.ok) {
                    const tbody = document.getElementById('sb-history-body');
                    if (!tbody) return;
                    tbody.innerHTML = '';
                    const history = data.history || [];
                    if (history.length === 0) {
                        tbody.innerHTML = '<tr><td colspan="4" class="sb-empty-cell">No exited positions recorded.</td></tr>';
                    } else {
                        history.slice().reverse().forEach(pos => {
                            const pnl = pos.realized_pnl || 0;
                            const color = pnl >= 0 ? '#00e676' : '#ff3366';
                            const tr = document.createElement('tr');
                            tr.innerHTML = `
                                <td>${pos.exit_time || '-'}</td>
                                <td style="font-weight:700; color:#fff;">${pos.name}</td>
                                <td>₹${Math.round(pos.estimated_margin || 0).toLocaleString('en-IN')}</td>
                                <td style="font-weight:800; color:${color}; font-family:var(--font-mono);">${pnl >= 0 ? '+' : ''}₹${Math.round(pnl).toLocaleString('en-IN')}</td>
                            `;
                            tbody.appendChild(tr);
                        });
                    }
                    const modal = document.getElementById('sb-orderbook-modal');
                    if (modal) modal.style.display = 'flex';
                }
            });
    }

    function closeOrderbook() {
        const modal = document.getElementById('sb-orderbook-modal');
        if (modal) modal.style.display = 'none';
    }

    // Compatibility shim
    function switchSubTab() {}
    function buildStrategy() {}
    function setChainView() {}

    return {
        init: init,
        onTabActivated: onTabActivated,
        switchMainMode: switchMainMode,
        toggleAtmLock: toggleAtmLock,
        centerAtm: centerAtm,
        setSpotShift: setSpotShift,
        resetSimulation: resetSimulation,
        newCustomStrategy: newCustomStrategy,
        loadStrategyIntoBuilder: loadStrategyIntoBuilder,
        addLeg: addLeg,
        removeLeg: removeLeg,
        toggleLegAction: toggleLegAction,
        updateLegLots: updateLegLots,
        clearBasket: clearBasket,
        deployStrategy: deployStrategy,
        deployStrategyDirect: deployStrategyDirect,
        exitPosition: exitPosition,
        fetchPortfolio: fetchPortfolio,
        setStrategyName: setStrategyName,
        addLegDirect: addLegDirect,
        triggerAnalyze: triggerAnalyze,
        executeTrackerAction: executeTrackerAction,
        pollTracker: pollTracker,
        openOrderbook: openOrderbook,
        closeOrderbook: closeOrderbook,
        switchSubTab: switchSubTab,
        buildStrategy: buildStrategy,
        setChainView: setChainView
    };
})();
