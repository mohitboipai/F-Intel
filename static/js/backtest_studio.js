/**
 * static/js/backtest_studio.js
 * =============================
 * Interactive Backtest Studio & GEX Move Forecaster frontend logic.
 * Handles running backtests, rendering Plotly charts, displaying granular trade logs,
 * custom numeric exit parameters, target mode toggling, and the comprehensive Strategy Factors Guide.
 */

let currentBacktestData = null;
let currentGexData = null;
let strategyFactorsCatalog = null;

// Safe DOM Helper Functions (Guarantees zero null reference crashes)
function safeSetText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
    return el;
}
function safeSetClass(id, className) {
    const el = document.getElementById(id);
    if (el) el.className = className;
    return el;
}
function safeSetHtml(id, html) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = html;
    return el;
}
function safeSetDisplay(id, display) {
    const el = document.getElementById(id);
    if (el) el.style.display = display;
    return el;
}

function initBacktestStudio() {
    console.log("[BacktestStudio] Initialized.");
    const daysSel = document.getElementById('bt-days-select');
    if (daysSel) {
        daysSel.addEventListener('change', onHorizonChange);
    }
    const modeSel = document.getElementById('bt-mode-select');
    if (modeSel) {
        modeSel.addEventListener('change', onBacktestModeChange);
    }
    const stratSel = document.getElementById('bt-strategy-select');
    if (stratSel) {
        stratSel.addEventListener('change', onStrategySelectChange);
    }
    const sizingSel = document.getElementById('bt-sizing-mode-select');
    if (sizingSel) {
        sizingSel.addEventListener('change', onSizingModeChange);
    }

    // Initialize intel card & preload factor catalog
    updateStrategyIntelCard();
    preloadStrategyFactors();
}

function onSizingModeChange() {
    const sel = document.getElementById('bt-sizing-mode-select');
    const fixedGrp = document.getElementById('bt-grp-fixed-lots');
    if (!sel || !fixedGrp) return;
    if (sel.value === 'FIXED_LOTS') {
        fixedGrp.style.display = 'flex';
    } else {
        fixedGrp.style.display = 'none';
    }
}

function setStudioCapital(val) {
    const el = document.getElementById('bt-capital-input');
    if (el) el.value = val;
}

function onHorizonChange() {
    const sel = document.getElementById('bt-days-select');
    const startGrp = document.getElementById('bt-grp-start-date');
    const endGrp = document.getElementById('bt-grp-end-date');
    if (!sel || !startGrp || !endGrp) return;
    if (sel.value === 'custom') {
        startGrp.style.display = 'flex';
        endGrp.style.display = 'flex';
    } else {
        startGrp.style.display = 'none';
        endGrp.style.display = 'none';
    }
}

function onBacktestModeChange() {
    updateStrategyIntelCard();
}

function setTargetMode(mode) {
    const valInput = document.getElementById('bt-target-mode-val');
    if (valInput) valInput.value = mode;

    const btnBoth = document.getElementById('btn-mode-both');
    const btnT1 = document.getElementById('btn-mode-t1');
    const btnT2 = document.getElementById('btn-mode-t2');

    [btnBoth, btnT1, btnT2].forEach(b => {
        if (b) {
            b.style.background = 'transparent';
            b.style.color = '#94a3b8';
            b.classList.remove('active');
        }
    });

    const activeBtn = mode === 'BOTH' ? btnBoth : (mode === 'T1_ONLY' ? btnT1 : btnT2);
    if (activeBtn) {
        activeBtn.style.background = '#00e5ff';
        activeBtn.style.color = '#0b0f19';
        activeBtn.classList.add('active');
    }

    const grpT1 = document.getElementById('bt-grp-t1');
    const grpT2 = document.getElementById('bt-grp-t2');
    const grpBook = document.getElementById('bt-grp-book-t1');

    if (mode === 'T1_ONLY') {
        if (grpT2) { grpT2.style.opacity = '0.35'; grpT2.style.pointerEvents = 'none'; }
        if (grpBook) { grpBook.style.opacity = '0.35'; grpBook.style.pointerEvents = 'none'; }
        if (grpT1) { grpT1.style.opacity = '1'; grpT1.style.pointerEvents = 'auto'; }
    } else if (mode === 'T2_ONLY') {
        if (grpT1) { grpT1.style.opacity = '0.35'; grpT1.style.pointerEvents = 'none'; }
        if (grpBook) { grpBook.style.opacity = '0.35'; grpBook.style.pointerEvents = 'none'; }
        if (grpT2) { grpT2.style.opacity = '1'; grpT2.style.pointerEvents = 'auto'; }
    } else {
        if (grpT1) { grpT1.style.opacity = '1'; grpT1.style.pointerEvents = 'auto'; }
        if (grpT2) { grpT2.style.opacity = '1'; grpT2.style.pointerEvents = 'auto'; }
        if (grpBook) { grpBook.style.opacity = '1'; grpBook.style.pointerEvents = 'auto'; }
    }

    updateStrategyIntelCard();
}

function setCustomT1(val) {
    const el = document.getElementById('bt-target-input');
    if (el) { el.value = val; onCustomParamsChange(); }
}

function setCustomT2(val) {
    const el = document.getElementById('bt-target2-input');
    if (el) { el.value = val; onCustomParamsChange(); }
}

function setCustomSL(val) {
    const el = document.getElementById('bt-sl-input');
    if (el) { el.value = val; onCustomParamsChange(); }
}

function setBookT1(val) {
    const el = document.getElementById('bt-book-t1-input');
    if (el) { el.value = val; onCustomParamsChange(); }
}

function onCustomParamsChange() {
    updateStrategyIntelCard();
}

function onStrategySelectChange() {
    const stratSel = document.getElementById('bt-strategy-select');
    if (!stratSel) return;

    const strat = stratSel.value;
    const isGex = (strat === 'GEX_MOVES');

    // Adapt trade parameter input fields when GEX forecaster is chosen
    const tradeControls = ['bt-capital-input', 'bt-sizing-mode-select', 'bt-target-input', 'bt-target2-input', 'bt-sl-input', 'bt-book-t1-input', 'bt-trailing-sl-select', 'bt-conf-select', 'bt-gatekeeper-chk', 'bt-trend-chk'];
    tradeControls.forEach(cId => {
        const el = document.getElementById(cId);
        if (el) {
            const grp = el.closest('.bt-input-group');
            if (grp) {
                grp.style.opacity = isGex ? '0.38' : '1.0';
                grp.style.pointerEvents = isGex ? 'none' : 'auto';
            }
        }
    });

    // Apply strategy-tuned custom numeric defaults
    if (strat === 'AFTERNOON_GAMMA_COIL') {
        setTargetMode('BOTH');
        setCustomT1(50);
        setBookT1(50);
        setCustomT2(140);
        setCustomSL(25);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'OI_VELOCITY_SURGE') {
        setTargetMode('BOTH');
        setCustomT1(45);
        setBookT1(50);
        setCustomT2(120);
        setCustomSL(25);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'CONVEXITY_MAXIMIZER' || strat === 'INTRADAY_CONVEXITY_ROCKET') {
        setTargetMode('BOTH');
        setCustomT1(50);
        setBookT1(50);
        setCustomT2(140);
        setCustomSL(30);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'DAILY_MOMENTUM_BUYER' || strat === 'DAILY_BUYER') {
        setTargetMode('BOTH');
        setCustomT1(30);
        setBookT1(50);
        setCustomT2(60);
        setCustomSL(22);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'OPTION_BUYER_20K' || strat === 'BUYER_20K') {
        setTargetMode('BOTH');
        setCustomT1(22);
        setBookT1(60);
        setCustomT2(55);
        setCustomSL(10);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
        const capInp = document.getElementById('bt-capital-input');
        if (capInp) capInp.value = 20000;
        const lotInp = document.getElementById('bt-lots-input');
        if (lotInp) lotInp.value = 1;
    } else if (strat === 'SECOND_ORDER_GREEKS' || strat === 'SECOND_ORDER' || strat === 'VANNA_VOLGA') {
        setTargetMode('BOTH');
        setCustomT1(40);
        setBookT1(50);
        setCustomT2(130);
        setCustomSL(28);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'ROCKET_OTM') {
        setTargetMode('BOTH');
        setCustomT1(50);
        setBookT1(50);
        setCustomT2(130);
        setCustomSL(30);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'RADAR_ATM') {
        setTargetMode('T1_ONLY');
        setCustomT1(80);
        setCustomSL(40);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'FIXED';
    } else if (strat === 'RADAR_TREND' || strat === 'RADAR_OTM') {
        setTargetMode('BOTH');
        setCustomT1(80);
        setBookT1(50);
        setCustomT2(120);
        setCustomSL(40);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'BREAKEVEN';
    } else if (strat === 'INTRADAY_MOMENTUM_DSP' || strat === 'MOMENTUM_DSP') {
        setTargetMode('BOTH');
        setCustomT1(35);
        setBookT1(50);
        setCustomT2(70);
        setCustomSL(20);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'MOMENTUM_REVERSAL';
    } else if (strat === 'SHORT_STRADDLE' || strat === 'SHORT_STRANGLE' || strat === 'IRON_CONDOR' || strat === 'BULL_PUT_SPREAD' || strat === 'BEAR_CALL_SPREAD') {
        setTargetMode('T1_ONLY');
        setCustomT1(50);
        setCustomSL(30);
        const slSel = document.getElementById('bt-trailing-sl-select');
        if (slSel) slSel.value = 'FIXED';
    }

    updateStrategyIntelCard();
}

function updateStrategyIntelCard() {
    const stratSel = document.getElementById('bt-strategy-select');
    if (!stratSel) return;
    const strat = stratSel.value;
    const isGex = (strat === 'GEX_MOVES');

    const intelName = document.getElementById('bt-intel-name');
    const intelCat = document.getElementById('bt-intel-category');
    const intelInd = document.getElementById('bt-intel-indicators');
    const intelConf = document.getElementById('bt-intel-confluence');
    const intelExit = document.getElementById('bt-intel-exit');

    const targetModeVal = document.getElementById('bt-target-mode-val');
    const targetMode = targetModeVal ? targetModeVal.value : 'BOTH';
    const t1Val = document.getElementById('bt-target-input') ? document.getElementById('bt-target-input').value : '50';
    const t2Val = document.getElementById('bt-target2-input') ? document.getElementById('bt-target2-input').value : '140';
    const slVal = document.getElementById('bt-sl-input') ? document.getElementById('bt-sl-input').value : '30';
    const bookVal = document.getElementById('bt-book-t1-input') ? document.getElementById('bt-book-t1-input').value : '50';
    const trailSel = document.getElementById('bt-trailing-sl-select');
    const trailText = trailSel ? trailSel.options[trailSel.selectedIndex].text : 'Breakeven';
    const confSel = document.getElementById('bt-conf-select');
    const confScore = confSel ? confSel.value : '50';
    const gateChk = document.getElementById('bt-gatekeeper-chk');
    const gateOn = gateChk ? gateChk.checked : true;

    // Comprehensive Strategy Metadata Catalog
    const meta = {
        'AFTERNOON_GAMMA_COIL': {
            name: '⚡ Afternoon Gamma Coil Breakout',
            category: 'Expiry-Afternoon Volatility Compression',
            strike: 'OTM Convexity Sweet Spot (₹18–₹45)',
            indicators: '20-min BBW Compression (≤0.10%), Higher Low Base, 9-EMA Reclaim, DSP Slope ≥+0.25'
        },
        'OI_VELOCITY_SURGE': {
            name: '🌊 OI Velocity Surge Squeeze',
            category: 'Institutional Order Flow & Delta Hedging',
            strike: 'Responsive OTM/ATM (₹20–₹55)',
            indicators: 'Order Flow Velocity Ratio ≥1.8x, 9-EMA Flow Alignment, DSP SuperSmoother Momentum'
        },
        'CONVEXITY_MAXIMIZER': {
            name: '💎 Convexity Profit Maximizer',
            category: 'Asymmetric High-Gamma Buyer',
            strike: 'OTM Sweet Spot (₹15–₹55)',
            indicators: 'Net GEX, 40-bar DSP Slope, 9-EMA, VWAP, Session Extremes Breakout'
        },
        'ROCKET_OTM': {
            name: '🚀 OTM Convexity Rocket',
            category: 'Momentum Volatility Explosion',
            strike: 'Deep OTM Sweet Spot (₹15–₹45)',
            indicators: 'GEX Rebalance Radar, 20-EMA Macro Trend, Dealer Wall Proximity'
        },
        'INTRADAY_CONVEXITY_ROCKET': {
            name: '⚡ Intraday Convexity Rocket (0DTE/Tick)',
            category: '1-Min Tick Scalper & Runner',
            strike: 'OTM Dynamic Vega/Gamma (₹15–₹50)',
            indicators: '1-min Ticks, Session Day High/Low, DSP SuperSmoother Slope, 9-EMA'
        },
        'RADAR_TREND': {
            name: '🎯 All-Weather Trend-Aligned Radar',
            category: 'Macro Trend & Gamma Confluence',
            strike: 'ATM Delta ~0.50 (Macro Aligned)',
            indicators: 'Daily 20-EMA Trend Filter, Net Dealer Delta, GEX Rebalance Radar'
        },
        'DAILY_MOMENTUM_BUYER': {
            name: '⚡ Daily Momentum Option Buyer (High Win Rate)',
            category: 'Institutional Momentum & Time Window',
            strike: 'Strict ATM (45Δ–50Δ)',
            indicators: 'Zero-Lag DSP SuperSmoother & COG, Microstructure Gatekeeper, Session Windows (09:40–11:30 & 13:00–14:45)'
        },
        'OPTION_BUYER_20K': {
            name: '🛡️ ₹20K Small-Cap Option Buyer Champion',
            category: 'Constrained Risk / Small Capital (Single Lot)',
            strike: 'OTM Sweet Spot (₹15–₹45) / Single Lot (65 Qty)',
            indicators: 'DSP SuperSmoother Confluence, Second-Order Greeks (Vanna/Volga), Max 10% DD Guardrail'
        },
        'SECOND_ORDER_GREEKS': {
            name: '🔬 Second-Order Adaptive Greeks (Vanna / Volga Convexity)',
            category: 'Dynamic Analytical Greeks & Surface Dynamics',
            strike: 'Volga Sweet Spot (₹25–₹65) / High Volga Efficiency',
            indicators: 'Analytical Gamma (∂²V/∂S²), Vanna Rehedging Velocity (∂²V/∂S∂σ), Volga Convexity (∂²V/∂σ²), Strict DD ≤ 10%'
        },
        'RADAR_ATM': {
            name: 'Option Buyer Radar (ATM Delta)',
            category: 'Directional Delta Breakout',
            strike: 'ATM Delta ~0.50',
            indicators: 'ATM Delta Sensitivity (~0.50), GEX Rebalance Score, IV Expansion'
        },
        'RADAR_OTM': {
            name: 'Option Buyer Radar (OTM Gamma)',
            category: 'OTM Gamma Acceleration',
            strike: '1 Strike OTM',
            indicators: '1-Strike OTM Gamma, Delta Skew (~0.30), Microstructure Gate'
        },
        'INTRADAY_MOMENTUM_DSP': {
            name: '⚡ Intraday Momentum & DSP Breakout',
            category: 'Intraday ATM Momentum',
            strike: 'ATM Breakout',
            indicators: 'MasterSignalEngine DSP Triggers, John Ehlers SuperSmoother, 9-EMA Cross'
        },
        'MOMENTUM_DSP': {
            name: '⚡ Momentum & DSP Breakout',
            category: 'ATM Momentum Cycle',
            strike: 'ATM Breakout',
            indicators: 'MasterSignalEngine DSP Triggers, John Ehlers SuperSmoother, 9-EMA Cross'
        },
        'SHORT_STRADDLE': {
            name: 'Short Straddle (Option Seller Mode)',
            category: 'Delta-Neutral Theta Harvesting',
            strike: 'ATM CE + ATM PE (Straddle)',
            indicators: 'Simultaneous ATM CE + PE Sale, Volatility Risk Premium (IV > RV)'
        },
        'SHORT_STRANGLE': {
            name: '⚖️ Short Strangle (Option Seller Mode)',
            category: 'Delta-Neutral OTM Theta Harvesting',
            strike: 'OTM Strangle (+100 CE / -100 PE)',
            indicators: 'Simultaneous OTM CE + PE Sale, Volatility Risk Premium (IV > RV)'
        },
        'IRON_CONDOR': {
            name: '🛡️ Iron Condor (Defined Risk)',
            category: 'Winged Credit Spread',
            strike: 'Short Strangle ±100 pts + Long Wings ±200 pts',
            indicators: 'Range-Bound Mean Reversion, Low Realized Volatility, 4-Leg Wing Armor'
        },
        'BULL_PUT_SPREAD': {
            name: '📈 Bull Put Spread (Credit Spread)',
            category: 'Bullish Support Defense',
            strike: 'Sell -50 PE / Buy -150 PE',
            indicators: 'Put Wall Defense, Structural Higher Low, Positive GEX Slope'
        },
        'BEAR_CALL_SPREAD': {
            name: '📉 Bear Call Spread (Credit Spread)',
            category: 'Bearish Resistance Defense',
            strike: 'Sell +50 CE / Buy +150 CE',
            indicators: 'Call Wall Defense, Structural Lower High, Negative GEX Slope'
        },
        'GEX_MOVES': {
            name: '📊 GEX Expected Move System',
            category: 'Market Volatility & Move Forecaster',
            strike: 'Full Options Chain Surface (±5% Strikes)',
            indicators: 'Total Net GEX (₹ Cr), Call Wall, Put Wall, Zero Gamma Flip Boundary'
        }
    };

    const sMeta = meta[strat] || {
        name: strat,
        category: 'Quantitative Strategy',
        strike: 'ATM / OTM Rule Based',
        indicators: 'Institutional GEX, Greeks, Volatility Surface'
    };

    const intelStrike = document.getElementById('bt-intel-strike');
    if (intelStrike && sMeta.strike) intelStrike.textContent = sMeta.strike;
    if (intelName) intelName.textContent = sMeta.name;
    if (intelCat) intelCat.textContent = sMeta.category;
    if (intelInd) intelInd.textContent = sMeta.indicators;

    if (isGex) {
        safeSetText('bt-intel-confluence', 'Expected Move Tiers: BIG (>180 pts) | MEDIUM (80–180 pts) | SMALL (<80 pts)');
        safeSetText('bt-intel-exit', 'Regime Forecaster: Realized Next-Day Spot Range vs Dealer Gamma Pressure');
    } else {
        safeSetText('bt-intel-confluence', `Score ≥ ${confScore} | Gatekeeper: ${gateOn ? 'ACTIVE' : 'OFF'}`);
        if (intelExit) {
            if (targetMode === 'T1_ONLY') {
                intelExit.textContent = `Mode: T1_ONLY | Target 1: +${t1Val}% (100% Exit) | Stop Loss: -${slVal}%`;
            } else if (targetMode === 'T2_ONLY') {
                intelExit.textContent = `Mode: T2_ONLY | Target 2: +${t2Val}% (Full Runner) | Stop Loss: -${slVal}%`;
            } else {
                intelExit.textContent = `Mode: BOTH | T1: +${t1Val}% (Book ${bookVal}%) | SL: -${slVal}% (Trail: ${trailText}) | T2: +${t2Val}%`;
            }
        }
    }
}

async function preloadStrategyFactors() {
    try {
        const resp = await fetch('/api/backtest/strategy-factors');
        const data = await resp.json();
        if (data.ok) {
            strategyFactorsCatalog = data.strategies;
        }
    } catch (e) {
        console.warn("[BacktestStudio] Preload factors error:", e);
    }
}

async function openStrategyFactorsModal() {
    const modal = document.getElementById('bt-factors-modal');
    const modalBody = document.getElementById('bt-factors-modal-body');
    if (!modal || !modalBody) return;

    modal.style.display = 'flex';

    if (!strategyFactorsCatalog) {
        try {
            const resp = await fetch('/api/backtest/strategy-factors');
            const data = await resp.json();
            if (data.ok) strategyFactorsCatalog = data.strategies;
        } catch (e) {
            modalBody.innerHTML = `<div style="color:#ef4444; padding:20px;">Failed to load strategy factors: ${e}</div>`;
            return;
        }
    }

    if (!strategyFactorsCatalog || !strategyFactorsCatalog.length) {
        modalBody.innerHTML = `<div style="color:#ef4444; padding:20px;">No factor catalog data found.</div>`;
        return;
    }

    const currentStratId = document.getElementById('bt-strategy-select') ? document.getElementById('bt-strategy-select').value : '';

    let html = `
        <div style="margin-bottom:14px; padding:10px 12px; background:#151822; border:1px solid #232733; border-radius:6px; color:#cbd5e1; font-size:11px;">
            <strong style="color:#00e5ff;">Institutional Framework:</strong> Every strategy in F-Intel evaluates multi-layered quantitative market variables:
            <strong>Dealer Gamma Regimes (GEX)</strong>, <strong>Digital Signal Processing (DSP) cycle slopes</strong>, <strong>Market Maker Wall breakouts</strong>, and <strong>Microstructure Orderflow liquidity traps</strong>.
        </div>
        <div style="display:flex; flex-direction:column; gap:16px;">
    `;

    strategyFactorsCatalog.forEach(strat => {
        const isCurrent = strat.id === currentStratId;
        const borderStyle = isCurrent ? 'border:1.5px solid #00e5ff; background:#121624;' : 'border:1px solid #202433; background:#10131c;';
        const currentBadge = isCurrent ? '<span style="background:#00e5ff; color:#0b0f19; font-weight:700; padding:2px 6px; border-radius:3px; font-size:9px; margin-left:6px;">ACTIVE SELECTION</span>' : '';

        // Plain-English summary block (only rendered if field exists)
        const simpleSummaryHtml = strat.simple_summary ? `
            <div style="margin-bottom:10px; padding:9px 12px; background:rgba(251,191,36,0.06); border:1px solid rgba(251,191,36,0.2); border-left:3px solid #fbbf24; border-radius:5px; display:flex; gap:8px; align-items:flex-start;">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#fbbf24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:1px;"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                <div>
                    <div style="font-size:9.5px; font-weight:700; color:#fbbf24; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:3px;">In Plain English — What Is This Strategy?</div>
                    <div style="font-size:11.5px; color:#e2e8f0; line-height:1.55;">${strat.simple_summary}</div>
                </div>
            </div>
        ` : '';

        html += `
            <div style="${borderStyle} border-radius:6px; padding:14px; transition:border-color 0.2s;">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
                    <div>
                        <div style="display:flex; align-items:center;">
                            <h4 style="margin:0; font-size:13px; color:#f8fafc; font-weight:700;">${strat.name}</h4>
                            ${currentBadge}
                        </div>
                        <div style="display:flex; gap:10px; margin-top:3px; font-size:10.5px; color:#94a3b8;">
                            <span>Category: <strong style="color:#38bdf8;">${strat.category}</strong></span>
                            <span>•</span>
                            <span>Timeframe: <strong style="color:#e2e8f0;">${strat.timeframe}</strong></span>
                            <span>•</span>
                            <span>Strike: <strong style="color:#fbbf24;">${strat.strike_selection}</strong></span>
                        </div>
                    </div>
                    <div style="text-align:right; font-size:10px; color:#64748b; font-family:monospace;">
                        T1: +${strat.default_t1_pct}% | T2: +${strat.default_t2_pct}% | SL: -${strat.default_sl_pct}%
                    </div>
                </div>

                ${simpleSummaryHtml}

                <p style="margin:0 0 10px 0; font-size:11px; color:#94a3b8; line-height:1.45;">${strat.description}</p>

                <!-- Confluence Factors Table -->
                <div style="background:#090b10; border:1px solid #1a1e2b; border-radius:4px; overflow:hidden; margin-bottom:10px;">
                    <table style="width:100%; border-collapse:collapse; font-size:10.5px;">
                        <thead>
                            <tr style="background:#151822; color:#94a3b8; text-align:left; border-bottom:1px solid #1f2535;">
                                <th style="padding:6px 10px; font-weight:700;">Factor / Indicator</th>
                                <th style="padding:6px 10px; font-weight:700;">Weight</th>
                                <th style="padding:6px 10px; font-weight:700;">Mathematical Trigger Condition</th>
                                <th style="padding:6px 10px; font-weight:700;">Underlying Metric</th>
                            </tr>
                        </thead>
                        <tbody>
        `;

        (strat.confluence_factors || []).forEach((f, idx) => {
            const bg = idx % 2 === 0 ? 'transparent' : 'rgba(255,255,255,0.015)';
            html += `
                <tr style="background:${bg}; border-bottom:1px solid rgba(255,255,255,0.03);">
                    <td style="padding:6px 10px; font-weight:600; color:#f1f5f9;">${f.factor}</td>
                    <td style="padding:6px 10px; font-weight:700; color:#00e5ff;">${f.weight}</td>
                    <td style="padding:6px 10px; color:#94a3b8; font-family:monospace;">${f.condition}</td>
                    <td style="padding:6px 10px; color:#64748b;">${f.metric}</td>
                </tr>
            `;
        });

        html += `
                        </tbody>
                    </table>
                </div>

                <!-- Exit Architecture -->
                <div style="display:flex; flex-wrap:wrap; gap:8px; font-size:10.5px; background:rgba(0,229,255,0.03); border:1px solid rgba(0,229,255,0.1); border-radius:4px; padding:8px 10px;">
        `;

        if (strat.exit_rules) {
            for (const [k, v] of Object.entries(strat.exit_rules)) {
                const label = k.replace(/_/g, ' ').toUpperCase();
                html += `<div><strong style="color:#00e5ff;">${label}:</strong> <span style="color:#94a3b8;">${v}</span></div>`;
            }
        }

        html += `
                </div>
            </div>
        `;
    });

    html += `</div>`;
    modalBody.innerHTML = html;
}

function closeStrategyFactorsModal() {
    const modal = document.getElementById('bt-factors-modal');
    if (modal) modal.style.display = 'none';
}

async function runStudioBacktest() {
    const stratSelect = document.getElementById('bt-strategy-select');
    const modeSelect = document.getElementById('bt-mode-select');
    const daysSelect = document.getElementById('bt-days-select');
    const startDateInput = document.getElementById('bt-start-date');
    const endDateInput = document.getElementById('bt-end-date');

    const targetModeVal = document.getElementById('bt-target-mode-val');
    const targetMode = targetModeVal ? targetModeVal.value : 'BOTH';
    const targetInput = document.getElementById('bt-target-input');
    const target2Input = document.getElementById('bt-target2-input');
    const slInput = document.getElementById('bt-sl-input');
    const bookT1Input = document.getElementById('bt-book-t1-input');
    const trailingSlSelect = document.getElementById('bt-trailing-sl-select');
    const confSelect = document.getElementById('bt-conf-select');
    const lotsInput = document.getElementById('bt-lots-input');
    const capitalInput = document.getElementById('bt-capital-input');
    const sizingSelect = document.getElementById('bt-sizing-mode-select');
    const gatekeeperChk = document.getElementById('bt-gatekeeper-chk');
    const trendChk = document.getElementById('bt-trend-chk');
    const runBtn = document.getElementById('btn-run-backtest');
    const statusMsg = document.getElementById('bt-status-msg');

    const strategy = stratSelect ? stratSelect.value : 'CONVEXITY_MAXIMIZER';
    const mode = modeSelect ? modeSelect.value : 'intraday';
    const isCustomHorizon = daysSelect && daysSelect.value === 'custom';
    const days = (daysSelect && !isCustomHorizon) ? parseInt(daysSelect.value) : 0;
    const start_date = (isCustomHorizon && startDateInput) ? startDateInput.value : '';
    const end_date = (isCustomHorizon && endDateInput) ? endDateInput.value : '';

    // Direct custom numeric parsing
    const target = targetInput ? (parseFloat(targetInput.value) / 100.0) : 0.50;
    const target_2 = (targetMode === 'T1_ONLY' || !target2Input) ? null : (parseFloat(target2Input.value) / 100.0);
    const sl = slInput ? (parseFloat(slInput.value) / 100.0) : 0.30;
    const book_pct_t1 = bookT1Input ? (parseFloat(bookT1Input.value) / 100.0) : 0.50;
    const trailing_sl = trailingSlSelect ? trailingSlSelect.value : 'BREAKEVEN';
    const confluence = confSelect ? parseFloat(confSelect.value) : 50.0;
    const lots = lotsInput ? parseInt(lotsInput.value) : 1;
    const capital = capitalInput ? (parseFloat(capitalInput.value) || 100000.0) : 100000.0;
    const sizing_mode = sizingSelect ? sizingSelect.value : 'MAX_CAPITAL';
    const gatekeeper = gatekeeperChk ? gatekeeperChk.checked : true;
    const trend_filter = trendChk ? trendChk.checked : false;

    if (runBtn) {
        runBtn.disabled = true;
        runBtn.innerHTML = `<span class="spinner" style="display:inline-block;width:14px;height:14px;border:2px solid rgba(255,255,255,0.3);border-top-color:#fff;border-radius:50%;animation:spin 0.8s linear infinite;margin-right:6px;"></span> Running...`;
    }
    if (statusMsg) statusMsg.textContent = "Simulating historical trades across institutional dataset...";

    try {
        if (strategy === 'GEX_MOVES') {
            const resp = await fetch(`/api/backtest/gex-moves?days=${days || 365}`);
            const data = await resp.json();
            if (data.ok) {
                currentGexData = data;
                renderGexMoveResults(data);
                if (statusMsg) statusMsg.textContent = `Completed: Evaluated ${data.summary.total_days_evaluated} trading days.`;
            } else {
                alert("GEX Backtest failed: " + (data.error || "Unknown error"));
            }
        } else {
            const payload = {
                strategy,
                mode,
                days,
                start_date,
                end_date,
                target_mode: targetMode,
                book_pct_t1: book_pct_t1,
                sl,
                target,
                target_2,
                trailing_sl,
                confluence,
                lots,
                capital,
                sizing_mode,
                gatekeeper,
                trend_filter
            };
            const resp = await fetch('/api/backtest/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await resp.json();
            if (data.ok) {
                currentBacktestData = data;
                renderStrategyBacktestResults(data);
                const periodText = isCustomHorizon ? `${start_date} to ${end_date}` : `${data.start_date} to ${data.end_date}`;
                if (statusMsg) statusMsg.textContent = `Completed: Simulated ${data.summary.total_trades} trades across ${periodText}.`;
            } else {
                alert("Strategy Backtest failed: " + (data.error || "Unknown error"));
            }
        }
    } catch (err) {
        console.error("Backtest execution error:", err);
        alert("Backtest failed to execute: " + err);
    } finally {
        if (runBtn) {
            runBtn.disabled = false;
            runBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg> <span>Run Backtest</span>`;
        }
    }
}

function renderStrategyBacktestResults(data) {
    if (!data || !data.summary) return;
    const s = data.summary;
    const initCap = s.initial_capital !== undefined ? s.initial_capital : 100000;
    const finalCap = s.final_capital !== undefined ? s.final_capital : (initCap + (s.total_net_pnl || 0));
    const roiPct = s.total_roi_pct !== undefined ? s.total_roi_pct : (((finalCap - initCap) / initCap) * 100);
    const peakCap = s.peak_capital !== undefined ? s.peak_capital : Math.max(initCap, finalCap);
    const minLots = s.min_lots !== undefined ? s.min_lots : 1;
    const maxLots = s.max_lots !== undefined ? s.max_lots : 1;

    // Reset tile labels to standard trading metrics
    safeSetText('bt-lbl-tile-1', 'Initial Capital');
    safeSetText('bt-lbl-tile-2', 'Final Equity');
    safeSetText('bt-lbl-tile-3', 'Compounded ROI %');
    safeSetText('bt-lbl-tile-4', 'Peak Capital');
    safeSetText('bt-lbl-tile-5', 'Max Drawdown');
    safeSetText('bt-lbl-tile-6', 'Win Rate / PF');
    safeSetText('bt-lbl-tile-7', 'Lots Used Range');
    safeSetText('bt-lbl-tile-8', 'Total Trades');

    // Populate tile values
    safeSetText('bt-metric-init-cap', formatInr(initCap));
    safeSetClass('bt-metric-init-cap', 'sb-stat-kpi-val');

    safeSetText('bt-metric-final-cap', formatInr(finalCap));
    safeSetClass('bt-metric-final-cap', finalCap >= initCap ? 'sb-stat-kpi-val text-green' : 'sb-stat-kpi-val text-red');

    const sign = roiPct >= 0 ? '+' : '';
    safeSetText('bt-metric-roi-pct', `${sign}${roiPct.toFixed(1)}%`);
    safeSetClass('bt-metric-roi-pct', roiPct >= 0 ? 'sb-stat-kpi-val text-green' : 'sb-stat-kpi-val text-red');

    safeSetText('bt-metric-peak-cap', formatInr(peakCap));
    safeSetClass('bt-metric-peak-cap', 'sb-stat-kpi-val');

    const ddPct = s.max_drawdown_pct !== undefined ? ` (-${s.max_drawdown_pct.toFixed(1)}%)` : '';
    safeSetText('bt-metric-max-dd', `${formatInr(s.max_drawdown)}${ddPct}`);
    safeSetClass('bt-metric-max-dd', 'sb-stat-kpi-val text-red');

    const pfStr = (s.profit_factor !== undefined && !isNaN(s.profit_factor)) ? s.profit_factor.toFixed(2) : '0.00';
    safeSetText('bt-metric-win-rate', `${s.win_rate_pct}% (PF ${pfStr})`);
    safeSetClass('bt-metric-win-rate', 'sb-stat-kpi-val');

    const lotsText = s.sizing_mode === 'MAX_CAPITAL' ? `${minLots} – ${maxLots} Lots (Compounded)` : `${minLots} Lots (Fixed)`;
    safeSetText('bt-metric-lots-range', lotsText);
    safeSetClass('bt-metric-lots-range', 'sb-stat-kpi-val font-mono');

    safeSetText('bt-metric-trades', s.total_trades);
    safeSetClass('bt-metric-trades', 'sb-stat-kpi-val');

    // Backward-compatible fallback bindings
    safeSetText('bt-metric-net-pnl', formatInr(s.total_net_pnl, true));
    safeSetClass('bt-metric-net-pnl', s.total_net_pnl >= 0 ? 'sb-stat-kpi-val text-green' : 'sb-stat-kpi-val text-red');
    safeSetText('bt-net-pnl-label', 'Total Net P&L');
    safeSetText('bt-win-rate-label', 'Win Rate');
    safeSetText('bt-metric-profit-factor', pfStr);
    safeSetText('bt-pf-label', 'Profit Factor');
    safeSetText('bt-max-dd-label', 'Max Drawdown');
    if (s.sharpe_ratio !== undefined) safeSetText('bt-metric-sharpe', s.sharpe_ratio.toFixed(2));
    safeSetText('bt-sharpe-label', 'Sharpe Ratio');
    safeSetText('bt-trades-label', 'Total Trades');

    const t2Hits = s.target_2_hits !== undefined ? ` / ${s.target_2_hits} T2 Runner` : '';
    safeSetText('bt-target-hits-sub', `${s.target_1_hits} Target${t2Hits} / ${s.stop_loss_hits} SL / ${s.expiry_settlements || 0} Expiry`);

    // Render Equity Curve via Plotly
    renderEquityCurve(data.equity_curve, s.strategy);

    // Render Granular Trade Table
    renderTradeTable(data.trades);

    safeSetDisplay('bt-strategy-panels', 'block');
    safeSetDisplay('bt-gex-panels', 'none');
    safeSetDisplay('btn-export-csv', 'inline-flex');
}

function renderGexMoveResults(data) {
    if (!data || !data.summary) return;
    const s = data.summary;

    // Tile 1: Avg Daily Range
    safeSetText('bt-lbl-tile-1', 'Avg Daily Range');
    safeSetText('bt-metric-init-cap', `${s.avg_next_day_range_pts} pts`);
    safeSetClass('bt-metric-init-cap', 'sb-stat-kpi-val text-green');

    // Tile 2: Tier Accuracy %
    safeSetText('bt-lbl-tile-2', 'Tier Accuracy');
    safeSetText('bt-metric-final-cap', `${s.tier_accuracy_pct}%`);
    safeSetClass('bt-metric-final-cap', 'sb-stat-kpi-val text-green');

    // Tile 3: Range Hit Rate %
    safeSetText('bt-lbl-tile-3', 'Range Hit Rate');
    safeSetText('bt-metric-roi-pct', `${s.range_hit_rate_pct}%`);
    safeSetClass('bt-metric-roi-pct', 'sb-stat-kpi-val text-green');

    // Tile 4: Big Move Days
    safeSetText('bt-lbl-tile-4', 'Big Move Days (>180p)');
    safeSetText('bt-metric-peak-cap', `${s.big_move_days_count} days`);
    safeSetClass('bt-metric-peak-cap', 'sb-stat-kpi-val text-red');

    // Tile 5: Big Move Realization %
    safeSetText('bt-lbl-tile-5', 'Big Move Realization');
    safeSetText('bt-metric-max-dd', `${s.big_move_realization_rate}%`);
    safeSetClass('bt-metric-max-dd', 'sb-stat-kpi-val text-yellow');

    // Tile 6: GEX Correlation
    safeSetText('bt-lbl-tile-6', 'GEX-Range Correlation');
    safeSetText('bt-metric-win-rate', `${s.net_gex_range_correlation}`);
    safeSetClass('bt-metric-win-rate', 'sb-stat-kpi-val text-cyan');

    // Tile 7: Move Regime Model
    safeSetText('bt-lbl-tile-7', 'Forecasting Model');
    safeSetText('bt-metric-lots-range', '3-Tier GEX Surface');
    safeSetClass('bt-metric-lots-range', 'sb-stat-kpi-val font-mono');

    // Tile 8: Days Evaluated
    safeSetText('bt-lbl-tile-8', 'Days Evaluated');
    safeSetText('bt-metric-trades', `${s.total_days_evaluated} Days`);
    safeSetClass('bt-metric-trades', 'sb-stat-kpi-val');

    // Backward-compatible bindings
    safeSetText('bt-metric-net-pnl', `${s.avg_next_day_range_pts} pts`);
    safeSetClass('bt-metric-net-pnl', 'sb-stat-kpi-val text-green');
    safeSetText('bt-net-pnl-label', 'Avg Daily Range');
    safeSetText('bt-win-rate-label', 'Tier Accuracy');
    safeSetText('bt-metric-profit-factor', `${s.range_hit_rate_pct}%`);
    safeSetText('bt-pf-label', 'Range Hit Rate');
    safeSetText('bt-max-dd-label', 'Big Move Days');
    safeSetText('bt-metric-sharpe', `${s.big_move_realization_rate}%`);
    safeSetText('bt-sharpe-label', 'Big Move Realization');
    safeSetText('bt-trades-label', 'Days Evaluated');

    safeSetText('bt-target-hits-sub', `Correlation: ${s.net_gex_range_correlation} | Big Move Realization: ${s.big_move_realization_rate}%`);
    safeSetText('bt-gex-corr-sub', `Correlation: ${s.net_gex_range_correlation} | Avg Big Move: ${s.avg_range_on_big_move_days || 0} pts`);

    // Render Scatter Chart
    renderGexScatterChart(data.scatter_points);

    // Render GEX Day Log Table
    renderGexRecordsTable(data.records);

    safeSetDisplay('bt-strategy-panels', 'none');
    safeSetDisplay('bt-gex-panels', 'block');
    safeSetDisplay('btn-export-csv', 'inline-flex');
}

function renderEquityCurve(equityCurve, stratName) {
    const chartDiv = document.getElementById('bt-equity-chart');
    if (!chartDiv || !equityCurve || !equityCurve.length) return;
    if (typeof Plotly === 'undefined') {
        console.warn('Plotly is not loaded yet');
        return;
    }

    try {
        const x = equityCurve.map(p => p.date);
        const hasCapital = equityCurve[0].capital !== undefined;
        const y = hasCapital ? equityCurve.map(p => p.capital) : equityCurve.map(p => p.cum_pnl);
        const yTitle = hasCapital ? 'Portfolio Equity (₹)' : 'Cumulative P&L (₹)';

        const trace = {
            x: x,
            y: y,
            type: 'scatter',
            mode: 'lines',
            line: { color: '#00e5ff', width: 2.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(0, 229, 255, 0.08)',
            name: hasCapital ? 'Compounded Capital' : 'Cumulative P&L'
        };

        const layout = {
            title: { text: `${stratName} — ${yTitle} Curve`, font: { color: '#f8fafc', size: 14 } },
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            margin: { l: 70, r: 20, t: 40, b: 40 },
            xaxis: { color: '#94a3b8', gridcolor: 'rgba(255,255,255,0.05)', showgrid: true },
            yaxis: { color: '#94a3b8', gridcolor: 'rgba(255,255,255,0.05)', showgrid: true, tickprefix: '₹' },
        };

        Plotly.newPlot(chartDiv, [trace], layout, { responsive: true, displayModeBar: false });
    } catch (err) {
        console.error('Error rendering equity curve:', err);
    }
}

function renderGexScatterChart(points) {
    const chartDiv = document.getElementById('bt-gex-chart') || document.getElementById('bt-gex-scatter-chart');
    if (!chartDiv || !points || !points.length) return;
    if (typeof Plotly === 'undefined') {
        console.warn('Plotly is not loaded yet');
        return;
    }

    try {
        const bigPoints = points.filter(p => p.tier === 'BIG MOVE');
        const medPoints = points.filter(p => p.tier === 'MEDIUM MOVE');
        const smallPoints = points.filter(p => p.tier === 'SMALL MOVE');

        const traceBig = {
            x: bigPoints.map(p => p.x),
            y: bigPoints.map(p => p.y),
            mode: 'markers',
            type: 'scatter',
            name: 'Big Move (>180 pts)',
            marker: { color: '#ef4444', size: 8 }
        };

        const traceMed = {
            x: medPoints.map(p => p.x),
            y: medPoints.map(p => p.y),
            mode: 'markers',
            type: 'scatter',
            name: 'Medium Move (80-180 pts)',
            marker: { color: '#f59e0b', size: 7 }
        };

        const traceSmall = {
            x: smallPoints.map(p => p.x),
            y: smallPoints.map(p => p.y),
            mode: 'markers',
            type: 'scatter',
            name: 'Small Move (<80 pts)',
            marker: { color: '#10b981', size: 7 }
        };

        const layout = {
            title: { text: 'Net GEX (₹ Cr) vs Realized Next-Day Range (pts)', font: { color: '#f8fafc', size: 14 } },
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            margin: { l: 60, r: 20, t: 40, b: 40 },
            xaxis: { title: 'Net GEX (₹ Crores)', color: '#94a3b8', gridcolor: 'rgba(255,255,255,0.05)' },
            yaxis: { title: 'Next-Day Spot Range (pts)', color: '#94a3b8', gridcolor: 'rgba(255,255,255,0.05)' },
            legend: { font: { color: '#cbd5e1' } }
        };

        Plotly.newPlot(chartDiv, [traceBig, traceMed, traceSmall], layout, { responsive: true, displayModeBar: false });
    } catch (err) {
        console.error('Error rendering GEX scatter chart:', err);
    }
}

function renderTradeTable(trades) {
    const tbody = document.getElementById('bt-trades-table-body');
    if (!tbody) return;
    tbody.innerHTML = '';

    if (!trades || !trades.length) {
        tbody.innerHTML = `<tr><td colspan="14" style="text-align:center;color:#64748b;padding:2rem;">No trades simulated.</td></tr>`;
        return;
    }

    trades.forEach(t => {
        const tr = document.createElement('tr');
        const pnl = t.lot_pnl !== undefined ? t.lot_pnl : (t.points * 65);
        const pnlClass = pnl >= 0 ? 'text-green' : 'text-red';
        const pnlSign = pnl >= 0 ? '+' : '';
        const entryStr = t.entry_time ? (t.entry_time.length > 10 ? t.entry_time.slice(0, 16) : `${t.date || ''} ${t.entry_time}`) : (t.entry_date || t.date || '-');
        const exitStr = t.exit_time ? (t.exit_time.length > 10 ? t.exit_time.slice(0, 16) : t.exit_time) : (t.exit_date || '-');
        const action = t.action || t.direction || 'BUY';
        const duration = t.duration_days !== undefined ? `${t.duration_days}d` : (t.hold_days && t.hold_days > 1 ? `${t.hold_days}d` : 'Intraday');
        const lots = t.lots !== undefined ? t.lots : 1;
        const capDeployed = t.capital_deployed !== undefined ? formatInr(t.capital_deployed) : '-';
        const capAfter = t.capital_after !== undefined ? formatInr(t.capital_after) : '-';
        
        // Robust Strike & Bhavcopy Contract Resolution
        const strikeNum = t.strike ? Math.round(t.strike) : '';
        const optType = t.opt_type || '';
        const contractMain = (strikeNum && optType) ? `${strikeNum} ${optType}` : (t.contract || t.symbol || 'NIFTY');
        const bhavSym = t.bhavcopy_symbol || (t.symbol && !t.symbol.startsWith('NIFTY ') ? t.symbol : '');
        const ivText = (t.iv && t.iv > 0) ? `${t.iv}% IV` : '';
        const deltaText = (t.delta !== undefined && t.delta !== null && t.delta !== 0.0) ? `Δ ${t.delta > 0 ? '+' : ''}${t.delta}` : '';
        
        let reasonColor = '#94a3b8';
        const rUpper = String(t.exit_reason || '').toUpperCase();
        if (rUpper.includes('TARGET_2')) reasonColor = '#38bdf8';
        else if (rUpper.includes('TARGET_1') || rUpper.includes('TARGET')) reasonColor = '#10b981';
        else if (rUpper.includes('BREAKEVEN')) reasonColor = '#f59e0b';
        else if (rUpper.includes('MOMENTUM')) reasonColor = '#a855f7';
        else if (rUpper.includes('STOP_LOSS')) reasonColor = '#ef4444';

        tr.innerHTML = `
            <td style="font-weight:700;color:#cbd5e1;">#${t.trade_id}</td>
            <td class="font-mono" style="font-size:0.8rem;">${entryStr}</td>
            <td class="font-mono">
                <div style="font-weight:700; color:#00e5ff; font-size:0.88rem; letter-spacing:0.3px;">${contractMain}</div>
                <div style="font-size:0.7rem; color:#94a3b8; display:flex; align-items:center; gap:6px; margin-top:2px; flex-wrap:wrap;">
                    ${bhavSym ? `<span style="color:#38bdf8; font-family:monospace; font-size:0.68rem;">${bhavSym}</span>` : ''}
                    ${ivText ? `<span style="color:#10b981; background:rgba(16,185,129,0.1); padding:1px 4px; border-radius:3px; font-weight:600; font-size:0.68rem;">${ivText}</span>` : ''}
                    ${deltaText ? `<span style="color:#cbd5e1; font-size:0.68rem;">${deltaText}</span>` : ''}
                </div>
            </td>
            <td class="font-mono" style="font-weight:700; color:#00e5ff;">${lots}</td>
            <td><span style="font-size:0.75rem;padding:2px 6px;border-radius:4px;background:${action === 'BUY' ? 'rgba(16,185,129,0.15)' : 'rgba(239,68,68,0.15)'};color:${action === 'BUY' ? '#10b981' : '#ef4444'};">${action}</span></td>
            <td class="font-mono">₹${Number(t.entry_price).toFixed(1)}</td>
            <td class="font-mono" style="font-size:0.8rem;">${exitStr}</td>
            <td class="font-mono">₹${Number(t.exit_price || t.entry_price).toFixed(1)}</td>
            <td><span style="font-size:0.75rem;padding:2px 8px;border-radius:4px;background:rgba(255,255,255,0.05);color:${reasonColor};font-weight:600;border:1px solid rgba(255,255,255,0.1);">${t.exit_reason}</span></td>
            <td class="font-mono" style="color:#94a3b8;">${capDeployed}</td>
            <td class="font-mono ${pnlClass}" style="font-weight:700;">${pnlSign}₹${Number(pnl).toLocaleString('en-IN', {maximumFractionDigits: 0})}</td>
            <td class="font-mono" style="font-weight:700; color:#f8fafc;">${capAfter}</td>
            <td class="font-mono ${pnlClass}">${pnlSign}${Number(t.roi_pct).toFixed(1)}%</td>
            <td style="color:#94a3b8;font-size:0.8rem;">${duration}</td>
        `;
        tbody.appendChild(tr);
    });
}

function renderGexRecordsTable(records) {
    const tbody = document.getElementById('bt-gex-table-body');
    if (!tbody) return;
    tbody.innerHTML = '';

    if (!records || !records.length) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#64748b;padding:2rem;">No GEX records found for this period.</td></tr>`;
        return;
    }

    records.forEach(r => {
        const tr = document.createElement('tr');
        const tierColor = r.actual_tier === 'BIG MOVE' ? '#ef4444' : (r.actual_tier === 'SMALL MOVE' ? '#10b981' : '#f59e0b');
        const gexCr = Number(r.net_gex_crores || 0);
        const gexColor = gexCr < 0 ? '#ef4444' : '#10b981';
        const hitBadge = r.tier_hit 
            ? '<span style="color:#10b981;font-weight:700;background:rgba(16,185,129,0.12);padding:2px 8px;border-radius:3px;border:1px solid rgba(16,185,129,0.25);">HIT</span>' 
            : '<span style="color:#64748b;background:rgba(255,255,255,0.05);padding:2px 8px;border-radius:3px;">MISSED</span>';

        tr.innerHTML = `
            <td class="font-mono" style="font-size:0.8rem; color:#cbd5e1;">${r.date}</td>
            <td class="font-mono" style="font-weight:600; color:#f8fafc;">${Number(r.spot).toFixed(1)}</td>
            <td class="font-mono" style="color:${gexColor}; font-weight:600;">${gexCr > 0 ? '+' : ''}${gexCr.toFixed(1)} Cr</td>
            <td style="font-size:0.8rem; color:#94a3b8;">${r.predicted_tier || '-'}</td>
            <td class="font-mono" style="font-size:0.8rem; color:#00e5ff;">${r.predicted_range || '-'}</td>
            <td class="font-mono" style="font-weight:700; color:#f8fafc;">${r.actual_range_pts} pts</td>
            <td><span style="font-size:0.75rem;padding:2px 8px;border-radius:4px;background:rgba(255,255,255,0.05);color:${tierColor};font-weight:700;">${r.actual_tier}</span></td>
            <td>${hitBadge}</td>
        `;
        tbody.appendChild(tr);
    });
}

function exportTradesToCsv() {
    exportCurrentBacktestCsv();
}

function exportCurrentBacktestCsv() {
    const stratSelect = document.getElementById('bt-strategy-select');
    const strat = stratSelect ? stratSelect.value : '';

    if (strat === 'GEX_MOVES' && currentGexData && currentGexData.records) {
        exportGexCsv(currentGexData.records);
        return;
    }

    if (currentBacktestData && currentBacktestData.job_id) {
        window.location.href = `/api/backtest/export?job_id=${currentBacktestData.job_id}`;
    } else {
        const daysSelect = document.getElementById('bt-days-select');
        const days = daysSelect ? daysSelect.value : 365;
        window.location.href = `/api/backtest/export?strategy=${strat || 'RADAR_ATM'}&days=${days}`;
    }
}

function exportGexCsv(records) {
    if (!records || !records.length) return;
    let csv = "Date,Spot,Net_GEX_Crores,Predicted_Tier,Predicted_Range,Actual_Range_Pts,Actual_Tier,Outcome\n";
    records.forEach(r => {
        csv += `"${r.date}",${r.spot},${r.net_gex_crores},"${r.predicted_tier || ''}","${r.predicted_range || ''}",${r.actual_range_pts},"${r.actual_tier}","${r.tier_hit ? 'HIT' : 'MISSED'}"\n`;
    });
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", `fintel_gex_expected_moves_${new Date().toISOString().slice(0,10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

function filterGexTable() {
    const input = document.getElementById('bt-gex-search');
    if (!input || !currentGexData || !currentGexData.records) return;
    const filter = input.value.toLowerCase();
    const filtered = currentGexData.records.filter(r => 
        (r.date && r.date.toLowerCase().includes(filter)) ||
        (r.predicted_tier && r.predicted_tier.toLowerCase().includes(filter)) ||
        (r.actual_tier && r.actual_tier.toLowerCase().includes(filter))
    );
    renderGexRecordsTable(filtered);
}

function filterTradeTable() {
    const input = document.getElementById('bt-table-search');
    if (!input || !currentBacktestData || !currentBacktestData.trades) return;
    const filter = input.value.toLowerCase();
    const filtered = currentBacktestData.trades.filter(t => 
        t.contract.toLowerCase().includes(filter) ||
        t.exit_reason.toLowerCase().includes(filter) ||
        t.entry_date.includes(filter)
    );
    renderTradeTable(filtered);
}

function formatInr(val, showSign = false) {
    if (val === undefined || val === null || isNaN(val)) return '₹0';
    const num = Math.abs(val).toLocaleString('en-IN', { maximumFractionDigits: 0 });
    if (showSign) {
        const sign = val >= 0 ? '+' : '-';
        return `${sign}₹${num}`;
    }
    return val < 0 ? `-₹${num}` : `₹${num}`;
}
