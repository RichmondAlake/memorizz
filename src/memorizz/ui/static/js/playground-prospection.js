// MemoRizz Prospection Loop in the Playground:
// 1. Minimal 1-line suggestion nudge above the chat composer (hidden when idle)
//    + subtle Prospection status pill in the composer toolbar.
// 2. Visually friendly, borderless "Prospection" inspector side tab (Option B):
//    autonomy & trigger controls, budget/KPIs, filterable prospect queue,
//    inline approvals & outcome feedback, seed weights, capabilities, policy tuning.
(function() {
    'use strict';
    const dock = document.getElementById('pg-prospection');
    if (!dock || typeof AGENT_ID === 'undefined') return;

    const readOnly = Boolean(document.body && document.body.dataset.readOnly === 'true');
    const cards = dock.querySelector('.pg-prospection-cards');

    // Quick controls now live cleanly inside the Prospection inspector tab
    const levelEl = document.getElementById('pg-prospection-level');
    const tickEl = document.getElementById('pg-prospection-tick');
    const shadowEl = document.getElementById('pg-prospection-shadow');
    const scanEl = document.getElementById('pg-prospection-scan');
    const predictEl = document.getElementById('pg-prospection-predict');
    const noteEl = document.querySelector('#pg-panel-prospection .pg-prospection-note');

    const chipEl = document.getElementById('pg-prospection-chip');
    const factEl = document.getElementById('pg-prospection-fact');
    const composerAnchor = document.getElementById('pg-prosp-anchor');
    const composerPill = document.getElementById('pg-composer-prosp');
    const composerPillLabel = document.getElementById('pg-composer-prosp-label');
    const composerTip = document.getElementById('pg-composer-prosp-tip');

    // Inspector tab elements (Option B)
    const tabBtn = document.getElementById('pg-tab-prospection');
    const piRunBtn = document.getElementById('pg-pi-run');
    const piSnoozeBtn = document.getElementById('pg-pi-snooze');
    const piRefreshBtn = document.getElementById('pg-pi-refresh');
    const piStatusEl = document.getElementById('pg-pi-status');
    const piKpisEl = document.getElementById('pg-pi-kpis');
    const piFiltersEl = document.getElementById('pg-pi-filters');
    const piListEl = document.getElementById('pg-pi-list');
    const piMetricsBody = document.getElementById('pg-pi-metrics-body');
    const piCapsBody = document.getElementById('pg-pi-caps-body');
    const piPolicyForm = document.getElementById('pg-pi-policy-form');
    const piSaveNote = document.getElementById('pg-pi-save-note');

    const base = `/api/agents/${encodeURIComponent(AGENT_ID)}/prospection`;
    const approvalsBase = `/api/agents/${encodeURIComponent(AGENT_ID)}/approvals`;

    const QUIET_MS = 6000;
    const POLL_MS = 15000;
    const LEVEL_NOTES = {
        off: 'Off — prospection does not run in the background.',
        low: 'Proposes next steps only; nothing runs without you.',
        medium: 'Auto-runs read-only prep; reversible & outbound actions wait for you.',
        high: 'Auto-runs read-only and reversible actions; outbound actions wait for you.'
    };
    const BADGE_NOTES = {
        low: 'Prospection proposes next steps from stored memory.',
        medium: 'Prospection auto-runs read-only prep; side-effecting actions ask first.',
        high: 'Prospection auto-runs reversible actions; outbound actions ask first.',
        ultra: 'Prospection anticipates habits and runs reversible prep.',
        shadow: 'Shadow mode: simulates and logs prospects quietly without surfacing.'
    };

    const STATUS_LABELS = {
        proposed: 'Ready',
        accepted: 'Accepted',
        executed: 'Completed',
        awaiting_approval: 'Needs approval',
        failed: 'Failed',
        running: 'Running…',
        deferred: 'Snoozed',
        rejected: 'Dismissed',
        expired: 'Expired',
        stale: 'Expired',
        shadow: 'Shadow'
    };

    const OUTCOME_LABELS = {
        useful: 'Helpful',
        not_useful: 'Not helpful',
        situation_did_not_occur: 'Did not apply'
    };

    let state = null;
    let metricsData = null;
    let capsData = null;
    let activeFilter = '';
    let shown = null;
    let hiddenIds = new Set();
    let tipCloseTimer = null;
    let pendingFocusId = null;
    let checking = false;
    let inspectorRefreshing = false;
    let lastInput = 0;
    let nextCheck = 0;
    let trigger = 'event';

    function memoryId() {
        const input = document.getElementById('pg-memory-id');
        return input ? (input.value || '').trim() : '';
    }

    function busy() {
        const send = document.getElementById('pg-send-btn');
        const stop = document.getElementById('pg-stop-btn');
        return Boolean((send && send.disabled) || (stop && stop.style.display !== 'none'));
    }

    async function call(path, body, method) {
        const httpMethod = method || (body === undefined ? 'GET' : 'POST');
        const init = {method: httpMethod, headers: {}};
        if (body !== undefined) {
            init.headers['Content-Type'] = 'application/json';
            init.body = JSON.stringify(body);
        }
        const response = await fetch(base + path, init);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        return data;
    }

    function line(className, text) {
        const el = document.createElement('div');
        el.className = className;
        el.textContent = text;
        return el;
    }

    function pill(text, modifier) {
        const el = document.createElement('span');
        el.className = modifier ? `pg-prospect-pill ${modifier}` : 'pg-prospect-pill';
        el.textContent = text;
        return el;
    }

    function button(label, className, onClick) {
        const el = document.createElement('button');
        el.type = 'button';
        el.className = className ? `btn btn-sm ${className}` : 'btn btn-sm';
        el.textContent = label;
        el.addEventListener('click', onClick);
        return el;
    }

    function cleanActionRef(ref) {
        if (!ref) return '';
        return String(ref).replace(/^(tool|workflow):/, '');
    }

    function riskChipText(tier) {
        if (tier === 0) return 'Read-only';
        if (tier === 1) return 'Reversible';
        return 'Approval';
    }

    function plainPreview(text) {
        return String(text || '')
            .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
            .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
            .replace(/```[\s\S]*?```/g, '')
            .replace(/`([^`]+)`/g, '$1')
            .replace(/^\s*#{1,6}\s+/gm, '')
            .replace(/^\s*[-*+]\s+/gm, '')
            .replace(/\*\*([^*]+)\*\*/g, '$1')
            .replace(/\*([^*]+)\*/g, '$1')
            .replace(/\s+/g, ' ')
            .trim();
    }

    function openProspectionTab() {
        if (typeof openInspectorTab === 'function') {
            openInspectorTab('prospection');
        } else if (tabBtn) {
            tabBtn.click();
        }
    }

    function getReadyProspects() {
        const recent = (state && Array.isArray(state.recent)) ? state.recent : [];
        const live = recent.filter(p => p && (p.status === 'proposed' || p.status === 'awaiting_approval'));
        const mid = memoryId();
        if (!mid) return live;
        // Prefer suggestions from the active thread first
        const onThread = live.filter(p => !p.memory_id || p.memory_id === mid);
        const others = live.filter(p => p.memory_id && p.memory_id !== mid);
        return [...onThread, ...others];
    }

    function countReadyInState() {
        return getReadyProspects().length;
    }

    function pickComposerCandidate(ignoreHidden) {
        if (!state || !state.enabled || state.shadow || state.surface_to_main_thread === false) return null;
        const live = getReadyProspects();
        const visible = ignoreHidden
            ? live
            : live.filter(p => !hiddenIds.has(p.prospect_id || p.id));
        return visible[0] || null;
    }

    function setTooltipOpen(open) {
        if (!composerTip || !composerPill) return;
        if (tipCloseTimer) { clearTimeout(tipCloseTimer); tipCloseTimer = null; }
        if (open) renderComposerTooltip();
        composerTip.hidden = !open;
        composerPill.setAttribute('aria-expanded', open ? 'true' : 'false');
    }

    function scheduleTooltipClose() {
        if (tipCloseTimer) clearTimeout(tipCloseTimer);
        tipCloseTimer = setTimeout(() => setTooltipOpen(false), 180);
    }

    function spotlightCard(prospectId) {
        if (!piListEl || !prospectId) return false;
        const cardsInTab = piListEl.querySelectorAll('.pg-prospect[data-prospect-id]');
        const match = Array.from(cardsInTab).find(node => node.dataset.prospectId === String(prospectId));
        if (!match) return false;
        match.scrollIntoView({behavior: 'smooth', block: 'center'});
        match.classList.remove('is-spotlight');
        void match.offsetWidth; // restart animation
        match.classList.add('is-spotlight');
        setTimeout(() => match.classList.remove('is-spotlight'), 1900);
        return true;
    }

    async function focusProspectInTab(prospect) {
        const pid = prospect ? (prospect.prospect_id || prospect.id) : null;
        pendingFocusId = pid;
        // If current filter would hide this prospect, reset filter to All
        if (prospect && activeFilter && prospect.status !== activeFilter) {
            activeFilter = '';
            if (piFiltersEl) {
                piFiltersEl.querySelectorAll('.pg-pi-filter').forEach(b => {
                    b.classList.toggle('is-active', (b.dataset.status || '') === '');
                });
            }
        }
        openProspectionTab();
        if (pid && spotlightCard(pid)) {
            pendingFocusId = null;
            return;
        }
        await refreshInspector();
        if (pid) {
            spotlightCard(pid);
            pendingFocusId = null;
        }
    }

    function renderComposerTooltip() {
        if (!composerTip) return;
        const ready = getReadyProspects();
        composerTip.replaceChildren();

        const head = document.createElement('div');
        head.className = 'pg-prosp-tip-head';
        head.append(
            document.createTextNode(ready.length ? `${ready.length} ready suggestion${ready.length === 1 ? '' : 's'}` : 'Prospection'),
            document.createTextNode(ready.length ? 'Click to inspect' : '')
        );
        composerTip.append(head);

        if (!ready.length) {
            const msg = state && state.enabled
                ? 'No waiting suggestions right now. Click to open Prospection.'
                : 'Prospection is off. Click to configure in the Prospection tab.';
            composerTip.append(line('pg-prosp-tip-empty', msg));
            return;
        }

        ready.slice(0, 4).forEach(prospect => {
            const pid = prospect.prospect_id || prospect.id;
            const row = document.createElement('div');
            row.className = 'pg-prosp-tip-item';

            const main = document.createElement('button');
            main.type = 'button';
            main.className = 'pg-prosp-tip-main';
            main.append(line('pg-prosp-tip-title', prospect.title || 'Suggested next step'));
            if (prospect.message) {
                main.append(line('pg-prosp-tip-desc', prospect.message));
            }
            main.addEventListener('click', () => {
                hiddenIds.delete(pid);
                show(prospect);
                setTooltipOpen(false);
                focusProspectInTab(prospect);
            });
            row.append(main);

            if (prospect.status === 'proposed' && !readOnly) {
                const go = document.createElement('button');
                go.type = 'button';
                go.className = 'pg-nudge-btn pg-nudge-btn--primary pg-prosp-tip-go';
                go.textContent = 'Do it';
                go.addEventListener('click', ev => {
                    ev.stopPropagation();
                    setTooltipOpen(false);
                    accept(prospect);
                });
                row.append(go);
            }
            composerTip.append(row);
        });
    }

    function updateComposerPill() {
        if (!composerPill || !composerPillLabel || !state) return;
        const readyCount = countReadyInState();
        composerPill.classList.toggle('is-on', Boolean(state.enabled));
        composerPill.classList.toggle('has-ready', Boolean(state.enabled && readyCount > 0));
        if (!state.enabled) {
            composerPillLabel.textContent = 'Prospection off';
        } else if (readyCount > 0) {
            composerPillLabel.textContent = `${readyCount} suggestion${readyCount === 1 ? '' : 's'}`;
        } else {
            const label = String(state.label || state.level || 'on');
            const nice = label.charAt(0).toUpperCase() + label.slice(1);
            composerPillLabel.textContent = `Prospection · ${nice}`;
        }
        if (composerTip && !composerTip.hidden) {
            renderComposerTooltip();
        }
    }

    function renderControl() {
        if (!state) return;
        const level = state.enabled ? state.level : 'off';
        if (levelEl) {
            levelEl.value = level;
            levelEl.disabled = readOnly;
        }
        if (tickEl) {
            tickEl.value = state.tick_mode || 'event';
            tickEl.disabled = readOnly || !state.enabled;
        }
        if (shadowEl) {
            shadowEl.checked = Boolean(state.shadow);
            shadowEl.disabled = readOnly || !state.enabled;
        }
        if (scanEl) {
            scanEl.checked = Boolean(state.scan);
            scanEl.disabled = readOnly || !state.enabled;
        }
        if (predictEl) {
            predictEl.checked = Boolean(state.predict);
            predictEl.disabled = readOnly || !state.enabled;
        }
        if (noteEl) {
            let note = state.shadow
                ? 'Shadow mode — logging prospects quietly without surfacing.'
                : (LEVEL_NOTES[level] || '');
            if (state.snoozed_until) {
                const mins = Math.max(1, Math.round((state.snoozed_until - Date.now() / 1000) / 60));
                note = `Snoozed for ~${mins} min.`;
            }
            noteEl.textContent = note;
        }
        renderBadge();
        updateComposerPill();
        syncPolicyForm();
    }

    function renderBadge() {
        if (!state) return;
        const label = state.enabled ? String(state.label || state.level) : 'off';
        const name = label.charAt(0).toUpperCase() + label.slice(1);
        if (chipEl) {
            chipEl.hidden = !state.enabled;
            chipEl.dataset.level = label;
            chipEl.textContent = state.enabled ? `Prospection · ${name}` : '';
            chipEl.title = state.enabled ? `${BADGE_NOTES[label] || BADGE_NOTES.low} Click to open Prospection.` : '';
        }
        if (factEl) factEl.textContent = state.enabled ? `${name} (${state.tick_mode || 'event'})` : 'Off';
    }

    function syncPolicyForm() {
        if (!piPolicyForm || !state) return;
        const setVal = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
        const setChk = (id, v) => { const el = document.getElementById(id); if (el) el.checked = Boolean(v); };
        setVal('pg-pi-budget', state.token_budget_per_day ?? 50000);
        setVal('pg-pi-min-score', state.min_score ?? 0.4);
        setVal('pg-pi-top-k', state.top_k_to_main_thread ?? 3);
        setVal('pg-pi-clock', state.clock_interval_minutes ?? 15);
        setVal('pg-pi-expiry', state.default_expiry_hours ?? 72);
        setChk('pg-pi-surface', state.surface_to_main_thread_setting !== false);
        setChk('pg-pi-adaptive', state.adaptive_budget !== false);
        setChk('pg-pi-ext-actions', Boolean(state.allow_external_actions));
    }

    function renderInspectorStatus() {
        if (!piKpisEl || !state) return;
        if (piRunBtn) piRunBtn.disabled = readOnly || !state.enabled;
        if (piSnoozeBtn) {
            piSnoozeBtn.disabled = readOnly || !state.enabled;
            piSnoozeBtn.textContent = state.snoozed_until ? 'Wake' : 'Snooze 1h';
        }
        const tokUsed = Number(state.tokens_used_today || 0);
        const tokEff = Number(state.token_budget_effective || state.token_budget_per_day || 0);
        const pct = tokEff > 0 ? Math.min(100, Math.round((tokUsed / tokEff) * 100)) : 0;
        const mult = Number(state.budget_multiplier || 1).toFixed(2);
        const acc = metricsData && metricsData.acceptance_rate != null ? `${Math.round(metricsData.acceptance_rate * 100)}%` : '—';
        const use = metricsData && metricsData.usefulness_rate != null ? `${Math.round(metricsData.usefulness_rate * 100)}%` : '—';

        piKpisEl.replaceChildren();
        const items = [
            {k: 'Status', v: state.enabled ? `${state.label} · ${state.tick_mode}` : 'Off'},
            {k: 'Daily budget', v: tokEff > 0 ? `${tokUsed.toLocaleString()} / ${tokEff.toLocaleString()} (${mult}×)` : 'Unlimited', bar: pct},
            {k: 'Accepted', v: acc},
            {k: 'Helpful', v: use}
        ];
        items.forEach(item => {
            const card = document.createElement('div');
            card.className = 'pg-pi-kpi';
            card.append(line('pg-pi-kpi-label', item.k), line('pg-pi-kpi-val', item.v));
            if (typeof item.bar === 'number') {
                const track = document.createElement('div');
                track.className = 'pg-pi-bar';
                const fill = document.createElement('div');
                fill.className = 'pg-pi-bar-fill';
                fill.style.width = `${item.bar}%`;
                track.append(fill);
                card.append(track);
            }
            piKpisEl.append(card);
        });
    }

    function renderInspectorMetrics() {
        if (!piMetricsBody) return;
        if (!metricsData) {
            piMetricsBody.replaceChildren(line('context-log-empty', 'No prospection metrics yet.'));
            return;
        }
        const wrap = document.createElement('div');
        wrap.className = 'pg-pi-metrics';
        const weights = metricsData.adapted_seed_weights || {};
        const bySeed = metricsData.by_seed_kind || {};
        const table = document.createElement('table');
        table.className = 'pg-pi-table';
        const thead = document.createElement('thead');
        thead.innerHTML = '<tr><th>Seed</th><th>Weight</th><th>Total</th><th>Helpful</th></tr>';
        table.append(thead);
        const tbody = document.createElement('tbody');
        Object.keys(weights).forEach(kind => {
            const row = bySeed[kind] || {};
            const tr = document.createElement('tr');
            const c1 = document.createElement('td'); c1.textContent = kind;
            const c2 = document.createElement('td'); c2.textContent = Number(weights[kind]).toFixed(2);
            const c3 = document.createElement('td'); c3.textContent = String(row.total || 0);
            const c4 = document.createElement('td'); c4.textContent = String(row.useful || 0);
            tr.append(c1, c2, c3, c4);
            tbody.append(tr);
        });
        table.append(tbody);
        wrap.append(table);
        piMetricsBody.replaceChildren(wrap);
    }

    function renderInspectorCapabilities() {
        if (!piCapsBody) return;
        if (!capsData) {
            piCapsBody.replaceChildren(line('context-log-empty', 'No capabilities loaded.'));
            return;
        }
        const wrap = document.createElement('div');
        wrap.className = 'pg-pi-caps';
        const groups = [
            ['Tools', capsData.tools || []],
            ['Workflows', capsData.workflows || []],
            ['Skills', capsData.skills || []]
        ];
        let any = false;
        groups.forEach(([heading, entries]) => {
            if (!entries.length) return;
            any = true;
            wrap.append(line('pg-pi-cap-group', heading));
            entries.forEach(entry => {
                const row = document.createElement('div');
                row.className = 'pg-pi-cap-item';
                const top = document.createElement('div');
                top.className = 'pg-pi-cap-head';
                const nm = document.createElement('code');
                nm.textContent = entry.name;
                const tier = Number(entry.risk_tier ?? 1);
                top.append(nm, pill(riskChipText(tier), `pg-prospect-pill--tier${tier}`));
                row.append(top);
                if (entry.description) row.append(line('pg-pi-cap-desc', entry.description));
                wrap.append(row);
            });
        });
        if (!any) wrap.append(line('context-log-empty', 'No tools, workflows, or skills registered on this agent.'));
        piCapsBody.replaceChildren(wrap);
    }

    // Minimal 1-line composer nudge (never dominates the chat input!)
    function buildComposerNudge(prospect) {
        const pid = prospect.prospect_id || prospect.id;
        const wrap = document.createElement('div');
        wrap.className = 'pg-nudge';
        wrap.dataset.status = prospect.status;
        wrap.dataset.prospectId = pid;
        wrap.setAttribute('role', 'status');

        const row = document.createElement('div');
        row.className = 'pg-nudge-row';

        const spark = document.createElement('span');
        spark.className = 'pg-nudge-spark';
        spark.setAttribute('aria-hidden', 'true');
        spark.textContent = prospect.status === 'executed' ? '✓' : '✦';
        row.append(spark);

        const body = document.createElement('div');
        body.className = 'pg-nudge-body';
        body.hidden = prospect.status === 'awaiting_approval' ? false : true;

        const toggle = document.createElement('button');
        toggle.type = 'button';
        toggle.className = 'pg-nudge-toggle';
        toggle.setAttribute('aria-expanded', body.hidden ? 'false' : 'true');
        toggle.title = 'Click to view details';
        const titleSpan = document.createElement('span');
        titleSpan.className = 'pg-nudge-title';
        titleSpan.textContent = prospect.title || 'Suggested next step';
        toggle.append(titleSpan);

        const extraCount = countReadyInState() - 1;
        if (prospect.status === 'proposed' && extraCount > 0) {
            const moreBadge = document.createElement('span');
            moreBadge.className = 'pg-nudge-badge';
            moreBadge.textContent = `+${extraCount}`;
            toggle.append(moreBadge);
        }
        toggle.addEventListener('click', () => {
            body.hidden = !body.hidden;
            toggle.setAttribute('aria-expanded', body.hidden ? 'false' : 'true');
            focusProspectInTab(prospect);
        });
        row.append(toggle);

        const actions = document.createElement('div');
        actions.className = 'pg-nudge-actions';
        const nudgeBtn = (label, primary, fn) => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = primary ? 'pg-nudge-btn pg-nudge-btn--primary' : 'pg-nudge-btn';
            b.textContent = label;
            b.addEventListener('click', fn);
            return b;
        };

        let approvalStatus = null;
        if (prospect.status === 'proposed' && !readOnly) {
            actions.append(
                nudgeBtn('Do it', true, () => accept(prospect)),
                nudgeBtn('Later', false, () => answer(prospect, 'defer'))
            );
        } else if (prospect.status === 'awaiting_approval' && prospect.proposal_id && !readOnly) {
            const appBtn = nudgeBtn('Approve', true, () => {});
            const rejBtn = nudgeBtn('Reject', false, () => {});
            appBtn.addEventListener('click', () => decideApproval(prospect, 'approve', approvalStatus, [appBtn, rejBtn]));
            rejBtn.addEventListener('click', () => decideApproval(prospect, 'reject', approvalStatus, [appBtn, rejBtn]));
            actions.append(appBtn, rejBtn);
        } else if ((prospect.status === 'executed' || prospect.status === 'accepted') && !readOnly && !prospect.outcome) {
            actions.append(
                nudgeBtn('Helpful', true, () => rateOutcome(prospect, 'useful')),
                nudgeBtn('Not helpful', false, () => rateOutcome(prospect, 'not_useful'))
            );
        }

        const closeBtn = document.createElement('button');
        closeBtn.type = 'button';
        closeBtn.className = 'pg-nudge-close';
        closeBtn.title = 'Hide for now';
        closeBtn.setAttribute('aria-label', 'Hide suggestion');
        closeBtn.textContent = '×';
        closeBtn.addEventListener('click', () => {
            hiddenIds.add(pid);
            clearCard();
        });
        actions.append(closeBtn);
        row.append(actions);
        wrap.append(row);

        // Collapsible detail body (clean & concise)
        if (prospect.message) {
            body.append(line('', prospect.message));
        }
        if (prospect.status === 'executed' && prospect.result) {
            const plain = plainPreview(prospect.result);
            body.append(line('pg-prospect-result', plain.length > 200 ? plain.slice(0, 199) + '…' : plain));
        }
        if (prospect.status === 'awaiting_approval' && prospect.proposal_id) {
            const details = document.createElement('details');
            details.className = 'pg-prospect-details';
            const summary = document.createElement('summary');
            summary.textContent = 'Exact tool call';
            const pre = document.createElement('pre');
            pre.className = 'pg-prospect-result';
            pre.textContent = 'Loading…';
            details.append(summary, pre);
            body.append(details);
            loadProposalArgs(prospect.proposal_id, pre);
            approvalStatus = line('', '');
            body.append(approvalStatus);
        }

        const foot = document.createElement('div');
        foot.className = 'pg-nudge-foot';
        const toolName = cleanActionRef((prospect.proposed_action || {}).tool_or_workflow);
        const tier = Number.isFinite(Number(prospect.risk_tier)) ? Number(prospect.risk_tier) : 1;
        const metaTxt = [riskChipText(tier), toolName].filter(Boolean).join(' · ');
        foot.append(document.createTextNode(metaTxt));

        const footActions = document.createElement('div');
        footActions.className = 'pg-nudge-foot-actions';
        if (prospect.status === 'proposed' && !readOnly) {
            const disBtn = document.createElement('button');
            disBtn.type = 'button';
            disBtn.className = 'pg-nudge-link';
            disBtn.textContent = 'Dismiss';
            disBtn.addEventListener('click', () => answer(prospect, 'dismiss'));
            footActions.append(disBtn);
        }
        const allBtn = document.createElement('button');
        allBtn.type = 'button';
        allBtn.className = 'pg-nudge-link';
        allBtn.textContent = 'Open Prospection →';
        allBtn.addEventListener('click', openProspectionTab);
        footActions.append(allBtn);
        foot.append(footActions);
        body.append(foot);

        wrap.append(body);
        return wrap;
    }

    // Visually friendly, borderless Prospect card for the inspector side tab
    function buildProspectCard(prospect) {
        const pid = prospect.prospect_id || prospect.id;
        const root = document.createElement('div');
        root.className = 'pg-prospect';
        root.dataset.status = prospect.status;
        root.dataset.prospectId = pid;

        const header = document.createElement('div');
        header.className = 'pg-prospect-head';

        const statusWrap = document.createElement('span');
        statusWrap.className = 'pg-prospect-status';
        const dot = document.createElement('span');
        dot.className = 'pg-prospect-dot';
        const statusText = prospect.status === 'proposed' && prospect.origin === 'predicted'
            ? 'Predicted'
            : (STATUS_LABELS[prospect.status] || prospect.status || 'Prospect');
        statusWrap.append(dot, document.createTextNode(statusText));
        header.append(statusWrap);

        const tier = Number.isFinite(Number(prospect.risk_tier)) ? Number(prospect.risk_tier) : 1;
        header.append(pill(riskChipText(tier), `pg-prospect-pill--tier${tier}`));
        root.append(header);

        root.append(line('pg-prospect-title', prospect.title || 'Prospect'));
        if (prospect.message) {
            root.append(line('pg-prospect-message', prospect.message));
        }

        // Concise soft tags (only tool/workflow name and rated outcome)
        const chips = document.createElement('div');
        chips.className = 'pg-prospect-chips';
        const toolName = cleanActionRef((prospect.proposed_action || {}).tool_or_workflow);
        if (toolName) {
            chips.append(pill(toolName, 'pg-prospect-pill--tool'));
        }
        if (prospect.outcome) {
            chips.append(pill(OUTCOME_LABELS[prospect.outcome] || prospect.outcome, 'pg-prospect-pill--outcome'));
        }
        if (chips.childNodes.length) root.append(chips);

        if (prospect.status === 'executed' && prospect.result) {
            const plain = plainPreview(prospect.result);
            root.append(line('pg-prospect-result', plain.length > 220 ? plain.slice(0, 219) + '…' : plain));
        } else if (prospect.status === 'awaiting_approval' && prospect.result) {
            root.append(line('pg-prospect-result', prospect.result));
        } else if (prospect.status === 'failed' && prospect.error) {
            root.append(line('pg-prospect-result', prospect.error));
        }

        let approvalStatus = null;
        if (prospect.status === 'awaiting_approval' && prospect.proposal_id) {
            const details = document.createElement('details');
            details.className = 'pg-prospect-details';
            const summary = document.createElement('summary');
            summary.textContent = 'Exact tool call';
            const pre = document.createElement('pre');
            pre.className = 'pg-prospect-result';
            pre.textContent = 'Loading…';
            details.append(summary, pre);
            root.append(details);
            loadProposalArgs(prospect.proposal_id, pre);
            approvalStatus = line('pg-prospect-message', '');
            root.append(approvalStatus);
        }

        // Collapsible "Why & details" so cards stay airy & friendly at a glance
        const extraRows = [];
        if (prospect.predicted_situation && prospect.predicted_situation !== prospect.message) {
            extraRows.push(['Expected', prospect.predicted_situation]);
        }
        if (typeof prospect.score === 'number') {
            const pct = Math.round((Number(prospect.confidence) || 0) * 100);
            extraRows.push(['Confidence', `${pct}% (score ${prospect.score.toFixed(2)})`]);
        }
        const sources = (prospect.evidence || []).map(item => item.label).filter(Boolean);
        if (sources.length) {
            extraRows.push(['Based on', sources.join(', ')]);
        } else if (Array.isArray(prospect.source_memory_ids) && prospect.source_memory_ids.length) {
            extraRows.push(['Based on', prospect.source_memory_ids.slice(0, 3).join(', ')]);
        }
        if (prospect.reason) {
            extraRows.push(['Note', prospect.reason]);
        }
        if (extraRows.length) {
            const more = document.createElement('details');
            more.className = 'pg-prospect-more';
            const sum = document.createElement('summary');
            sum.textContent = 'Details';
            const moreBody = document.createElement('div');
            moreBody.className = 'pg-prospect-more-body';
            extraRows.forEach(([k, v]) => {
                const row = document.createElement('div');
                const strong = document.createElement('strong');
                strong.textContent = `${k}: `;
                row.append(strong, document.createTextNode(v));
                moreBody.append(row);
            });
            more.append(sum, moreBody);
            root.append(more);
        }

        const actions = document.createElement('div');
        actions.className = 'pg-prospect-actions';
        if ((prospect.status === 'proposed' || prospect.status === 'deferred') && !readOnly) {
            actions.append(button('Do it', 'btn-primary', () => accept(prospect)));
            if (prospect.status === 'proposed') {
                actions.append(button('Later', '', () => answer(prospect, 'defer')));
            }
            actions.append(button('Dismiss', '', () => answer(prospect, 'dismiss')));
        } else if (prospect.status === 'awaiting_approval' && prospect.proposal_id && !readOnly) {
            const approveBtn = button('Approve & run', 'btn-primary', () => {});
            const rejectBtn = button('Reject', '', () => {});
            approveBtn.addEventListener('click', () => decideApproval(prospect, 'approve', approvalStatus, [approveBtn, rejectBtn]));
            rejectBtn.addEventListener('click', () => decideApproval(prospect, 'reject', approvalStatus, [approveBtn, rejectBtn]));
            actions.append(approveBtn, rejectBtn);
        } else if ((prospect.status === 'executed' || prospect.status === 'accepted') && !readOnly && !prospect.outcome) {
            actions.append(
                button('Helpful', 'btn-primary', () => rateOutcome(prospect, 'useful')),
                button('Not helpful', '', () => rateOutcome(prospect, 'not_useful')),
                button('Did not apply', '', () => rateOutcome(prospect, 'situation_did_not_occur'))
            );
        }
        if (actions.childNodes.length) root.append(actions);
        return root;
    }

    async function loadInspectorProspects() {
        if (!piListEl) return;
        try {
            const params = new URLSearchParams({limit: '40'});
            if (activeFilter) params.set('status', activeFilter);
            const data = await call('/prospects?' + params.toString(), undefined, 'GET');
            const items = data.prospects || [];
            if (!items.length) {
                piListEl.replaceChildren(
                    line(
                        'context-log-empty',
                        activeFilter
                            ? 'No matching prospects.'
                            : 'No prospects yet. Prospection surfaces suggestions when it spots an open commitment, deadline, follow-up, or recurring task in your conversation or memory.'
                    )
                );
                return;
            }
            piListEl.replaceChildren(...items.map(item => buildProspectCard(item)));
            if (pendingFocusId) {
                spotlightCard(pendingFocusId);
                pendingFocusId = null;
            }
        } catch (_) {
            piListEl.replaceChildren(line('context-log-empty', 'Could not load prospects.'));
        }
    }

    async function refreshInspector() {
        if (inspectorRefreshing) return;
        inspectorRefreshing = true;
        try {
            const mid = memoryId();
            const capPath = mid ? `/capabilities?memory_id=${encodeURIComponent(mid)}` : '/capabilities';
            const [m, c] = await Promise.all([
                call('/metrics', undefined, 'GET').catch(() => null),
                call(capPath, undefined, 'GET').catch(() => null),
                loadInspectorProspects()
            ]);
            if (m) metricsData = m;
            if (c) capsData = c;
            renderInspectorStatus();
            renderInspectorMetrics();
            renderInspectorCapabilities();
        } finally {
            inspectorRefreshing = false;
        }
    }

    async function refreshAll() {
        await loadState(false);
        if (tabBtn && tabBtn.getAttribute('aria-selected') === 'true') {
            await refreshInspector();
        }
    }

    async function loadState(autoRefreshInspector) {
        try {
            state = await call('');
            renderControl();
            renderInspectorStatus();
            if (!shown) {
                const candidate = pickComposerCandidate();
                if (candidate) show(candidate);
            } else {
                const sid = shown.prospect_id || shown.id;
                const recent = Array.isArray(state.recent) ? state.recent : [];
                const updated = recent.find(p => (p.prospect_id || p.id) === sid);
                if (updated && (updated.status === 'rejected' || updated.status === 'deferred' || updated.status === 'expired')) {
                    clearCard();
                }
            }
            if (autoRefreshInspector !== false && tabBtn && tabBtn.getAttribute('aria-selected') === 'true') {
                refreshInspector();
            }
        } catch (_) {
            if (levelEl) levelEl.disabled = true;
        }
    }

    async function toggleSnooze() {
        if (readOnly || !state || !state.enabled) return;
        const seconds = state.snoozed_until ? 0 : 3600;
        try {
            state = await call('/snooze', {seconds});
            renderControl();
            renderInspectorStatus();
            if (piStatusEl) piStatusEl.textContent = seconds ? 'Snoozed for 1 hour.' : 'Prospection resumed.';
        } catch (err) {
            if (piStatusEl) piStatusEl.textContent = err.message;
        }
    }

    if (chipEl) chipEl.addEventListener('click', () => {
        const top = pickComposerCandidate(true);
        if (top) {
            hiddenIds.delete(top.prospect_id || top.id);
            show(top);
            focusProspectInTab(top);
        } else {
            openProspectionTab();
        }
    });
    if (factEl) factEl.addEventListener('click', openProspectionTab);

    if (composerAnchor && composerPill) {
        composerAnchor.addEventListener('mouseenter', () => setTooltipOpen(true));
        composerAnchor.addEventListener('mouseleave', scheduleTooltipClose);
        composerPill.addEventListener('focus', () => setTooltipOpen(true));
        composerAnchor.addEventListener('focusout', ev => {
            if (!composerAnchor.contains(ev.relatedTarget)) scheduleTooltipClose();
        });
        composerPill.addEventListener('click', () => {
            const top = pickComposerCandidate(true);
            if (top) {
                hiddenIds.delete(top.prospect_id || top.id);
                show(top);
                setTooltipOpen(true);
                focusProspectInTab(top);
            } else {
                setTooltipOpen(false);
                openProspectionTab();
            }
        });
    }

    async function configure(change) {
        if (readOnly) return;
        if (levelEl) levelEl.disabled = true;
        if (tickEl) tickEl.disabled = true;
        if (shadowEl) shadowEl.disabled = true;
        if (scanEl) scanEl.disabled = true;
        if (predictEl) predictEl.disabled = true;
        try {
            state = await call('', change);
            renderControl();
            renderInspectorStatus();
            clearCard();
            const candidate = pickComposerCandidate();
            if (candidate) show(candidate);
            nextCheck = Date.now() + 1500;
            if (tabBtn && tabBtn.getAttribute('aria-selected') === 'true') {
                refreshInspector();
            }
        } catch (error) {
            if (noteEl) noteEl.textContent = error.message;
        } finally {
            if (levelEl) levelEl.disabled = readOnly;
        }
    }

    function clearCard() {
        shown = null;
        cards.replaceChildren();
        dock.hidden = true;
    }

    async function askApproverId(action) {
        let saved = 'local-ui';
        try { saved = localStorage.getItem('memorizzApproverId') || saved; } catch (_) {}
        if (typeof MemorizzDialogs !== 'undefined' && MemorizzDialogs && typeof MemorizzDialogs.prompt === 'function') {
            const entered = await MemorizzDialogs.prompt(
                action === 'approve' ? 'Approve this call?' : 'Reject this call?',
                {
                    detail: 'The decision is recorded under this identity.',
                    label: 'Approver identity (email or operator ID)',
                    value: saved,
                    required: true,
                    confirmLabel: action === 'approve' ? 'Approve & run' : 'Reject'
                }
            );
            if (entered === null) return null;
            const trimmed = entered.trim();
            try { localStorage.setItem('memorizzApproverId', trimmed); } catch (_) {}
            return trimmed;
        }
        return saved;
    }

    async function loadProposalArgs(proposalId, preEl) {
        try {
            const response = await fetch(`${approvalsBase}?status=pending&limit=100`);
            const body = await response.json();
            const match = (body.approvals || []).find(item => item.proposal_id === proposalId);
            if (!match) {
                preEl.textContent = 'This approval is no longer pending.';
                return;
            }
            preEl.textContent = `${match.tool_name}(${JSON.stringify(match.arguments || {}, null, 2)})`;
        } catch (_) {
            preEl.textContent = 'Could not load tool arguments.';
        }
    }

    async function decideApproval(prospect, action, statusEl, buttons) {
        if (readOnly || !prospect.proposal_id) return;
        const approverId = await askApproverId(action);
        if (approverId === null) return;
        buttons.forEach(btn => { btn.disabled = true; });
        if (statusEl) statusEl.textContent = action === 'approve' ? 'Recording approval…' : 'Rejecting…';
        try {
            const pid = encodeURIComponent(prospect.proposal_id);
            const decisionResp = await fetch(`${approvalsBase}/${pid}/${action}`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({approver_id: approverId})
            });
            const decision = await decisionResp.json().catch(() => ({}));
            if (!decisionResp.ok) throw new Error(decision.detail || `HTTP ${decisionResp.status}`);

            if (action === 'reject') {
                clearCard();
                if (typeof loadThreadMessages === 'function' && memoryId()) loadThreadMessages(memoryId());
                await refreshAll();
                return;
            }

            if (statusEl) statusEl.textContent = 'Approved. Running the approved step…';
            const resumeResp = await fetch(`${approvalsBase}/${pid}/resume`, {method: 'POST'});
            const resumed = await resumeResp.json().catch(() => ({}));
            if (!resumeResp.ok) throw new Error(resumed.detail || `HTTP ${resumeResp.status}`);

            const evidence = resumed.result;
            const resultValue = evidence && typeof evidence === 'object'
                ? (evidence.assistant_response ?? evidence.tool_result ?? evidence)
                : evidence;
            let chained = null;
            [resultValue, evidence && evidence.tool_result, evidence].forEach(value => {
                if (chained || !value) return;
                if (typeof value === 'string' && value.trim().startsWith('{')) {
                    try { value = JSON.parse(value); } catch (_) { return; }
                }
                if (value && typeof value === 'object' && value.error_code === 'approval_required' && value.proposal) {
                    chained = value.proposal;
                }
            });
            if (typeof loadThreadMessages === 'function' && memoryId()) loadThreadMessages(memoryId());
            if (chained && chained.proposal_id) {
                show({
                    ...prospect,
                    status: 'awaiting_approval',
                    proposal_id: chained.proposal_id,
                    result: `Waiting for your approval to run ${chained.tool_name || 'a tool'}.`
                });
            } else {
                const text = typeof resultValue === 'string'
                    ? resultValue
                    : (resultValue ? JSON.stringify(resultValue) : 'Approved and completed.');
                show({...prospect, status: 'executed', proposal_id: null, result: text});
            }
            await refreshAll();
        } catch (err) {
            if (statusEl) statusEl.textContent = `Approval action failed: ${err.message}`;
            buttons.forEach(btn => { btn.disabled = false; });
        }
    }

    function show(prospect) {
        shown = prospect;
        cards.replaceChildren(buildComposerNudge(prospect));
        dock.hidden = false;
    }

    async function accept(prospect) {
        if (readOnly) return;
        const queryEl = document.getElementById('pg-query');
        if (!queryEl || busy() || typeof sendMessage !== 'function') return;
        const pid = prospect.prospect_id || prospect.id;
        clearCard();
        try { await call(`/prospects/${encodeURIComponent(pid)}/accept`, {run: false}); } catch (_) {}
        const draft = queryEl.value;
        // Same wording as ACT_PREFIX in prospection/engine.py: a step only the
        // owner can take is prepared for, not refused.
        queryEl.value = 'Please carry out this prospected action. Do the parts you can do with your tools. '
            + "A part only I can do in person (attend, meet, call, approach someone) is mine: don't refuse it, "
            + 'prepare what I need for it instead (a shortlist, an opening line, a brief) and say what is left for me to do:\n\n'
            + (prospect.prompt || (prospect.proposed_action && prospect.proposed_action.description) || prospect.message);
        queryEl.dispatchEvent(new Event('input', {bubbles: true}));
        nextCheck = Date.now() + POLL_MS;
        sendMessage();
        if (draft) {
            queryEl.value = draft;
            queryEl.dispatchEvent(new Event('input', {bubbles: true}));
        }
        await refreshAll();
    }

    async function answer(prospect, action) {
        if (readOnly) return;
        const pid = prospect.prospect_id || prospect.id;
        if (shown && (shown.prospect_id || shown.id) === pid) clearCard();
        try { await call(`/prospects/${encodeURIComponent(pid)}/${action}`, {}); } catch (_) {}
        nextCheck = Date.now() + POLL_MS;
        await refreshAll();
    }

    async function rateOutcome(prospect, outcome) {
        if (readOnly) return;
        const pid = prospect.prospect_id || prospect.id;
        if (shown && (shown.prospect_id || shown.id) === pid) clearCard();
        try { await call(`/prospects/${encodeURIComponent(pid)}/outcome`, {outcome: outcome}); } catch (_) {}
        await refreshAll();
    }

    function renderPassFeedback(result, prospect) {
        if (!piStatusEl) return;
        const status = (result && result.status) || 'quiet';
        const reasonCode = (result && result.reason_code) || status;
        const explanation = (result && result.explanation) || '';

        const card = document.createElement('div');
        card.className = 'pg-pi-feedback';

        let headline = '';
        let detail = explanation;
        let tip = '';
        let tone = '';

        if (prospect && ['ready', 'acted', 'refreshed', 'shadow'].includes(status)) {
            tone = 'ok';
            const verb = status === 'acted'
                ? 'Ran automatically'
                : (status === 'shadow' ? 'Logged in shadow mode' : (status === 'refreshed' ? 'Updated suggestion' : 'New suggestion ready'));
            headline = `${verb}: ${prospect.title}`;
        } else if (status === 'quiet') {
            headline = 'All quiet — nothing urgent to suggest';
            if (!detail) {
                detail = 'The agent reviewed your recent conversation and memory and decided nothing concrete needed an interruption right now.';
            }
            if (reasonCode === 'model_quiet' || reasonCode === 'below_min_score' || reasonCode === 'quiet') {
                tip = 'Tip: Mention a concrete follow-up, deadline, or upcoming task in chat (for example, "Remind me to follow up with Alex before Friday"), then click Run pass.';
            }
        } else if (status === 'insufficient_context') {
            headline = 'Need a bit more context first';
            detail = detail || 'Chat about a task, goal, or upcoming deadline so prospection has something grounded to work from.';
        } else if (status === 'budget_exhausted') {
            tone = 'warn';
            headline = 'Daily token budget reached';
            detail = detail || 'Increase Daily token budget under Policy tuning, or wait until the daily counter resets.';
        } else if (status === 'snoozed') {
            headline = 'Prospection is snoozed';
            detail = detail || 'Click Wake to resume background passes.';
        } else if (status === 'unavailable') {
            tone = 'error';
            headline = 'Pass could not complete';
            detail = detail || 'The model did not return a clear decision on this pass. Try running again.';
        } else {
            headline = `Pass finished (${status})`;
        }

        if (tone) card.dataset.tone = tone;
        const title = document.createElement('strong');
        title.textContent = headline;
        card.append(title);
        if (detail) card.append(line('', detail));
        if (tip) card.append(line('pg-pi-feedback-tip', tip));
        piStatusEl.replaceChildren(card);
    }

    async function check(force) {
        if (readOnly || !state || !state.enabled || checking) return;
        if (!force && (document.visibilityState !== 'visible' || busy())) return;
        if (!force && shown && (shown.status === 'proposed' || shown.status === 'awaiting_approval')) return;
        const now = Date.now();
        if (!force && (now < nextCheck || now - lastInput < QUIET_MS)) return;
        checking = true;
        nextCheck = now + POLL_MS;
        if (force && piStatusEl) {
            const loadingCard = document.createElement('div');
            loadingCard.className = 'pg-pi-feedback';
            loadingCard.textContent = 'Reviewing recent memories and tools…';
            piStatusEl.replaceChildren(loadingCard);
        }
        try {
            const asked = memoryId();
            const result = await call('/prospects', {memory_id: asked, trigger: force ? 'manual' : trigger, force: Boolean(force)});
            trigger = 'event';
            const prospect = (result.prospects || [])[0];
            if (force) {
                renderPassFeedback(result, prospect);
            }
            if (force || ['ready', 'acted', 'refreshed', 'snoozed', 'shadow', 'budget_exhausted'].includes(result.status)) {
                await refreshAll();
            }
            if (!prospect || result.status === 'shadow' || asked !== memoryId() || busy()) return;
            hiddenIds.delete(prospect.prospect_id || prospect.id);
            show(prospect);
            if (result.status === 'acted' && typeof loadThreadMessages === 'function') {
                loadThreadMessages(asked);
            }
        } catch (err) {
            if (force && piStatusEl) {
                const errCard = document.createElement('div');
                errCard.className = 'pg-pi-feedback';
                errCard.dataset.tone = 'error';
                const strong = document.createElement('strong');
                strong.textContent = 'Pass failed';
                errCard.append(strong, line('', err.message));
                piStatusEl.replaceChildren(errCard);
            }
        } finally {
            checking = false;
        }
    }

    if (tabBtn) {
        tabBtn.addEventListener('click', () => { refreshInspector(); });
    }
    if (piFiltersEl) {
        piFiltersEl.addEventListener('click', ev => {
            const btn = ev.target.closest('.pg-pi-filter');
            if (!btn) return;
            activeFilter = btn.dataset.status || '';
            piFiltersEl.querySelectorAll('.pg-pi-filter').forEach(b => b.classList.toggle('is-active', b === btn));
            loadInspectorProspects();
        });
    }
    if (piRefreshBtn) piRefreshBtn.addEventListener('click', () => { refreshAll(); });

    if (!readOnly) {
        if (levelEl) levelEl.addEventListener('change', () => configure({level: levelEl.value}));
        if (tickEl) tickEl.addEventListener('change', () => configure({tick_mode: tickEl.value}));
        if (shadowEl) shadowEl.addEventListener('change', () => configure({shadow: shadowEl.checked}));
        if (predictEl) predictEl.addEventListener('change', () => configure({predict: predictEl.checked}));
        if (scanEl) scanEl.addEventListener('change', () => configure({scan: scanEl.checked}));
        if (piRunBtn) piRunBtn.addEventListener('click', () => check(true));
        if (piSnoozeBtn) piSnoozeBtn.addEventListener('click', toggleSnooze);
        if (piPolicyForm) {
            piPolicyForm.addEventListener('submit', async ev => {
                ev.preventDefault();
                if (!state || !state.enabled) {
                    if (piSaveNote) piSaveNote.textContent = 'Enable an autonomy level first.';
                    return;
                }
                if (piSaveNote) piSaveNote.textContent = 'Saving…';
                try {
                    state = await call('', {
                        level: state.level,
                        token_budget_per_day: Number(document.getElementById('pg-pi-budget').value),
                        min_score: Number(document.getElementById('pg-pi-min-score').value),
                        top_k_to_main_thread: Number(document.getElementById('pg-pi-top-k').value),
                        clock_interval_minutes: Number(document.getElementById('pg-pi-clock').value),
                        default_expiry_hours: Number(document.getElementById('pg-pi-expiry').value),
                        surface_to_main_thread: Boolean(document.getElementById('pg-pi-surface').checked),
                        adaptive_budget: Boolean(document.getElementById('pg-pi-adaptive').checked),
                        allow_external_actions: Boolean(document.getElementById('pg-pi-ext-actions').checked)
                    });
                    renderControl();
                    renderInspectorStatus();
                    if (piSaveNote) piSaveNote.textContent = 'Saved.';
                } catch (err) {
                    if (piSaveNote) piSaveNote.textContent = err.message;
                }
            });
        }
        ['keydown', 'pointerdown'].forEach(name => window.addEventListener(name, () => { lastInput = Date.now(); }, {passive: true}));
        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') {
                trigger = 'return';
                nextCheck = Date.now() + 2000;
            }
        });
        setInterval(() => check(false), 3000);
    }

    loadState(true);
    const api = {refresh: () => { refreshAll(); }, check: () => check(true), clear: clearCard};
    window.pgProspection = api;
    window.pgProactive = api;
})();
