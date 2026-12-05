/* Dedicated /agents/{agent_id}/prospection console controller. */
(function () {
    'use strict';

    const root = document.getElementById('prosp-root');
    if (!root) return;

    const agentId = root.dataset.agentId || '';
    const defaultMemoryId = root.dataset.memoryId || '';
    const readOnly = root.dataset.readOnly === '1';
    const apiBase = `/api/agents/${encodeURIComponent(agentId)}/prospection`;
    const approvalsBase = `/api/agents/${encodeURIComponent(agentId)}/approvals`;

    const noticeEl = document.getElementById('prosp-notice');
    const offPanel = document.getElementById('prosp-off');
    const enableLowBtn = document.getElementById('prosp-enable-low');
    const kpisEl = document.getElementById('prosp-kpis');
    const queueEl = document.getElementById('prosp-queue');
    const queueCountEl = document.getElementById('prosp-queue-count');
    const filtersEl = document.getElementById('prosp-filters');
    const memoryFilterEl = document.getElementById('prosp-memory-filter');
    const seedTbody = document.getElementById('prosp-seed-tbody');
    const budgetMultEl = document.getElementById('prosp-budget-mult');
    const capsEl = document.getElementById('prosp-caps');
    const capsCountEl = document.getElementById('prosp-caps-count');
    const runNowBtn = document.getElementById('prosp-run-now');
    const snoozeBtn = document.getElementById('prosp-snooze');
    const refreshBtn = document.getElementById('prosp-refresh');
    const clearBtn = document.getElementById('prosp-clear');
    const policyForm = document.getElementById('prosp-policy-form');
    const policyNote = document.getElementById('prosp-policy-note');
    const policySaveBtn = document.getElementById('prosp-policy-save');

    let state = null;
    let metrics = null;
    let capabilities = null;
    let activeStatus = '';
    let activeMemoryId = '';

    function showNotice(text, tone) {
        if (!noticeEl) return;
        if (!text) {
            noticeEl.hidden = true;
            noticeEl.textContent = '';
            delete noticeEl.dataset.tone;
            return;
        }
        noticeEl.hidden = false;
        noticeEl.textContent = text;
        if (tone) noticeEl.dataset.tone = tone;
        else delete noticeEl.dataset.tone;
    }

    async function api(path, options) {
        const resp = await fetch(`${apiBase}${path}`, options);
        const body = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(body.detail || `HTTP ${resp.status}`);
        }
        return body;
    }

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text != null) node.textContent = String(text);
        return node;
    }

    function btn(label, className, onClick) {
        const b = el('button', className ? `btn btn-sm ${className}` : 'btn btn-sm', label);
        b.type = 'button';
        b.addEventListener('click', onClick);
        return b;
    }

    function formatPct(val) {
        if (val == null || Number.isNaN(Number(val))) return '—';
        return `${Math.round(Number(val) * 100)}%`;
    }

    function formatIsoShort(iso) {
        if (!iso) return '';
        try {
            const d = new Date(iso);
            if (Number.isNaN(d.getTime())) return String(iso);
            return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
        } catch (_) {
            return String(iso);
        }
    }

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

    function tierLabel(tier) {
        if (tier === 0) return 'Read-only';
        if (tier === 1) return 'Reversible';
        return 'Approval';
    }

    function cleanRef(ref) {
        return ref ? String(ref).replace(/^(tool|workflow):/, '') : '';
    }

    function formatCompactTokens(value) {
        const n = Number(value || 0);
        if (n >= 1000000) return `${(n / 1000000).toFixed(1).replace(/\.0$/, '')}M`;
        if (n >= 1000) return `${(n / 1000).toFixed(n >= 100000 ? 0 : 1).replace(/\.0$/, '')}k`;
        return n.toLocaleString();
    }

    function capitalize(text) {
        const s = String(text || '');
        return s ? s.charAt(0).toUpperCase() + s.slice(1) : '';
    }

    const TICK_LABELS = {
        event: 'On change',
        clock: 'Clock',
        async: 'Continuous'
    };

    function renderKpis() {
        if (!kpisEl) return;
        kpisEl.replaceChildren();
        const s = state || {};
        const m = metrics || {};

        const usedTokens = Number(s.tokens_used_today || 0);
        const effBudget = Number(s.token_budget_effective || s.token_budget_per_day || 0);
        const pct = effBudget > 0 ? Math.min(100, Math.round((usedTokens / effBudget) * 100)) : 0;
        const mult = Number(s.budget_multiplier || 1.0);
        const snoozed = Boolean(s.snoozed_until);

        const byStatus = (m.by_status && typeof m.by_status === 'object') ? m.by_status : {};
        const byOutcome = (m.by_outcome && typeof m.by_outcome === 'object') ? m.by_outcome : {};
        const acceptedCount = Number(byStatus.accepted || 0) + Number(byStatus.executed || 0);
        const rejectedCount = Number(byStatus.rejected || 0);
        const usefulCount = Number(byOutcome.useful || 0);
        const notUsefulCount = Number(byOutcome.not_useful || 0);
        const expiredCount = Number(byStatus.expired || 0) + Number(byStatus.stale || 0);
        const totalProspects = Number(m.total_prospects ?? 0);

        const tickLabel = TICK_LABELS[s.tick_mode] || capitalize(s.tick_mode || 'event');
        const autoLabel = s.auto_run_max_risk_tier === 0
            ? 'auto read-only'
            : (s.auto_run_max_risk_tier === 1 ? 'auto ≤ reversible' : 'propose only');

        const cards = [
            {
                label: 'Autonomy',
                value: s.enabled ? capitalize(s.label || s.level) : 'Off',
                sub: s.enabled
                    ? `${tickLabel} · ${autoLabel}${s.shadow ? ' · shadow' : ''}${snoozed ? ' · snoozed' : ''}`
                    : 'Disabled by default'
            },
            {
                label: 'Daily token budget',
                value: effBudget > 0
                    ? `${formatCompactTokens(usedTokens)} / ${formatCompactTokens(effBudget)}`
                    : formatCompactTokens(usedTokens),
                title: effBudget > 0 ? `${usedTokens.toLocaleString()} of ${effBudget.toLocaleString()} tokens used today` : '',
                sub: `${effBudget > 0 ? `${pct}% used · ` : ''}${s.evaluations_today || 0}/${s.evaluations_allowed || s.daily_evaluations || 0} passes · ×${mult.toFixed(2)}`,
                bar: effBudget > 0 ? pct : null
            },
            {
                label: 'Acceptance rate',
                value: formatPct(m.acceptance_rate),
                sub: `${acceptedCount} accepted · ${rejectedCount} dismissed`
            },
            {
                label: 'Helpfulness',
                value: formatPct(m.usefulness_rate),
                sub: `${usefulCount} helpful · ${notUsefulCount} not helpful`
            },
            {
                label: 'Prospects',
                value: String(totalProspects),
                sub: `${byStatus.proposed || 0} ready · ${byStatus.executed || 0} done · ${expiredCount} expired`
            }
        ];

        cards.forEach(item => {
            const card = el('div', 'kpi');
            if (item.title) card.title = item.title;
            card.append(
                el('span', 'kpi-label', item.label),
                el('strong', 'kpi-value', item.value),
                el('small', 'kpi-note', item.sub)
            );
            if (item.bar != null) {
                const bar = el('div', 'prosp-kpi-bar');
                const fill = document.createElement('span');
                fill.style.width = `${item.bar}%`;
                if (item.bar >= 95) fill.className = 'is-full';
                else if (item.bar >= 75) fill.className = 'is-warn';
                bar.append(fill);
                card.append(bar);
            }
            kpisEl.append(card);
        });

        if (budgetMultEl) {
            budgetMultEl.textContent = `×${mult.toFixed(2)} budget`;
        }
        if (offPanel) {
            offPanel.hidden = Boolean(s.enabled);
        }
        if (runNowBtn) {
            runNowBtn.disabled = readOnly || !s.enabled;
        }
        if (snoozeBtn) {
            snoozeBtn.disabled = readOnly || !s.enabled;
            snoozeBtn.textContent = snoozed ? 'Wake now' : 'Snooze 1h';
        }
    }

    function populatePolicyForm() {
        if (!policyForm || !state) return;
        const s = state;
        const setVal = (id, value) => {
            const node = document.getElementById(id);
            if (node && value != null) node.value = String(value);
        };
        const setCheck = (id, value) => {
            const node = document.getElementById(id);
            if (node) node.checked = Boolean(value);
        };

        const levelValue = !s.enabled ? 'off' : (s.level === 'high' && s.predict ? 'ultra' : s.level);
        setVal('pf-level', levelValue);
        setVal('pf-tick-mode', s.tick_mode || 'event');
        setVal('pf-token-budget', s.token_budget_per_day ?? 25000);
        setVal('pf-clock-interval', s.clock_interval_minutes ?? 30);
        setVal('pf-min-score', s.min_score ?? 0.35);
        setVal('pf-top-k', s.top_k_to_main_thread ?? 3);
        setVal('pf-max-seeds', s.max_seeds_per_pass ?? 3);
        setVal('pf-expiry', s.default_expiry_hours ?? 72);
        setVal('pf-daily-evals', s.daily_evaluations ?? 24);
        setVal('pf-daily-actions', s.daily_actions ?? 6);
        setVal('pf-cooldown', s.cooldown_seconds ?? 120);
        setVal('pf-auto-after', s.auto_after ?? 3);

        setCheck('pf-adaptive-budget', s.adaptive_budget);
        setCheck('pf-surface', s.surface_to_main_thread_setting !== undefined ? s.surface_to_main_thread_setting : s.surface_to_main_thread);
        setCheck('pf-shadow', s.shadow);
        setCheck('pf-scan', s.scan);
        setCheck('pf-external', s.allow_external_actions);
        setCheck('pf-predict', s.predict);

        const activeTriggers = new Set(Array.isArray(s.event_triggers) ? s.event_triggers : []);
        policyForm.querySelectorAll('input[name="event_trigger"]').forEach(box => {
            box.checked = activeTriggers.has(box.value);
        });
    }

    function renderSeedTable() {
        if (!seedTbody) return;
        seedTbody.replaceChildren();
        const baseWeights = (state && state.seed_weights) || {};
        const adapted = (metrics && metrics.adapted_seed_weights) || {};
        const bySeed = (metrics && metrics.by_seed_kind) || {};
        const kinds = Array.from(new Set([...Object.keys(baseWeights), ...Object.keys(adapted), ...Object.keys(bySeed)]));

        if (!kinds.length) {
            const tr = document.createElement('tr');
            const td = el('td', 'prosp-empty-cell', 'No seed data yet.');
            td.colSpan = 8;
            tr.append(td);
            seedTbody.append(tr);
            return;
        }

        kinds.forEach(kind => {
            const stats = bySeed[kind] || {};
            const tr = document.createElement('tr');
            const baseVal = baseWeights[kind] != null ? Number(baseWeights[kind]).toFixed(2) : '—';
            const adaptVal = adapted[kind] != null ? Number(adapted[kind]).toFixed(2) : baseVal;
            tr.append(
                el('td', '', kind),
                el('td', '', baseVal),
                el('td', '', adaptVal),
                el('td', '', stats.total || 0),
                el('td', '', stats.accepted || 0),
                el('td', '', stats.rejected || 0),
                el('td', '', stats.useful || 0),
                el('td', '', stats.not_useful || 0)
            );
            seedTbody.append(tr);
        });
    }

    function renderCapabilities() {
        if (!capsEl) return;
        capsEl.replaceChildren();
        const tools = (capabilities && capabilities.tools) || [];
        const workflows = (capabilities && capabilities.workflows) || [];
        const skills = (capabilities && capabilities.skills) || [];
        const total = tools.length + workflows.length + skills.length;
        if (capsCountEl) capsCountEl.textContent = String(total);

        if (!total) {
            capsEl.append(el('p', 'prosp-empty', 'No tools, workflows, or skills registered on this agent.'));
            return;
        }

        const sections = [
            ['Tools', tools],
            ['Saved workflows', workflows],
            ['Skills', skills]
        ];

        sections.forEach(([heading, items]) => {
            if (!items.length) return;
            const group = document.createElement('div');
            group.append(el('h3', 'prosp-cap-group-title', `${heading} (${items.length})`));
            const list = el('div', 'prosp-cap-list');
            items.forEach(item => {
                const card = el('div', 'prosp-cap-item');
                const head = el('div', 'prosp-cap-head');
                head.append(el('code', '', item.name || 'unnamed'));
                if (item.risk_tier != null) {
                    const tier = Number(item.risk_tier);
                    head.append(el('span', `prosp-badge prosp-badge--tier${tier}`, tierLabel(tier)));
                }
                card.append(head);
                if (item.description) {
                    card.append(el('p', 'prosp-cap-desc', item.description));
                }
                if (Array.isArray(item.parameters) && item.parameters.length) {
                    card.append(el('div', 'prosp-cap-params', `params: ${item.parameters.join(', ')}`));
                }
                list.append(card);
            });
            group.append(list);
            capsEl.append(group);
        });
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
            const resp = await fetch(`${approvalsBase}?status=pending&limit=100`);
            const body = await resp.json();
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
        buttons.forEach(b => { b.disabled = true; });
        if (statusEl) statusEl.textContent = action === 'approve' ? 'Recording approval…' : 'Rejecting…';
        try {
            const pid = encodeURIComponent(prospect.proposal_id);
            const decResp = await fetch(`${approvalsBase}/${pid}/${action}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ approver_id: approverId })
            });
            const decBody = await decResp.json().catch(() => ({}));
            if (!decResp.ok) throw new Error(decBody.detail || `HTTP ${decResp.status}`);

            if (action === 'reject') {
                showNotice('Approval rejected.', '');
                await loadAll();
                return;
            }
            if (statusEl) statusEl.textContent = 'Approved. Resuming action…';
            const resResp = await fetch(`${approvalsBase}/${pid}/resume`, { method: 'POST' });
            const resBody = await resResp.json().catch(() => ({}));
            if (!resResp.ok) throw new Error(resBody.detail || `HTTP ${resResp.status}`);
            showNotice('Approved and resumed.', '');
            await loadAll();
        } catch (err) {
            showNotice(`Approval action failed: ${err.message}`, 'error');
            if (statusEl) statusEl.textContent = err.message;
            buttons.forEach(b => { b.disabled = false; });
        }
    }

    async function actOnProspect(prospect, action, payload) {
        if (readOnly) return;
        const pid = encodeURIComponent(prospect.prospect_id || prospect.id);
        try {
            showNotice(`Applying "${action}"…`, '');
            await api(`/prospects/${pid}/${action}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload || {})
            });
            showNotice(`Prospect updated (${action}).`, '');
            await loadAll();
        } catch (err) {
            showNotice(`Could not update prospect: ${err.message}`, 'error');
        }
    }

    function buildProspectCard(prospect) {
        const card = el('article', 'prosp-card');
        card.dataset.status = prospect.status || 'proposed';
        card.dataset.prospectId = prospect.prospect_id || prospect.id || '';

        const head = el('div', 'prosp-card-head');
        const statusWrap = el('span', 'prosp-card-status');
        statusWrap.append(
            el('span', 'prosp-card-dot'),
            document.createTextNode(STATUS_LABELS[prospect.status] || prospect.status || 'Prospect')
        );
        head.append(statusWrap);

        const right = el('div', 'prosp-card-badges');
        const tier = Number.isFinite(Number(prospect.risk_tier)) ? Number(prospect.risk_tier) : 1;
        right.append(el('span', `prosp-badge prosp-badge--tier${tier}`, tierLabel(tier)));
        if (prospect.created_at) {
            right.append(el('span', 'prosp-card-time', formatIsoShort(prospect.created_at)));
        }
        head.append(right);
        card.append(head);

        card.append(el('h3', 'prosp-card-title', prospect.title || 'Prospect'));

        if (prospect.message) {
            card.append(el('p', 'prosp-card-message', prospect.message));
        }

        // Concise soft tags (tool/workflow name + outcome)
        const tags = el('div', 'prosp-card-badges');
        const actionObj = prospect.proposed_action || {};
        const toolName = cleanRef(actionObj.tool_or_workflow);
        if (toolName) {
            tags.append(el('span', 'prosp-badge prosp-badge--tool', toolName));
        }
        if (prospect.outcome) {
            tags.append(el('span', 'prosp-badge prosp-badge--outcome', OUTCOME_LABELS[prospect.outcome] || prospect.outcome));
        }
        if (tags.childNodes.length) card.append(tags);

        if (prospect.status === 'executed' && prospect.result) {
            card.append(el('pre', 'prosp-card-result', String(prospect.result)));
        } else if (prospect.status === 'awaiting_approval' && prospect.result) {
            card.append(el('pre', 'prosp-card-result', String(prospect.result)));
        } else if (prospect.status === 'failed' && prospect.error) {
            card.append(el('pre', 'prosp-card-result', String(prospect.error)));
        }

        let approvalStatusEl = null;
        if (prospect.status === 'awaiting_approval' && prospect.proposal_id) {
            const details = document.createElement('details');
            details.className = 'prosp-card-details';
            details.append(el('summary', '', 'Exact tool call'));
            const pre = el('pre', 'prosp-card-result', 'Loading…');
            details.append(pre);
            card.append(details);
            loadProposalArgs(prospect.proposal_id, pre);
            approvalStatusEl = el('div', 'prosp-card-meta', '');
            card.append(approvalStatusEl);
        }

        // Collapsible details keeps each card calm & visually friendly
        const detailRows = [];
        if (prospect.predicted_situation && prospect.predicted_situation !== prospect.message) {
            detailRows.push(['Expected', prospect.predicted_situation]);
        }
        if (typeof prospect.score === 'number') {
            const conf = Math.round((Number(prospect.confidence) || 0) * 100);
            detailRows.push(['Confidence', `${conf}% (score ${prospect.score.toFixed(2)})`]);
        }
        const seedKind = (prospect.seed && prospect.seed.kind) || '';
        if (seedKind) detailRows.push(['Seed', seedKind]);
        const sources = (prospect.evidence || []).map(item => item.label).filter(Boolean);
        if (sources.length) {
            detailRows.push(['Based on', sources.join(', ')]);
        } else if (Array.isArray(prospect.source_memory_ids) && prospect.source_memory_ids.length) {
            detailRows.push(['Based on', prospect.source_memory_ids.join(', ')]);
        }
        if (prospect.memory_id) detailRows.push(['Thread', prospect.memory_id]);
        if (prospect.expires_at) detailRows.push(['Expires', formatIsoShort(prospect.expires_at)]);
        if (prospect.reason) detailRows.push(['Note', prospect.reason]);

        if (detailRows.length) {
            const more = document.createElement('details');
            more.className = 'prosp-card-more';
            more.append(el('summary', '', 'Details'));
            const body = el('div', 'prosp-card-more-body');
            detailRows.forEach(([k, v]) => {
                const lineEl = document.createElement('div');
                lineEl.append(el('strong', '', `${k}: `), document.createTextNode(v));
                body.append(lineEl);
            });
            more.append(body);
            card.append(more);
        }

        if (!readOnly) {
            const actions = el('div', 'prosp-card-actions');
            if (prospect.status === 'proposed' || prospect.status === 'deferred') {
                actions.append(
                    btn('Do it', 'btn-primary', () => actOnProspect(prospect, 'accept', { run: true })),
                    btn('Accept only', '', () => actOnProspect(prospect, 'accept', { run: false }))
                );
                if (prospect.status === 'proposed') {
                    actions.append(btn('Later (24h)', '', () => actOnProspect(prospect, 'defer', { hours: 24 })));
                }
                actions.append(btn('Dismiss', '', () => actOnProspect(prospect, 'dismiss', {})));
            } else if (prospect.status === 'awaiting_approval' && prospect.proposal_id) {
                const approveBtn = btn('Approve & run', 'btn-primary', () => {});
                const rejectBtn = btn('Reject', '', () => {});
                approveBtn.addEventListener('click', () => decideApproval(prospect, 'approve', approvalStatusEl, [approveBtn, rejectBtn]));
                rejectBtn.addEventListener('click', () => decideApproval(prospect, 'reject', approvalStatusEl, [approveBtn, rejectBtn]));
                actions.append(approveBtn, rejectBtn);
            } else if ((prospect.status === 'executed' || prospect.status === 'accepted') && !prospect.outcome) {
                actions.append(
                    btn('Helpful', 'btn-primary', () => actOnProspect(prospect, 'outcome', { outcome: 'useful' })),
                    btn('Not helpful', '', () => actOnProspect(prospect, 'outcome', { outcome: 'not_useful' })),
                    btn('Did not apply', '', () => actOnProspect(prospect, 'outcome', { outcome: 'situation_did_not_occur' }))
                );
            }
            if (actions.childNodes.length) card.append(actions);
        }

        return card;
    }

    async function loadProspects() {
        if (!queueEl) return;
        const params = new URLSearchParams({ limit: '100' });
        if (activeStatus) params.set('status', activeStatus);
        if (activeMemoryId) params.set('memory_id', activeMemoryId);
        try {
            const data = await api(`/prospects?${params.toString()}`, { method: 'GET' });
            const items = Array.isArray(data.prospects) ? data.prospects : [];
            if (queueCountEl) queueCountEl.textContent = String(items.length);
            queueEl.replaceChildren();
            if (!items.length) {
                queueEl.append(el('p', 'prosp-empty', activeStatus
                    ? `No prospects with status "${activeStatus.replace('_', ' ')}".`
                    : 'No prospects yet. Prospection proposes next steps when it spots an open commitment, deadline, follow-up, or recurring task in your conversation or memory.'));
                return;
            }
            items.forEach(item => queueEl.append(buildProspectCard(item)));
        } catch (err) {
            queueEl.replaceChildren(el('p', 'prosp-empty', `Failed to load prospects: ${err.message}`));
        }
    }

    async function loadAll() {
        const capQuery = activeMemoryId ? `?memory_id=${encodeURIComponent(activeMemoryId)}` : (defaultMemoryId ? `?memory_id=${encodeURIComponent(defaultMemoryId)}` : '');
        try {
            const [sData, mData, cData] = await Promise.all([
                api('', { method: 'GET' }),
                api('/metrics', { method: 'GET' }),
                api(`/capabilities${capQuery}`, { method: 'GET' })
            ]);
            state = sData;
            metrics = mData;
            capabilities = cData;
            renderKpis();
            populatePolicyForm();
            renderSeedTable();
            renderCapabilities();
        } catch (err) {
            showNotice(`Failed to load prospection state: ${err.message}`, 'error');
        }
        await loadProspects();
    }

    async function savePolicy(payload) {
        if (readOnly) return;
        if (policySaveBtn) policySaveBtn.disabled = true;
        if (policyNote) policyNote.textContent = 'Saving…';
        try {
            state = await api('', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            if (policyNote) policyNote.textContent = 'Saved.';
            showNotice('Prospection policy updated.', '');
            await loadAll();
        } catch (err) {
            if (policyNote) policyNote.textContent = err.message;
            showNotice(`Could not save policy: ${err.message}`, 'error');
        } finally {
            if (policySaveBtn) policySaveBtn.disabled = readOnly;
        }
    }

    if (policyForm) {
        policyForm.addEventListener('submit', event => {
            event.preventDefault();
            if (readOnly) return;
            const level = document.getElementById('pf-level').value;
            if (level === 'off') {
                savePolicy({ level: 'off' });
                return;
            }
            const triggers = Array.from(policyForm.querySelectorAll('input[name="event_trigger"]:checked'))
                .map(box => box.value);
            const payload = {
                level,
                tick_mode: document.getElementById('pf-tick-mode').value,
                token_budget_per_day: Number(document.getElementById('pf-token-budget').value),
                clock_interval_minutes: Number(document.getElementById('pf-clock-interval').value),
                min_score: Number(document.getElementById('pf-min-score').value),
                top_k_to_main_thread: Number(document.getElementById('pf-top-k').value),
                max_seeds_per_pass: Number(document.getElementById('pf-max-seeds').value),
                default_expiry_hours: Number(document.getElementById('pf-expiry').value),
                daily_evaluations: Number(document.getElementById('pf-daily-evals').value),
                daily_actions: Number(document.getElementById('pf-daily-actions').value),
                cooldown_seconds: Number(document.getElementById('pf-cooldown').value),
                auto_after: Number(document.getElementById('pf-auto-after').value),
                event_triggers: triggers,
                adaptive_budget: document.getElementById('pf-adaptive-budget').checked,
                surface_to_main_thread: document.getElementById('pf-surface').checked,
                shadow: document.getElementById('pf-shadow').checked,
                scan: document.getElementById('pf-scan').checked,
                allow_external_actions: document.getElementById('pf-external').checked,
                predict: document.getElementById('pf-predict').checked
            };
            savePolicy(payload);
        });
    }

    if (enableLowBtn) {
        enableLowBtn.addEventListener('click', () => {
            savePolicy({ level: 'low', tick_mode: 'event' });
        });
    }

    if (runNowBtn) {
        runNowBtn.addEventListener('click', async () => {
            if (readOnly) return;
            runNowBtn.disabled = true;
            showNotice('Running prospection pass…', '');
            try {
                const targetMemory = activeMemoryId || defaultMemoryId || undefined;
                const res = await api('/prospects', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        memory_id: targetMemory,
                        trigger: 'manual',
                        force: true
                    })
                });
                const count = (res.prospects || []).length;
                if (res.status === 'quiet') {
                    const detail = res.explanation || 'The agent reviewed your memories and tools and found nothing urgent to suggest right now.';
                    showNotice(`All quiet — ${detail}`, '');
                } else if (res.explanation && count === 0) {
                    showNotice(`${res.explanation}`, '');
                } else {
                    showNotice(`Pass finished (${res.status}) · ${count} prospect${count === 1 ? '' : 's'} returned.`, '');
                }
                await loadAll();
            } catch (err) {
                showNotice(`Prospection pass failed: ${err.message}`, 'error');
            } finally {
                runNowBtn.disabled = readOnly || !(state && state.enabled);
            }
        });
    }

    if (snoozeBtn) {
        snoozeBtn.addEventListener('click', async () => {
            if (readOnly) return;
            const isSnoozed = Boolean(state && state.snoozed_until);
            snoozeBtn.disabled = true;
            try {
                state = await api('/snooze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ seconds: isSnoozed ? 0 : 3600 })
                });
                showNotice(isSnoozed ? 'Prospection woken.' : 'Prospection snoozed for 1 hour.', '');
                renderKpis();
            } catch (err) {
                showNotice(`Snooze action failed: ${err.message}`, 'error');
            } finally {
                snoozeBtn.disabled = readOnly || !(state && state.enabled);
            }
        });
    }

    if (refreshBtn) {
        refreshBtn.addEventListener('click', () => loadAll());
    }

    if (clearBtn) {
        clearBtn.addEventListener('click', async () => {
            if (readOnly) return;
            // The app's own dialog; browser pop-ups are not used anywhere.
            const confirmed = await window.MemorizzDialogs.confirm('Clear all stored prospects?', {
                detail: 'Deletes stored prospects and resets prospection counters for this agent.',
                confirmLabel: 'Clear store'
            });
            if (!confirmed) return;
            try {
                await api('/prospects', { method: 'DELETE' });
                showNotice('Prospect store cleared.', '');
                await loadAll();
            } catch (err) {
                showNotice(`Could not clear store: ${err.message}`, 'error');
            }
        });
    }

    if (filtersEl) {
        filtersEl.addEventListener('click', event => {
            const target = event.target.closest('button[data-status]');
            if (!target) return;
            activeStatus = target.dataset.status || '';
            filtersEl.querySelectorAll('button[data-status]').forEach(b => {
                b.classList.toggle('is-active', b === target);
            });
            loadProspects();
        });
    }

    if (memoryFilterEl) {
        memoryFilterEl.addEventListener('change', () => {
            activeMemoryId = memoryFilterEl.value || '';
            loadAll();
        });
    }

    loadAll();
})();
