/* Compact Execution Traces & Timeline view inside the Playground inspector side tab. */
(function () {
    'use strict';

    const panel = document.getElementById('pg-panel-traces');
    const tabBtn = document.getElementById('pg-tab-traces');
    if (!panel || !tabBtn || typeof AGENT_ID === 'undefined') return;

    const subEl = document.getElementById('pg-tr-sub');
    const fullLink = document.getElementById('pg-tr-full');
    const scopeGroup = document.getElementById('pg-tr-scope');
    const refreshBtn = document.getElementById('pg-tr-refresh');
    const noteEl = document.getElementById('pg-tr-note');
    const kpisEl = document.getElementById('pg-tr-kpis');
    const turnsCountEl = document.getElementById('pg-tr-turns-count');
    const turnsEl = document.getElementById('pg-tr-turns');
    const detailEl = document.getElementById('pg-tr-detail');
    const detailTitleEl = document.getElementById('pg-tr-detail-title');
    const detailLinkEl = document.getElementById('pg-tr-detail-link');
    const metaEl = document.getElementById('pg-tr-meta');
    const breakdownEl = document.getElementById('pg-tr-breakdown');
    const lanesEl = document.getElementById('pg-tr-lanes');
    const rulerEl = document.getElementById('pg-tr-ruler');
    const timelineEl = document.getElementById('pg-tr-timeline');

    const apiUrl = `/api/agents/${encodeURIComponent(AGENT_ID)}/playground/traces`;

    let scope = 'thread';
    let loadedOnce = false;
    let dirty = true;
    let inFlight = false;
    let payload = null;
    let selectedTurnId = null;
    let activeLane = 'all';
    let openSpanId = null;

    function activeMemoryId() {
        const input = document.getElementById('pg-memory-id');
        return input ? String(input.value || '').trim() : '';
    }

    function isTabVisible() {
        return tabBtn.getAttribute('aria-selected') === 'true' && !panel.hidden;
    }

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text != null) node.textContent = String(text);
        return node;
    }

    function formatDuration(ms) {
        if (ms == null || Number.isNaN(Number(ms))) return '—';
        const v = Number(ms);
        if (v < 1) return `${v.toFixed(2)} ms`;
        if (v < 100) return `${v.toFixed(1)} ms`;
        if (v < 1000) return `${Math.round(v)} ms`;
        const s = v / 1000;
        if (s < 10) return `${s.toFixed(2)} s`;
        if (s < 60) return `${s.toFixed(1)} s`;
        const m = Math.floor(s / 60);
        const rem = Math.round(s % 60);
        return `${m}m ${String(rem).padStart(2, '0')}s`;
    }

    function formatCost(costStr) {
        if (costStr == null || costStr === '') return '—';
        const num = Number(costStr);
        if (Number.isNaN(num)) return String(costStr);
        if (num === 0) return '$0.00';
        if (num < 0.0001) return '<$0.0001';
        if (num < 0.01) return `$${num.toFixed(4)}`;
        return `$${num.toFixed(3)}`;
    }

    function formatCompactInt(value) {
        const n = Number(value || 0);
        if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
        if (n >= 10000) return `${(n / 1000).toFixed(1)}k`;
        return n.toLocaleString();
    }

    function formatClock(iso) {
        if (!iso) return '';
        try {
            const d = new Date(iso);
            if (Number.isNaN(d.getTime())) return '';
            return d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        } catch (_) {
            return '';
        }
    }

    function setScopeUI(nextScope) {
        scope = nextScope;
        if (!scopeGroup) return;
        scopeGroup.querySelectorAll('button[data-scope]').forEach(btn => {
            btn.classList.toggle('is-active', btn.dataset.scope === scope);
        });
    }

    function renderKpis(data) {
        if (!kpisEl) return;
        kpisEl.replaceChildren();
        const s = (data && data.summary) || {};
        const turnCount = Number(s.turn_count || 0);
        const failedTurns = Number(s.failed_turns || 0);
        const totalTokens = Number(s.total_tokens || 0);
        const cachedTokens = Number(s.cached_tokens || 0);

        const cards = [
            {
                label: 'Turns',
                value: String(turnCount),
                sub: failedTurns > 0
                    ? `${failedTurns} failed · ${s.span_count || 0} spans`
                    : `${s.span_count || 0} spans · ${s.model_calls || 0} model calls`
            },
            {
                label: 'Latency',
                value: s.latest_duration || s.avg_duration || '—',
                sub: s.avg_duration ? `avg ${s.avg_duration}` : 'no timed turns'
            },
            {
                label: 'Tokens',
                value: totalTokens > 0 ? formatCompactInt(totalTokens) : '0',
                sub: cachedTokens > 0
                    ? `${formatCompactInt(cachedTokens)} cached`
                    : `${formatCompactInt(s.input_tokens || 0)} in · ${formatCompactInt(s.output_tokens || 0)} out`
            },
            {
                label: 'Est. cost',
                value: formatCost(s.cost_usd),
                sub: data.scope === 'thread' && data.memory_id ? `thread ${data.memory_id.slice(0, 12)}` : 'all loaded runs'
            }
        ];

        cards.forEach(item => {
            const card = el('div', 'pg-tr-kpi');
            card.append(
                el('div', 'pg-tr-kpi-label', item.label),
                el('div', 'pg-tr-kpi-val', item.value),
                el('div', 'pg-tr-kpi-sub', item.sub)
            );
            kpisEl.append(card);
        });
    }

    function renderNote(data) {
        if (!noteEl) return;
        const turns = (data && data.turns) || [];
        if (turns.length === 0 && data && data.observability_enabled === false) {
            noteEl.hidden = false;
            noteEl.replaceChildren(
                document.createTextNode('Observability is off for this agent, so detailed model & memory spans are not recorded. '),
            );
            const btn = el('button', '', 'Turn on in Settings');
            btn.type = 'button';
            btn.addEventListener('click', () => {
                if (typeof pgOpenSettingsGroup === 'function') {
                    pgOpenSettingsGroup('observability', 'cfg-observability');
                } else {
                    const settingsTab = document.getElementById('pg-tab-settings');
                    if (settingsTab) settingsTab.click();
                }
            });
            noteEl.append(btn);
            return;
        }
        noteEl.hidden = true;
        noteEl.replaceChildren();
    }

    function renderTurns(data) {
        if (!turnsEl) return;
        const turns = (data && data.turns) || [];
        if (turnsCountEl) turnsCountEl.textContent = turns.length ? `(${turns.length})` : '';
        turnsEl.replaceChildren();

        if (!turns.length) {
            const empty = el('div', 'context-log-empty');
            if (scope === 'thread' && activeMemoryId()) {
                empty.append(document.createTextNode('No traces recorded for this thread yet. '));
                const switchBtn = el('button', 'pg-fact-link', 'View all agent runs');
                switchBtn.type = 'button';
                switchBtn.addEventListener('click', () => {
                    setScopeUI('agent');
                    refresh({ force: true, selectLatest: true });
                });
                empty.append(switchBtn);
            } else {
                empty.textContent = 'No traces recorded yet. Send a message to inspect execution spans here.';
            }
            turnsEl.append(empty);
            if (detailEl) detailEl.hidden = true;
            return;
        }

        const currentMatch = turns.find(t => t.id === selectedTurnId);
        const activeTurn = currentMatch || turns[0];
        selectedTurnId = activeTurn.id;

        turns.forEach(turn => {
            const btn = el('button', 'pg-tr-turn-btn');
            btn.type = 'button';
            if (turn.id === selectedTurnId) btn.classList.add('is-selected');

            const top = el('div', 'pg-tr-turn-top');
            const name = el('span', 'pg-tr-turn-name');
            const dot = el('span', turn.failed > 0 ? 'pg-tr-dot is-err' : 'pg-tr-dot');
            const clock = formatClock(turn.started_at);
            name.append(dot, document.createTextNode(clock ? `${turn.title} · ${clock}` : turn.title));
            top.append(name, el('span', 'pg-tr-turn-dur', turn.duration || '—'));
            btn.append(top);

            const sub = el('div', 'pg-tr-turn-sub');
            if (turn.tokens && turn.tokens.total > 0) {
                sub.append(el('span', 'pg-tr-pill', `${formatCompactInt(turn.tokens.total)} tok`));
            }
            if (turn.tool_calls > 0) {
                sub.append(el('span', 'pg-tr-pill', `${turn.tool_calls} tool${turn.tool_calls === 1 ? '' : 's'}`));
            }
            if (turn.model_calls > 0) {
                sub.append(el('span', 'pg-tr-pill', `${turn.model_calls} model`));
            }
            if (turn.failed > 0) {
                sub.append(el('span', 'pg-tr-pill pg-tr-pill--err', `${turn.failed} failed`));
            } else if (!sub.childNodes.length) {
                sub.append(el('span', '', `${turn.span_count} span${turn.span_count === 1 ? '' : 's'}`));
            }
            btn.append(sub);

            btn.title = 'Show this turn here and in the chat';
            btn.addEventListener('click', () => {
                selectedTurnId = turn.id;
                activeLane = 'all';
                openSpanId = null;
                turnsEl.querySelectorAll('.pg-tr-turn-btn').forEach(node => {
                    node.classList.toggle('is-selected', node === btn);
                });
                renderTurnDetail(turn);
                // The chat follows: the turn's question comes into view.
                if (window.pgShowTurnInChat) window.pgShowTurnInChat(turn);
            });
            turnsEl.append(btn);
        });

        renderTurnDetail(activeTurn);
    }

    function renderTurnDetail(turn) {
        if (!detailEl || !turn) return;
        detailEl.hidden = false;

        const clock = formatClock(turn.started_at);
        if (detailTitleEl) {
            detailTitleEl.textContent = clock ? `${turn.title} · ${clock}` : turn.title;
        }
        if (detailLinkEl && turn.trace_url) {
            detailLinkEl.href = turn.trace_url;
        }

        // Key details grid
        if (metaEl) {
            metaEl.replaceChildren();
            const tok = turn.tokens || {};
            const tokText = tok.total > 0
                ? `${formatCompactInt(tok.total)} (${formatCompactInt(tok.input)} in / ${formatCompactInt(tok.output)} out${tok.cached ? ` / ${formatCompactInt(tok.cached)} cached` : ''})`
                : '—';
            const fields = [
                { k: 'Status', v: turn.failed > 0 ? `Failed (${turn.failed})` : 'OK' },
                { k: 'Duration', v: turn.duration || '—' },
                { k: 'Est. cost', v: formatCost(turn.cost_usd) },
                { k: 'Spans', v: `${turn.span_count || 0} (${turn.model_calls || 0} model · ${turn.tool_calls || 0} tool)` },
                { k: 'Tokens', v: tokText, wide: true }
            ];
            if (Array.isArray(turn.models) && turn.models.length) {
                fields.push({ k: 'Model', v: turn.models.join(', '), wide: true });
            }
            if (Array.isArray(turn.tools) && turn.tools.length) {
                fields.push({ k: 'Tools', v: turn.tools.join(', '), wide: true });
            }
            fields.forEach(f => {
                const item = el('div', f.wide ? 'pg-tr-meta-item pg-tr-meta-item--wide' : 'pg-tr-meta-item');
                item.append(el('span', 'pg-tr-meta-k', f.k), el('span', 'pg-tr-meta-v', f.v));
                item.title = f.v;
                metaEl.append(item);
            });
        }

        // Stacked time breakdown bar
        if (breakdownEl) {
            const bd = Array.isArray(turn.breakdown) ? turn.breakdown : [];
            if (!bd.length) {
                breakdownEl.hidden = true;
                breakdownEl.replaceChildren();
            } else {
                breakdownEl.hidden = false;
                breakdownEl.replaceChildren();
                const bar = el('div', 'pg-tr-bd-bar');
                const legend = el('div', 'pg-tr-bd-legend');
                bd.forEach(part => {
                    const seg = el('span', 'pg-tr-bd-seg');
                    seg.dataset.lane = part.key;
                    seg.style.width = `${Math.max(Number(part.share || 0), 1)}%`;
                    seg.title = `${part.label}: ${part.duration} (${Math.round(Number(part.share || 0))}%)`;
                    bar.append(seg);

                    const item = el('span', 'pg-tr-bd-item');
                    item.dataset.lane = part.key;
                    item.append(
                        el('span', 'pg-tr-bd-swatch'),
                        document.createTextNode(`${part.label} ${part.duration}`)
                    );
                    legend.append(item);
                });
                breakdownEl.append(bar, legend);
            }
        }

        // Lane filter chips
        if (lanesEl) {
            lanesEl.replaceChildren();
            const lanes = turn.lanes || {};
            const chips = [{ key: 'all', label: `All (${turn.span_count || 0})` }];
            [
                ['model', 'Model'],
                ['tool', 'Tools'],
                ['memory', 'Memory'],
                ['output', 'Output'],
                ['run', 'Run']
            ].forEach(([key, label]) => {
                if (lanes[key]) chips.push({ key, label: `${label} (${lanes[key]})` });
            });
            if (turn.failed > 0) {
                chips.push({ key: 'failed', label: `Failed (${turn.failed})` });
            }
            if (!chips.some(c => c.key === activeLane)) activeLane = 'all';

            chips.forEach(chip => {
                const btn = el('button', 'pg-tr-lane-btn', chip.label);
                btn.type = 'button';
                if (chip.key === activeLane) btn.classList.add('is-active');
                btn.addEventListener('click', () => {
                    activeLane = chip.key;
                    lanesEl.querySelectorAll('.pg-tr-lane-btn').forEach(b => b.classList.toggle('is-active', b === btn));
                    renderTimeline(turn);
                });
                lanesEl.append(btn);
            });
        }

        renderTimeline(turn);
    }

    function buildSpanDrawer(row, info) {
        const drawer = el('div', 'pg-tr-span-drawer');
        drawer.dataset.lane = row.lane || 'run';

        if (info.why || row.why) {
            drawer.append(el('div', 'pg-tr-drawer-err', info.why || row.why));
        }
        if (info.warning || row.warning) {
            drawer.append(el('div', 'pg-tr-drawer-warn', info.warning || row.warning));
        }

        const dl = el('dl', 'pg-tr-drawer-kv');
        const addKv = (k, v) => {
            if (v == null || v === '') return;
            dl.append(el('dt', '', k), el('dd', '', typeof v === 'object' ? JSON.stringify(v) : String(v)));
        };

        addKv('Status', info.status || row.status);
        addKv('Offset', row.offset_ms != null ? `+${formatDuration(row.offset_ms)}` : null);
        if (row.duration) {
            const selfTxt = info.self_ms != null ? ` (self ${formatDuration(info.self_ms)})` : '';
            addKv('Duration', `${row.duration}${selfTxt}`);
        }
        if (info.kind) addKv('Kind', info.kind);
        if (info.span_id) addKv('Span ID', info.span_id);

        const attrs = (info && info.attributes) || {};
        Object.keys(attrs).forEach(key => {
            addKv(key.replace(/_/g, ' '), attrs[key]);
        });

        if (dl.childNodes.length) drawer.append(dl);
        return drawer;
    }

    function renderTimeline(turn) {
        if (!timelineEl || !rulerEl) return;
        const extent = Number(turn.extent_ms || 0);
        rulerEl.replaceChildren(
            el('span', '', '0'),
            el('span', '', extent > 0 ? formatDuration(extent / 2) : ''),
            el('span', '', turn.duration || (extent > 0 ? formatDuration(extent) : ''))
        );

        const rows = (Array.isArray(turn.rows) ? turn.rows : []).filter(row => {
            if (activeLane === 'all') return true;
            if (activeLane === 'failed') return Boolean(row.failed);
            return row.lane === activeLane;
        });

        timelineEl.replaceChildren();
        if (!rows.length) {
            timelineEl.append(el('div', 'context-log-empty', 'No spans match this lane filter.'));
            return;
        }

        const detailsMap = turn.details || {};
        rows.forEach(row => {
            const wrap = el('div', 'pg-tr-span-wrap');
            const isGap = row.type === 'gap' || row.lane === 'gap';
            const btn = el('button', 'pg-tr-span');
            btn.type = 'button';
            btn.dataset.lane = row.lane || 'run';
            if (row.failed) btn.classList.add('is-failed');
            if (isGap) btn.classList.add('is-gap');
            if (row.id && row.id === openSpanId) btn.classList.add('is-open');

            const depth = Math.min(Number(row.depth || 0), 4);
            if (depth > 0) {
                btn.style.paddingLeft = `${7 + depth * 10}px`;
            }

            const top = el('div', 'pg-tr-span-top');
            const leftBox = el('div', 'pg-tr-span-left');
            leftBox.append(
                el('span', 'pg-tr-span-dot'),
                el('span', 'pg-tr-span-label', row.label || row.kind || 'Span')
            );
            if (row.detail) {
                const detailNode = el('span', 'pg-tr-span-detail', row.detail);
                detailNode.title = row.detail;
                leftBox.append(detailNode);
            }
            if (row.count && Number(row.count) > 1) {
                leftBox.append(el('span', 'pg-tr-pill', `×${row.count}`));
            }
            top.append(leftBox, el('span', 'pg-tr-span-dur', row.duration || (row.shape === 'point' ? 'point' : '')));
            btn.append(top);

            if (row.shape && row.shape !== 'untimed') {
                const track = el('div', 'pg-tr-track');
                const bar = el('span', 'pg-tr-bar');
                if (row.shape === 'point') bar.classList.add('is-point');
                if (isGap) bar.classList.add('is-gap');
                const leftPct = Math.max(0, Math.min(98, Number(row.left || 0)));
                const widthPct = Math.max(1.5, Math.min(100 - leftPct, Number(row.width || 0)));
                bar.style.left = `${leftPct}%`;
                bar.style.width = `${widthPct}%`;
                track.append(bar);
                btn.append(track);
            }

            wrap.append(btn);

            if (row.id && row.id === openSpanId) {
                wrap.append(buildSpanDrawer(row, detailsMap[row.id] || {}));
            }

            btn.addEventListener('click', () => {
                if (!row.id) return;
                openSpanId = openSpanId === row.id ? null : row.id;
                renderTimeline(turn);
            });

            timelineEl.append(wrap);
        });
    }

    async function refresh(options) {
        const opts = options || {};
        if (inFlight && !opts.force) return;
        inFlight = true;
        if (refreshBtn) refreshBtn.disabled = true;

        try {
            const params = new URLSearchParams({ scope, limit: '20' });
            const mid = activeMemoryId();
            if (mid) params.set('memory_id', mid);
            const resp = await fetch(`${apiUrl}?${params.toString()}`, {
                headers: { Accept: 'application/json' }
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

            payload = data;
            loadedOnce = true;
            dirty = false;

            if (opts.selectLatest && Array.isArray(data.turns) && data.turns.length) {
                selectedTurnId = data.turns[0].id;
                activeLane = 'all';
                openSpanId = null;
            }
            if (fullLink && data.full_traces_url) {
                fullLink.href = data.full_traces_url;
            }
            if (subEl) {
                subEl.textContent = data.scope === 'thread' && data.memory_id
                    ? `Current thread · ${data.memory_id.slice(0, 18)}`
                    : 'All recent runs for this agent';
            }
            renderNote(data);
            renderKpis(data);
            renderTurns(data);
        } catch (err) {
            if (turnsEl) {
                turnsEl.replaceChildren(el('div', 'context-log-empty', `Could not load traces: ${err.message}`));
            }
        } finally {
            inFlight = false;
            if (refreshBtn) refreshBtn.disabled = false;
        }
    }

    tabBtn.addEventListener('click', () => {
        if (!loadedOnce || dirty) {
            refresh({ selectLatest: !loadedOnce });
        }
    });

    if (scopeGroup) {
        scopeGroup.addEventListener('click', event => {
            const btn = event.target.closest('button[data-scope]');
            if (!btn || btn.dataset.scope === scope) return;
            setScopeUI(btn.dataset.scope);
            selectedTurnId = null;
            activeLane = 'all';
            openSpanId = null;
            refresh({ force: true, selectLatest: true });
        });
    }

    if (refreshBtn) {
        refreshBtn.addEventListener('click', () => refresh({ force: true }));
    }

    window.pgTraces = {
        refresh,
        onThreadChange() {
            selectedTurnId = null;
            activeLane = 'all';
            openSpanId = null;
            dirty = true;
            if (isTabVisible()) {
                refresh({ force: true, selectLatest: true });
            }
        },
        onTurnComplete() {
            dirty = true;
            if (isTabVisible()) {
                refresh({ force: true, selectLatest: true });
            }
        },
        openTab() {
            tabBtn.click();
        }
    };

    // The tab can already be showing when the page opens (it is the one
    // remembered from last time); it loads then too, not only on a click.
    if (isTabVisible()) refresh({ selectLatest: true });
})();
