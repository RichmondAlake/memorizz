/* Connectors page: connect a service once, then switch it on per agent.
 *
 * The shelf's Connect opens one dialog for every kind of sign-in: OAuth
 * with nothing to fill in, OAuth with your own app's client ID (Gmail, X,
 * LinkedIn) or a token (GitHub). The detail pane signs in, tests, lists
 * tools and holds a switch per agent. Secrets go straight to the encrypted
 * credential store through /api/connectors and never come back.
 */
(function () {
    'use strict';

    const dataEl = document.getElementById('conn-data');
    if (!dataEl) return;
    const DATA = JSON.parse(dataEl.textContent || '{}');
    const PRESETS = DATA.presets || [];
    const RECORDS = DATA.records || [];
    const HINTS = DATA.errorHints || {};
    const CALLBACK_URL = `${window.location.origin}/api/mcp/oauth/callback`;
    const enc = encodeURIComponent;
    const SELECTED_KEY = 'memorizz.connectors.selected';

    document.querySelectorAll('[data-callback-url]').forEach(el => { el.textContent = CALLBACK_URL; });

    // ------------------------------------------------------------ requests

    async function request(url, options = {}) {
        const response = await fetch(url, options);
        let body = {};
        try { body = await response.json(); } catch (_) { /* not JSON */ }
        if (!response.ok) {
            const detail = body.detail;
            const message = (detail && typeof detail === 'object' && (detail.message || detail.error))
                || (typeof detail === 'string' ? detail : '')
                || body.error
                || `Request failed (${response.status})`;
            const error = new Error(message);
            error.body = body;
            throw error;
        }
        return body;
    }

    function postJson(url, payload) {
        return request(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload || {}) });
    }

    function each(selector, fn) { document.querySelectorAll(selector).forEach(fn); }
    function presetFor(key) { return PRESETS.find(item => item.key === key) || null; }
    function recordFor(name) { return RECORDS.find(item => item.name === name) || null; }
    function presetOfRecord(record) {
        if (!record) return null;
        if (record.preset) return presetFor(record.preset);
        return PRESETS.find(item => (item.url && record.url && item.url.replace(/\/$/, '') === record.url.replace(/\/$/, ''))
            || (item.builtin && item.builtin === record.builtin)) || null;
    }
    function notify(message, tone) {
        if (window.MemorizzDialogs && MemorizzDialogs.notify) MemorizzDialogs.notify(message, { tone });
    }

    // --------------------------------------------------------- detail pane

    function outputFor(name, value) {
        const output = document.getElementById(`conn-output-${name}`);
        if (!output) return;
        output.hidden = false;
        const head = document.getElementById(`conn-output-head-${name}`);
        if (head) head.hidden = false;
        output.textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
    }

    function setState(name, health, label) {
        each(`[data-conn-status="${name}"]`, el => { el.className = `fleet-health fleet-health--${health}`; el.textContent = label; });
    }

    function showProblem(name, body) {
        const alert = document.getElementById(`conn-alert-${name}`);
        const code = (body && body.error_code) || 'error';
        const auth = code === 'authorization_required';
        setState(name, auth ? 'degraded' : 'failing', auth ? 'Needs sign-in' : 'Failing');
        if (!alert) return;
        alert.className = `mcp-alert ${auth ? 'is-warn' : 'is-bad'}`;
        alert.textContent = '';
        const title = document.createElement('strong');
        const codeEl = document.createElement('span'); codeEl.className = 'mono'; codeEl.textContent = code;
        title.append(codeEl, document.createTextNode(' · just now'));
        const hint = document.createElement('p');
        hint.textContent = (body && body.error ? body.error + ' ' : '') + (HINTS[code] || 'Select Test to retry.');
        alert.append(title, hint);
        alert.hidden = false;
    }

    function clearProblem(name) {
        const alert = document.getElementById(`conn-alert-${name}`);
        if (alert) alert.hidden = true;
        setState(name, 'healthy', 'Ready');
    }

    function renderTools(name, tools) {
        const list = document.getElementById(`conn-tools-${name}`);
        if (list) {
            list.textContent = '';
            if (!tools.length) {
                const empty = document.createElement('li'); empty.className = 'mcp-tools-empty'; empty.textContent = 'This server exposes no tools.';
                list.appendChild(empty);
            }
            tools.forEach(tool => {
                const item = document.createElement('li');
                const text = document.createElement('div');
                const code = document.createElement('code'); code.textContent = tool.name; text.appendChild(code);
                if (tool.description) { const p = document.createElement('p'); p.textContent = tool.description; text.appendChild(p); }
                item.appendChild(text);
                list.appendChild(item);
            });
        }
        each(`[data-conn-tools="${name}"]`, el => { el.textContent = String(tools.length); });
        each(`[data-conn-last="${name}"]`, el => { el.textContent = 'Just now'; el.removeAttribute('title'); });
        const row = document.querySelector(`#conn-table tr[data-key="${name}"]`);
        if (row) { row.dataset.tools = String(tools.length); row.dataset.last = String(Date.now() / 1000); }
    }

    async function check(name, action) {
        outputFor(name, action === 'test' ? 'Testing…' : 'Listing tools…');
        try {
            const body = action === 'test'
                ? await postJson(`/api/connectors/${enc(name)}/test`)
                : await request(`/api/connectors/${enc(name)}/tools`);
            outputFor(name, body);
            if (body.ok) { clearProblem(name); renderTools(name, body.tools || []); }
            else showProblem(name, body);
            return body;
        } catch (error) {
            outputFor(name, { ok: false, error: error.message });
            showProblem(name, { error: error.message });
            return { ok: false, error: error.message };
        }
    }

    async function signIn(name) {
        outputFor(name, 'Starting sign-in…');
        try {
            const body = await postJson(`/api/connectors/${enc(name)}/authorize`, { return_to: `/connectors?connector=${enc(name)}` });
            if (body.already_authenticated) { outputFor(name, 'Already signed in.'); await check(name, 'test'); return; }
            if (!body.authorization_url) throw new Error(body.message || 'The sign-in address was not returned');
            window.location.assign(body.authorization_url);
        } catch (error) {
            outputFor(name, { ok: false, error: error.message });
        }
    }

    async function signOut(name, title) {
        const ok = await MemorizzDialogs.confirm(`Sign out of ${title}?`, {
            detail: 'Every agent that uses it loses access until you sign in again. The connector and its settings stay.',
            confirmLabel: 'Sign out', cancelLabel: 'Keep',
        });
        if (!ok) return;
        try { await request(`/api/connectors/${enc(name)}/sign-in`, { method: 'DELETE' }); reloadOn(name); }
        catch (error) { outputFor(name, { ok: false, error: error.message }); }
    }

    async function remove(name, title, agents) {
        const count = Number(agents || 0);
        const ok = await MemorizzDialogs.confirm(`Remove ${title}?`, {
            detail: count
                ? `${count} agent${count === 1 ? '' : 's'} lose${count === 1 ? 's' : ''} its tools, and its sign-in is deleted.`
                : 'Its sign-in is deleted.',
            confirmLabel: 'Remove connector', cancelLabel: 'Keep',
        });
        if (!ok) return;
        try { await request(`/api/connectors/${enc(name)}`, { method: 'DELETE' }); window.location.assign('/connectors'); }
        catch (error) { outputFor(name, { ok: false, error: error.message }); }
    }

    async function merge(button) {
        const name = button.dataset.connector;
        const ok = await MemorizzDialogs.confirm(`Merge into ${button.dataset.intoTitle}?`, {
            detail: `Agents using this connector switch to ${button.dataset.intoTitle}'s sign-in and keep their tools. This connector and its sign-in are then removed.`,
            confirmLabel: 'Merge', cancelLabel: 'Keep both', danger: false,
        });
        if (!ok) return;
        try { await postJson(`/api/connectors/${enc(name)}/merge`, { into: button.dataset.into }); reloadOn(button.dataset.into); }
        catch (error) { outputFor(name, { ok: false, error: error.message }); }
    }

    function reloadOn(name) {
        window.location.assign(`/connectors?connector=${enc(name)}`);
    }

    // ------------------------------------------------------- agent switches

    async function toggleAgent(input) {
        const name = input.dataset.connector;
        const enabled = input.checked;
        input.disabled = true;
        try {
            await postJson(`/api/connectors/${enc(name)}/agents/${enc(input.dataset.connAgent)}`, { enabled });
            const names = Array.from(document.querySelectorAll(`input[data-connector="${name}"][data-conn-agent]`))
                .filter(el => el.checked)
                .map(el => el.closest('label').querySelector('.conn-agent-name').textContent);
            each(`[data-conn-agents="${name}"]`, cell => {
                cell.textContent = '';
                if (names.length) cell.textContent = names.join(', ');
                else { const none = document.createElement('span'); none.className = 'conn-muted'; none.textContent = 'None yet'; cell.appendChild(none); }
            });
            const row = document.querySelector(`#conn-table tr[data-key="${name}"]`);
            if (row) row.dataset.agents = String(names.length);
        } catch (error) {
            input.checked = !enabled;
            notify(error.message, 'error');
        } finally {
            input.disabled = false;
        }
    }

    // --------------------------------------------------------- connect dialog

    const dialog = document.getElementById('conn-dialog');
    const fields = {
        client: document.getElementById('conn-dialog-client-id'),
        secret: document.getElementById('conn-dialog-client-secret'),
        token: document.getElementById('conn-dialog-token'),
    };
    let dialogState = null;

    function showField(kind, visible, required) {
        dialog.querySelectorAll(`[data-field="${kind}"]`).forEach(el => { el.hidden = !visible; });
        fields[kind].required = Boolean(visible && required);
        fields[kind].value = '';
    }

    // ``mode``: 'connect' (from the gallery), 'client' or 'token' (fix an existing one).
    function openDialog(preset, mode, connector) {
        dialogState = { preset, mode, connector };
        const title = document.getElementById('conn-dialog-title');
        title.textContent = mode === 'client' ? `Add your ${preset.client} for ${preset.title}`
            : mode === 'token' ? `${connector ? 'Replace the' : 'Add a'} ${preset.title} token`
            : `Connect ${preset.title}`;
        const badge = document.getElementById('conn-dialog-badge');
        badge.textContent = preset.title.split(/\s+/).length > 1 ? preset.title.split(/\s+/).map(w => w[0]).join('').slice(0, 2).toUpperCase() : preset.title.slice(0, 2);
        badge.className = `conn-badge conn-badge--${preset.key}`;
        document.getElementById('conn-dialog-setup').textContent = preset.setup;
        const oauthClient = preset.auth === 'oauth' && preset.needs_client;
        document.getElementById('conn-dialog-redirect').hidden = !oauthClient;
        showField('client', oauthClient, true);
        showField('secret', oauthClient && preset.client_secret !== 'none', preset.client_secret === 'required');
        dialog.querySelector('label[data-field="client"]').textContent = `${preset.client || 'OAuth'} client ID`;
        dialog.querySelector('label[data-field="secret"]').textContent = preset.client_secret === 'optional'
            ? `${preset.client || 'OAuth'} client secret (only for a confidential app)` : `${preset.client || 'OAuth'} client secret`;
        showField('token', preset.auth === 'bearer', true);
        dialog.querySelector('label[data-field="token"]').textContent = preset.token || 'Token';
        const agents = document.getElementById('conn-dialog-agents');
        if (agents) agents.hidden = mode !== 'connect';
        const docs = document.getElementById('conn-dialog-docs');
        docs.href = preset.docs; docs.textContent = `${preset.title} setup guide`;
        const submit = document.getElementById('conn-dialog-submit');
        submit.disabled = false;
        submit.textContent = preset.auth === 'oauth' ? (mode === 'connect' ? 'Connect and sign in' : 'Save and sign in') : 'Save';
        document.getElementById('conn-dialog-error').hidden = true;
        dialog.showModal();
        const first = [fields.client, fields.token].find(el => !el.hidden) || submit;
        first.focus();
    }

    async function submitDialog(event) {
        event.preventDefault();
        if (!dialogState) return;
        const { preset } = dialogState;
        const errorBox = document.getElementById('conn-dialog-error');
        const submit = document.getElementById('conn-dialog-submit');
        const missing = ['client', 'secret', 'token'].filter(kind => !fields[kind].hidden && fields[kind].required && !fields[kind].value.trim());
        if (missing.length) {
            errorBox.textContent = `Fill in ${missing.map(kind => dialog.querySelector(`label[data-field="${kind}"]`).textContent).join(' and ')}.`;
            errorBox.hidden = false;
            return;
        }
        submit.disabled = true;
        errorBox.hidden = true;
        const payload = {
            client_id: fields.client.hidden ? '' : fields.client.value.trim(),
            client_secret: fields.secret.hidden ? '' : fields.secret.value.trim(),
            token: fields.token.hidden ? '' : fields.token.value.trim(),
        };
        const agents = document.getElementById('conn-dialog-agents');
        if (agents && !agents.hidden) {
            payload.agent_ids = Array.from(agents.querySelectorAll('input:checked')).map(input => input.value);
        }
        try {
            const body = await postJson(`/api/connectors/presets/${enc(preset.key)}`, payload);
            const name = body.connector.name;
            if (preset.auth === 'oauth' && !body.server.authenticated) {
                const started = await postJson(`/api/connectors/${enc(name)}/authorize`, { return_to: `/connectors?connector=${enc(name)}` });
                if (started.authorization_url) { window.location.assign(started.authorization_url); return; }
            }
            if (preset.auth === 'bearer' || body.server.authenticated) {
                await postJson(`/api/connectors/${enc(name)}/test`).catch(() => null);
            }
            reloadOn(name);
        } catch (error) {
            errorBox.textContent = error.message;
            errorBox.hidden = false;
            submit.disabled = false;
        }
    }

    if (dialog) {
        document.getElementById('conn-dialog-form').addEventListener('submit', submitDialog);
        dialog.querySelector('[data-conn-dialog-cancel]').addEventListener('click', () => dialog.close());
        dialog.querySelector('[data-conn-copy-callback]').addEventListener('click', async event => {
            try { await navigator.clipboard.writeText(CALLBACK_URL); event.target.textContent = 'Copied'; setTimeout(() => { event.target.textContent = 'Copy'; }, 1400); }
            catch (_) { /* the address stays selectable */ }
        });
    }

    // ------------------------------------------------------ custom connector

    function setField(id, value) { const el = document.getElementById(id); if (el) el.value = value == null ? '' : value; }

    function syncCustomFields() {
        const transport = document.getElementById('conn-transport');
        const auth = document.getElementById('conn-auth-type');
        if (!transport || !auth) return;
        const stdio = transport.value === 'stdio';
        each('#conn-form .stdio-field', el => { el.style.display = stdio ? '' : 'none'; });
        each('#conn-form .remote-field', el => { el.style.display = stdio ? 'none' : ''; });
        each('#conn-form .oauth-field', el => { el.style.display = auth.value === 'oauth' ? '' : 'none'; });
        each('#conn-form .bearer-field', el => { el.style.display = auth.value === 'bearer' ? '' : 'none'; });
    }

    function openPanel(id) {
        const panel = document.getElementById(id);
        if (!panel) return null;
        panel.open = true;
        const motion = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
        panel.scrollIntoView({ behavior: motion, block: 'start' });
        return panel;
    }

    function openCustom(record) {
        const form = document.getElementById('conn-form');
        if (!form) return;
        form.reset();
        setField('conn-editing', record ? record.name : '');
        setField('conn-timeout', 30);
        document.getElementById('conn-name').readOnly = Boolean(record);
        document.getElementById('conn-form-title').textContent = record ? `Edit ${record.title || record.name}` : 'Add custom connector';
        if (record) {
            const auth = record.auth || {};
            setField('conn-name', record.name); setField('conn-title', record.title);
            setField('conn-transport', record.transport); setField('conn-url', record.url);
            setField('conn-command', record.command); setField('conn-args', JSON.stringify(record.args || []));
            setField('conn-timeout', record.timeout || 30); setField('conn-auth-type', auth.type || 'none');
            setField('conn-client-id', auth.client_id); setField('conn-scopes', (auth.scopes || []).join(' '));
            document.getElementById('conn-allow-private').checked = Boolean(record.allow_private_network);
        }
        document.getElementById('conn-form-error').hidden = true;
        syncCustomFields();
        openPanel('conn-custom');
        document.getElementById(record ? 'conn-title' : 'conn-name').focus({ preventScroll: true });
    }

    function jsonField(id, fallback) {
        const raw = document.getElementById(id).value.trim();
        return raw ? JSON.parse(raw) : fallback;
    }

    async function submitCustom(event) {
        event.preventDefault();
        const errorBox = document.getElementById('conn-form-error');
        errorBox.hidden = true;
        const editing = document.getElementById('conn-editing').value;
        try {
            const transport = document.getElementById('conn-transport').value;
            const authType = document.getElementById('conn-auth-type').value;
            const config = {
                name: document.getElementById('conn-name').value.trim(),
                transport,
                timeout: Number(document.getElementById('conn-timeout').value || 30),
                allow_private_network: document.getElementById('conn-allow-private').checked,
                auth: {
                    type: authType,
                    redirect_uri: authType === 'oauth' ? CALLBACK_URL : undefined,
                    scopes: document.getElementById('conn-scopes').value.trim().split(/\s+/).filter(Boolean),
                    client_id: document.getElementById('conn-client-id').value.trim() || undefined,
                    client_secret: document.getElementById('conn-client-secret').value.trim() || undefined,
                    token: document.getElementById('conn-token').value.trim() || undefined,
                },
            };
            if (transport === 'stdio') {
                config.command = document.getElementById('conn-command').value.trim();
                config.args = jsonField('conn-args', []);
                const env = jsonField('conn-env', {});
                if (Object.keys(env).length) config.env = env;
            } else {
                config.url = document.getElementById('conn-url').value.trim();
                const headers = jsonField('conn-headers', {});
                if (Object.keys(headers).length) config.headers = headers;
            }
            const title = document.getElementById('conn-title').value.trim();
            if (editing) {
                await postJson(`/api/connectors/${enc(editing)}`, { ...config, title });
                reloadOn(editing);
                return;
            }
            const body = await postJson('/api/connectors', { config, title });
            const name = body.connector.name;
            if (authType === 'oauth') {
                const started = await postJson(`/api/connectors/${enc(name)}/authorize`, { return_to: `/connectors?connector=${enc(name)}` }).catch(() => ({}));
                if (started.authorization_url) { window.location.assign(started.authorization_url); return; }
            }
            await postJson(`/api/connectors/${enc(name)}/test`).catch(() => null);
            reloadOn(name);
        } catch (error) {
            errorBox.textContent = error.message;
            errorBox.hidden = false;
        }
    }

    document.getElementById('conn-form')?.addEventListener('submit', submitCustom);
    document.getElementById('conn-transport')?.addEventListener('change', syncCustomFields);
    document.getElementById('conn-auth-type')?.addEventListener('change', syncCustomFields);
    syncCustomFields();

    // --------------------------------------------------------------- clicks

    const ACTIONS = {
        authorize: button => signIn(button.dataset.connector),
        test: button => check(button.dataset.connector, 'test'),
        tools: button => check(button.dataset.connector, 'tools'),
        signout: button => signOut(button.dataset.connector, button.dataset.title),
        remove: button => remove(button.dataset.connector, button.dataset.title, button.dataset.agents),
        merge: button => merge(button),
        edit: button => openCustom(recordFor(button.dataset.connector)),
        client: button => {
            const preset = presetOfRecord(recordFor(button.dataset.connector));
            if (preset) openDialog(preset, 'client', button.dataset.connector);
        },
        token: button => {
            const record = recordFor(button.dataset.connector);
            const preset = presetOfRecord(record);
            if (preset) openDialog(preset, 'token', button.dataset.connector);
            else openCustom(record);
        },
    };

    let monitor = null;

    document.addEventListener('click', event => {
        const action = event.target.closest('[data-conn-action]');
        if (action && ACTIONS[action.dataset.connAction]) { ACTIONS[action.dataset.connAction](action); return; }
        const connect = event.target.closest('[data-conn-preset]');
        if (connect) { const preset = presetFor(connect.dataset.connPreset); if (preset) openDialog(preset, 'connect'); return; }
        const manage = event.target.closest('[data-conn-manage]');
        if (manage) {
            const row = document.querySelector(`#conn-table tr[data-key="${manage.dataset.connManage}"]`);
            if (row && monitor) { monitor.select(row, true); row.scrollIntoView({ block: 'center' }); }
            return;
        }
        const open = event.target.closest('[data-conn-open]');
        if (open) {
            event.preventDefault();
            if (open.dataset.connOpen === 'conn-custom') openCustom(null);
            else if (open.dataset.connOpen === 'conn-shelf') showShelf();
            else {
                openPanel(open.dataset.connOpen);
                const input = document.querySelector('#conn-catalog-search input');
                // A filter that matched nothing on the shelf becomes the search.
                const typed = (document.getElementById('conn-filter') || {}).value || '';
                if (input && typed.trim() && open.closest('#conn-shelf')) {
                    input.value = typed.trim();
                    const go = document.querySelector('#conn-catalog-search [data-catalog-form] button');
                    if (go) go.click();
                }
                if (input) input.focus({ preventScroll: true });
            }
            return;
        }
        if (event.target.closest('[data-conn-close-custom]')) { document.getElementById('conn-custom').open = false; }
    });

    document.addEventListener('change', event => {
        const input = event.target.closest('input[data-conn-agent]');
        if (input) toggleAgent(input);
    });

    // Test all: one at a time, so slow local servers don't pile up.
    document.getElementById('conn-test-all')?.addEventListener('click', async event => {
        const button = event.currentTarget;
        const live = document.getElementById('conn-live');
        const names = Array.from(document.querySelectorAll('#conn-table tbody tr[data-key]')).map(row => row.dataset.key);
        button.disabled = true;
        let failed = 0;
        for (let i = 0; i < names.length; i += 1) {
            live.textContent = `Testing ${names[i]} (${i + 1} of ${names.length})…`;
            const body = await check(names[i], 'test');
            if (!body || !body.ok) failed += 1;
        }
        live.textContent = failed ? `${failed} of ${names.length} connectors failed the test. Select one to see why.` : `All ${names.length} connectors answered.`;
        button.disabled = false;
    });

    // The header's Add a connector: bring the shelf into view, mark it for a
    // moment so the eye lands on it, and put focus on its first service.
    function showShelf() {
        const shelf = document.getElementById('conn-shelf');
        if (!shelf) return;
        const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        shelf.scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'start' });
        const first = shelf.querySelector('li:not([hidden]) .conn-shelf-item');
        if (first) first.focus({ preventScroll: true });
        shelf.classList.remove('is-called');
        void shelf.offsetWidth; // restart the highlight on a second click
        shelf.classList.add('is-called');
        window.setTimeout(() => shelf.classList.remove('is-called'), 1400);
    }

    // The connected list's filter also narrows the shelf of services to add.
    function filterShelf() {
        const shelf = document.getElementById('conn-shelf');
        if (!shelf) return;
        const filter = document.getElementById('conn-filter');
        const words = (filter ? filter.value : '').trim().toLowerCase().split(/\s+/).filter(Boolean);
        shelf.querySelectorAll('[data-conn-group]').forEach(group => {
            let shown = 0;
            group.querySelectorAll('li[data-conn-shelf]').forEach(item => {
                const hit = words.every(word => item.dataset.connShelf.includes(word));
                item.hidden = !hit;
                if (hit) shown += 1;
            });
            if (!('connAlways' in group.dataset)) group.hidden = shown === 0;
        });
    }

    document.addEventListener('input', event => {
        if (event.target && event.target.id === 'conn-filter') filterShelf();
    });

    document.addEventListener('DOMContentLoaded', () => {
        filterShelf();
        if (DATA.selected) { try { localStorage.setItem(SELECTED_KEY, DATA.selected); } catch (_) { /* private mode */ } }
        if (window.MemorizzMonitor && document.getElementById('conn-table')) {
            monitor = MemorizzMonitor.init({
                table: 'conn-table',
                storageKey: SELECTED_KEY,
                keys: {
                    Enter: row => check(row.dataset.key, 'tools'),
                    t: row => check(row.dataset.key, 'test'),
                },
            });
        }
        if (window.MemorizzCatalog) {
            MemorizzCatalog.mount(document.getElementById('conn-catalog-search'), {
                onAttached: server => { if (((server && server.auth) || {}).type !== 'oauth') reloadOn(server.name); },
            });
        }
        const params = new URLSearchParams(window.location.search);
        const query = params.get('q');
        if (query) {
            openPanel('conn-registry');
            const input = document.querySelector('#conn-catalog-search input');
            if (input) { input.value = query; const go = document.querySelector('#conn-catalog-search [data-catalog-form] button'); if (go) go.click(); }
        }
        // Back from a sign-in: list the tools straight away.
        if (DATA.signedIn && document.querySelector(`#conn-table tr[data-key="${DATA.signedIn}"]`)) {
            check(DATA.signedIn, 'test');
        }
        // Old links: /mcp?agent_id=… opened an agent's connections; open that preset's form.
        if (params.get('preset')) { const preset = presetFor(params.get('preset')); if (preset) openDialog(preset, 'connect'); }
    });
})();
