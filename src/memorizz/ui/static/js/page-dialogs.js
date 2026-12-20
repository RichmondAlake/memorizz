/* In-page confirmations and notices, in place of the browser's confirm() and
   alert(), which block the page (and any automation driving it).
   MemorizzDialogs.confirm(message, {detail, confirmLabel, cancelLabel, danger})
   resolves true only when the confirming button is pressed; Escape or the
   other button resolves false. MemorizzDialogs.notify(message, {tone}) shows a
   notice that closes itself.
   MemorizzDialogs.prompt(message, {detail, facts, label, value, placeholder,
   multiline, mono, readOnly, required, validate, confirmLabel, cancelLabel,
   altLabel}) asks for one value. It resolves the text, or null when closed.
   `facts` is a list of [label, value] rows shown above the field; `validate`
   returns a message to refuse a value. With `altLabel` (a second, destructive
   answer such as Reject) it resolves {action: 'ok' | 'alt', value}.
   MemorizzDialogs.approval({tool, reason, arguments, digest, expires,
   approver, loadArguments, alwaysNote}) asks about one tool call that is
   waiting for a person. It resolves {action: 'once' | 'always' | 'reject',
   approver}, or null when it is closed without an answer: the call then stays
   pending. `loadArguments` (async, resolving {arguments, digest}) fills the
   arguments in when the caller does not have them yet. */
(function () {
    const confirmDialog = (message, options = {}) => new Promise((resolve) => {
        const dialog = document.createElement('dialog');
        dialog.className = 'mz-dialog';
        dialog.setAttribute('aria-labelledby', 'mz-dialog-text');
        const form = document.createElement('form');
        form.method = 'dialog';
        const text = document.createElement('p');
        text.className = 'mz-dialog-text';
        text.id = 'mz-dialog-text';
        text.textContent = message;
        form.append(text);
        if (options.detail) {
            const detail = document.createElement('p');
            detail.className = 'mz-dialog-detail';
            detail.textContent = options.detail;
            form.append(detail);
        }
        const actions = document.createElement('div');
        actions.className = 'mz-dialog-actions';
        const cancel = document.createElement('button');
        cancel.className = 'btn';
        cancel.value = 'cancel';
        cancel.textContent = options.cancelLabel || 'Keep';
        const ok = document.createElement('button');
        ok.className = 'btn ' + (options.danger === false ? 'btn-primary' : 'btn-danger');
        ok.value = 'ok';
        ok.textContent = options.confirmLabel || 'Delete';
        actions.append(cancel, ok);
        form.append(actions);
        dialog.append(form);
        dialog.addEventListener('close', () => {
            resolve(dialog.returnValue === 'ok');
            dialog.remove();
        });
        document.body.append(dialog);
        dialog.showModal();
        cancel.focus();  // The safe choice is the default.
    });

    let promptCount = 0;
    const promptDialog = (message, options = {}) => new Promise((resolve) => {
        const id = 'mz-prompt-' + (++promptCount);
        const dialog = document.createElement('dialog');
        dialog.className = 'mz-dialog mz-dialog--prompt';
        dialog.setAttribute('aria-labelledby', id + '-text');
        const form = document.createElement('form');
        form.method = 'dialog';
        form.noValidate = true;
        const text = document.createElement('p');
        text.className = 'mz-dialog-text';
        text.id = id + '-text';
        text.textContent = message;
        form.append(text);
        if (options.detail) {
            const detail = document.createElement('p');
            detail.className = 'mz-dialog-detail';
            detail.textContent = options.detail;
            form.append(detail);
        }
        if (options.facts && options.facts.length) {
            const list = document.createElement('dl');
            list.className = 'mz-dialog-facts';
            options.facts.forEach(([name, value]) => {
                const term = document.createElement('dt');
                term.textContent = name;
                const data = document.createElement('dd');
                data.textContent = value == null || value === '' ? '—' : String(value);
                list.append(term, data);
            });
            form.append(list);
        }
        const label = document.createElement('label');
        label.className = 'mz-dialog-label';
        label.htmlFor = id + '-input';
        label.textContent = options.label || message;
        if (!options.label) label.classList.add('visually-hidden');
        const input = document.createElement(options.multiline ? 'textarea' : 'input');
        input.id = id + '-input';
        input.className = 'mz-dialog-input' + (options.mono ? ' mono' : '');
        if (options.multiline) input.rows = options.rows || 8;
        else input.type = 'text';
        input.value = options.value == null ? '' : String(options.value);
        if (options.placeholder) input.placeholder = options.placeholder;
        if (options.readOnly) input.readOnly = true;
        input.spellcheck = false;
        input.autocomplete = 'off';
        input.setAttribute('aria-describedby', id + '-error');
        const error = document.createElement('p');
        error.className = 'mz-dialog-error';
        error.id = id + '-error';
        error.setAttribute('role', 'alert');
        form.append(label, input, error);
        const actions = document.createElement('div');
        actions.className = 'mz-dialog-actions';
        const button = (labelText, className) => {
            const el = document.createElement('button');
            el.type = 'button';
            el.className = className;
            el.textContent = labelText;
            actions.append(el);
            return el;
        };
        const cancel = button(options.cancelLabel || 'Cancel', 'btn');
        const alt = options.altLabel ? button(options.altLabel, 'btn btn-danger') : null;
        const ok = button(options.confirmLabel || 'Save', 'btn btn-primary');
        form.append(actions);
        dialog.append(form);

        let answer = null;
        const finish = (action) => {
            const value = input.value;
            const problem = (options.required && !value.trim() ? 'Enter a value.' : '')
                || (options.validate ? options.validate(value, action) : '');
            if (problem) {
                error.textContent = problem;
                input.setAttribute('aria-invalid', 'true');
                input.focus();
                return;
            }
            answer = options.altLabel ? {action, value} : value;
            dialog.close();
        };
        cancel.addEventListener('click', () => dialog.close());
        ok.addEventListener('click', () => finish('ok'));
        if (alt) alt.addEventListener('click', () => finish('alt'));
        input.addEventListener('input', () => {
            error.textContent = '';
            input.removeAttribute('aria-invalid');
        });
        // Enter answers from a one-line field; in a text area it is a new line
        // (Ctrl/⌘ + Enter answers there).
        input.addEventListener('keydown', (event) => {
            if (event.key !== 'Enter' || event.isComposing) return;
            if (options.multiline && !(event.metaKey || event.ctrlKey)) return;
            event.preventDefault();
            finish('ok');
        });
        dialog.addEventListener('close', () => {
            resolve(answer);
            dialog.remove();
        });
        document.body.append(dialog);
        dialog.showModal();
        input.focus();
        if (!options.multiline || options.readOnly) input.select();
    });

    // One argument as a short line: text as it is, anything else as JSON.
    const argumentText = (value) => {
        const text = typeof value === 'string' ? value : JSON.stringify(value);
        const line = String(text === undefined ? '' : text);
        return line.length > 320 ? line.slice(0, 319) + '…' : line;
    };

    let approvalCount = 0;
    const approvalDialog = (options = {}) => new Promise((resolve) => {
        const id = 'mz-approval-' + (++approvalCount);
        const tool = String(options.tool || 'this tool');
        const dialog = document.createElement('dialog');
        dialog.className = 'mz-dialog mz-dialog--approval';
        dialog.setAttribute('aria-labelledby', id + '-text');
        dialog.setAttribute('aria-describedby', id + '-detail');
        const form = document.createElement('form');
        form.method = 'dialog';
        form.noValidate = true;

        const text = document.createElement('p');
        text.className = 'mz-dialog-text';
        text.id = id + '-text';
        text.append('Allow ');
        const name = document.createElement('code');
        name.textContent = tool;
        text.append(name, '?');
        const detail = document.createElement('p');
        detail.className = 'mz-dialog-detail';
        detail.id = id + '-detail';
        detail.textContent = 'The agent has stopped at this step and is waiting for you.'
            + (options.reason ? ' ' + String(options.reason).replace(/\.?$/, '.') : '');
        form.append(text, detail);

        const facts = document.createElement('dl');
        facts.className = 'mz-dialog-facts mz-approval-arguments';
        const exact = document.createElement('details');
        exact.className = 'mz-approval-exact';
        const summary = document.createElement('summary');
        summary.textContent = 'Exact arguments and digest';
        const pre = document.createElement('pre');
        const digest = document.createElement('code');
        exact.append(summary, pre, digest);
        form.append(facts, exact);

        const showArguments = (values, hash, failed) => {
            facts.replaceChildren();
            const entries = values && typeof values === 'object' ? Object.entries(values) : [];
            const row = (label, value, quiet) => {
                const term = document.createElement('dt');
                term.textContent = label;
                const data = document.createElement('dd');
                data.textContent = value;
                if (quiet) data.className = 'mz-approval-quiet';
                facts.append(term, data);
            };
            if (failed) row('Arguments', 'Could not be loaded. Check them on the Approvals page before allowing this.', true);
            else if (values === undefined) row('Arguments', 'Loading…', true);
            else if (!entries.length) row('Arguments', 'None', true);
            else entries.forEach(([key, value]) => row(key, argumentText(value)));
            pre.textContent = values === undefined ? '' : JSON.stringify(values || {}, null, 2);
            digest.textContent = hash ? String(hash) : '';
            exact.hidden = values === undefined || failed;
        };
        showArguments(options.arguments, options.digest);

        const label = document.createElement('label');
        label.className = 'mz-dialog-label';
        label.htmlFor = id + '-approver';
        label.textContent = 'Your decision is recorded as';
        const approver = document.createElement('input');
        approver.id = id + '-approver';
        approver.className = 'mz-dialog-input';
        approver.type = 'text';
        approver.value = options.approver == null ? '' : String(options.approver);
        approver.placeholder = 'Email or operator ID';
        approver.spellcheck = false;
        approver.autocomplete = 'off';
        approver.setAttribute('aria-describedby', id + '-error');
        const error = document.createElement('p');
        error.className = 'mz-dialog-error';
        error.id = id + '-error';
        error.setAttribute('role', 'alert');
        form.append(label, approver, error);

        const actions = document.createElement('div');
        actions.className = 'mz-dialog-actions mz-approval-actions';
        const button = (labelText, className) => {
            const el = document.createElement('button');
            el.type = 'button';
            el.className = className;
            el.textContent = labelText;
            actions.append(el);
            return el;
        };
        const reject = button("Don't allow", 'btn btn-danger mz-approval-reject');
        const always = button("Allow, and don't ask again", 'btn mz-approval-always');
        const once = button('Allow once', 'btn btn-primary mz-approval-once');
        form.append(actions);
        const note = document.createElement('p');
        note.className = 'mz-approval-note';
        note.textContent = options.alwaysNote
            || '“Don’t ask again” covers later calls to ' + tool + ' only. Closing this leaves the step waiting.';
        form.append(note);
        dialog.append(form);

        let answer = null;
        const finish = (action) => {
            const who = approver.value.trim();
            if (!who) {
                error.textContent = 'Say who is deciding: an email or an operator ID.';
                approver.setAttribute('aria-invalid', 'true');
                approver.focus();
                return;
            }
            answer = {action, approver: who};
            dialog.close();
        };
        reject.addEventListener('click', () => finish('reject'));
        always.addEventListener('click', () => finish('always'));
        once.addEventListener('click', () => finish('once'));
        approver.addEventListener('input', () => {
            error.textContent = '';
            approver.removeAttribute('aria-invalid');
        });
        // Enter in the name field is not an answer: a call that changes
        // something is allowed with a button, on purpose.
        approver.addEventListener('keydown', (event) => {
            if (event.key === 'Enter') event.preventDefault();
        });
        dialog.addEventListener('close', () => {
            resolve(answer);
            dialog.remove();
        });
        document.body.append(dialog);
        dialog.showModal();
        // Neither answer is the default: focus starts on the dialog itself.
        dialog.tabIndex = -1;
        dialog.focus();

        if (options.arguments === undefined && options.loadArguments) {
            // What will be sent is shown before anyone can allow it.
            once.disabled = always.disabled = true;
            Promise.resolve()
                .then(options.loadArguments)
                .then((found) => showArguments((found && found.arguments) || {}, found && found.digest))
                .catch(() => showArguments(undefined, '', true))
                .then(() => { once.disabled = always.disabled = false; });
        }
    });

    let region = null;
    const notify = (message, options = {}) => {
        if (!region) {
            region = document.createElement('div');
            region.className = 'mz-notices';
            region.setAttribute('role', 'status');
            region.setAttribute('aria-live', 'polite');
            document.body.append(region);
        }
        const notice = document.createElement('div');
        notice.className = 'mz-notice mz-notice--' + (options.tone || 'error');
        const text = document.createElement('span');
        text.textContent = message;
        const close = document.createElement('button');
        close.type = 'button';
        close.className = 'mz-notice-close';
        close.setAttribute('aria-label', 'Dismiss');
        close.textContent = '×';
        close.addEventListener('click', () => notice.remove());
        notice.append(text, close);
        region.append(notice);
        setTimeout(() => notice.remove(), options.timeout || 8000);
    };

    window.MemorizzDialogs = {confirm: confirmDialog, prompt: promptDialog, approval: approvalDialog, notify};
})();
