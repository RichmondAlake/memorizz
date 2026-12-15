// The Fine-tuning page's views for a memory manager: a small language model
// that reads a turn (or a list of memories) and writes memory operations.
// finetune.js builds the page and calls in here for what differs: writing a
// dataset from scenarios, showing an example, the training settings, the
// score per scenario, trying a turn, the calls agents logged and the gate a
// new version passes before it replaces the one in use.
(() => {
  window.MemorizzFinetuneManager = (ctx) => {
    const { h, api, fill, say, busy, autosize, pct, plural, readOnly, S, clampText } = ctx;
    const TYPES = ["semantic", "episodic", "procedural"];
    const TASKS = { turn: "After a turn", consolidate: "Consolidation pass" };
    const OP_TONE = { RETAIN: "success", REFINE: "info", FORGET: "danger", ASK_USER: "warning", MERGE: "info", RESOLVE: "info", SUMMARISE: "info", NOOP: "muted" };
    const OP_WORDS = { RETAIN: "keep", REFINE: "change", FORGET: "forget", ASK_USER: "ask", MERGE: "merge", RESOLVE: "resolve", SUMMARISE: "summarise", NOOP: "nothing to do" };
    const contract = () => (S.overview && S.overview.manager_contract) || { turn_ops: [], consolidate_ops: [], needs: {}, defaults: {}, lfm3_targets: [], generation: {} };
    const scenarioTitle = (name) => ((S.overview.manager_scenarios || []).find((s) => s.name === name) || { title: name === "production" ? "From your agents' calls" : name }).title;

    // -- showing operations and examples ---------------------------------------
    // One operation on a line: what it does, to which memory, with what text.
    function opLine(op, extra = {}) {
      if (!op || typeof op !== "object") return h("div", { class: "fm-op" }, h("span", { class: "fm-badge fm-badge--danger" }, "not an operation"), h("code", {}, JSON.stringify(op)));
      const name = String(op.op || "?");
      const target = op.ids ? op.ids.join(" + ") : op.id || "";
      const bits = [];
      if (op.type) bits.push(op.type);
      if (op.when) bits.push(`when: “${op.when}”`);
      if (extra.date) bits.push(`dated ${extra.date}`);
      else if (op.when && extra.date === null) bits.push("no date could be read");
      if (op.reason) bits.push(op.reason);
      return h(
        "div",
        { class: `fm-op${extra.status === "skip" ? " fm-op--skip" : ""}` },
        h("span", { class: `fm-badge fm-badge--${OP_TONE[name] || "danger"}`, title: OP_WORDS[name] || "Not an operation the manager may write" }, name),
        target ? h("code", { class: "fm-target" }, target) : null,
        h("span", { class: "fm-op-text" }, op.content || op.question || (name === "NOOP" ? "Nothing worth keeping or changing." : "")),
        bits.length ? h("small", { class: "ft-muted" }, bits.join(" · ")) : null,
        extra.status === "skip" ? h("small", { class: "fm-why" }, `Skipped: ${extra.reason || "a check stopped it"}`) : null,
        extra.status === "applied" ? h("small", { class: "fm-done" }, extra.reason ? `applied · ${extra.reason}` : "applied") : null,
      );
    }
    const opsView = (ops) => h("div", { class: "fm-ops" }, (ops || []).map((op) => opLine(op)));

    function memoryList(memories, lines = 3) {
      if (!memories || !memories.length) return h("small", { class: "ft-muted" }, "No memories shown.");
      const rows = memories.map((m) => h("li", {}, h("code", { class: "fm-target" }, m.id), h("span", { class: `fm-type fm-type--${m.type}` }, m.type), h("span", {}, m.content), m.event_date ? h("small", { class: "ft-muted" }, ` on ${m.event_date}`) : null, m.recorded ? h("small", { class: "ft-muted" }, ` · saved ${m.recorded}`) : null));
      if (rows.length <= lines) return h("ul", { class: "fm-memories" }, rows);
      const list = h("ul", { class: "fm-memories" }, rows.slice(0, lines));
      const more = h("button", { type: "button", class: "ft-more", onclick: () => { fill(list, rows); more.remove(); } }, `Show all ${rows.length} memories`);
      return h("div", {}, list, more);
    }

    function exampleCell(e) {
      const input = e.input || {};
      const turn = (input.task || "turn") === "turn";
      return h(
        "div",
        { class: "fm-example" },
        h("div", { class: "fm-example-head" }, h("span", { class: "ft-k" }, TASKS[input.task || "turn"]), h("small", { class: "ft-muted" }, `today is ${input.today || "?"}`)),
        turn ? h("div", { class: "fm-said" }, h("span", { class: "ft-k" }, "User"), clampText(input.user, 3)) : null,
        turn && input.assistant ? h("div", { class: "fm-said fm-said--assistant" }, h("span", { class: "ft-k" }, "Assistant"), clampText(input.assistant, 1)) : null,
        h("div", {}, h("span", { class: "ft-k" }, turn ? "Memories shown" : "Memories to tidy"), memoryList(input.memories)),
        h("div", {}, h("span", { class: "ft-k" }, "Right operations"), opsView((e.label || {}).operations)),
      );
    }

    // -- data tab ----------------------------------------------------------------
    function scenarioBars() {
      const labels = S.dataset.labels || {};
      const names = Object.keys(labels);
      if (!names.length) return null;
      const max = Math.max(1, ...Object.values(labels).map((v) => (v.accepted || 0) + (v.pending || 0)));
      return h(
        "div",
        {},
        h("h3", {}, "Examples per scenario"),
        h("div", { class: "ft-bars fm-bars" }, names.map((key) => {
          const v = labels[key];
          const accepted = v.accepted || 0;
          const pending = v.pending || 0;
          return h("div", { class: "ft-bar", title: `${scenarioTitle(key)}: ${accepted} accepted, ${pending} to review, ${v.rejected || 0} rejected` }, h("span", {}, scenarioTitle(key)), h("span", { class: "ft-bar-track" }, h("span", { class: "ft-bar-fill", style: `width:${(accepted / max) * 100}%` }), h("span", { class: "ft-bar-fill ft-bar-fill--pending", style: `width:${(pending / max) * 100}%` })), h("span", { class: "ft-bar-num" }, `${accepted}${pending ? "+" + pending : ""}`));
        })),
        h("p", { class: "ft-muted" }, "A scenario is one kind of turn or one kind of clutter in the store. The model learns each from its examples, so thin ones are the ones to write more of."),
      );
    }

    function generatePanel(done) {
      const d = S.dataset;
      const scenarios = S.overview.manager_scenarios || [];
      const teacher = `${S.overview.teacher.provider}/${S.overview.teacher.model}`;
      const status = h("div", { class: "ft-progress", hidden: true });
      const wanted = new Set(S.preselect || []);
      S.preselect = null;
      const chip = (s) => {
        const box = h("input", { type: "checkbox", name: "scenarios", value: s.name });
        box.checked = wanted.has(s.name);
        return h("label", { class: "ft-chip", title: s.name }, box, h("span", {}, s.title));
      };
      const group = (task) => h("div", { class: "fm-chip-group" }, h("small", { class: "ft-muted" }, TASKS[task]), scenarios.filter((s) => s.task === task).map(chip));
      const rewrite = h("input", { type: "checkbox", name: "rewrite" });
      const teacherRow = h("div", { class: "ft-row", hidden: true }, h("label", { class: "ft-wide" }, "Teacher (provider/model)", h("input", { name: "teacher", value: teacher })), h("label", { class: "ft-check" }, h("input", { type: "checkbox", name: "verify", checked: true }), h("span", {}, "Have it answer the rewritten examples too, and drop the ones it answers differently")));
      rewrite.onchange = () => { teacherRow.hidden = !rewrite.checked; };
      const form = h(
        "form",
        {
          id: "ft-generate",
          onsubmit: async (event) => {
            event.preventDefault();
            const f = event.target.elements;
            const picked = [...event.target.querySelectorAll("input[name=scenarios]:checked")].map((b) => b.value);
            const body = { count: Number(f.count.value), scenarios: picked.length ? picked : null, rewrite: rewrite.checked, verify: f.verify.checked, teacher: rewrite.checked ? f.teacher.value.trim() || null : null };
            const button = event.target.querySelector("button[type=submit]");
            button.disabled = true;
            status.hidden = false;
            const bar = h("div", { class: "ft-progress-fill", style: "width:2%" });
            const label = h("span", {}, "Starting…");
            fill(status, label, h("div", { class: "ft-progress-track" }, bar));
            try {
              const { job_id } = await api(`/api/finetune/datasets/${d.dataset_id}/generate`, { method: "POST", body });
              const poll = async () => {
                const job = await api(`/api/finetune/jobs/${job_id}`);
                bar.style.width = `${Math.max(2, (job.done / job.total) * 100)}%`;
                label.textContent = job.message;
                if (job.status === "running") {
                  S.timers.job = setTimeout(poll, 1200);
                  return;
                }
                button.disabled = readOnly;
                if (job.status === "failed") return say(label, job.error, true);
                const r = job.report || {};
                const parts = [`Added ${r.added} of ${r.written} written`];
                if (r.splits) parts.push(`${r.splits.train} train, ${r.splits.validation} validation, ${r.splits.test} test`);
                if (r.rewrite) parts.push(`${r.rewrite.rewritten} messages rewritten by ${r.teacher}${r.rewrite.rejected ? ` (${r.rewrite.rejected} rewrites lost the user's words and were not used)` : ""}`);
                if (r.label_check) parts.push(`teacher agreed with ${r.label_check.agreed} of ${r.label_check.checked} labels it checked, ${r.label_check.dropped} dropped`);
                if (r.duplicates) parts.push(`${r.duplicates} already in the dataset`);
                if (r.usage && r.usage.cost_usd !== null && r.usage.cost_usd !== undefined) parts.push(`cost $${r.usage.cost_usd.toFixed(4)}`);
                bar.style.width = "100%";
                label.textContent = parts.join(" · ") + ".";
                await done();
              };
              poll();
            } catch (error) {
              button.disabled = readOnly;
              say(label, error.message, true);
            }
          },
        },
        h("div", { class: "ft-row" }, h("label", {}, "How many", h("input", { type: "number", name: "count", min: 1, max: 5000, value: 400 })), h("p", { class: "form-note fm-count-note" }, "1,600 to 1,800 is what the LFM3 manager was trained on; 400 is enough to see it learn.")),
        h("fieldset", { class: "ft-chips fm-chips" }, h("legend", {}, "Only these scenarios ", h("span", { class: "ft-muted" }, "(none ticked: all, in their usual shares)")), group("turn"), group("consolidate")),
        h("label", { class: "ft-check" }, rewrite, h("span", {}, "Have a teacher model reword the messages so they read like a person typed them")),
        teacherRow,
        h("div", { class: "ft-actions" }, h("button", { class: "btn btn-primary", type: "submit", disabled: readOnly }, "Write examples")),
        status,
      );
      return h(
        "section",
        { class: "ft-panel" },
        h("h2", {}, "Write examples"),
        h("p", { class: "ft-muted" }, "Code writes each example from a scenario, so its answer is right by construction and no model is needed. Test examples use names, places and events the training ones never see. A teacher can then reword the messages; a rewording is kept only if the words the answer depends on are still in it."),
        form,
      );
    }

    // "semantic: Lives in Leeds" per line -> memories with short ids.
    const parseMemories = (text, consolidate) =>
      text.split("\n").map((s) => s.trim()).filter(Boolean).map((line, i) => {
        const match = line.match(/^(semantic|episodic|procedural)\s*[:|-]\s*(.+)$/i);
        const memory = { id: `m${i + 1}`, type: match ? match[1].toLowerCase() : "semantic", content: match ? match[2].trim() : line };
        if (consolidate) Object.assign(memory, { recorded: new Date().toISOString().slice(0, 10), event_date: null });
        return memory;
      });

    function turnFields({ withTask = true } = {}) {
      const task = h("select", { name: "task" }, Object.entries(TASKS).map(([v, l]) => h("option", { value: v }, l)));
      const today = h("input", { type: "date", name: "today", value: new Date().toISOString().slice(0, 10) });
      const user = autosize(h("textarea", { name: "user", rows: 2, class: "ft-full", placeholder: "What the user wrote, e.g. I did my first half marathon last Saturday" }));
      const assistant = h("input", { name: "assistant", class: "ft-full", placeholder: "The assistant's reply (optional)" });
      const memories = autosize(h("textarea", { name: "memories", rows: 2, class: "ft-full", placeholder: "Memories it is shown, one per line (they become m1, m2, …)\nsemantic: Lives in Bristol\nepisodic: Ran a 10k" }));
      const turnOnly = h("div", { class: "fm-turn-only" }, user, assistant);
      task.onchange = () => { turnOnly.hidden = task.value !== "turn"; };
      return {
        nodes: [h("div", { class: "ft-row" }, withTask ? h("label", {}, "When", task) : null, h("label", {}, "Today's date", today)), turnOnly, memories],
        read: () => ({ task: task.value, today: today.value, user: user.value.trim(), assistant: assistant.value.trim(), memories: parseMemories(memories.value, task.value === "consolidate") }),
        clear: () => { user.value = ""; assistant.value = ""; },
      };
    }

    function addExampleForm(done) {
      const d = S.dataset;
      const note = h("span", { class: "ft-muted", role: "status" });
      const fields = turnFields();
      const ops = autosize(h("textarea", { name: "operations", rows: 3, class: "ft-full fm-json", spellcheck: "false", value: '[{"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}]' }));
      const needs = contract().needs || {};
      return h(
        "form",
        {
          onsubmit: async (event) => {
            event.preventDefault();
            try {
              let operations;
              try {
                operations = JSON.parse(ops.value);
              } catch (error) {
                throw new Error("The operations are not valid JSON");
              }
              if (!Array.isArray(operations)) operations = operations.operations || [operations];
              await api(`/api/finetune/datasets/${d.dataset_id}/examples`, { method: "POST", body: { input: fields.read(), label: { operations } } });
              fields.clear();
              say(note, "Added.");
              await done();
            } catch (error) {
              say(note, error.message, true);
            }
          },
        },
        h("h3", {}, "Add one by hand"),
        ...fields.nodes,
        h("label", { class: "form-group" }, "Right operations (JSON)", ops),
        h("details", { class: "ft-advanced" }, h("summary", {}, "What each operation needs"), h("ul", { class: "fm-needs" }, Object.entries(needs).map(([name, list]) => h("li", {}, h("code", {}, name), list.length ? ` needs ${list.join(", ")}` : " needs nothing", name === "RETAIN" ? "; an event also carries when: the user's own time words, or null" : "")))),
        h("div", { class: "ft-actions" }, h("button", { class: "btn", type: "submit", disabled: readOnly }, "Add"), note),
      );
    }

    // -- the learning loop: what managers did in use --------------------------------
    function callsPanel(done) {
      const d = S.dataset;
      const panel = h("section", { class: "ft-panel", id: "fm-calls" });
      const state = { only: "", limit: 20 };
      const note = h("span", { class: "ft-muted", role: "status" });
      const load = async () => {
        let data;
        try {
          data = await api(`/api/finetune/manager/calls?${new URLSearchParams({ only: state.only, limit: state.limit })}`);
        } catch (error) {
          fill(panel, h("h2", {}, "From your agents"), h("p", { class: "ft-down" }, error.message));
          return;
        }
        const t = data.totals;
        const waiting = t.labelled - t.in_a_dataset;
        const pick = h("select", { "aria-label": "Which calls", onchange: () => { state.only = pick.value; state.limit = 20; load(); } }, [["", "All calls"], ["unlabelled", "Not labelled yet"], ["labelled", "Labelled"], ["skipped", "A check stopped an operation"], ["fallback", "The background model took over"]].map(([v, l]) => h("option", { value: v }, l)));
        pick.value = state.only;
        const label = async (call, body, button) => busy(button, async () => {
          try {
            await api(`/api/finetune/manager/calls/${call.call_id}/label`, { method: "POST", body });
            await load();
          } catch (error) {
            say(note, error.message, true);
          }
        });
        const row = (call) => {
          const editor = h("div", { class: "fm-correct", hidden: true });
          const correction = call.correction;
          const current = (call.operations || []).filter((o) => o.status !== "skip").map((o) => o.op);
          const open = () => {
            const text = autosize(h("textarea", { class: "ft-full fm-json", rows: 3, spellcheck: "false", value: JSON.stringify(correction ? correction.operations : current.length ? current : [{ op: "NOOP" }], null, 1) }));
            const why = h("input", { class: "ft-full", placeholder: "Why (optional), e.g. signing up is not running", value: (correction && correction.note) || "" });
            editor.hidden = false;
            fill(editor, h("label", { class: "form-group" }, "What it should have written (JSON)", text), why, h("div", { class: "ft-actions" }, h("button", { class: "btn btn-sm btn-primary", type: "button", onclick: (ev) => { let operations; try { operations = JSON.parse(text.value); } catch (error) { return say(note, "The operations are not valid JSON", true); } label(call, { operations, note: why.value }, ev.currentTarget); } }, "Save correction"), h("button", { class: "btn btn-sm", type: "button", onclick: () => { editor.hidden = true; } }, "Cancel")));
            text.focus();
          };
          return h(
            "li",
            { class: "fm-call" },
            h("div", { class: "fm-call-head" }, h("span", { class: "ft-k" }, TASKS[call.task] || call.task), h("small", { class: "ft-muted" }, `${String(call.created_at || "").slice(0, 16).replace("T", " ")} · ${call.model || "manager"}${call.seconds ? ` · ${Number(call.seconds).toFixed(1)}s` : ""}`), call.fallback ? h("span", { class: "pill pill--warning" }, "background model took over") : null, correction ? h("span", { class: "pill pill--success" }, call.in_a_dataset ? "labelled · in a dataset" : "labelled") : null),
            call.task === "turn" ? h("div", { class: "fm-said" }, h("span", { class: "ft-k" }, "User"), clampText(call.user, 2)) : null,
            h("details", { class: "ft-advanced" }, h("summary", {}, `${plural((call.memories || []).length, "memory").replace("memorys", "memories")} shown`), memoryList(call.memories, 50)),
            h("div", {}, h("span", { class: "ft-k" }, "What it wrote"), call.valid === false ? h("p", { class: "ft-down fm-raw" }, `Not usable: ${call.error || "the reply was not JSON"}`, call.raw ? h("code", {}, String(call.raw).slice(0, 300)) : null) : h("div", { class: "fm-ops" }, (call.operations || []).map((o) => opLine(o.op, o)))),
            correction ? h("div", {}, h("span", { class: "ft-k" }, correction.note === "confirmed as it stood" ? "Confirmed as right" : "Corrected to"), correction.note === "confirmed as it stood" ? null : opsView(correction.operations), correction.note && correction.note !== "confirmed as it stood" ? h("small", { class: "ft-muted" }, correction.note) : null) : null,
            readOnly ? null : h("div", { class: "ft-actions" }, call.valid === false || correction ? null : h("button", { class: "btn btn-sm", type: "button", title: "Its operations become this call's label", onclick: (ev) => label(call, {}, ev.currentTarget) }, "It was right"), h("button", { class: "btn btn-sm", type: "button", onclick: open }, correction ? "Change the correction" : "Correct it")),
            editor,
          );
        };
        fill(panel,
          h("div", { class: "ft-panel-head" }, h("h2", {}, "From your agents"), h("span", { class: "ft-muted" }, `${plural(t.calls, "call")} logged · ${t.labelled} labelled · ${t.skipped} with a skipped operation · ${t.fallback} fell back`)),
          h("p", { class: "ft-muted" }, "Every call an agent's memory manager makes is kept with what it was shown and what it wrote. Say which were right and correct the ones that were not: each labelled call becomes an example, a quarter of them held back as the recent turns a new version must do at least as well on."),
          h("div", { class: "ft-actions ft-toolbar" }, pick,
            h("button", { class: "btn btn-sm btn-primary", type: "button", disabled: readOnly || waiting <= 0, title: waiting > 0 ? null : "Label some calls first", onclick: (ev) => busy(ev.currentTarget, async () => {
              try {
                const r = await api(`/api/finetune/datasets/${d.dataset_id}/import-calls`, { method: "POST" });
                say(note, `Added ${r.added} (${r.held_back} held back as recent turns)${r.skipped ? `; ${r.skipped} could not be used` : ""}.`);
                await done();
                await load();
              } catch (error) {
                say(note, error.message, true);
              }
            }) }, waiting > 0 ? `Add ${plural(waiting, "labelled call")} to this dataset` : "Add labelled calls to this dataset"),
            note),
          data.rows.length ? h("ul", { class: "fm-calls" }, data.rows.map(row)) : h("p", { class: "ft-muted" }, t.calls ? "No calls match." : "No calls yet. Give an agent a memory manager and talk to it; its calls appear here."),
          data.total > data.rows.length ? h("button", { class: "btn btn-sm", type: "button", onclick: () => { state.limit += 20; load(); } }, `Show 20 more (${data.total - data.rows.length} left)`) : null,
        );
      };
      fill(panel, h("h2", {}, "From your agents"), h("p", { class: "ft-muted" }, "Loading…"));
      load();
      return panel;
    }

    // -- the contract (advanced) ------------------------------------------------------
    function contractPanel() {
      const c = contract();
      const g = c.generation || {};
      return h(
        "section",
        { class: "ft-panel" },
        h("h2", {}, "What a memory manager reads and may write"),
        h("p", { class: "ft-muted" }, `These prompts are part of the model: it is trained on them and they are saved beside its weights (memorizz_manager.json, schema ${c.schema}), so a model always runs with the prompts it learned. They are not edited per dataset.`),
        h("h3", {}, "After a turn"),
        h("p", { class: "ft-muted" }, `It reads today's date with its weekday, the memories under short ids and what the user wrote, and replies with JSON only. It may write: ${c.turn_ops.join(", ")}.`),
        h("p", { class: "ft-muted" }, `It is not shown the assistant's reply: every turn, in training and in use, carries “${c.neutral_reply || "Good to know."}” on that line. A real reply repeats what the assistant remembers, which the model would store again, and in generated examples the reply gives the answer away (“Sorry about that, fixed.” after a correction), so a model shown it learns to read the reply and not the message. Your examples keep their replies; they are only left out of the prompt.`),
        h("pre", { class: "ft-code fm-prompt" }, c.turn_system || ""),
        h("h3", {}, "In a consolidation pass"),
        h("p", { class: "ft-muted" }, `It reads the memories with the day each was saved. It may write: ${c.consolidate_ops.join(", ")}.`),
        h("pre", { class: "ft-code fm-prompt" }, c.consolidate_system || ""),
        h("h3", {}, "Rules code enforces, whatever the model writes"),
        h("ul", { class: "ft-notes" },
          h("li", {}, "An operation that names a memory id it was not shown is skipped."),
          h("li", {}, "One change per memory per pass: the first wins."),
          h("li", {}, "Merge, resolve and summarise need two or more different memories."),
          h("li", {}, "The model never writes a date. It copies the user's time words (“last Saturday”) and code works out the day; words it cannot read leave the event undated, with the words kept."),
          h("li", {}, "Time words that are not in the user's message are dropped: the event is stored without a date."),
          h("li", {}, "A new fact, or the new value of a changed one, must share a word with what the user wrote, and a new fact must not already be in memory."),
          h("li", {}, "A reply that is not valid JSON falls back to the background model for that turn.")),
        h("p", { class: "ft-muted" }, `Generation: reasoning off, temperature ${g.temperature ?? 0}, up to ${g.max_new_tokens ?? 320} new tokens, repetition penalty ${g.repetition_penalty ?? 1.1}.`),
      );
    }

    // -- train tab ----------------------------------------------------------------------
    function trainFields() {
      const p = contract().defaults || {};
      const targets = contract().lfm3_targets || [];
      const num = (label, name, value, attrs = {}) => h("label", {}, label, h("input", { type: "number", name, value, ...attrs }));
      return [
        h("div", { class: "ft-row" },
          h("label", {}, "Trainer", h("select", { name: "backend" }, h("option", { value: "local" }, "This machine (PEFT)"))),
          num("Epochs", "epochs", p.epochs ?? 2, { min: 1, max: 10, step: 1 }),
          num("Batch size", "batch_size", p.batch_size ?? 4, { min: 1, max: 64 }),
          num("Batches per update", "grad_accumulation", p.grad_accumulation ?? 4, { min: 1, max: 64, title: "Gradients are added up over this many batches before the weights change: 4 × 4 trains like a batch of 16 in a quarter of the memory" }),
          num("Learning rate", "learning_rate", p.learning_rate ?? 0.0002, { step: "any", min: "0" }),
          num("Max tokens", "max_length", p.max_length ?? 2048, { min: 256, max: 8192, step: 64 })),
        h("div", { class: "ft-row" },
          num("LoRA rank", "lora_r", p.lora_r ?? 16, { min: 4, max: 128 }),
          num("LoRA alpha", "lora_alpha", p.lora_alpha ?? 32, { min: 4, max: 256 }),
          num("LoRA dropout", "lora_dropout", p.lora_dropout ?? 0.05, { min: 0, max: 0.5, step: 0.01 }),
          h("label", { class: "ft-wide" }, "LoRA layers", h("input", { name: "target_modules", value: "auto", title: `auto: ${targets.join(", ")} on LFM3, every linear layer on another base. Or name them, comma separated.` }))),
        h("div", { class: "ft-row" },
          num("Held-out examples scored", "eval_limit", 0, { min: 0, max: 5000, title: "0 scores every test example before and after. Each takes about a second, twice." }),
          num("Validation examples per epoch", "validation_limit", p.validation_limit ?? 40, { min: 0, max: 1000 }),
          h("label", { class: "ft-check", title: "Recomputes each layer's activations on the way back instead of keeping them: about half the memory for a slower step. On for a laptop, off for an NVIDIA GPU." }, h("input", { type: "checkbox", name: "gradient_checkpointing", checked: p.gradient_checkpointing !== false }), h("span", {}, "Gradient checkpointing (half the memory)"))),
        h("p", { class: "ft-muted" }, `On LFM3, auto puts LoRA on ${targets.join(", ")}. These defaults fit this machine: ${p.batch_size ?? 4} examples a batch, ${p.grad_accumulation ?? 4} batches per update (${(p.batch_size ?? 4) * (p.grad_accumulation ?? 4)} examples per update, as in the notebook). Continuing a version halves the learning rate, as a correction round should.`),
      ];
    }
    // Continuing a version is a correction round: half the learning rate,
    // unless the person has typed their own.
    function onParent(form, continuing) {
      const field = form && form.elements.learning_rate;
      if (!field) return;
      const fresh = Number((contract().defaults || {}).learning_rate ?? 0.0002);
      const now = Number(field.value);
      if (continuing && now === fresh) field.value = String(fresh / 2);
      if (!continuing && now === fresh / 2) field.value = String(fresh);
    }
    const trainParams = (f) => {
      const params = { epochs: Number(f.epochs.value), batch_size: Number(f.batch_size.value), grad_accumulation: Number(f.grad_accumulation.value), learning_rate: Number(f.learning_rate.value), max_length: Number(f.max_length.value), lora_r: Number(f.lora_r.value), lora_alpha: Number(f.lora_alpha.value), lora_dropout: Number(f.lora_dropout.value), eval_limit: Number(f.eval_limit.value), validation_limit: Number(f.validation_limit.value), gradient_checkpointing: f.gradient_checkpointing.checked };
      const targets = f.target_modules.value.trim();
      if (targets && targets !== "auto") params.target_modules = targets;
      return params;
    };

    // -- results ----------------------------------------------------------------------------
    // Where it is right and wrong: operations matched, per task and per scenario.
    function scenarioReport(run) {
      const before = run.metrics_before || {};
      const after = run.metrics_after || {};
      const names = [...new Set([...Object.keys(before.by_scenario || {}), ...Object.keys(after.by_scenario || {})])];
      if (!names.length) return null;
      const cell = (v) => (v === null || v === undefined ? "–" : pct(v));
      const change = (a, b) => {
        if (typeof a !== "number" || typeof b !== "number") return h("td", {}, "–");
        const delta = b - a;
        return h("td", { class: Math.abs(delta) < 1e-9 ? "" : delta > 0 ? "ft-up" : "ft-down" }, `${delta > 0 ? "+" : ""}${(delta * 100).toFixed(1)} pts`);
      };
      const taskRows = ["turn", "consolidate"].filter((t) => after[t] || before[t]).map((t) => h("tr", {}, h("td", {}, h("span", {}, TASKS[t]), h("small", {}, `${(after[t] || before[t]).n} examples`)), h("td", {}, cell((before[t] || {}).ops_exact)), h("td", {}, cell((after[t] || {}).ops_exact)), change((before[t] || {}).ops_exact, (after[t] || {}).ops_exact)));
      const rows = names.map((name) => ({ name, n: ((after.by_scenario || {})[name] || (before.by_scenario || {})[name]).n, a: ((before.by_scenario || {})[name] || {}).ops_exact, b: ((after.by_scenario || {})[name] || {}).ops_exact })).sort((x, y) => (x.b ?? 2) - (y.b ?? 2));
      const weak = rows.filter((r) => typeof r.b === "number" && r.b < 0.8 && r.name !== "production").map((r) => r.name);
      // Two bars per scenario: before training (light) and after.
      const bar = (v, cls) => h("span", { class: "fm-pair-track" }, h("span", { class: `fm-pair-fill ${cls}`, style: `width:${Math.max(0, Math.min(1, v ?? 0)) * 100}%` }));
      const chart = h("div", { class: "fm-pairs", role: "img", "aria-label": "Right operations per scenario, before and after training" },
        h("div", { class: "fm-pair-legend" }, h("span", {}, h("i", { class: "fm-pair-key fm-pair-fill--before" }), run.parent_label ? `started from ${run.parent_label}` : "untrained base"), h("span", {}, h("i", { class: "fm-pair-key fm-pair-fill--after" }), run.label)),
        rows.map((r) => h("div", { class: "fm-pair", title: `${scenarioTitle(r.name)}: ${cell(r.a)} → ${cell(r.b)} on ${plural(r.n, "example")}` }, h("span", { class: "fm-pair-name" }, scenarioTitle(r.name)), h("span", { class: "fm-pair-bars" }, bar(r.a, "fm-pair-fill--before"), bar(r.b, "fm-pair-fill--after")), h("span", { class: "fm-pair-num" }, cell(r.b)))));
      return h(
        "div",
        { class: "fm-scenarios" },
        h("h3", {}, "Right operations, by what was asked"),
        h("p", { class: "ft-muted" }, `The share of examples where ${run.label} wrote exactly the right operations, on the right memories. Lowest first: those are the scenarios to write more examples for.`),
        chart,
        h("div", { class: "ft-table-wrap" }, h("table", { class: "ft-metrics" }, h("thead", {}, h("tr", {}, h("th", {}, "Asked"), h("th", {}, run.parent_label ? `Started from ${run.parent_label}` : "Untrained base"), h("th", {}, run.label), h("th", {}, "Change"))), h("tbody", {}, taskRows, rows.map((r) => h("tr", {}, h("td", {}, h("span", {}, scenarioTitle(r.name)), h("small", {}, `${r.name} · ${plural(r.n, "example")}`)), h("td", {}, cell(r.a)), h("td", {}, cell(r.b)), change(r.a, r.b)))))),
        weak.length && !readOnly && !S.dataset.test_set ? h("div", { class: "ft-actions" }, h("button", { class: "btn btn-sm", type: "button", onclick: () => { S.preselect = weak; ctx.setTab("data"); } }, `Write more for what it gets wrong (${weak.slice(0, 3).map(scenarioTitle).join(", ")}${weak.length > 3 ? "…" : ""})`)) : null,
      );
    }

    function gatePanel(run, done) {
      const box = h("div", { class: "fm-gate" }, h("p", { class: "ft-muted" }, "Checking whether it may replace the manager in use…"));
      api(`/api/finetune/runs/${run.run_id}/gate`).then((g) => {
        const tone = g.status === "passed" ? "good" : g.status === "failed" ? "bad" : "unsure";
        const head = g.status === "passed" ? (g.in_use ? "✓ It may replace the manager in use" : "✓ Nothing to be worse than") : g.status === "failed" ? "It has not earned the swap" : "Not compared with the manager in use yet";
        fill(box,
          h("div", { class: `ft-verdict ${tone}` }, head, h("small", {}, g.reason)),
          g.checks && g.checks.length
            ? h("div", { class: "ft-table-wrap" }, h("table", { class: "ft-metrics" }, h("thead", {}, h("tr", {}, h("th", {}, "Held-out set"), h("th", {}, "In use"), h("th", {}, run.label), h("th", {}, "Needs"), h("th", {}, ""))), h("tbody", {}, g.checks.map((c) => h("tr", {}, h("td", {}, h("span", {}, c.dataset_name), h("small", {}, `${c.kind} · ${c.count} examples`)), h("td", {}, pct(c.in_use)), h("td", {}, pct(c.new)), h("td", {}, `${pct(c.needs)} or more`), h("td", { class: c.passed ? "ft-up" : "ft-down" }, c.passed ? "passes" : "fails"))))))
            : null,
          h("p", { class: "ft-muted" }, "The rule: on every held-out set both were scored on, a new manager must be no more than 2 points worse on a fixed set, and at least as good on recent turns from your agents. Score both on the same sets under Across versions below."),
          !g.passed && !readOnly && g.in_use
            ? h("div", { class: "ft-actions" }, h("button", { class: "btn btn-sm", type: "button", onclick: async (ev) => {
                const button = ev.currentTarget;
                if (!(await window.MemorizzDialogs.confirm(`Swap in ${run.label} although it has not cleared the gate?`, { detail: g.reason, confirmLabel: "Swap in anyway" }))) return;
                ctx.runJob("/api/finetune/models/memory_manager/swap", { run_id: run.run_id, force: true }, button, box.querySelector(".fm-gate-note"), "Swapping in…", done);
              } }, "Swap in anyway"), h("span", { class: "ft-muted fm-gate-note", role: "status" }))
            : null);
      }).catch((error) => fill(box, h("p", { class: "ft-down" }, error.message)));
      return box;
    }

    function tryIt(run) {
      const out = h("div", { class: "fm-try-out" });
      const fields = turnFields();
      const ask = async (button) => busy(button, async () => {
        say(out, "Asking the model (the first call loads it, about ten seconds)…");
        try {
          const reply = await api("/api/finetune/manager/try", { method: "POST", body: { run_id: run ? run.run_id : null, ...fields.read() } });
          const applied = (reply.operations || []).filter((o) => o.status === "apply").length;
          fill(out,
            reply.error ? h("p", { class: "ft-down" }, `Not usable: ${reply.error}. In an agent, the background model would take this turn.`) : h("p", {}, h("strong", {}, applied ? `${plural(applied, "operation")} would be applied` : "Nothing would be written"), h("span", { class: "ft-muted" }, ` · ${Number(reply.seconds || 0).toFixed(1)}s · ${reply.model}`)),
            h("div", { class: "fm-ops" }, (reply.operations || []).map((o) => opLine(o.op, { ...o, status: o.status === "skip" ? "skip" : null }))),
            h("details", { class: "ft-advanced" }, h("summary", {}, "Its raw reply"), h("pre", { class: "ft-code" }, reply.raw || "")),
          );
        } catch (error) {
          say(out, error.message, true);
        }
      });
      return h("div", {}, h("p", { class: "ft-muted" }, "Nothing is written to memory here: you see what the model writes, what the checks would skip and each event's date as code works it out."), ...fields.nodes, h("div", { class: "ft-actions" }, h("button", { class: "btn", type: "button", onclick: (ev) => ask(ev.currentTarget) }, "Ask the manager")), out);
    }

    function useText(run) {
      return [
        "Swap it in (above), then set an agent's memory manager to “the fine-tuned manager in use” on its page. Or name this version on one agent.",
        `Python: MemAgent(..., memory_manager="finetuned:${run.run_id}") · the one in use: memory_manager="finetuned" · CLI: memorizz finetune swap memory_manager ${run.run_id}`,
      ];
    }

    return { exampleCell, opsView, opLine, scenarioBars, generatePanel, addExampleForm, callsPanel, contractPanel, trainFields, trainParams, onParent, scenarioReport, gatePanel, tryIt, useText, scenarioTitle };
  };
})();
