// The harness trace view pairs each tool call with its result, whichever
// shape the harness reports them in. Run with node; no browser needed.
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../../src/memorizz/ui/static/js/harness-trajectory.js'), 'utf8');
const sandbox = {window: {}};
vm.runInNewContext(source, sandbox);
const T = sandbox.window.MemorizzTrajectory;

let sequence = 0;
const at = () => new Date(Date.UTC(2026, 10, 28, 12, 0, sequence)).toISOString();
const event = (type, data) => ({sequence: ++sequence, type, data, timestamp: at()});
const build = (events) => T.buildSteps(events).steps;
const tools = (steps) => steps.filter(step => step.kind === 'tool');
const COMPLETE = () => event('complete', {status: 'succeeded'});

// 1. Claude Code, Codex and MemAgent: `id` on the call, `tool_use_id` and `content` on the result.
{
    const steps = build([
        event('tool_call', {id: 'toolu_1', name: 'Read', input: {file_path: 'pricing.py'}}),
        event('tool_result', {tool_use_id: 'toolu_1', content: '# prices', is_error: false}),
        COMPLETE(),
    ]);
    const [step] = tools(steps);
    assert.strictEqual(step.running, false);
    assert.strictEqual(step.error, false);
    assert.match(step.detail, /^Input\n[\s\S]*pricing\.py[\s\S]*\n\nResult\n# prices$/);
    assert.ok(step.end != null && !step.unanswered);
}

// 2. Claude Code's message form: results as blocks inside a message.
{
    const [step] = tools(build([
        event('tool_call', {id: 'toolu_2', name: 'Grep', input: {pattern: 'x'}}),
        event('tool_result', {message: {content: [{type: 'tool_result', tool_use_id: 'toolu_2', content: 'no matches', is_error: true}]}}),
    ]));
    assert.strictEqual(step.running, false);
    assert.strictEqual(step.error, true);
    assert.strictEqual(step.summary, 'no matches');
}

// 3. pi and Droid: `call_id` on both, and the output in `text`.
{
    const steps = build([
        event('tool_call', {call_id: 'toolu_3', name: 'read', input: {path: 'pricing.py', offset: 1, limit: 400}}),
        event('tool_result', {call_id: 'toolu_3', name: 'read', is_error: false, text: '# Fern & Ember prices'}),
        event('tool_call', {call_id: 'toolu_4', name: 'grep', input: {pattern: 'vat'}}),
        event('tool_result', {call_id: 'toolu_4', name: 'grep', is_error: true, text: 'grep: bad pattern'}),
        COMPLETE(),
    ]);
    const [read, grep] = tools(steps);
    assert.strictEqual(read.running, false, 'a finished pi tool step must not spin');
    assert.strictEqual(read.error, false);
    assert.match(read.detail, /^Input\n[\s\S]*\n\nResult\n# Fern & Ember prices$/);
    assert.strictEqual(read.toolId, 'toolu_3');
    assert.strictEqual(grep.running, false);
    assert.strictEqual(grep.error, true, 'a failed pi tool result is an error step');
    assert.strictEqual(grep.summary, 'grep: bad pattern');
}

// 4. Hermes: real records carry no id on either side, only the tool's name.
{
    const [first, second, third] = tools(build([
        event('tool_call', {name: 'read_file', input: {path: 'a.txt'}, call_id: null}),
        event('tool_result', {name: 'read_file', is_error: false, duration_ms: 28, text: '1|hello'}),
        event('tool_call', {name: 'read_file', input: {path: 'b.txt'}, call_id: null}),
        event('tool_call', {name: 'search', input: {q: 'x'}, call_id: null}),
        event('tool_result', {name: 'search', is_error: true, text: 'offline'}),
        event('tool_result', {name: 'read_file', is_error: false, text: '1|world'}),
    ]));
    assert.match(first.detail, /Result\n1\|hello$/);
    assert.match(second.detail, /b\.txt[\s\S]*Result\n1\|world$/, 'each result goes to its own call, in order');
    assert.strictEqual(third.error, true);
    assert.ok(![first, second, third].some(step => step.running));
}

// 5. A shell command pi reported as a tool call gets its output and its failure.
{
    const steps = build([
        event('command', {call_id: 'toolu_5', name: 'bash', input: {command: 'ls'}, command: 'ls'}),
        event('tool_result', {call_id: 'toolu_5', name: 'bash', is_error: false, text: 'pricing.py'}),
        event('command', {call_id: 'toolu_6', name: 'bash', input: {command: 'false'}, command: 'false'}),
        event('tool_result', {call_id: 'toolu_6', name: 'bash', is_error: true, text: 'exit 1'}),
        event('file_change', {call_id: 'toolu_7', name: 'edit', input: {path: 'a.py'}, path: 'a.py'}),
        event('tool_result', {call_id: 'toolu_7', name: 'edit', is_error: true, text: 'old text not found'}),
    ]);
    const [ls, bad] = steps.filter(step => step.kind === 'command');
    assert.strictEqual(ls.detail, '$ ls\n\npricing.py');
    assert.ok(!ls.error && !ls.running);
    assert.strictEqual(bad.error, true);
    const [edit] = steps.filter(step => step.kind === 'file');
    assert.strictEqual(edit.error, true);
    assert.match(edit.detail, /Result\nold text not found$/);
}

// 6. Codex reports a command twice by `id`; its second report still updates the first.
{
    const commands = build([
        event('command', {id: 'item_1', command: '/bin/zsh -lc ls', status: 'in_progress'}),
        event('command', {id: 'item_1', command: '/bin/zsh -lc ls', status: 'completed', exit_code: 0, aggregated_output: 'a\nb'}),
    ]).filter(step => step.kind === 'command');
    assert.strictEqual(commands.length, 1);
    assert.strictEqual(commands[0].running, false);
    assert.match(commands[0].detail, /a\nb$/);
}

// 7. A call whose result never came spins while the run is live, and stops once it has ended.
{
    const call = () => event('tool_call', {id: 'toolu_8', name: 'Read', input: {}});
    assert.strictEqual(tools(build([call()]))[0].running, true);
    const [step] = tools(build([call(), COMPLETE()]));
    assert.strictEqual(step.running, false);
    assert.strictEqual(step.unanswered, true);
    // A result that arrives after the end (a sub-agent finishing late) still lands.
    const [late] = tools(build([call(), COMPLETE(), event('tool_result', {tool_use_id: 'toolu_8', content: 'done'})]));
    assert.ok(!late.unanswered && /Result\ndone$/.test(late.detail));
}

// 8. A result with no output says so instead of printing "undefined".
{
    const [step] = tools(build([
        event('tool_call', {call_id: 'toolu_9', name: 'write', input: {}}),
        event('tool_result', {call_id: 'toolu_9', name: 'write', is_error: false, text: ''}),
    ]));
    assert.match(step.detail, /Result\n\(no output\)$/);
}

// 9. The drawn list marks no finished step as running, and marks the failure.
{
    const container = {dataset: {active: 'false'}, innerHTML: '', querySelectorAll: () => []};
    T.render(container, {loaded: true, events: [
        event('tool_call', {call_id: 'toolu_10', name: 'read', input: {path: 'x'}}),
        event('tool_result', {call_id: 'toolu_10', name: 'read', is_error: true, text: 'missing'}),
        COMPLETE(),
    ]});
    assert.ok(!container.innerHTML.includes('is-running'));
    assert.ok(container.innerHTML.includes('is-error'));
    assert.ok(container.innerHTML.includes('Result\nmissing'));
}

console.log('harness trajectory: 9 checks passed');
