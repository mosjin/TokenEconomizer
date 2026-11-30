"""Kimi Code: wire sessions, native hooks, usage, history, and text-only side calls."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

from tokeneconomizer import trace
from tokeneconomizer.plugin import accounting, denylist, fold, hosts, sidecall
from tokeneconomizer.plugin.hook import run
from tokeneconomizer.plugin.store import Store


def _session(home, sid="session_test", agent="main"):
    session = home / "sessions" / "wd_repo_123456789012" / sid
    wire_dir = session / "agents" / agent
    wire_dir.mkdir(parents=True, exist_ok=True)
    (session / "state.json").write_text(json.dumps({
        "id": sid, "cwd": "D:/work/repo", "createdAt": 1767225600000}), encoding="utf-8")
    rows = [
        {"type": "metadata", "protocol_version": "1.5"},
        {"type": "profile.bind", "modelAlias": "kimi-code/k3.1-pro",
         "activeToolNames": ["Read", "Bash", "TodoList", "mcp__*"],
         "disallowedTools": ["TodoList"]},
        {"type": "context.append_message", "message": {
            "role": "user", "content": [{"type": "text", "text": "run the tests"}],
            "origin": {"kind": "user"}}},
        {"type": "context.append_message", "message": {
            "role": "user", "content": [{"type": "text", "text": "injected"}],
            "origin": {"kind": "injection"}}},
        {"type": "context.append_loop_event", "event": {
            "type": "tool.call", "toolCallId": "call-1", "name": "Bash",
            "args": {"command": "pytest -q"}}},
        {"type": "context.append_loop_event", "event": {
            "type": "tool.result", "toolCallId": "call-1",
            "result": {"output": "3 passed", "isError": False}}},
        {"type": "usage.record", "model": "kimi-code/k3.1-pro", "usageScope": "turn",
         "usage": {"inputOther": 100, "output": 20, "inputCacheRead": 30,
                   "inputCacheCreation": 4}},
        {"type": "usage.record", "model": "kimi-code/k3.1-pro", "usageScope": "session",
         "usage": {"inputOther": 1000, "output": 200, "inputCacheRead": 300,
                   "inputCacheCreation": 40}},
        {"type": "context.append_message", "message": {
            "role": "assistant", "content": [{"type": "text", "text": "done"}]}},
    ]
    path = wire_dir / "wire.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_wire_becomes_shared_trace_and_catalog(tmp_path):
    path = _session(tmp_path)
    target = tmp_path / "trace.jsonl"
    assert trace.kimi_prompt_count(str(path)) == 1
    assert trace.kimi_session_to_claude(str(path), str(target)) == 5
    calls = trace.load_trajectory(str(target))
    assert [(name, args, result, ok) for name, args, result, ok in calls] == [
        ("Bash", {"command": "pytest -q"}, "3 passed", True)]
    assert trace.call_cwds(str(target)) == ["D:/work/repo"]
    assert trace.kimi_tool_catalog(str(target)) == {"Read", "Bash"}


def test_usage_sums_turn_records_only_and_includes_subagents(tmp_path):
    main = _session(tmp_path)
    sub = _session(tmp_path, agent="agent-0")
    usage = trace.kimi_session_usage(str(main))
    assert usage == {"input_tokens": 200, "cache_read_input_tokens": 60,
                     "cache_creation_input_tokens": 8, "output_tokens": 40,
                     "requests": 2, "model": "kimi-code/k3.1-pro"}
    assert trace.kimi_tool_usage(str(main)) == {"Bash": 2}
    assert trace.kimi_tool_usage(str(sub), include_subagents=False) == {"Bash": 1}
    effective, priced_by = accounting.effective(usage)
    assert effective > 0 and priced_by == "fallback"


def test_history_and_host_lookup(tmp_path, monkeypatch):
    path = _session(tmp_path)
    env = {"KIMI_CODE_HOME": str(tmp_path)}
    monkeypatch.setenv("KIMI_CODE_HOME", str(tmp_path))
    rows = trace.kimi_history(env)
    assert len(rows) == 1 and rows[0]["session_id"] == "session_test"
    assert trace.kimi_transcript("session_test", env) == str(path)
    assert trace.kimi_transcript("../bad", env) == ""
    assert trace.kimi_log_head(str(path)) == {
        "cwd": "D:/work/repo", "started": 1767225600.0, "entrypoint": "kimi"}
    assert len(list(trace.kimi_prompt_turns(str(path)))) == 1
    assert hosts.detect({"client_type": "kimi_code_cli"}, env).name == "kimi"
    assert hosts.Kimi().transcript({"session_id": "session_test"}) == str(path)
    assert not denylist.supports("kimi")


def test_kimi_context_uses_message_and_merges():
    host = hosts.Kimi()
    assert host.context("UserPromptSubmit", "facts") == {
        "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "message": "facts"}}
    merged = hosts.merge_outputs(host.context("UserPromptSubmit", "one"),
                                 host.context("UserPromptSubmit", "two"))
    assert merged["hookSpecificOutput"]["message"] == "one\n\ntwo"


def test_first_prompt_receives_cached_microskills(tmp_path):
    _session(tmp_path)
    repo = tmp_path / "repo"
    (repo / ".git" / "info").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    env = {"TOKENECONOMIZER_HOME": str(tmp_path / "te"),
           "KIMI_CODE_HOME": str(tmp_path), "TE_MICROSKILLS": "on",
           "TE_LOOPGUARD": "off", "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    payload = {"hook_event_name": "SessionStart", "session_id": "session_test",
               "cwd": str(repo), "source": "startup"}
    run(payload, env, host_hint="kimi")
    from tokeneconomizer.plugin.paths import repo_identity, repo_state_dir
    store = Store(repo_state_dir(repo_identity(str(repo), env), "kimi", env))
    store.write("injection.json", {"rendered": "learned fact", "rendered_ids": []})
    out = run(dict(payload, hook_event_name="UserPromptSubmit", prompt="work"), env,
              host_hint="kimi")
    assert out["hookSpecificOutput"]["message"] == "learned fact"
    assert store.read("sessions/session_test.json")["prompt_injected"] is True


def test_kimi_headless_stop_detection(monkeypatch):
    host = hosts.Kimi()
    monkeypatch.setattr(hosts, "_ancestor_args", lambda: [
        "node.exe D:/node_modules/@moonshot-ai/kimi-code/dist/main.mjs -p test"])
    assert host.headless({}) is True
    assert host.watch_at_start({}, {}) is True
    monkeypatch.setattr(hosts, "_ancestor_args", lambda: [])
    assert host.headless({}) is False
    assert host.watch_at_start({}, {}) is True


def test_headless_watch_folds_after_lock_release(tmp_path, monkeypatch):
    _session(tmp_path)
    lock = tmp_path / "locks" / "sessions" / "session_test.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("held", encoding="utf-8")
    ctx = SimpleNamespace(env={"KIMI_CODE_HOME": str(tmp_path)},
                          store=Store(str(tmp_path / "state")))
    monkeypatch.setattr(fold.time, "sleep", lambda _: lock.unlink(missing_ok=True))
    monkeypatch.setattr(fold, "fold_session", lambda ctx, sid: {"session_id": sid})
    assert fold.watch_session(ctx, "session_test") == {"session_id": "session_test"}
    assert ctx.store.read("sessions/session_test.json")["ended"] > 0


def test_kimi_plugin_declares_native_hooks():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "plugin/.kimi-plugin/plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "tokeneconomizer"
    hooks = manifest["hooks"]
    assert {hook["event"] for hook in hooks} == {
        "SessionStart", "UserPromptSubmit", "PostToolUse", "PostToolUseFailure", "Stop", "SessionEnd"}
    assert all("./scripts/te_bootstrap.py" in hook["command"]
               and "--host kimi" in hook["command"] for hook in hooks)


def test_kimi_sidecall_has_no_tools_and_prices_own_session(tmp_path, monkeypatch):
    wire = _session(tmp_path)
    seen = {}

    def fake_run(cmd, **kwargs):
        agent = cmd[cmd.index("--agent-file") + 1]
        seen["agent"] = Path(agent).read_text(encoding="utf-8")
        seen["cmd"] = cmd
        stdout = "\n".join([
            json.dumps({"role": "assistant", "content": "SIDE_OK"}),
            json.dumps({"type": "session.resume_hint", "session_id": "session_test"})])
        return SimpleNamespace(stdout=stdout, stderr="", returncode=0)

    monkeypatch.setattr(sidecall, "program", lambda cli: [cli])
    monkeypatch.setattr(sidecall.subprocess, "run", fake_run)
    monkeypatch.setattr(trace, "kimi_transcript", lambda sid: str(wire))
    text, effective = sidecall.kimi_call("test", model="kimi-code/kimi-for-coding")
    assert text == "SIDE_OK" and effective > 0
    assert "tools: []" in seen["agent"]
    assert seen["cmd"][-4:] == ["-p", "test", "--output-format", "stream-json"]


def test_kimi_runner_uses_default_model_not_claude_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(sidecall, "kimi_call", lambda prompt, model="": seen.update(model=model)
                        or ("ok", 1))
    config = SimpleNamespace(paid_model="haiku")
    assert sidecall.runner_for("kimi", config)("prompt") == ("ok", 1)
    assert seen["model"] == ""
