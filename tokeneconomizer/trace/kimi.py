"""Kimi Code wire.jsonl sessions, normalized to the shared Claude-shaped trace."""
import glob
import json
import os

from .claude import claude_safe_session_id
from .jsonl import records


def kimi_home(env=None):
    env = os.environ if env is None else env
    return env.get("KIMI_CODE_HOME") or os.path.join(os.path.expanduser("~"), ".kimi-code")


def kimi_transcript(session_id, env=None):
    sid = claude_safe_session_id(session_id)
    if not sid:
        return ""
    pattern = os.path.join(kimi_home(env), "sessions", "*", sid, "agents", "main", "wire.jsonl")
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else ""


def _session_dir(path):
    return os.path.dirname(os.path.dirname(os.path.dirname(path)))


def _state(path):
    try:
        with open(os.path.join(_session_dir(path), "state.json"), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def kimi_session_cwd(path):
    cwd = _state(path).get("cwd")
    if cwd:
        return cwd
    for ev in records(path):
        if ev.get("type") == "profile.bind":
            disclosure = ev.get("environmentDisclosure")
            if isinstance(disclosure, dict) and disclosure.get("cwd"):
                return disclosure["cwd"]
    return ""


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text") or "") for block in content
                         if isinstance(block, dict) and block.get("type") == "text")
    return ""


def _is_prompt(ev):
    if ev.get("type") != "context.append_message":
        return False
    message = ev.get("message")
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    origin = message.get("origin")
    return isinstance(origin, dict) and origin.get("kind") == "user" and bool(
        _text(message.get("content")).strip())


def _result_text(result):
    if not isinstance(result, dict):
        return str(result or "")
    for key in ("output", "error", "content"):
        value = result.get(key)
        if isinstance(value, str):
            return value
        if value is not None:
            return json.dumps(value, ensure_ascii=False)
    return ""


def _event_line(ev, cwd, model):
    kind = ev.get("type")
    if kind == "context.append_message":
        message = ev.get("message")
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        if role == "user":
            if not _is_prompt(ev):
                return None
        elif role != "assistant":
            return None
        text = _text(message.get("content"))
        if not text:
            return None
        record = {"type": role, "cwd": cwd, "message": {"role": role, "content": [
            {"type": "text", "text": text}]}}
        if role == "assistant" and model:
            record["message"]["model"] = model
        return record
    if kind != "context.append_loop_event":
        return None
    event = ev.get("event")
    if not isinstance(event, dict):
        return None
    if event.get("type") == "tool.call":
        tool_id = str(event.get("toolCallId") or event.get("uuid") or "")
        record = {"type": "assistant", "cwd": cwd, "message": {
            "role": "assistant", "content": [{"type": "tool_use", "id": tool_id,
                                               "name": str(event.get("name") or "unknown"),
                                               "input": event.get("args") or {}}]}}
        if model:
            record["message"]["model"] = model
        return record
    if event.get("type") == "tool.result":
        result = event.get("result")
        return {"type": "user", "cwd": cwd, "message": {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": str(event.get("toolCallId") or ""),
            "content": _result_text(result),
            "is_error": bool(isinstance(result, dict) and result.get("isError"))}]}}
    return None


def _lines(path):
    cwd = kimi_session_cwd(path)
    model = ""
    for ev in records(path):
        if ev.get("type") == "profile.bind":
            model = ev.get("modelAlias") or model
            yield json.dumps(ev, ensure_ascii=False)
        line = _event_line(ev, cwd, model)
        if line is not None:
            yield json.dumps(line, ensure_ascii=False)


def kimi_session_to_claude(path, out_path):
    if not path or not os.path.exists(path):
        return None
    n = 0
    try:
        with open(out_path, "w", encoding="utf-8") as out:
            for line in _lines(path):
                out.write(line + "\n")
                n += 1
    except OSError:
        return None
    return n


def kimi_prompt_count(path):
    return sum(1 for ev in records(path) if _is_prompt(ev))


def kimi_prompt_turns(path):
    current = None
    for ev in records(path):
        if _is_prompt(ev):
            if current is not None:
                yield current
            current = []
        if current is None:
            continue
        cwd = kimi_session_cwd(path)
        model = ev.get("modelAlias") if ev.get("type") == "profile.bind" else ""
        line = _event_line(ev, cwd, model)
        if line is not None:
            current.append(json.dumps(line, ensure_ascii=False))
    if current is not None:
        yield current


def kimi_tool_catalog(path):
    """Tools in the latest profile bind, minus its disabled entries."""
    active, disabled = set(), set()
    for ev in records(path):
        if ev.get("type") != "profile.bind":
            continue
        active = {str(name) for name in ev.get("activeToolNames") or []}
        disabled = {str(name) for name in ev.get("disallowedTools") or []}
    return {name for name in active - disabled if name != "mcp__*"}


def _wire_files(path, include_subagents):
    folder = os.path.dirname(os.path.dirname(path))
    files = [path]
    if include_subagents:
        files += sorted(glob.glob(os.path.join(folder, "*", "wire.jsonl")))
    return list(dict.fromkeys(files))


def kimi_session_usage(path, include_subagents=True):
    totals = {"input_tokens": 0, "cache_read_input_tokens": 0,
              "cache_creation_input_tokens": 0, "output_tokens": 0, "requests": 0}
    models = {}
    fields = {"inputOther": "input_tokens", "inputCacheRead": "cache_read_input_tokens",
              "inputCacheCreation": "cache_creation_input_tokens", "output": "output_tokens"}
    for wire in _wire_files(path, include_subagents):
        for ev in records(wire):
            if ev.get("type") != "usage.record" or ev.get("usageScope") != "turn":
                continue
            usage = ev.get("usage")
            if not isinstance(usage, dict):
                continue
            totals["requests"] += 1
            for source, target in fields.items():
                value = usage.get(source)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals[target] += int(value)
            model = ev.get("model")
            if model:
                models[model] = models.get(model, 0) + 1
    totals["model"] = max(models, key=models.get) if models else None
    return totals


def kimi_tool_usage(path, include_subagents=True):
    from .calls import tool_usage
    counts = {}
    for wire in _wire_files(path, include_subagents):
        calls = {}
        for ev in records(wire):
            if ev.get("type") != "context.append_loop_event":
                continue
            event = ev.get("event")
            if isinstance(event, dict) and event.get("type") == "tool.call":
                name = str(event.get("name") or "unknown")
                calls[name] = calls.get(name, 0) + 1
        for name, n in calls.items():
            counts[name] = counts.get(name, 0) + n
    return counts


def kimi_log_head(path):
    state = _state(path)
    created = state.get("createdAt")
    return {"cwd": state.get("cwd") or kimi_session_cwd(path),
            "started": created / 1000 if isinstance(created, (int, float)) else None,
            "entrypoint": "kimi"}


def kimi_history(env=None):
    root = os.path.join(kimi_home(env), "sessions")
    pattern = os.path.join(root, "*", "session_*", "agents", "main", "wire.jsonl")
    out = []
    for path in glob.glob(pattern):
        session_dir = _session_dir(path)
        sid = os.path.basename(session_dir)
        if not claude_safe_session_id(sid):
            continue
        try:
            stat = os.stat(path)
        except OSError:
            continue
        out.append({"session_id": sid, "folder": os.path.basename(os.path.dirname(session_dir)),
                    "path": path, "mtime": stat.st_mtime, "size": stat.st_size})
    return out
