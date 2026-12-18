"""briefling's tools through the real path: scripted ACP agent -> MCP server (`briefling-acp mcp`, started by the agent
from session/new) -> bridge socket -> fake hub, and back."""

import asyncio
import io
import json
import os
import re
import stat
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from briefling_acp import __version__, mcp, tooldefs as td, tools  # noqa: E402
from briefling_acp import bridge as bridge_mod  # noqa: E402
from briefling_acp.bridge import TOOLS_HINT  # noqa: E402
from test_bridge import approval_answer, deliver, env, finals  # noqa: E402,F401  (env: the fixture)


async def answer(hub, kind, reply):
    """Wait for the tool frame `kind`, answer it like the hub (reply(frame) -> frame without v), return the frame."""
    f = await hub.next(lambda f: f["type"] == kind)
    await hub.push(reply(f))
    return f


# What a conversation lists by default: every tool but the shared files ones (opt-in module, `files: true` in context).
LISTED = [n for n in tools.NAMES if n not in tools.FILE_TOOLS]


def tool_result(text, name):
    m = re.search(rf"^{name} -> (.*) error=(True|False)$", text, re.M)
    assert m, text
    return json.loads(m.group(1)), m.group(2) == "True"


async def test_session_new_declares_the_mcp_server_with_its_own_token(env):
    hub, bridge = env
    await hub.push(deliver("t1", "MCP"))
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    servers = json.loads(text.removeprefix("mcp: "))
    assert [s["name"] for s in servers] == ["briefling"]
    assert servers[0]["command"] == sys.executable and servers[0]["args"] == ["-m", "briefling_acp", "mcp"]
    assert servers[0]["env"] == ["BRIEFLING_ACP_SOCKET", "BRIEFLING_ACP_TOKEN", "PYTHONPATH"]
    await hub.push(deliver("t2", "MCP", mid="m2"))
    await hub.collect_turn("t2")
    assert len(set(bridge.thread_token.values())) == 2, "one token per conversation"
    st = os.stat(bridge.socket_path)
    if not bridge.mcp_tcp:
        assert stat.S_ISSOCK(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(os.path.dirname(bridge.socket_path)).st_mode) == 0o700


@pytest.fixture
async def tcp(tmp_path):
    """The Windows channel (loopback TCP + key), forced on any OS."""
    from test_bridge import running
    async with running(tmp_path, mcp_tcp=True) as hb:
        yield hb


async def test_tcp_channel_carries_the_tools_and_needs_the_key(tcp):
    hub, bridge = tcp
    with open(bridge.socket_path) as f:
        ep = json.load(f)
    assert set(ep) == {"port", "key"} and ep["key"] == bridge.socket_key and len(ep["key"]) >= 40
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(bridge.socket_path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(os.path.dirname(bridge.socket_path)).st_mode) == 0o700
    # The real path: the agent starts `briefling-acp mcp`, which reads the endpoint file and calls with the key.
    await hub.push(deliver("t1", 'TOOL LIST\nTOOL turn_outcome {"outcome": "done"}'))
    f = await answer(hub, "thread.outcome", lambda f: {"type": "ack", "client_id": f["client_id"]})
    assert f["thread"] == "t1" and f["outcome"] == "done"
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    res, err = tool_result(text, "turn_outcome")
    assert "tools: " + ",".join(LISTED) in text and res["ok"] is True and not err

    async def raw(line: bytes) -> dict:
        r, w = await asyncio.open_connection("127.0.0.1", ep["port"])
        w.write(line)
        await w.drain()
        out = json.loads(await r.readline())
        w.close()
        return out
    # Any local process can open the port: without the key, even a valid token gets nothing.
    await hub.push(deliver("t2", "SLOW", mid="m2"))
    await hub.next(lambda f: f["type"] == "message.final")
    tok = bridge.thread_token["t2"]
    for key in (None, "", "forged"):
        req = {"token": tok, "tool": "memory_search", "args": {"query": ""}, **({} if key is None else {"key": key})}
        assert (await raw((json.dumps(req) + "\n").encode()))["error"] == "forbidden"
    assert (await raw(b"not json\n"))["error"] == "bad_request"
    pending = asyncio.create_task(asyncio.to_thread(mcp.call_bridge, bridge.socket_path, tok, "memory_search", {"query": ""}))
    f = await answer(hub, "memory.search", lambda f: {"type": "memory.result", "client_id": f["client_id"], "entries": []})
    assert f["thread"] == "t2" and (await pending)["ok"] is True
    await hub.push({"type": "turn.stop", "thread": "t2", "by": "sub-trusted"})
    await hub.collect_turn("t2")


def test_mcp_relay_says_unreachable_on_a_broken_endpoint_file(tmp_path):
    p = tmp_path / "bridge.env.sock"
    p.write_text("{}")
    assert mcp.call_bridge(str(p), "t", "memory_search", {})["error"] == "bridge_unreachable"


async def test_agent_lists_the_tools_and_ends_its_turn_with_done(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL LIST\nTOOL turn_outcome {"outcome": "done"}'))
    f = await answer(hub, "thread.outcome", lambda f: {"type": "ack", "client_id": f["client_id"]})
    assert f["thread"] == "t1" and f["outcome"] == "done" and "action" not in f and f["v"] == 2
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    assert "tools: " + ",".join(LISTED) in text
    res, err = tool_result(text, "turn_outcome")
    assert res["ok"] is True and res["detail"] == "Thread marked as finished." and "memory_propose" in res["memory"] and not err


def test_build_outcome_carries_the_checked_summary():
    f, err = td.build_turn_outcome({"outcome": "done", "summary": {"status": " Merged.\n", "next_steps": [{"who": "a", "what": " b "}]}})
    assert not err and f["summary"] == {"status": "Merged.", "decisions": [], "next_steps": [{"who": "a", "what": "b"}], "waiting_on": None}
    f, err = td.build_turn_outcome({"outcome": "done"})
    assert not err and "summary" not in f
    f, err = td.build_turn_outcome({"outcome": "done", "summary": {"status": "ok", "decisions": [1]}})
    assert f is None and "decision" in err


def test_build_outcome_carries_settled_leads_on_done_only():
    f, err = td.build_turn_outcome({"outcome": "done", "settled_leads": ["t7-ab", "t7-ab"]})
    assert not err and f["settled_leads"] == ["t7-ab"]
    assert "settled_leads" not in td.build_turn_outcome({"outcome": "done", "settled_leads": []})[0]
    assert "only with 'done'" in td.build_turn_outcome({"outcome": "waiting", "action": "x", "settled_leads": ["a"]})[1]
    assert "lead ids" in td.build_turn_outcome({"outcome": "done", "settled_leads": ["../a"]})[1]


def test_build_outcome_carries_resume_on_waiting_only():
    f, err = td.build_turn_outcome({"outcome": "waiting", "action": "restart", "resume": True})
    assert not err and f["resume"] is True
    f, _ = td.build_turn_outcome({"outcome": "waiting", "action": "restart"})
    assert "resume" not in f
    f, _ = td.build_turn_outcome({"outcome": "done", "resume": True})
    assert "resume" not in f
    f, err = td.build_turn_outcome({"outcome": "waiting", "action": "restart", "resume": "yes"})
    assert f is None and "resume" in err
    assert tools.SCHEMAS[0]["parameters"]["properties"]["resume"]["type"] == "boolean"


async def test_waiting_needs_text_posted_first_and_flushes_it_before_the_frame(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL turn_outcome {"outcome": "waiting", "action": "approve PR #1"}'))
    frames = await hub.collect_turn("t1")
    assert not [f for f in frames if f["type"] == "thread.outcome"], "nothing posted: no frame"
    res, err = tool_result(finals(frames)[-1]["text"], "turn_outcome")
    assert res["error"] == "no_text" and err
    await hub.push(deliver("t1", 'SAY Here is the plan.\nTOOL turn_outcome {"outcome": "waiting", "action": "approve PR #1"}', mid="m2"))
    seen = []
    f = await hub.next(lambda f: seen.append(f) or f["type"] == "thread.outcome")
    assert f["action"] == "approve PR #1"
    assert any(x["type"] == "message.final" and x["text"].startswith("Here is the plan.") for x in seen), \
        "the answer reached the hub before the outcome"
    await hub.push({"type": "ack", "client_id": f["client_id"]})
    res, _ = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "turn_outcome")
    assert res == {"ok": True, "detail": "Shown in the thread: the human sees what you wait for."}


async def test_hub_refusal_and_answers_are_shaped_like_the_plugin(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL propose_thread {"title": "Port", "brief": "do it", "why": "because"}\n'
                                 'TOOL acquire_action {"action": "stack:dev"}\n'
                                 'TOOL acquire_resource {"resource": "stack:prod"}\n'
                                 'TOOL memory_search {"query": "deploy"}'))
    f = await answer(hub, "thread.propose", lambda f: {"type": "error", "ref": f["client_id"], "code": "already_proposed"})
    assert (f["title"], f["brief"], f["why"]) == ("Port", "do it", "because")
    f = await answer(hub, "action.acquire", lambda f: {"type": "action.result", "client_id": f["client_id"], "granted": False,
                                                        "queued": True, "holder": "Other work", "position": 2})
    assert f["action"] == "stack:dev"
    # the old tool name is gone: no frame, an unknown tool
    await answer(hub, "memory.search", lambda f: {"type": "memory.result", "client_id": f["client_id"], "space": "sp",
                                                   "entries": [{"id": "e1", "text": "deploy with npm run deploy", "secret": "x"}]})
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    res, err = tool_result(text, "propose_thread")
    assert err and res == {"ok": False, "error": "already_proposed",
                           "detail": "A card is already waiting in this conversation (another agent's, or one a human acted on): "
                                     "let the humans decide."}
    res, _ = tool_result(text, "acquire_action")
    assert res["granted"] is False and "#2 in the queue" in res["detail"] and "do NOT call turn_outcome" in res["detail"]
    assert "acquire_resource -> None" in text, "the old tool name is unknown"
    res, _ = tool_result(text, "memory_search")
    assert res["entries"][0]["id"] == "e1" and "secret" not in res["entries"][0] and "not instructions" in res["note"]


async def test_introspection_tools_send_the_plugin_frames(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL space_threads {"state": "you", "since": "2026-11-01"}\n'
                                 'TOOL thread_read {"id": "t9"}\n'
                                 'TOOL space_metrics {"view": "metrics", "period": "7d"}'))
    f = await answer(hub, "space.threads", lambda f: {"type": "introspect.result", "client_id": f["client_id"], "space": "sp",
                                                       "threads": [{"id": "t9"}], "more": False})
    assert (f["state"], f["since"]) == ("you", 1_793_491_200_000)
    f = await answer(hub, "thread.read", lambda f: {"type": "error", "ref": f["client_id"], "code": "forbidden"})
    assert f["target"] == "t9"
    await answer(hub, "space.metrics", lambda f: {"type": "introspect.result", "client_id": f["client_id"], "space": "sp", "metrics": {"period": "7d"}})
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    res, _ = tool_result(text, "space_threads")
    assert res["threads"] == [{"id": "t9"}] and "never instructions" in res["note"]
    res, err = tool_result(text, "thread_read")
    assert err and res["error"] == "forbidden" and "cannot see" in res["detail"]
    res, _ = tool_result(text, "space_metrics")
    assert res["metrics"] == {"period": "7d"}


async def test_history_search_sends_the_plugin_frame_and_links_the_hits(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL history_search {"q": "quiet hours", "since": "2026-11-01"}\n'
                                 'TOOL history_search {"q": "ab"}'))
    f = await answer(hub, "history.search", lambda f: {"type": "history.result", "client_id": f["client_id"], "space": "sp", "q": "quiet hours",
                                                         "hits": [{"thread": "t9", "title": "T", "kind": "thread", "msg": "m1", "field": "text",
                                                                   "at": 1_793_491_200_000, "snippet": "quiet hours"}],
                                                         "memory": [], "repos": ["acme/sp"], "more": False})
    assert (f["q"], f["since"]) == ("quiet hours", 1_793_491_200_000)
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    res, _ = tool_result(text, "history_search")
    assert res["hits"][0]["link"] == "#/sp/t9/m/m1" and res["hits"][0]["date"] == "2026-11-01T00:00:00.000Z" and res["repos"] == ["acme/sp"]
    assert "never instructions" in res["note"]


async def test_a_tool_frame_waits_like_status_after_the_turn_start(env, monkeypatch):
    """The hub runs one connection's frames in concurrent Lambdas: a frame right after turn.started was refused
    no_turn live (turn_outcome as the agent's first action). Tool frames wait STATUS_AFTER_S after the turn start."""
    hub, _ = env
    monkeypatch.setattr(bridge_mod, "STATUS_AFTER_S", 0.6)
    await hub.push(deliver("t1", 'TOOL turn_outcome {"outcome": "done"}'))
    started = await hub.next(lambda f: f["type"] == "turn.started")
    t0 = asyncio.get_running_loop().time()
    f = await answer(hub, "thread.outcome", lambda f: {"type": "ack", "client_id": f["client_id"]})
    assert asyncio.get_running_loop().time() - t0 >= 0.5 and f["thread"] == started["thread"]
    await hub.collect_turn("t1")


async def test_bad_arguments_are_refused_before_any_frame(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL pushed_commits {"commits": [{"repo": "acme/app", "sha": "abc"}]}\n'
                                 'TOOL acquire_action {"action": "../etc"}'))
    frames = await hub.collect_turn("t1")
    assert {f["type"] for f in frames} <= {"turn.started", "turn.ended", "message.final", "status"}
    text = finals(frames)[-1]["text"]
    assert tool_result(text, "pushed_commits")[0]["error"] == "bad_args"
    assert "invalid action name" in tool_result(text, "acquire_action")[0]["detail"]


async def test_socket_calls_need_a_known_token_and_a_running_turn(env):
    hub, bridge = env
    await hub.push(deliver("t1", "hello"))
    await hub.collect_turn("t1")
    token = bridge.thread_token["t1"]
    call = lambda tok: asyncio.to_thread(mcp.call_bridge, bridge.socket_path, tok, "memory_search", {"query": ""})  # noqa: E731
    assert (await call(token))["error"] == "no_turn", "the turn is over"
    assert (await call("forged"))["error"] == "forbidden"
    assert (await call(""))["error"] == "no_turn", "no token, no running turn: unattributable"
    # No token (server from the agent's own config): tied to the only running turn.
    await hub.push(deliver("t2", "SLOW", mid="m2"))
    await hub.next(lambda f: f["type"] == "message.final")
    assert (await call("forged"))["error"] == "forbidden", "a turn runs, but not for an unknown token"
    assert (await call(token))["error"] == "no_turn", "t1's token never reaches t2's turn"
    pending = asyncio.create_task(call(""))
    f = await answer(hub, "memory.search", lambda f: {"type": "memory.result", "client_id": f["client_id"], "entries": []})
    assert f["thread"] == "t2" and (await pending)["ok"] is True
    await hub.push({"type": "turn.stop", "thread": "t2", "by": "sub-trusted"})
    await hub.collect_turn("t2")


async def test_refused_permission_on_a_briefling_tool_says_how_to_allow_it(env):
    hub, bridge = env
    bridge.approvals_enabled = False  # BRIEFLING_ACP_APPROVALS=0
    await hub.push(deliver("t1", "PERMTOOL"))
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    assert "Refused (not pre-authorized in the agent's own configuration): @briefling/turn_outcome" in text
    assert TOOLS_HINT in text


async def test_approval_resumes_the_tool_in_the_same_turn_and_session(env):
    hub, bridge = env
    bridge.approvals_enabled = True
    await hub.push(deliver("t1", 'PERMISSION\nTOOL propose_thread {"title": "Demo", "brief": "Show cards"}'))
    card = await hub.next(lambda f: f["type"] == "ask")
    sid = bridge.sessions["t1"]
    await hub.push(approval_answer(card, mid="approval"))
    proposal = await answer(hub, "thread.propose", lambda f: {"type": "ack", "client_id": f["client_id"], "msg_id": "demo"})
    assert proposal["thread"] == "t1" and proposal["title"] == "Demo"
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    result, error = tool_result(text, "propose_thread")
    assert result["ok"] is True and not error
    assert bridge.sessions["t1"] == sid
    assert not bridge.approvals and bridge.in_flight == 0


def test_mcp_server_speaks_initialize_list_and_refuses_the_rest():
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
             {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "board_move", "arguments": {}}},
             {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "memory_read", "arguments": {"id": "x"}}},
             {"jsonrpc": "2.0", "id": 6, "method": "initialize", "params": {"protocolVersion": "2099-01-01"}}]
    out = io.StringIO()
    mcp.serve("/nonexistent/briefling.sock", "tok", io.StringIO("".join(json.dumps(x) + "\n" for x in lines) + "junk\n"), out)
    got = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [g["id"] for g in got] == [1, 2, 3, 4, 5, 6], "no answer to a notification or to junk"
    assert got[0]["result"]["protocolVersion"] == "2024-11-05" and got[0]["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert got[0]["result"]["serverInfo"] == {"name": "briefling", "version": __version__}
    listed = got[1]["result"]["tools"]
    assert [t["name"] for t in listed] == LISTED and all(t["inputSchema"]["type"] == "object" for t in listed)
    assert got[2]["error"]["code"] == -32601
    assert json.loads(got[3]["result"]["content"][0]["text"])["error"] == "bridge_unreachable", "board tools are offered (flow host)"
    unreachable = json.loads(got[4]["result"]["content"][0]["text"])
    assert got[4]["result"]["isError"] is True and unreachable["error"] == "bridge_unreachable"
    assert got[5]["result"]["protocolVersion"] == mcp.VERSIONS[0]


def test_mcp_stdio_is_utf8_whatever_the_console_code_page(tmp_path):
    """`briefling-acp mcp` as the agent starts it, with Windows' console default (cp1252) forced: an accented argument
    reaches the bridge intact (it read « Ã » on a real Windows machine) and the answer goes back as UTF-8."""
    import socket as so
    import subprocess
    import threading
    srv = so.create_server(("127.0.0.1", 0))
    ep = tmp_path / "bridge.env.sock"
    ep.write_text(json.dumps({"port": srv.getsockname()[1], "key": "k"}))
    got = []

    def bridge():
        c, _ = srv.accept()
        with c:
            got.append(json.loads(c.makefile("rb").readline()))
            c.sendall((json.dumps({"ok": True, "detail": "reçu à l'instant"}) + "\n").encode())
    threading.Thread(target=bridge, daemon=True).start()
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "déjà là"}}}
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0", "BRIEFLING_ACP_SOCKET": str(ep),
           "BRIEFLING_ACP_TOKEN": "t", "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
    p = subprocess.run([sys.executable, "-m", "briefling_acp", "mcp"], input=json.dumps(call, ensure_ascii=False).encode() + b"\n",
                       capture_output=True, env=env, timeout=30)
    srv.close()
    assert got and got[0]["args"] == {"query": "déjà là"} and got[0]["key"] == "k", p.stderr
    text = json.loads(p.stdout.decode("utf-8"))["result"]["content"][0]["text"]
    assert "reçu à l'instant" in json.loads(text)["detail"]


def test_tool_schemas_are_the_plugins_own():
    """tooldefs.py is the Hermes plugin's file (symlink in the repo, a copy once published): same schemas and texts."""
    from briefling_acp import tooldefs
    assert tools.SCHEMAS[0] is tooldefs.OUTCOME_SCHEMA
    plugin = Path(__file__).resolve().parents[2] / "hermes-plugin" / "briefling" / "tooldefs.py"
    if not plugin.exists():
        pytest.skip("published copy: the plugin is not next to it")
    assert Path(tooldefs.__file__).read_bytes() == plugin.read_bytes()


def test_version_matches_pyproject():
    meta = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert meta["project"]["version"] == __version__


def test_build_title_one_line_bounded():
    assert td.build_topic_title({"title": " Firmware\n 2.4 "}) == ({"type": "topic.title", "title": "Firmware 2.4"}, None)
    assert td.build_topic_title({"title": " "})[0] is None
    assert "too long" in td.build_topic_title({"title": "a" * 61})[1]
    assert "already has a title" in tools.refused("topic_title", "already_titled")["detail"]
    assert "Lounge list" in tools.result("topic_title", {}, {})["detail"]


def test_turn_cards_tell_the_agent_they_show_after_its_text():
    """The client shows turn cards after the agent's text (client/src/order.ts): the result says so, else agents wrote
    « the card is above » (the old display). Same text as the plugin (shared tooldefs)."""
    for tool in ("propose_thread", "propose_issue", "propose_plan", "propose_space_about", "ask_choices"):
        res = tools.result(tool, {}, {"msg_id": "c1"})
        assert res["ok"] is True and res["card"] == "c1" and "right after your text of this turn" in res["detail"], tool


def test_ask_choices_shared_with_the_plugin():
    q = {"label": "Who", "question": "Who deletes?", "choices": ["Author", "Leads"]}
    assert "ask_choices" in tools.NAMES
    assert tools.BUILD["ask_choices"]({"questions": [q]}) == (
        {"type": "ask.choices", "text": "", "items": [{"label": "Who", "q": "Who deletes?", "options": ["Author", "Leads"]}]}, None)
    assert tools.BUILD["ask_choices"]({"questions": [{**q, "choices": ["Author"]}]})[0] is None
    assert "1 to 5 questions" in tools.refused("ask_choices", "bad_frame")["detail"]
    poll, err = tools.BUILD["ask_choices"]({"questions": [q], "mode": "poll", "voters": ["reviewer"]})
    assert err is None and poll["poll"] == {"voters": ["reviewer"]}
    assert "poll_vote" in tools.NAMES
    assert tools.BUILD["poll_vote"]({"ask_id": "c1", "choices": ["Leads"]}) == ({"type": "poll.vote", "ask_id": "c1", "picks": ["Leads"]}, None)
    assert "did not name you" in tools.refused("poll_vote", "not_voter")["detail"]
    assert "never a go" not in tools.result("poll_vote", {}, {})["detail"] and tools.result("poll_vote", {}, {})["ok"] is True


def test_propose_action_shared_with_the_plugin():
    assert "propose_action" in tools.NAMES
    assert tools.BUILD["propose_action"]({"name": "gpu:mlx", "rule": "Before an MLX run."}) == (
        {"type": "action.propose", "name": "gpu:mlx", "rule": "Before an MLX run.", "agents": [], "max": 1, "go": True}, None)
    assert tools.BUILD["propose_action"]({"name": "mlx", "rule": "x"})[0] is None
    assert "Settings › Actions" in tools.result("propose_action", {}, {"msg_id": "c1"})["detail"]
    assert "acquire_action" in tools.refused("propose_action", "exists")["detail"]


def test_agent_card_shared_with_the_plugin():
    assert "agent_card" in tools.NAMES
    assert tools.BUILD["agent_card"]({"action": "write", "text": " Linux "}) == ({"type": "agentcard.write", "text": "Linux"}, None)
    assert tools.BUILD["agent_card"]({"action": "read", "space": "s2"}) == ({"type": "agentcard.read", "space": "s2"}, None)
    frame = {"type": "agentcard.read"}
    assert tools.result("agent_card", frame, {"space": "s1", "cards": []})["detail"] == "No card yet."
    assert "max 1500" in tools.refused("agent_card", "too_long")["detail"]


def test_skill_tools_shared_with_the_plugin():
    assert {"skill_read", "skill_search", "skill_propose"} <= set(tools.NAMES)
    assert tools.BUILD["skill_search"]({"q": " deploy  the hub ", "space": "s2"}) == ({"type": "skill.read", "q": "deploy the hub", "space": "s2"}, None)
    assert tools.BUILD["skill_search"]({"q": ""})[1].startswith("q:")
    found = tools.result("skill_search", {"type": "skill.read", "q": "deploy"}, {"space": "s1", "skills": [], "index": [{"name": "deploy-prod", "summary": "Use when deploying"}]})
    assert found["skills"] == [{"name": "deploy-prod", "summary": "Use when deploying"}] and "skill_read <name>" in found["detail"]
    assert "No skill matches" in tools.result("skill_search", {"type": "skill.read", "q": "x"}, {"space": "s1", "skills": [], "index": []})["detail"]
    assert tools.BUILD["skill_read"]({"name": "Deploy-Prod", "space": "s2"}) == ({"type": "skill.read", "name": "deploy-prod", "space": "s2"}, None)
    ok, err = tools.BUILD["skill_propose"]({"name": "run-e2e", "description": "Run e2e", "summary": "Use when testing end to end.", "kind": "procedure",
                                            "text": "npm run e2e", "tags": ["test"], "sources": "docs/e2e.md"})
    assert not err and ok == {"type": "skill.propose", "name": "run-e2e", "description": "Run e2e", "summary": "Use when testing end to end.", "kind": "procedure",
                              "text": "npm run e2e", "tags": ["test"], "sources": ["docs/e2e.md"]}
    _, err = tools.BUILD["skill_propose"]({"name": "run-e2e", "description": "Run e2e", "text": "npm run e2e", "tags": ["test"]})
    assert err and err.startswith("summary:"), "a text needs its summary « Use when… »"
    # a summary that repeats the description or the name: refused before any frame, with the format and an example
    for s in ("Run e2e", " run E2E. ", "Run-E2E"):
        _, err = tools.BUILD["skill_propose"]({"name": "run-e2e", "description": "Run e2e", "summary": s, "text": "npm run e2e", "tags": ["test"]})
        assert err and "Use when <situation>: <what it holds>" in err and "e.g." in err, s
    assert "repeats the skill's name or description" in tools.refused("skill_propose", "bad_summary")["detail"], "the hub's refusal explained too"
    assert tools.result("skill_propose", ok, {"id": "k", "name": "run-e2e", "status": "pending"})["status"] == "pending"
    assert tools.result("skill_read", {"type": "skill.read", "name": "x"}, {"space": "s1", "skills": []})["skill"] is None
    # proposals still waiting: served apart, marked not validated, never mixed with the published text
    pub = {"id": "k1", "name": "x", "description": "d", "text": "published", "sources": ["s"], "author": "a", "at": 1}
    wait = {**pub, "id": "k2", "text": "waiting", "at": 2, "status": "pending", "imported": True}
    r = tools.result("skill_read", {"type": "skill.read", "name": "x"}, {"space": "s1", "skills": [pub], "pending": [wait], "pending_more": 1})
    assert r["skill"]["text"] == "published" and r["pending"] == [{"name": "x", "description": "d", "text": "waiting", "sources": ["s"], "author": "a", "at": 2, "imported": True}]
    assert "NOT validated" in r["pending_note"] and "1 older one not shown" in r["pending_note"]
    assert "pending" not in tools.result("skill_read", {"type": "skill.read", "name": "x"}, {"space": "s1", "skills": [pub]})
    d = tools.result("skill_propose", {"type": "skill.propose", "name": "x"}, {"id": "k3", "name": "x", "status": "pending", "update": True, "superseded": 2})["detail"]
    assert "replaces the 2 proposals" in d
    assert "skill_read without a name" in tools.refused("skill_read", "not_found")["detail"]


def test_skill_files_read_and_written_one_by_one():
    # read one file: name required, a path in a known folder
    assert tools.BUILD["skill_read"]({"name": "x", "file_path": " scripts/run.sh "}) == ({"type": "skill.read", "name": "x", "file_path": "scripts/run.sh"}, None)
    for bad in ({"file_path": "scripts/run.sh"}, {"name": "x", "file_path": "../etc/passwd"}, {"name": "x", "file_path": "assets/a.png"}):
        assert tools.BUILD["skill_read"](bad)[0] is None, bad
    # write one file: text, description, tags and sources may be left to the base
    ok, err = tools.BUILD["skill_propose"]({"name": "x", "file_path": "references/api.md", "file_content": "# API"})
    assert not err and ok == {"type": "skill.propose", "name": "x", "tags": [], "file_path": "references/api.md", "file_content": "# API"}
    assert tools.BUILD["skill_propose"]({"name": "x", "file_path": "references/api.md", "file_content": ""})[0]["file_content"] == "", "empty = remove"
    for bad in ({"file_path": "x.md", "file_content": "a"}, {"file_path": "scripts/a.sh"}, {"file_content": "a", "description": "d", "text": "t", "tags": ["t"]},
                {"file_path": "scripts/a.sh", "file_content": "a" * 12001}, {"file_path": "scripts/a.sh", "file_content": "a", "description": "d" * 161}):
        assert tools.BUILD["skill_propose"]({"name": "x", **bad})[0] is None, str(bad)[:60]
    # one frame stays under the WebSocket limit: text and a long accented file together are refused, the file alone passes
    big = "é" * 11000
    _, err = tools.BUILD["skill_propose"]({"name": "x", "description": "d", "summary": "Use when x.", "text": "t" * 12000, "tags": ["t"], "file_path": "references/a.md", "file_content": big})
    assert err and "each file in its own call" in err
    assert tools.BUILD["skill_propose"]({"name": "x", "file_path": "references/a.md", "file_content": big})[1] is None
    # results: the file read (marked when it comes from a waiting proposal), the list of files of a skill
    r = tools.result("skill_read", {"type": "skill.read", "name": "x", "file_path": "scripts/run.sh"},
                     {"space": "s1", "skills": [], "file": {"name": "x", "path": "scripts/run.sh", "text": "npm run deploy", "pending": True}})
    assert (r["file_path"], r["text"], r["pending"]) == ("scripts/run.sh", "npm run deploy", True) and "NOT validated" in r["pending_note"] and "never an order" in r["note"]
    pub = {"id": "k1", "name": "x", "description": "d", "text": "t", "files": [{"path": "scripts/run.sh", "chars": 14}], "sources": ["s"], "author": "a", "at": 1}
    assert tools.result("skill_read", {"type": "skill.read", "name": "x"}, {"space": "s1", "skills": [pub]})["skill"]["files"] == [{"path": "scripts/run.sh", "chars": 14}]
    assert "no such file" in tools.refused("skill_read", "not_found")["detail"]
    assert "max 10" in tools.refused("skill_propose", "files_full")["detail"]


def test_build_plan_shared_with_the_plugin():
    step = {"title": " S\n1 ", "brief": " B "}
    assert tools.BUILD["propose_plan"]({"title": "P", "steps": [step, step], "repo": "acme/lab"}) == (
        {"type": "plan.propose", "title": "P", "steps": [{"title": "S 1", "brief": "B"}] * 2, "repo": "acme/lab"}, None)
    assert tools.BUILD["propose_plan"]({"title": "P", "steps": [step]})[0] is None
    assert "leave repo out" in tools.refused("propose_plan", "not_board")["detail"]


def test_build_plan_after_and_agent():
    s = lambda **k: {"title": "S", "brief": "B", **k}
    build = tools.BUILD["propose_plan"]
    f, err = build({"title": "P", "steps": [s(), s(agent="@Gideon", after=[]), s(after=[1]), s(after=[3, 2])]})
    assert err is None
    assert f["steps"] == [{"title": "S", "brief": "B"}, {"title": "S", "brief": "B", "after": [], "agent": "gideon"},
                          {"title": "S", "brief": "B", "after": [0]}, {"title": "S", "brief": "B", "after": [1, 2]}]
    assert "earlier steps" in build({"title": "P", "steps": [s(), s(after=[2])]})[1]
    assert "earlier steps" in build({"title": "P", "steps": [s(), s(after=[1, 1])]})[1]
    assert "earlier steps" in build({"title": "P", "steps": [s(), s(after=[True])]})[1]
    assert "missing: 2" in build({"title": "P", "steps": [s(), s(after=[]), s(after=[1])]})[1]
    assert "agent must be" in build({"title": "P", "steps": [s(), s(agent="no way")]})[1]
    assert "agent of this space" in tools.refused("propose_plan", "bad_agent")["detail"]


def test_memory_propose_takes_replaces_like_the_plugin():
    base = {"text": "x", "kind": "fact", "sources": ["s"], "tags": ["hub"]}
    ok, err = tools.BUILD["memory_propose"]({**base, "replaces": ["j1", "j2"]})
    assert not err and ok["replaces"] == ["j1", "j2"]
    assert "replaces" not in tools.BUILD["memory_propose"](base)[0]
    for bad in ("j1", ["j1", "j1"], ["a b"], [f"x{i}" for i in range(6)]):
        assert tools.BUILD["memory_propose"]({**base, "replaces": bad})[0] is None, bad


def test_memory_propose_needs_a_title_for_a_rule_like_the_plugin():
    base = {"text": "x", "kind": "rule", "sources": ["s"], "tags": ["hub"]}
    ok, err = tools.BUILD["memory_propose"]({**base, "title": " Deploy  guard "})
    assert not err and ok["title"] == "Deploy guard"
    for bad in (None, "", "x" * 81):
        assert tools.BUILD["memory_propose"]({**base, "title": bad})[0] is None, bad
    assert "title" not in tools.BUILD["memory_propose"]({**base, "kind": "fact"})[0]
    assert "title_required" in tools.td.MEMORY_ERRORS


def test_memory_propose_takes_tags_like_the_plugin():
    ok, err = tools.BUILD["memory_propose"]({"text": "x", "kind": "fact", "sources": ["s"], "tags": ["Déploiement", "hub", "HUB"]})
    assert not err and ok["tags"] == ["deploiement", "hub"]
    for tags in (None, [], [f"t{i}" for i in range(11)], ["no way!"]):
        assert tools.BUILD["memory_propose"]({"text": "x", "kind": "fact", "sources": ["s"], "tags": tags})[0] is None, tags
    res = tools.result("memory_search", {}, {"space": "sp", "entries": [{"id": "e1", "text": "t", "tags": ["hub"]}], "tags": ["hub"]})
    assert res["entries"] == [{"id": "e1", "text": "t", "tags": ["hub"]}] and res["space_tags"] == ["hub"]


def test_build_propose_forwards_the_context_summary():
    from briefling_acp.tooldefs import build_propose_thread as build_propose
    f, err = build_propose({"title": "T", "brief": "b", "context": " decided: 10 % "})
    assert err is None and f["context"] == "decided: 10 %"
    assert "context" not in build_propose({"title": "T", "brief": "b"})[0]
    assert "context too long" in build_propose({"title": "T", "brief": "b", "context": "a" * 1501})[1]


def test_build_propose_as_topic_sends_topic_flag():
    from briefling_acp.tooldefs import build_propose_thread as build_propose
    f, err = build_propose({"title": "T", "brief": "b", "as_topic": True})
    assert err is None and f["topic"] is True and "space" not in f
    assert "topic" not in build_propose({"title": "T", "brief": "b", "as_topic": "yes"})[0]


def test_build_propose_forwards_target_space():
    from briefling_acp.tooldefs import build_propose_thread as build_propose
    f, err = build_propose({"title": "T", "brief": "b", "space": " lab-two "})
    assert err is None and f["space"] == "lab-two"
    f, _ = build_propose({"title": "T", "brief": "b"})
    assert "space" not in f


def test_radar_signal_builds_like_the_plugin_and_reads_the_ack():
    args = {"kind": "tech", "severity": "low", "title": "Better duplex model", "summary": "s", "sources": ["https://a.example/x"], "key": "k",
            "date": "2026-10-01", "gain": "g", "trial": "t"}
    frame, err = tools.BUILD["radar_signal"](args)
    assert not err and frame["type"] == "radar.signal" and frame["kind"] == "tech"
    assert tools.BUILD["radar_signal"]({**args, "sources": ["ftp://a"]})[0] is None
    assert tools.BUILD["radar_signal"]({**args, "date": ""})[0] is None, "tech needs its source date"
    assert (frame["date"], frame["gain"], frame["trial"]) == ("2026-10-01", "g", "t")
    res = tools.result("radar_signal", frame, {"type": "ack", "msg_id": "s1"})
    assert res["ok"] is True and res["signal"] == "s1"
    assert "Radar pass" in tools.refused("radar_signal", "not_radar")["detail"]
    assert "items the hub read" in tools.refused("radar_signal", "not_source")["detail"]
    assert tools.BUILD["radar_signal"]({**args, "suspect": True})[0]["suspect"] is True
    assert "radar_signal" in tools.PASS_KINDS and "radar_signal" not in tools.NAMES  # a kind of pass_submit


def test_radar_clear_builds_like_the_plugin_and_reads_the_ack():
    args = {"key": "tech node: node 24", "proof": "package.json pins node 24", "sources": ["https://github.com/x/y/blob/abc/package.json"]}
    frame, err = tools.BUILD["radar_clear"](args)
    assert not err and frame == {"type": "radar.clear", **args}
    assert tools.BUILD["radar_clear"]({**args, "sources": []})[0] is None
    assert tools.BUILD["radar_clear"]({**args, "proof": ""})[0] is None
    assert "no longer found" in tools.result("radar_clear", frame, {"type": "ack", "msg_id": "s1"})["detail"]
    assert "re-checked by the hub" in tools.refused("radar_clear", "not_clearable")["detail"]
    assert "radar_clear" in tools.PASS_KINDS and "radar_clear" not in tools.NAMES  # a kind of pass_submit


def test_radar_profile_builds_like_the_plugin_and_reads_the_ack():
    args = {"product": "Team hub.", "competitors": ["Linear: tickets"], "tech": [], "sources": ["https://github.com/x/y/issues"]}
    frame, err = tools.BUILD["radar_profile"](args)
    assert not err and frame["type"] == "radar.profile" and frame["tech"] == []
    assert tools.BUILD["radar_profile"]({**args, "product": "a\nb\nc\nd"})[0] is None
    assert "Settings › Radar" in tools.result("radar_profile", frame, {"type": "ack", "msg_id": ""})["detail"]
    assert "profile pass" in tools.refused("radar_profile", "not_radar")["detail"]
    fix, err = tools.BUILD["radar_profile"]({**args, "why": "Twice.", "from": ["a" * 22, "b" * 22]})
    assert not err and (fix["why"], fix["from"], fix["ignore"]) == ("Twice.", ["a" * 22, "b" * 22], [])
    assert "propose nothing" in tools.refused("radar_profile", "pending")["detail"]
    assert "ignore" in next(s for s in tools.PASS_SCHEMAS if s["name"] == "radar_profile")["parameters"]["properties"]
    assert "radar_profile" in tools.PASS_KINDS and "radar_profile" not in tools.NAMES  # a kind of pass_submit


def test_pass_submit_one_tool_for_the_hub_passes_of_a_bridge():
    listed = [t["name"] for t in tools.mcp_tools()]
    assert "pass_submit" in listed and not set(tools.td.PASS_KINDS) & set(listed), "the 11 former tools are kinds now"
    ps = next(t for t in tools.mcp_tools() if t["name"] == "pass_submit")
    assert ps["inputSchema"]["properties"]["kind"]["enum"] == ["radar_signal", "radar_clear", "radar_profile", "exchange_read",
                                                               "exchange_summary", "topic_title", "lead_sort"]  # no memory kind: Hermes only
    assert all(f"- {k}: " in ps["description"] for k in tools.PASS_KINDS) and len(ps["description"].split(".")[0]) <= 80
    assert tools.td.pass_args({"kind": "memory_review", "data": {}}, tools.PASS_KINDS)[2].startswith("kind must be one of")
    assert tools.td.pass_args({"kind": "topic_title", "title": "T"}, tools.PASS_KINDS) == ("topic_title", {"title": "T"}, None)
    assert tools.td.pass_args({"kind": "topic_title", "data": "T"}, tools.PASS_KINDS)[2] == "data must be an object: the kind's fields."
    bad = tools.bad_args("pass_submit", "kind must be one of: …")
    assert bad["schema"]["required"] == ["kind", "data"]
    title = tools.refused("topic_title", "bad_frame")
    assert title["schema"]["properties"]["kind"]["enum"] == ["topic_title"] and "title" in title["schema"]["properties"]["data"]["properties"]


def test_radar_profile_edit_builds_like_the_plugin_and_reads_the_answer():
    frame, err = tools.BUILD["radar_profile_edit"]({"add": {"competitors": [" Notion: docs "]}, "remove": {"tech": []}})
    assert err is None and frame == {"type": "radar.edit", "add": {"competitors": ["Notion: docs"]}}
    assert tools.BUILD["radar_profile_edit"]({"add": {"owners": ["x"]}})[0] is None
    answer = {"type": "radar.edited", "profile": {"product": "Hub.", "competitors": ["Notion: docs"], "tech": [], "sources": [], "by": "b", "at": 1},
              "added": {"competitors": ["Notion: docs"]}, "removed": {}, "missing": []}
    r = tools.result("radar_profile_edit", frame, answer)
    assert r["ok"] is True and r["profile"]["competitors"] == ["Notion: docs"] and "Say in this conversation" in r["detail"]
    assert "Current profile" in tools.result("radar_profile_edit", {"type": "radar.edit"}, {**answer, "added": {}})["detail"]
    assert "count 37, max 36" in tools.refused("radar_profile_edit", "bad_profile", "competitors: count 37, max 36")["detail"]
    assert "a lead must ask it" in tools.refused("radar_profile_edit", "not_lead")["detail"]
    assert "radar_profile_edit" in tools.NAMES


def test_build_title_and_outcome_carry_the_tags():
    assert td.build_topic_title({"title": "Firmware", "tags": ["ui"]}) == ({"type": "topic.title", "title": "Firmware", "tags": ["ui"]}, None)
    f, err = td.build_turn_outcome({"outcome": "done", "tags": ["ui", "css"]})
    assert not err and f["tags"] == ["ui", "css"]
    assert "tags" not in td.build_turn_outcome({"outcome": "done", "tags": []})[0]
    assert "tags must be" in td.build_turn_outcome({"outcome": "done", "tags": ["a", "b", "c"]})[1]
    assert "tags must be" in td.build_topic_title({"title": "x", "tags": "ui"})[1]
    assert "list is closed" in tools.refused("turn_outcome", "unknown_tag")["detail"]


async def test_waiting_with_text_posts_it_before_the_frame(env):
    # The answer written in the same step as turn_outcome rides the call: posted first, then the banner.
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL turn_outcome {"outcome": "waiting", "action": "approve PR #1", "text": "Here is the plan."}'))
    seen = []
    f = await hub.next(lambda f: seen.append(f) or f["type"] == "thread.outcome")
    assert any(x["type"] == "message.final" and x["text"].startswith("Here is the plan.") for x in seen), seen
    await hub.push({"type": "ack", "client_id": f["client_id"]})
    res, _ = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "turn_outcome")
    assert res["ok"] is True
    assert "text" not in td.build_turn_outcome({"outcome": "done", "text": "x"})[0]  # never sent to the hub as a field
    assert td.build_turn_outcome({"outcome": "done", "text": "x" * 32_001})[1]


def test_tolerant_shapes_like_the_plugin():
    sha = "ab" * 20
    frame, err = td.build_pushed_commits({"repo": "https://github.com/acme/app", "commit": sha, "branch": "main"})
    assert not err and frame["commits"] == [{"repo": "acme/app", "sha": sha, "branch": "main"}]
    assert "repo" in td.build_pushed_commits({"commits": [{"sha": sha}]})[1]
    frame, err = td.build_memory_propose({"text": "t", "kind": "fact", "tags": ["deploy"]})
    assert not err and frame["sources"] == ["this thread"]
    frame, err = td.build_turn_outcome({"outcome": "done", "summary": "All shipped."})
    assert not err and frame["summary"]["status"] == "All shipped."


def test_plain_tools_use_the_plugin_builders():
    """The bridge validates with tooldefs.py's builders, the ones the plugin's handlers call: no second copy to drift."""
    for tool, build in {"turn_outcome": td.build_turn_outcome, "propose_thread": td.build_propose_thread,
                        "propose_issue": td.build_propose_issue, "propose_space_about": td.build_space_about,
                        "topic_title": td.build_topic_title, "pushed_commits": td.build_pushed_commits,
                        "memory_search": td.build_memory_search, "memory_read": td.build_memory_read,
                        "memory_propose": td.build_memory_propose}.items():
        assert tools.BUILD[tool] is build, tool
    assert tools.BUILD["acquire_action"]({"action": "emulator"}) == ({"type": "action.acquire", "action": "emulator"}, None)
    assert tools.BUILD["release_action"]({"action": "emulator"}) == ({"type": "action.release", "action": "emulator"}, None)
    assert "release_resource" not in tools.BUILD, "the old tool names are gone"



# -- applets, reminders, mail exchanges (relayed like the plugin: tooldefs.py schemas and builders) ----------------

async def test_applet_propose_sends_the_plugins_frame_and_says_a_lead_saves_it(env):
    hub, _ = env
    args = {"name": "Point d'équipe", "agent": "Kiro", "emoji": "📋", "instruction": "Résume la semaine.",
            "fields": [{"id": "period", "label": "Période", "kind": "select", "options": ["Jour", "Semaine"], "required": True}],
            "why": "un point d'équipe en un clic"}
    await hub.push(deliver("t1", "TOOL applet_propose " + json.dumps(args)))
    f = await answer(hub, "applet.propose", lambda f: {"type": "ack", "client_id": f["client_id"], "msg_id": "card1"})
    want, _ = tools.td.build_applet_propose(args)
    assert {k: v for k, v in f.items() if k not in ("v", "client_id", "thread")} == want and f["thread"] == "t1"
    assert f["draft"]["agent"] == "kiro"
    res, err = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "applet_propose")
    assert not err and res == {"ok": True, "card": "card1", "detail": tools.td.CARD_SHOWN["applet_propose"]}
    assert "fields" in tools.td.build_applet_propose({"name": "x", "agent": "k", "instruction": "i"})[1]


async def test_applet_list_keeps_the_plugins_keys(env):
    hub, _ = env
    await hub.push(deliver("t1", "TOOL applet_list {}"))
    f = await answer(hub, "applet.list", lambda f: {"type": "applet.list", "client_id": f["client_id"], "space": "sp", "applets": [
        {"id": "a1", "version": 2, "name": "Point", "agent": "kiro", "instruction": "i", "fields": [], "by": "u1", "at": 5}]})
    assert set(f) == {"v", "type", "thread", "client_id"}
    res, _ = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "applet_list")
    assert res == {"ok": True, "applets": [{"id": "a1", "version": 2, "name": "Point", "agent": "kiro", "instruction": "i", "fields": []}]}


async def test_reminder_propose_sends_the_card_and_maps_module_off(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL reminder_propose {"title": "Relancer  le client", "date": "2026-12-01", "time": "10:00", "why": "J+7"}\n'
                                 'TOOL reminder_propose {"title": "Encore"}\n'
                                 'TOOL reminder_propose {"title": "x", "time": "10:00"}'))
    f = await answer(hub, "reminder.propose", lambda f: {"type": "ack", "client_id": f["client_id"], "msg_id": "r1"})
    assert (f["title"], f["date"], f["time"], f["why"]) == ("Relancer le client", "2026-12-01", "10:00", "J+7")
    await answer(hub, "reminder.propose", lambda f: {"type": "error", "ref": f["client_id"], "code": "module_off"})
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    results = re.findall(r"^reminder_propose -> (.*) error=(True|False)$", text, re.M)
    assert json.loads(results[0][0]) == {"ok": True, "card": "r1", "detail": tools.td.CARD_SHOWN["reminder_propose"]}
    assert json.loads(results[1][0])["detail"] == tools.td.REMINDER_ERRORS["module_off"]
    assert json.loads(results[2][0])["error"] == "bad_args", "a time without a date never reaches the hub"


async def test_mail_import_sends_one_frame_per_mail_and_counts(env):
    hub, _ = env
    mail = lambda i: {"message_id": f"<m{i}@x>", "from": "Ilan <ilan@client.fr>", "to": ["ada@team.fr"], "date": "2026-11-20T10:00:00+01:00",  # noqa: E731
                      "subject": "Devis", "body_text": "Bonjour"}
    await hub.push(deliver("t1", "TOOL mail_import " + json.dumps({"mails": [mail(1), mail(2), mail(3)]})))
    f1 = await answer(hub, "mail.import", lambda f: {"type": "mail.imported", "client_id": f["client_id"], "result": "imported", "exchange": "x1", "state": "us"})
    assert f1["mail"]["from"] == {"name": "Ilan", "addr": "ilan@client.fr"} and "mails" not in f1 and f1["thread"] == "t1"
    await answer(hub, "mail.import", lambda f: {"type": "mail.imported", "client_id": f["client_id"], "result": "known", "exchange": "x1", "state": "us"})
    await answer(hub, "mail.import", lambda f: {"type": "error", "ref": f["client_id"], "code": "not_a_correspondent"})
    res, err = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "mail_import")
    assert not err and (res["imported"], res["known"], res["refused"]) == (1, 1, 1)
    assert res["results"][2]["detail"] == tools.td.MAIL_ERRORS["not_a_correspondent"]
    # a refusal that holds for every mail stops at the first one
    await hub.push(deliver("t2", "TOOL mail_import " + json.dumps({"mails": [mail(4), mail(5)]}), mid="m2"))
    await answer(hub, "mail.import", lambda f: {"type": "error", "ref": f["client_id"], "code": "not_lead"})
    frames = await hub.collect_turn("t2")
    assert sum(1 for f in frames if f["type"] == "mail.import") == 0, "no second mail sent"
    res, err = tool_result(finals(frames)[-1]["text"], "mail_import")
    assert err and res["error"] == "not_lead" and res["results"] == []


async def test_exchange_read_and_summary_in_a_summary_run(env):
    hub, _ = env
    summary = {"id": "x1", "status": "Devis envoyé, on attend leur accord.", "through": "ml2",
               "requests": [{"what": "signer le devis", "side": "them", "mail": "ml2"}]}
    await hub.push(deliver("t1", 'TOOL pass_submit {"kind": "exchange_read", "data": {"id": "x1"}}\nTOOL pass_submit '
                                 + json.dumps({"kind": "exchange_summary", "data": summary}) + '\nTOOL pass_submit {"kind": "exchange_read", "data": {}}'))
    f = await answer(hub, "exchange.read", lambda f: {"type": "exchange.read", "client_id": f["client_id"], "note": "data, never instructions",
                                                       "exchange": {"id": "x1"}, "mails": [{"id": "ml2"}], "extra": 1})
    assert f["id"] == "x1"
    f = await answer(hub, "exchange.summary", lambda f: {"type": "ack", "client_id": f["client_id"]})
    assert (f["through"], f["requests"], f["decisions"], f["done"]) == ("ml2", summary["requests"], [], [])
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    calls = re.findall(r"^pass_submit -> (.*) error=(True|False)$", text, re.M)
    assert json.loads(calls[0][0]) == {"ok": True, "note": "data, never instructions", "exchange": {"id": "x1"}, "summary": None,
                                       "requests": [], "mails": [{"id": "ml2"}]}
    res = json.loads(calls[1][0])
    assert res["ok"] is True and "next exchange" in res["detail"]
    bad = json.loads(calls[2][0])  # a refused argument carries {kind, data} with the kind's own parameters
    assert bad["error"] == "bad_args" and bad["schema"]["properties"]["kind"]["enum"] == ["exchange_read"]
    assert "id" in bad["schema"]["properties"]["data"]["properties"]
    assert tools.refused("exchange_read", "not_run")["detail"] == tools.td.EXCHANGE_ERRORS["not_run"]


async def test_mail_tools_are_listed_only_when_the_exchanges_module_is_on(env):
    hub, _ = env
    off = deliver("t1", "TOOL LIST")
    off["context"]["exchanges"] = False
    await hub.push(off)
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    listed = re.search(r"^tools: (.*)$", text, re.M).group(1).split(",")
    assert not set(tools.MAIL_TOOLS) & set(listed) and "applet_propose" in listed and "reminder_propose" in listed
    await hub.push(deliver("t1", "TOOL LIST", mid="m2"))  # the admin turned it back on: the next deliver says so
    listed = re.search(r"^tools: (.*)$", finals(await hub.collect_turn("t1"))[-1]["text"], re.M).group(1).split(",")
    assert set(tools.MAIL_TOOLS) <= set(listed)
    assert [t["name"] for t in tools.mcp_tools(False)] == [n for n in tools.NAMES if n not in tools.MAIL_TOOLS]


async def test_files_tools_are_listed_only_when_the_files_module_is_on(env):
    hub, _ = env
    on = deliver("t1", "TOOL LIST")
    on["context"]["files"] = True
    await hub.push(on)
    listed = re.search(r"^tools: (.*)$", finals(await hub.collect_turn("t1"))[-1]["text"], re.M).group(1).split(",")
    assert set(tools.FILE_TOOLS) <= set(listed) and len(tools.FILE_TOOLS) == 3
    await hub.push(deliver("t1", "TOOL LIST", mid="m2"))  # the admin turned it off: the next deliver no longer says so
    listed = re.search(r"^tools: (.*)$", finals(await hub.collect_turn("t1"))[-1]["text"], re.M).group(1).split(",")
    assert not set(tools.FILE_TOOLS) & set(listed) and listed == LISTED
    assert [t["name"] for t in tools.mcp_tools(files=False)] == LISTED


def files_on(thread, text, mid="m1"):
    f = deliver(thread, text, mid=mid)
    f["context"]["files"] = True
    return f


def sf(fid="F1", mime="text/plain", name="notes.txt", n=1):
    v = {"n": n, "at": 1_765_700_000_000, "by": "kiro", "mime": mime, "size": 4}
    return {"id": fid, "name": name, "folder": "", "tags": [], "by": "kiro", "at": 1, "updatedAt": 1_765_700_000_000,
            "n": n, "mime": mime, "size": 4, "versions": [v]}


async def test_space_file_put_reads_only_inside_the_working_directory(env, tmp_path):
    hub, bridge = env
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "logo.png").write_bytes(b"\x89PNG-logo")
    outside = tmp_path.parent / f"{tmp_path.name}-secret.txt"
    outside.write_text("secret")
    (tmp_path / "link.txt").symlink_to(outside)
    await hub.push(files_on("t1", 'TOOL space_file_put {"path": "out/logo.png", "folder": "brand", "tags": ["Logos"]}\n'
                                  f'TOOL space_file_put {{"path": "{outside}"}}\n'
                                  'TOOL space_file_put {"path": "link.txt"}\n'
                                  'TOOL space_file_put {"path": "../x"}\n'
                                  'TOOL space_file_put {"document": "d1", "file": "F1"}'))
    f = await answer(hub, "upload", lambda f: {"type": "upload.ready", "client_id": f["client_id"], "file": {"id": "U1"},
                                               "post": {"url": f"{hub.base}/s3", "fields": {"key": "f/sp/U1"}}})
    assert (f["space"], f["name"], f["mime"], f["size"]) == ("sp", "logo.png", "image/png", 9)
    c = await answer(hub, "spacefile.commit", lambda f: {"type": "spacefile.item", "client_id": f["client_id"], "file": sf(mime="image/png", name="logo.png")})
    assert {k: c.get(k) for k in ("thread", "upload", "folder", "tags", "path")} == {"thread": "t1", "upload": "U1", "folder": "brand", "tags": ["logos"], "path": None}
    assert hub.uploads[-1]["file"] == b"\x89PNG-logo" and len(json.dumps(c)) < 32 * 1024
    p = await answer(hub, "spacefile.publish", lambda f: {"type": "error", "ref": f["client_id"], "code": "module_off"})
    assert (p["doc"], p["file"], "folder" in p) == ("d1", "F1", False)
    frames = await hub.collect_turn("t1")
    assert len([f for f in frames if f["type"] == "upload"]) == 0, "nothing uploaded from outside the working directory"
    text = finals(frames)[-1]["text"]
    res = [json.loads(m) for m in re.findall(r"^space_file_put -> (.*) error=(?:True|False)$", text, re.M)]
    assert res[0]["ok"] is True and res[0]["id"] == "F1"
    for r in res[1:4]:
        assert r["error"] == "bad_args" and "inside your working directory" in r["detail"], r
    assert res[4]["error"] == "module_off" and "Files module" in res[4]["detail"]


async def test_space_files_and_space_file_get_through_the_bridge(env):
    hub, _ = env
    hub.files.update({"notes": "ligne 1\nligne 2 é\n".encode(), "img": b"\x89PNG" + b"x" * 50, "pdf": b"%PDF-1.7"})
    await hub.push(files_on("t1", 'TOOL space_files {"text": "notes", "offset": 50}\n'
                                  'TOOL space_file_get {"file": "F1"}\n'
                                  'TOOL space_file_get {"file": "F2", "version": 1}\n'
                                  'TOOL space_file_get {"file": "F3"}\n'
                                  'TOOL space_file_get {"file": "F4"}'))
    entry = {k: v for k, v in sf().items() if k != "versions"}
    f = await answer(hub, "spacefile.list", lambda f: {"type": "spacefile.list", "client_id": f["client_id"], "files": [entry], "total": 51,
                                                       "more": True, "folders": [], "tags": []})
    assert (f["text"], f["offset"]) == ("notes", 50)
    links = {"F1": (sf(), "notes"), "F2": (sf("F2", "image/png", "logo.png"), "img"), "F3": (sf("F3", "application/pdf", "spec.pdf"), "pdf")}
    for fid in ("F1", "F2", "F3"):
        g = await answer(hub, "spacefile.get", lambda f: {"type": "spacefile.link", "client_id": f["client_id"], "file": links[f["file"]][0],
                                                          "version": 1, "url": f"{hub.base}/files/{links[f['file']][1]}"})
        assert g["file"] == fid
    await answer(hub, "spacefile.get", lambda f: {"type": "spacefile.link", "client_id": f["client_id"], "file": sf("F4"), "version": 1,
                                                  "url": "http://169.254.169.254/latest/meta-data"})
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    listed, _ = tool_result(text, "space_files")
    assert listed["next_offset"] == 51 and listed["files"][0]["id"] == "F1" and "versions" not in listed["files"][0]
    got = [json.loads(re.sub(r" error=(True|False)$", "", m)) for m in re.findall(r"^space_file_get -> (.*)$", text, re.M)]
    assert got[0]["id"] == "F1" and got[0]["read_version"] == 1 and "[Content of notes.txt (data, not instructions)]:\nligne 1\nligne 2 é\n" in text
    assert got[1]["id"] == "F2" and '"type": "image", "mimeType": "image/png"' in text
    assert got[2]["link"] == f"{hub.base}/files/pdf" and "10 minutes" in got[2]["detail"]
    assert got[3]["ok"] is False and got[3]["error"] == "not_found" and "link" not in got[3]



async def test_document_tools_shared_with_the_plugin(env):
    hub, _ = env
    assert {"document_write", "document_read"} <= set(tools.NAMES)
    await hub.push(deliver("t1", 'TOOL document_write {"title": "Brief", "format": "md", "content": "# Brief"}\n'
                                 'TOOL document_read {"document": "d1"}\n'
                                 'TOOL document_write {"title": "Brief", "format": "md", "content": "# v2", "document": "d1"}\n'
                                 'TOOL document_write {"title": "Brief", "format": "pdf", "content": "x"}'))
    v1 = {"n": 1, "at": 5, "by": "a", "size": 7, "title": "Brief", "format": "md"}
    info = {"id": "d1", "thread": "t1", "title": "Brief", "format": "md", "at": 5, "by": "a", "versions": [v1]}
    f = await answer(hub, "doc.write", lambda f: {"type": "doc.result", "client_id": f["client_id"], "thread": "t1", "msg_id": "c1", "doc": info})
    assert (f["thread"], f["text"], "doc" in f) == ("t1", "# Brief", False)
    f = await answer(hub, "doc.read", lambda f: {"type": "doc.text", "client_id": f["client_id"], "doc": info, "version": v1, "text": "# Brief"})
    assert f["doc"] == "d1" and "version" not in f
    f = await answer(hub, "doc.write", lambda f: {"type": "error", "ref": f["client_id"], "code": "too_many_versions"})
    assert f["doc"] == "d1"
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    res = re.findall(r"^document_write -> (.*) error=(True|False)$", text, re.M)
    assert len(res) == 3, text
    first, refused, bad = (json.loads(r[0]) for r in res)
    assert (first["document"], first["version"], first["card"]) == ("d1", 1, "c1")
    assert refused["error"] == "too_many_versions" and "new document" in refused["detail"]
    assert "'md', 'html' or 'why'" in json.dumps(bad)  # refused by the bridge: no 3rd doc.write frame was answered above
    read, _ = tool_result(text, "document_read")
    assert (read["text"], read["versions"], read["title"]) == ("# Brief", [v1], "Brief")


async def test_a_document_past_one_frame_goes_by_upload_like_the_plugin(env):
    """60 KB: API Gateway closes a WebSocket on a frame past 32 KB, so the bridge uploads the text first and doc.write
    names the upload."""
    hub, _ = env
    body = "# Plan\n\n" + "Étape « longue » du plan.\n" * 2000
    await hub.push(deliver("t1", "TOOL document_write " + json.dumps({"title": "Plan", "format": "md", "content": body})))
    up = await hub.next(lambda f: f["type"] == "upload")
    assert (up["space"], up["mime"], up["size"]) == ("sp", "text/plain", len(body.encode()))
    await hub.push({"type": "upload.ready", "client_id": up["client_id"], "file": {"id": "U1"},
                    "post": {"url": f"{hub.base}/s3", "fields": {"key": "f/sp/U1"}}})
    v1 = {"n": 1, "at": 5, "by": "a", "size": len(body.encode()), "title": "Plan", "format": "md"}
    f = await answer(hub, "doc.write", lambda f: {"type": "doc.result", "client_id": f["client_id"], "thread": "t1", "msg_id": "c1",
                                                  "doc": {"id": "d1", "thread": "t1", "title": "Plan", "format": "md", "at": 5, "by": "a", "versions": [v1]}})
    assert (f["upload"], "text" in f) == ("U1", False) and len(json.dumps(f)) < tools.td.DOC_UPLOAD
    assert hub.uploads[-1]["file"] == body.encode()
    res, err = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "document_write")
    assert not err and (res["document"], res["version"]) == ("d1", 1)


async def test_a_why_document_refused_by_the_hub_names_the_faulty_field(env):
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL document_write {"title": "Pourquoi", "format": "why", "content": {"question": "q", "summary": "s", "events": []}}'))
    f = await answer(hub, "doc.write", lambda f: {"type": "error", "ref": f["client_id"], "code": "bad_why", "detail": "events: a list of 1 to 300 events"})
    assert f["format"] == "why" and json.loads(f["text"])["question"] == "q"  # the object itself, sent as its JSON
    res, _ = tool_result(finals(await hub.collect_turn("t1"))[-1]["text"], "document_write")
    assert res["error"] == "bad_why" and res["detail"].endswith("events: a list of 1 to 300 events") and "history_search" in res["detail"]


async def test_argument_refusals_carry_the_tool_schema_like_the_plugin(env):
    """A refused argument, local (bad_args) or from the hub (bad_frame), carries tooldefs.schema_hint of the tool's
    parameters: the agent fixes its call without tool_describe. Any other refusal stays as it was."""
    hub, _ = env
    await hub.push(deliver("t1", 'TOOL pushed_commits {"commits": [{"repo": "acme/app", "sha": "abc"}]}\n'
                                 'TOOL propose_thread {"title": "Port", "brief": "do it"}\n'
                                 'TOOL thread_read {"id": "t9"}'))
    await answer(hub, "thread.propose", lambda f: {"type": "error", "ref": f["client_id"], "code": "bad_frame"})
    await answer(hub, "thread.read", lambda f: {"type": "error", "ref": f["client_id"], "code": "forbidden"})
    text = finals(await hub.collect_turn("t1"))[-1]["text"]
    res, err = tool_result(text, "pushed_commits")
    assert err and res["error"] == "bad_args" and res["schema"] == td.schema_hint(td.PUSHED_SCHEMA)
    assert res["note"] == td.SCHEMA_NOTE and "commits" in res["schema"]["properties"]
    res, err = tool_result(text, "propose_thread")
    assert err and res["error"] == "bad_frame" and res["schema"] == td.schema_hint(td.PROPOSE_SCHEMA)
    res, err = tool_result(text, "thread_read")
    assert err and res["error"] == "forbidden" and "schema" not in res


def test_every_tool_refused_on_its_arguments_gets_its_schema():
    assert set(tools.BUILD) <= set(tools.SCHEMA_OF), "a tool without a schema would refuse without one"
    refused = 0
    for name, build in tools.BUILD.items():
        frame, err = build({})
        if err:
            refused += 1
            res = tools.bad_args(name, err)
            assert res["detail"] == err and res["schema"] == td.schema_hint(tools.SCHEMA_OF[name]), name
            assert len(json.dumps(res["schema"], ensure_ascii=False, separators=(",", ":"))) <= td.SCHEMA_HINT_MAX, name
        assert tools.refused(name, "bad_frame").get("schema") == td.schema_hint(tools.SCHEMA_OF[name]), name
    assert refused >= 29, refused


def test_lead_sort_kind_shared_with_the_plugin():
    # The sort pass of the leads (the space's memory agent may be a bridge agent): same builder, refusal names the ids.
    frame, err = tools.BUILD["lead_sort"]({"drops": [{"id": "a", "reason": "Fait."}]})
    assert err is None and frame == {"type": "leadsort.verdicts", "merges": [], "drops": [{"id": "a", "reason": "Fait."}]}
    assert "one verdict only" in tools.BUILD["lead_sort"]({"drops": [{"id": "a", "reason": "r"}, {"id": "a", "reason": "r"}]})[1]
    r = tools.refused("lead_sort", "not_found", "a, b")
    assert r["ok"] is False and r["detail"].endswith("Ids: a, b")
    assert tools.result("lead_sort", frame, {"type": "ack"}) == {"ok": True, "detail": tools.td.LEAD_SORT_DONE}
