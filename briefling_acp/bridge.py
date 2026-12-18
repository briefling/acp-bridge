"""The bridge: one outbound WebSocket to the briefling hub (same wire as the Hermes plugin, protocol v2), one ACP agent
process, one ACP session per briefling conversation (thread or Lounge topic).

Hub -> bridge: `deliver` (a human's message), `turn.stop` (Stop button), `subscribed`, `error`, and the answers to
the tool frames (`ack`, `action.result`, `memory.result`, `introspect.result`, `memory.proposed`, `error` with `ref`).
Bridge -> hub: `subscribe`, `turn.started` / `turn.ended`, `message.final` (one message per turn, streamed through
successive edits: same msg_id, growing rev), `status` (tool in progress, ephemeral), `ping`, and the frames of
briefling's tools (`thread.outcome`, `thread.propose`, `issue.propose`, `about.propose`, `action.acquire|release`,
`ci.watch`, `memory.search|read|propose`), the same as the Hermes plugin's.

Tools: the agent gets them from a local MCP server (`briefling-acp mcp`, declared in `session/new`), which relays each
call to this process over a Unix socket in a directory only this user can open (Windows, which has no Unix socket in
asyncio: TCP on 127.0.0.1, any free port, each call carrying a random key read from an endpoint file at the socket's
place, in the same private directory; `mcp.py`). Each conversation's server carries
its own random token, so a call is tied to its conversation, and it only counts while that conversation has a turn
running (the hub checks the turn again). With `--mcp-port` (an agent in a microVM, which can start no host command),
the bridge also serves them over HTTP on 127.0.0.1 and declares that `http` server instead, same token in a header
(`mcp_http.py`).

Gates (the hub already applied its own: membership, roles): a message or a Stop counts only if its author is in
BRIEFLING_ALLOWED_USERS (the trusted humans the hub listed at join, Cognito subs). Empty list = nobody (fail closed).
"""

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import secrets
import sys
import tempfile
import time
from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import aiohttp
from aiohttp import web

from . import attachments as att
from . import voicekit as vk
from . import tools as tl
from .acp import AcpAgent, AcpError, allow_once_option
from .join import PROTOCOL, PROTOCOL_VERSION, proxy_for
from . import __version__, mcp_http, perms, selfupdate
from .mcp import SOCKET_ENV, TOKEN_ENV
from .tooldefs import FLOW_PREAMBLE, HUB_UNREACHABLE, NO_TEXT, SHOW_HINT_DOC, reply_hint, with_context
from .flowhost import FlowError, HubAnswer
from .flowrunner import FlowGateway, FlowRunner

UPDATE_IDLE_POLL_S = 5  # how often a bridge holding a new release looks for a moment with no turn

logger = logging.getLogger(__name__)

SCOPE = "briefling/instance"
MAX_TEXT = 32_000        # protocol/frames.ts MAX_TEXT
MAX_STATUS = 200         # protocol/frames.ts MAX_STATUS
MAX_ACTIVITY = 10        # protocol/frames.ts MAX_ACTIVITY
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
RECONNECT_BACKOFF = [1, 2, 5, 10, 30, 60]
PING_EVERY_S = 300       # API Gateway closes idle connections after 10 min
RECYCLE_AFTER_S = 110 * 60  # ... and every connection after 2 h
TOKEN_MARGIN_S = 120
EDIT_EVERY_S = 1.0       # streamed reply: at most one edit per second (each edit is a hub write)
# The hub runs the frames of one connection in concurrent Lambdas and refuses `status` outside a turn (no_turn): a status
# sent right after turn.started can be handled first (seen live). Status frames wait this long after the turn start.
STATUS_AFTER_S = 1.0
DEDUP_KEEP = 2000
_B36 = "0123456789abcdefghijklmnopqrstuvwxyz"

NO_REPLY = "(the agent ended its turn without a reply: {reason})"
AGENT_DOWN = "(the agent could not run this turn: {why}. The bridge log on the agent host has the details{hint}.)"
KIRO_HINT = "; for Kiro, check `kiro-cli whoami`"


def agent_down(command: List[str], why: str) -> str:
    """The turn's error line; the Kiro login hint only when the agent is Kiro (Qwen, opencode... have their own)."""
    name = re.split(r"[\\/]", command[0])[-1].lower() if command else ""
    return AGENT_DOWN.format(why=why, hint=KIRO_HINT if name.startswith("kiro") else "")


REFUSED = "Refused (not pre-authorized in the agent's own configuration): {title}"
TOOLS_HINT = ("briefling's tools need a one-time allow rule in the agent's config (Kiro: `@briefling` in the agent's "
              "allowedTools, or a `mcp` allow rule for `briefling/*` in V3 permissions); see the bridge README.")
MCP_SERVER = "briefling"   # the MCP server's name in the agent (Kiro: tools @briefling/<tool>)
REQUEST_TIMEOUT_S = 20.0   # the hub's answer to a tool frame (as the plugin)
FLOW_REQUEST_S = 30.0      # a flow frame (board.read through the hub: a page of issues and their notes)
SOCKET_LINE_MAX = 1 << 20
PERMISSION_TIMEOUT_S = 300.0
PERMISSION_PREFIX = "acp-approve-"


def new_id() -> str:
    """Time-sortable id (base36 ms + 12 hex), same shape as the hub's (hermes-plugin adapter.new_id)."""
    n, out = int(time.time() * 1000), ""
    while n:
        n, r = divmod(n, 36)
        out = _B36[r] + out
    return out + secrets.token_hex(6)


def frame_files(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The attachments of a deliver: `files` (the message's and those of the unseen messages, with a read URL and
    `by`), else the message's own (an older hub: listed, read with attachment_get)."""
    msg = frame.get("message") or {}
    files = frame.get("files") if isinstance(frame.get("files"), list) else msg.get("files")
    return [f for f in (files or []) if isinstance(f, dict) and isinstance(f.get("id"), str)]


def poster_names(frame: Dict[str, Any]) -> Dict[str, str]:
    """Who posted a file, as the listing says it: the message's author by name, this agent as « you »."""
    msg = frame.get("message") or {}
    out = {str(frame.get("agent") or ""): "you"}
    author = str((msg.get("author") or {}).get("id") or "")
    if author:
        out[author] = str(frame.get("author_name") or "the author of the message")
    return out


def prompt_text(frame: Dict[str, Any], sent: Optional[Set[str]] = None, voice: str = "") -> str:
    """What the agent receives: one line (where, who), the list of attachments (`sent`: ids whose content comes with
    the prompt), then the same context as a Hermes agent (space description, resources, repos, Lounge rules, unseen
    messages quoted as data: the plugin's `with_context`), then the text."""
    ctx = frame.get("context") if isinstance(frame.get("context"), dict) else {}
    msg = frame.get("message") or {}
    kind = "Lounge topic" if ctx.get("kind") == "topic" else "thread"
    title = str(ctx.get("title") or "")[:200]
    who = str(frame.get("author_name") or "a human")[:100]
    # The plugin's platform_hint line on showing things, without preview_share (the bridge has none).
    head = f"[briefling {kind} \"{title}\", message from {who}. {SHOW_HINT_DOC}]\n"
    head += att.listing(frame_files(frame), sent or set(), {k: v for k, v in poster_names(frame).items() if k})
    return head + with_context(ctx, voice + reply_hint(msg) + str(msg.get("text") or ""))


# Voice notes (embedded voice, voicekit): the bridge transcribes them itself (Whisper), the agent reads the words.
VOICE_NOTE_HINT = ("[The human sent a voice note recorded in briefling: its transcript follows (their own words). "
                   "Answer what it says, in text as usual.]\n")
VOICE_NOTE_LOST = ("[The human sent a voice note recorded in briefling, but it could not be transcribed on this machine: "
                   "say so in one sentence and ask them to type it.]\n")
AUDIO_MAX = 20 * 1024 * 1024   # one voice note (the hub's file cap)
NOTES_MAX = 3                  # voice notes transcribed per turn


def voice_notes(frame: Dict[str, Any], files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The recordings of the message's author among the delivered files (`by`; the message's own on an older hub):
    another member's note is never taken as the author's words (the plugin's inbound_type)."""
    msg = frame.get("message") or {}
    author = str((msg.get("author") or {}).get("id") or "")
    own = {f.get("id") for f in (msg.get("files") or []) if isinstance(f, dict)}
    return [f for f in files if vk.is_recording(f) and ((bool(author) and f["by"] == author) if "by" in f else f.get("id") in own)]


def task_text(title: str, text: str) -> str:
    """A board task's prompt (flow): no human sent it, the flow's preamble says how it ends (the plugin's own)."""
    return f"[briefling thread \"{str(title or '')[:200]}\", board task started by the flow]\n" + FLOW_PREAMBLE + text


def off(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in ("0", "false", "no", "off")


def is_briefling_tool(title: str) -> bool:
    """A permission request about one of briefling's tools (only used for a hint: the request is refused anyway)."""
    return any(re.search(rf"(?<![A-Za-z0-9_]){n}(?![A-Za-z0-9_])", title) for n in tl.NAMES)


class HubRefused(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code = code
        self.detail = detail


def socket_dir() -> str:
    """A fresh private directory for the socket (tests, or no credentials file)."""
    return tempfile.mkdtemp(prefix="briefling-acp-")


def one_line(value: Any) -> Optional[str]:
    """The first non-blank line of a label, cut to MAX_STATUS (a status shows one line)."""
    line = next((x.strip() for x in str(value or "").splitlines() if x.strip()), "")
    return line[:MAX_STATUS] or None


def tool_label(u: Dict[str, Any], kind: str) -> Optional[str]:
    """What members see of an action. A command (`kind: execute`) never shows its title, the raw command line (an
    `AWS_SECRET_ACCESS_KEY=…` would show, and the bridge has no Hermes redactor to mask it): only the description the
    agent wrote in its input (claude-agent-acp: Bash `description`), else nothing. Read from `rawInput`, never from
    `content`, which carries the command's output once it ran."""
    if kind == "execute":
        raw = u.get("rawInput") if isinstance(u.get("rawInput"), dict) else {}
        return one_line(raw.get("description") or raw.get("command_description"))
    return one_line(u.get("title"))


class Turn:
    """One running prompt turn of a conversation: accumulates the streamed reply and relays it."""

    def __init__(self, bridge: "Bridge", thread: str):
        self.bridge, self.thread = bridge, thread
        self.msg_id = new_id()
        self.text = ""
        self.refused: List[str] = []
        self.tools: deque = deque(maxlen=MAX_ACTIVITY)
        self.tool_ids: deque = deque(maxlen=MAX_ACTIVITY)  # toolCallId of each entry of `tools`
        self.kinds: Dict[str, str] = {}  # toolCallId -> kind (an update may not repeat it)
        self.steps = 0  # every tool call of the turn (`tools` keeps only the last MAX_ACTIVITY)
        self.trailing: Optional[asyncio.Task] = None  # deferred edit of text held back by the throttle
        self.tools_at: deque = deque(maxlen=MAX_ACTIVITY)  # start (epoch ms) of each entry of `tools`: status.recentAt
        self.acted = False
        self.sent = ""  # last text relayed
        self.last_edit = 0.0
        self.since = int(time.time() * 1000)
        self.started = time.monotonic()
        self.pending_status: Optional[str] = None
        self.late: Optional[asyncio.Task] = None
        self.after_tool = False  # a tool ran since the last text: the next chunk opens a new paragraph
        self.task = False        # a board task of the flow (no human sent it)
        self.author: Optional[str] = None
        self.perm: Optional[Dict[str, str]] = None  # first refusal that blocks a task: {what, fix} (perms.py)
        self.closed = False      # the agent itself set the task's status done / blocked during this turn

    def reply(self) -> str:
        notes = "\n".join(f"_{t if t == TOOLS_HINT else REFUSED.format(title=t)}_" for t in self.refused)
        text = self.text
        if self.thread in self.bridge.speak:  # a spoken reply is owed: the 🔊 line leaves the text, kept for the end
            text, said = vk.split_spoken(text)
            if said:
                self.bridge.speak[self.thread] = said
        return (text.strip() + ("\n\n" + notes if notes else "")).strip()

    async def flush(self, force: bool = False) -> None:
        body = self.reply()[:MAX_TEXT]
        if not body or body == self.sent:
            return
        wait = EDIT_EVERY_S - (time.monotonic() - self.last_edit)
        if not force and wait > 0:  # held back: sent when the window ends, never left frozen mid-word
            if self.trailing is None:
                self.trailing = asyncio.create_task(self._trailing(wait))
            return
        self.sent, self.last_edit = body, time.monotonic()
        await self.bridge.send({"type": "message.final", "thread": self.thread, "msg_id": self.msg_id, "text": body,
                                "rev": self.bridge.next_rev()})

    async def _trailing(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self.trailing = None
        if self.bridge.turns.get(self.thread) is self:
            await self.flush(force=True)

    async def status(self, text: Optional[str]) -> None:
        early = STATUS_AFTER_S - (time.monotonic() - self.started)
        if early > 0:  # too close to turn.started: send the latest one when the delay is over
            self.pending_status = text
            if self.late is None:
                self.late = asyncio.create_task(self._late_status(early))
            return
        await self._send_status(text)

    async def _late_status(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if self.bridge.turns.get(self.thread) is self:
            await self._send_status(self.pending_status)

    async def _send_status(self, text: Optional[str]) -> None:
        await self.bridge.send({"type": "status", "thread": self.thread, "text": text, "rev": self.bridge.next_rev(),
                                "since": self.since, **({"steps": self.steps} if self.steps else {}),
                                **({"recent": list(self.tools), "recentAt": list(self.tools_at)} if self.tools else {})})

    async def on_update(self, u: Dict[str, Any]) -> None:
        kind = u.get("sessionUpdate")
        if kind == "agent_message_chunk":
            c = u.get("content") or {}
            if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str):
                # Narration on both sides of a tool call would otherwise fuse (« …existant.Le travail avance »).
                if self.after_tool and self.text and not self.text.endswith("\n") and not c["text"].startswith("\n"):
                    self.text += "\n\n"
                self.after_tool = False
                self.text += c["text"]
                await self.flush()
        elif kind == "tool_call":
            await self.flush(force=True)  # the text so far goes out before the action, not after it
            self.acted = True
            self.after_tool = True
            self.steps += 1
            tk, cid = str(u.get("kind") or ""), str(u.get("toolCallId") or "")
            self.kinds[cid] = tk
            title = tool_label(u, tk) or ("Terminal" if tk == "execute" else tk or "tool")
            self.tools.append(title)
            self.tool_ids.append(cid)
            self.tools_at.append(int(time.time() * 1000))
            await self.status(title)
        elif kind == "tool_call_update" and ("title" in u or "rawInput" in u):
            # claude-agent-acp sends `tool_call` before the input streams in (« Terminal », « Preparing file… »),
            # then the real title in an update of the same toolCallId: rename that entry, never add one. A command's
            # description comes later still, in an update with `rawInput` only (an unchanged title is left out).
            cid = str(u.get("toolCallId") or "")
            if not cid or cid not in self.tool_ids:
                return
            tk = str(u.get("kind") or self.kinds.get(cid) or "")
            self.kinds[cid] = tk
            title = tool_label(u, tk)
            i = list(self.tool_ids).index(cid)
            if title and self.tools[i] != title:
                self.tools[i] = title
                await self.status(self.tools[-1])

    async def on_permission(self, p: Dict[str, Any]) -> Optional[str]:
        selected = await self.bridge.ask_permission(self, p)
        if selected is not None:
            return selected
        tc = p.get("toolCall") if isinstance(p.get("toolCall"), dict) else {}
        title = str(tc.get("title") or tc.get("kind") or "a tool call")[:MAX_STATUS]
        tool = is_briefling_tool(title)
        kind, what = perms.refused_of(p, tool)
        if kind == "shell":   # a command's title is its command line (claude-agent-acp): only its program is shown
            title = what
        logger.warning("permission refused in thread %s: %s", self.thread, title)
        self.refused.append(title)
        if tool and TOOLS_HINT not in self.refused:
            self.refused.append(TOOLS_HINT)
        if self.task and self.perm is None:   # a command, an edit or briefling's tools: the task cannot go on alone
            if kind != "tool":
                self.perm = {"what": what, "fix": perms.fix_line(perms.agent_of(self.bridge.command), kind, what)}
        await self.flush(force=True)


@dataclass
class Approval:
    turn: Turn
    session: str
    ask_id: str
    answer: asyncio.Future
    cancelled: bool = False


SF_READ_MAX = 100 * 1024 * 1024  # a shared file read for space_file_put: the hub's biggest cap (protocol/frames.ts maxFileBytes)


class Bridge:
    def __init__(self, env: Dict[str, str], command: List[str], cwd: str, state_path: Optional[str] = None,
                 socket_path: Optional[str] = None, mcp_port: Optional[int] = None, mcp_host: str = "127.0.0.1",
                 update_path: Optional[str] = None, mcp_tcp: Optional[bool] = None, flow_dir: Optional[str] = None):
        self.ws_url = env.get("BRIEFLING_WS_URL", "")
        self.token_url = env.get("BRIEFLING_TOKEN_URL", "")
        self.client_id = env.get("BRIEFLING_CLIENT_ID", "")
        self.client_secret = env.get("BRIEFLING_CLIENT_SECRET", "")
        self.allowed: Set[str] = {u.strip() for u in env.get("BRIEFLING_ALLOWED_USERS", "").split(",") if u.strip()}
        if not all((self.ws_url, self.token_url, self.client_id, self.client_secret)):
            raise ValueError("incomplete config: run `join` first (BRIEFLING_WS_URL/TOKEN_URL/CLIENT_ID/CLIENT_SECRET)")
        if not self.allowed:
            logger.warning("BRIEFLING_ALLOWED_USERS is empty: every message will be dropped")
        self.agent = AcpAgent(command, cwd)
        self.cwd = cwd
        self.command = command
        self.state_path = state_path
        self.sessions: Dict[str, str] = self._load_state()  # thread -> ACP sessionId
        self.loaded: Set[str] = set()  # sessions known to the current agent process
        self.agent_pid: Optional[int] = None
        self.turns: Dict[str, Turn] = {}
        self.approvals_enabled = env.get("BRIEFLING_ACP_APPROVALS", "").strip().lower() not in ("0", "false", "no", "off")
        self.approvals: Dict[str, Approval] = {}
        self.locks: Dict[str, asyncio.Lock] = {}
        self.stop_by: Dict[str, str] = {}
        self.tasks: Set[asyncio.Task] = set()
        self.seen: "OrderedDict[str, None]" = OrderedDict()
        self.session: Optional[aiohttp.ClientSession] = None
        self.ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self.send_lock = asyncio.Lock()
        self.token: Optional[str] = None
        self.token_exp = 0.0
        self.rev = 0
        self.last_turn_at: Dict[str, int] = {}
        self.running = False
        # Self-update (selfupdate.py): on unless BRIEFLING_ACP_AUTO_UPDATE=0; update_path = its record (None = off).
        self.update_path = update_path
        self.auto_update = update_path is not None and selfupdate.enabled(env.get(selfupdate.OFF_ENV))
        self.install: Optional[selfupdate.Install] = None
        self.updated_from = os.environ.pop(selfupdate.FROM_ENV, "") or None
        self.update_task: Optional[asyncio.Task] = None
        self.restart = False   # a release is installed: run() returns and the caller re-executes the bridge
        self.in_flight = 0     # turns delivered and not ended yet (waiting on their conversation's lock included)
        self.connected = asyncio.Event()
        self.waiting: Dict[str, asyncio.Future] = {}  # client_id -> hub answer to a tool frame
        self.socket_path = socket_path
        self.socket_server: Optional[asyncio.AbstractServer] = None
        # Windows: loopback TCP + key instead of the Unix socket (None = by platform; True on Unix for the tests).
        self.mcp_tcp = sys.platform == "win32" if mcp_tcp is None else mcp_tcp
        self.socket_key = ""
        self.tokens: Dict[str, str] = {}  # MCP token -> thread (this process only: a restart issues new ones)
        self.thread_token: Dict[str, str] = {}
        self.mcp_port = mcp_port   # HTTP MCP server on 127.0.0.1 (None = off; 0 = any free port, tests)
        self.mcp_host = mcp_host   # the host name the agent uses to reach it (sbx: host.docker.internal)
        self.mcp_runner: Optional[web.AppRunner] = None
        self._warned_no_http = False
        # Flow (the plugin's flowrunner.py, by symlink): the board engine for this agent in board-driven spaces. A task
        # = a turn in the issue thread's session, prompted by the flow (no human); its stopReason ends it, then a tick
        # at once. flow_dir = its state (None = off); BRIEFLING_FLOW = optional settings file, BRIEFLING_FLOW_AUTO=0 =
        # only that file's entries (no host made on the hub's `flow.pilot true`). ACP reports no cost: the caps that
        # hold are the config's tasks per day (max_events_per_day) and runs per task, not the cost ones.
        # Embedded voice (voicekit, BRIEFLING_VOICE_MODE: embedded by default, off; « hermes » means off here):
        # voice notes transcribed by the bridge, the 🔊 summary spoken after the turn. Installed at the first note.
        self.voice_mode = vk.mode(env, bridge=True)
        self.voice_env = env
        self.voice: Optional[vk.Voice] = None
        self.speak: Dict[str, Optional[str]] = {}  # thread -> 🔊 summary seen in this turn (None = owed, not seen)
        self.thread_space: Dict[str, str] = {}  # thread -> its space (deliver, flow task)
        self.mails_off: Set[str] = set()        # threads whose space has the « exchanges » module off (deliver context)
        self.files_on: Set[str] = set()         # threads whose space has the « files » module on (deliver context)
        self.flow_lock = asyncio.Lock()          # the hub's flow frames, handled one at a time in arrival order
        self.flow: Optional[FlowRunner] = None
        if flow_dir is not None:
            self.flow = FlowRunner(
                FlowGateway(send=self.send, request=self._flow_request, inject=self._flow_inject,
                            turn_running=lambda t: t in self.turns,
                            turn_since=lambda t: self.turns[t].since // 1000 if t in self.turns else 0,
                            connected=self.connected, running=lambda: self.running),
                env.get("BRIEFLING_FLOW", ""), not off(env.get("BRIEFLING_FLOW_AUTO")), lambda: Path(flow_dir), name="bridge")

    # -- state ----------------------------------------------------------------------

    def _load_state(self) -> Dict[str, str]:
        if not self.state_path or not os.path.exists(self.state_path):
            return {}
        try:
            with open(self.state_path) as f:
                data = json.load(f)
            return {k: v for k, v in data.get("sessions", {}).items() if isinstance(k, str) and isinstance(v, str)}
        except (OSError, ValueError, AttributeError):
            return {}

    def _save_state(self) -> None:
        if not self.state_path:
            return
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"sessions": self.sessions}, f)
        os.replace(tmp, self.state_path)

    def next_rev(self) -> int:
        self.rev = max(self.rev + 1, int(time.time() * 1000))
        return self.rev

    def turn_at(self, thread: str) -> int:
        at = max(int(time.time() * 1000), self.last_turn_at.get(thread, 0) + 1)
        self.last_turn_at[thread] = at
        return at

    # -- hub connection ---------------------------------------------------------------

    async def access_token(self) -> str:
        if self.token and time.time() < self.token_exp - TOKEN_MARGIN_S:
            return self.token
        basic = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
        async with self.session.post(self.token_url, data={"grant_type": "client_credentials", "scope": SCOPE},
                                     headers={"Authorization": f"Basic {basic}"}, proxy=proxy_for(self.token_url),
                                     timeout=aiohttp.ClientTimeout(total=15)) as r:
            if r.status != 200:
                raise RuntimeError(f"token endpoint HTTP {r.status}")  # body may echo the request: not logged
            body = await r.json()
        self.token = body["access_token"]
        self.token_exp = time.time() + int(body.get("expires_in", 3600))
        return self.token

    async def send(self, frame: Dict[str, Any]) -> bool:
        ws = self.ws
        if ws is None or ws.closed:
            return False
        async with self.send_lock:
            try:
                await ws.send_str(json.dumps({"v": PROTOCOL_VERSION, **frame}))
                return True
            except Exception as e:
                logger.warning("send to hub failed: %s", type(e).__name__)
                return False

    async def run(self) -> None:
        self.running = True
        try:  # fail fast on the operator's terminal (not logged in, wrong command) rather than at the first message
            await self.agent.ensure_started()
        except (AcpError, OSError) as e:
            await asyncio.sleep(0.2)  # let the stderr reader catch the agent's own explanation
            logger.error("the agent command failed to start: %s. Its stderr: %s", e, self.agent.stderr_tail.strip()[-800:] or "-")
            await self.agent.stop()
            raise SystemExit(1)
        await self._start_socket()
        try:
            await self._start_http()
        except OSError as e:
            logger.error("cannot serve briefling's MCP tools on 127.0.0.1:%s: %s", self.mcp_port, e)
            await self.close()
            raise SystemExit(1)
        self.session = aiohttp.ClientSession()
        if self.flow is not None:
            self.flow.start()
        backoff = 0
        try:
            while self.running:
                opened = time.monotonic()
                try:
                    token = await self.access_token()
                    self.ws = await self.session.ws_connect(self.ws_url, protocols=(PROTOCOL, token), heartbeat=None,
                                                            proxy=proxy_for(self.ws_url),
                                                            timeout=aiohttp.ClientWSTimeout(ws_close=10))
                    if self.ws.protocol != PROTOCOL:
                        raise RuntimeError(f"hub did not accept the {PROTOCOL} subprotocol")
                    await self.send({"type": "subscribe", "bridge": await self.bridge_report()})
                    logger.info("connected to the hub")
                    self.connected.set()
                    await self._read_loop(opened)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # network, 401/403 at handshake, token endpoint
                    logger.warning("hub connection error: %s", type(e).__name__)
                finally:
                    self._cancel_approvals()
                    self.connected.clear()
                    if self.ws is not None and not self.ws.closed:
                        await self.ws.close()
                if not self.running:
                    break
                if time.monotonic() - opened > 60:
                    backoff = 0
                await asyncio.sleep(RECONNECT_BACKOFF[min(backoff, len(RECONNECT_BACKOFF) - 1)])
                backoff += 1
        finally:
            await self.close()

    async def close(self) -> None:
        self.running = False
        self._cancel_approvals()
        if self.flow is not None:
            self.flow.stop()
        for t in list(self.tasks):
            t.cancel()
        if self.voice is not None:  # the warm voice worker never outlives the bridge
            self.voice.stop()
        await self.agent.stop()
        if self.socket_server is not None:
            self.socket_server.close()
            self.socket_server = None
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass
        if self.mcp_runner is not None:
            await self.mcp_runner.cleanup()
            self.mcp_runner = None
        if self.ws is not None and not self.ws.closed:
            await self.ws.close()
        if self.session:
            await self.session.close()
            self.session = None

    async def _read_loop(self, opened: float) -> None:
        next_ping = time.monotonic() + PING_EVERY_S
        while self.running:
            if time.monotonic() - opened > RECYCLE_AFTER_S:
                logger.info("recycling the hub connection before the 2 h limit")
                return
            try:
                msg = await self.ws.receive(timeout=max(1.0, next_ping - time.monotonic()))
            except asyncio.TimeoutError:
                await self.send({"type": "ping"})
                next_ping = time.monotonic() + PING_EVERY_S
                continue
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    frame = json.loads(msg.data)
                except ValueError:
                    continue
                if isinstance(frame, dict):
                    self.on_frame(frame)
            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR,
                              aiohttp.WSMsgType.CLOSING):
                return

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    def on_frame(self, frame: Dict[str, Any]) -> None:
        kind = frame.get("type")
        if kind == "deliver":
            self.on_deliver(frame)
        elif kind == "turn.stop":
            self._spawn(self.on_stop(frame))
        elif kind == "subscribed":
            if frame.get("denied"):
                logger.warning("hub refused spaces: %s", ",".join(map(str, frame["denied"])))
            self.on_release(frame.get("release"))
            if self.flow is not None:   # a new connection: nobody pilots until the hub's flow.pilot says so
                self.flow.unpilot_all()
                self._spawn(self._flow_frame(frame))
        elif kind in ("flow.config", "flow.pause", "flow.wake", "flow.pilot"):
            if self.flow is not None:
                self._spawn(self._flow_frame(frame))
        elif kind == "release":  # pushed by the hub right after a deploy
            self.on_release(frame.get("release"))
        elif kind in ("ack", "upload.ready", "action.result", "memory.result", "introspect.result", "history.result", "agentcard.result", "radar.edited", "skill.result", "skill.proposed", "doc.result", "doc.text", "memory.proposed", "files.urls", "spacefile.item", "spacefile.list", "spacefile.link",
                      "flow.result", "board.items", "board.written", "flow.switched", "applet.list", "mail.imported", "exchange.read"):
            fut = self.waiting.pop(str(frame.get("client_id")), None)
            if fut and not fut.done():
                fut.set_result(frame)
        elif kind == "error":
            for approval in self.approvals.values():
                if approval.ask_id == frame.get("ref") and not approval.answer.done():
                    approval.answer.set_result(False)
            fut = self.waiting.pop(str(frame.get("ref")), None)
            if fut and not fut.done():
                fut.set_exception(HubRefused(str(frame.get("code") or "error"), str(frame.get("detail") or "")[:400]))
            logger.warning("hub error: %s %s", frame.get("code"), str(frame.get("detail") or "")[:200])

    # -- turns ------------------------------------------------------------------------

    def on_deliver(self, frame: Dict[str, Any]) -> None:
        msg = frame.get("message") or {}
        thread, msg_id = frame.get("thread"), msg.get("id")
        if not (isinstance(thread, str) and ID_RE.match(thread) and isinstance(msg_id, str) and msg.get("text")):
            return
        key = f"{msg_id}@{msg.get('edited')}" if msg.get("edited") else msg_id
        if key in self.seen:
            return
        self.seen[key] = None
        while len(self.seen) > DEDUP_KEEP:
            self.seen.popitem(last=False)
        author = str((msg.get("author") or {}).get("id") or "")
        if isinstance(frame.get("space"), str) and ID_RE.match(frame["space"]):
            self.thread_space[thread] = frame["space"]
        ctx = frame.get("context") if isinstance(frame.get("context"), dict) else {}
        if ctx.get("exchanges") is False:  # the space's « exchanges » module is off: no mail tools listed
            self.mails_off.add(thread)
        else:
            self.mails_off.discard(thread)
        if ctx.get("files") is True:  # the space's « files » module is on: the shared files tools are listed
            self.files_on.add(thread)
        else:
            self.files_on.discard(thread)
        if author not in self.allowed:
            logger.warning("message dropped in %s: author not in BRIEFLING_ALLOWED_USERS", thread)
            return
        ask = msg.get("ask") if isinstance(msg.get("ask"), dict) else {}
        ask_id = ask.get("id")
        if msg.get("type") == "answer" and isinstance(ask_id, str) and ask_id.startswith(PERMISSION_PREFIX):
            approval = self.approvals.get(thread)
            if (approval is not None and approval.ask_id == ask_id and not approval.answer.done()
                    and (msg.get("author") or {}).get("kind") == "human" and not msg.get("edited")):
                approval.answer.set_result(msg.get("text") == "Approve")
            return  # Late, duplicate and foreign approval answers never start a new prompt.
        self._cancel_approvals(thread)
        self.in_flight += 1
        self._spawn(self.run_turn(thread, frame))

    async def _session_for(self, thread: str) -> str:
        await self.agent.ensure_started()
        if self.agent.proc.pid != self.agent_pid:  # a new process: it knows none of the sessions yet
            self.agent_pid, self.loaded = self.agent.proc.pid, set()
        sid = self.sessions.get(thread)
        if sid and (sid in self.loaded or await self.agent.load_session(sid, self.mcp_servers(thread))):
            self.loaded.add(sid)
            return sid
        sid = await self.agent.new_session(self.mcp_servers(thread))
        self.sessions[thread] = sid
        self.loaded.add(sid)
        self._save_state()
        return sid

    async def run_turn(self, thread: str, frame: Optional[Dict[str, Any]], task: Optional[tuple] = None) -> None:
        """One prompt turn: a human's message (`frame`), or a board task of the flow (`task` = (title, text))."""
        lock = self.locks.setdefault(thread, asyncio.Lock())
        async with lock:  # one turn at a time per conversation; a message sent meanwhile waits its turn
            turn = Turn(self, thread)
            turn.task = task is not None
            if frame and (frame.get("message", {}).get("author") or {}).get("kind") == "human":
                turn.author = frame["message"]["author"].get("id")
            self.turns[thread] = turn
            self.stop_by.pop(thread, None)
            await self.send({"type": "turn.started", "thread": thread, "at": self.turn_at(thread)})
            reason = "end_turn"
            try:
                sid = await self._session_for(thread)
                files = frame_files(frame) if frame else []
                blocks, sent = await att.prompt_blocks(self.session, files, self.agent.capabilities.get("promptCapabilities") or {},
                                                       self.ws_url, proxy_for) if files else ([], set())
                self.speak.pop(thread, None)
                heard = await self._hear(thread, frame, files) if frame and self.voice_mode == "embedded" else ""
                text = task_text(*task) if task else prompt_text(frame, sent, heard)
                reason = await self.agent.prompt(sid, text, turn.on_update, turn.on_permission, blocks)
            except (AcpError, OSError) as e:
                logger.warning("turn failed in %s: %s", thread, e)
                if self.agent.stderr_tail:
                    logger.warning("agent stderr (last lines): %s", self.agent.stderr_tail[-800:])
                reason = None
                turn.text += ("\n\n" if turn.text else "") + agent_down(self.command, type(e).__name__ if isinstance(e, OSError) else str(e)[:200])
            except Exception:
                logger.exception("turn crashed in %s", thread)
                reason = None
                turn.text += "\n\n(the bridge failed during this turn; see its log)"
            finally:
                self._cancel_approvals(thread)
                stopped = self.stop_by.pop(thread, None) is not None
                if reason and reason not in ("end_turn", "cancelled") and not turn.text.strip():
                    turn.text = NO_REPLY.format(reason=reason)
                await turn.flush(force=True)
                self.turns.pop(thread, None)
                self._say_later(thread)
                if turn.late:
                    turn.late.cancel()
                if turn.trailing:
                    turn.trailing.cancel()
                self.in_flight -= 1
                await self.send({"type": "turn.ended", "thread": thread, "at": self.turn_at(thread),
                                 **({"stopped": True, "acted": turn.acted} if stopped else {})})
                if self.flow is not None:   # ACP gives no usage: the flow counts tasks, never a cost
                    if turn.perm is not None:
                        await self._flow_blocked(thread, turn)
                    self.flow.turn_ended(thread, self.thread_space.get(thread), task is not None, None)

    # -- embedded voice (voicekit) -------------------------------------------------------

    def _voice_kit(self) -> "vk.Voice":
        if self.voice is None:
            self.voice = vk.Voice(env=self.voice_env)
        return self.voice

    async def _notice(self, thread: str, text: str) -> None:
        await self.send({"type": "message.final", "thread": thread, "msg_id": new_id(), "text": text,
                         "rev": self.next_rev(), "notice": True})

    async def _hear(self, thread: str, frame: Dict[str, Any], files: List[Dict[str, Any]]) -> str:
        """The author's voice notes as text for the prompt (hint + transcripts), each echoed in the thread as
        `🎙️ "…"` (the client shows it as a transcript); "" when there is none. « Reply by voice » owes a 🔊 line."""
        notes = [f for f in voice_notes(frame, files) if att.url_ok(f.get("url"), self.ws_url)][:NOTES_MAX]
        if not notes or self.session is None:
            return ""
        voice = self._voice_kit()
        if not voice.installed():
            await self._notice(thread, vk.INSTALLING)
        heard: List[str] = []
        for f in notes:
            data = await att.download(self.session, f["url"], AUDIO_MAX, proxy_for(f["url"]))
            if data is None:
                continue
            fd, path = tempfile.mkstemp(prefix="briefling-note-", suffix=os.path.splitext(str(f.get("name")))[1])
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                words = await voice.transcribe(path)
            except vk.VoiceError as e:
                logger.warning("voice note not transcribed in %s: %s", thread, e)
                await self._notice(thread, vk.failed_line(e).replace("No audio note", "Voice note not transcribed"))
                break
            finally:
                os.unlink(path)
            if words:
                heard.append(words)
                await self.send({"type": "message.final", "thread": thread, "msg_id": new_id(),
                                 "text": f"🎙️ \"{words[:MAX_TEXT - 10]}\"", "rev": self.next_rev()})
        if not heard:
            return VOICE_NOTE_LOST
        owed = vk.wants_voice(notes)
        if owed:
            self.speak[thread] = None
        return (VOICE_NOTE_HINT + (vk.reply_hint("embedded") if owed else "")
                + "".join(f"[Transcript of the voice note]: {w}\n" for w in heard))

    def _say_later(self, thread: str) -> None:
        said = self.speak.pop(thread, None)
        if said:
            self._spawn(self._say(thread, said))

    async def _say(self, thread: str, said: str) -> None:
        """The 🔊 summary as an audio note, posted after the turn's text (the client plays it, in or out of a turn)."""
        voice = self._voice_kit()
        if not voice.installed():
            await self._notice(thread, vk.INSTALLING)
        path = None
        try:
            path = await voice.speak(said)
            fid = await self._upload(thread, path, vk.spoken_name(), "audio/wav")
            if fid:
                await self.send({"type": "message.final", "thread": thread, "msg_id": new_id(), "text": " ",
                                 "rev": self.next_rev(), "files": [fid]})
        except vk.VoiceError as e:
            logger.warning("spoken reply failed in %s: %s", thread, e)
            await self._notice(thread, vk.failed_line(e))
        finally:
            if path:
                os.unlink(path)

    async def _upload(self, thread: str, path: str, name: str, mime: str) -> Optional[str]:
        """A local file into the thread's space through the hub's presigned S3 form (the plugin's _upload)."""
        try:
            return await self._upload_or_raise(thread, path, name, mime)
        except (HubRefused, ConnectionError, asyncio.TimeoutError, aiohttp.ClientError, KeyError, TypeError) as e:
            logger.warning("upload failed: %s", type(e).__name__)
            return None

    async def _upload_or_raise(self, thread: str, path: Optional[str], name: str, mime: str, data: Optional[bytes] = None) -> str:
        """_upload's work, raising: HubRefused (the hub's code, file_not_uploaded when S3 refuses), ConnectionError.
        The bytes come from `path`, or from `data` when it is given (a document's text, document_write)."""
        space = self.thread_space.get(thread)
        if not space or self.session is None:
            raise ConnectionError("hub not connected")
        size = len(data) if data is not None else os.path.getsize(path or "")
        ready = await self.request({"type": "upload", "space": space, "name": name, "mime": mime, "size": size})
        post = ready["post"]
        form = aiohttp.FormData()
        for k, v in (post.get("fields") or {}).items():
            form.add_field(k, v)
        with (open(path or "", "rb") if data is None else nullcontext(data)) as body:
            form.add_field("file", body, filename=name, content_type=mime)  # must be the last field
            async with self.session.post(post["url"], data=form, proxy=proxy_for(post["url"]),
                                         timeout=aiohttp.ClientTimeout(total=120)) as r:
                if r.status not in (200, 201, 204):
                    logger.warning("S3 upload failed: %s", r.status)
                    raise HubRefused("file_not_uploaded")
        return str(ready["file"]["id"])

    async def on_stop(self, frame: Dict[str, Any]) -> None:
        thread, by = frame.get("thread"), str(frame.get("by") or "")
        if not (isinstance(thread, str) and ID_RE.match(thread)):
            return
        if by not in self.allowed:
            logger.warning("stop ignored in %s: author not in BRIEFLING_ALLOWED_USERS", thread)
            return
        turn, sid = self.turns.get(thread), self.sessions.get(thread)
        if turn is None or sid is None:
            return  # the turn already ended
        self.stop_by[thread] = by
        await self.agent.cancel(sid)

    # -- one-shot human approvals ----------------------------------------------------

    def _cancel_approvals(self, thread: Optional[str] = None) -> None:
        for tid, approval in self.approvals.items():
            if thread is None or tid == thread:
                approval.cancelled = True
                if not approval.answer.done():
                    approval.answer.set_result(False)

    async def ask_permission(self, turn: Turn, params: Dict[str, Any]) -> Optional[str]:
        """A card answers this exact in-memory ACP request, never a new prompt or a persistent allow rule."""
        thread = turn.thread
        sid = self.sessions.get(thread)
        once = allow_once_option(params.get("options"))
        tc = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
        if (not self.approvals_enabled or turn.task or turn.author not in self.allowed or once is None
                or not isinstance(tc.get("toolCallId"), str) or not tc["toolCallId"]
                or not sid or params.get("sessionId") != sid or self.turns.get(thread) is not turn
                or thread in self.approvals or not self.connected.is_set()):
            return None
        ask_id = PERMISSION_PREFIX + new_id()
        approval = Approval(turn, sid, ask_id, asyncio.get_running_loop().create_future())
        self.approvals[thread] = approval
        summary = perms.approval_summary(params)
        question = (summary + "\n\nApprove this pending tool call once? This does not change the agent's permissions.\n"
                    "Only the tool or program is shown here. Arguments and command chains stay on the agent host: "
                    "review the full action there before approving if unsure.\n"
                    "This request expires in 5 minutes. Deny if you did not request it.")
        outcome = "Permission request cancelled."
        try:
            await turn.flush(force=True)
            if not await self.send({"type": "ask", "thread": thread, "ask_id": ask_id, "client_id": ask_id,
                                    "q": question, "options": ["Approve", "Deny"]}):
                logger.warning("permission card not sent in thread %s", thread)
                return None
            logger.info("permission approval requested in thread %s (%s)", thread, ask_id)
            try:
                approved = await asyncio.wait_for(approval.answer, PERMISSION_TIMEOUT_S)
            except asyncio.TimeoutError:
                outcome = "Permission request expired."
                logger.warning("permission approval expired in thread %s", thread)
                return None
            if (approved is True and not approval.cancelled and self.turns.get(thread) is turn and self.sessions.get(thread) == sid
                    and self.connected.is_set() and thread not in self.stop_by):
                outcome = "Permission approved once."
                logger.info("permission approved once in thread %s (%s)", thread, ask_id)
                return once
            outcome = "Permission not approved."
            return None
        finally:
            if self.approvals.get(thread) is approval:
                self.approvals.pop(thread)
            if not approval.answer.done():
                approval.answer.cancel()
            await self.send({"type": "message.final", "thread": thread, "msg_id": ask_id,
                             "text": summary + "\n\n" + outcome, "rev": self.next_rev()})

    # -- briefling's tools (MCP server <-> Unix socket <-> hub) -------------------------

    def mcp_servers(self, thread: str) -> List[Dict[str, Any]]:
        """The MCP server declared in session/new|load for this conversation: this package's `mcp` subcommand, with
        the socket path and this conversation's token in its environment (ACP stdio server, mandatory for agents);
        or, with `--mcp-port` and an agent that takes HTTP servers, the bridge's own HTTP server, token in a header."""
        if self.socket_server is None:
            return []
        token = self.thread_token.get(thread)
        if token is None:
            token = secrets.token_urlsafe(32)
            self.thread_token[thread], self.tokens[token] = token, thread
        if self.mcp_runner is not None:
            if (self.agent.capabilities.get("mcpCapabilities") or {}).get("http"):
                return [{"type": "http", "name": MCP_SERVER, "url": f"http://{self.mcp_host}:{self.mcp_port}{mcp_http.PATH}",
                         "headers": [{"name": "Authorization", "value": f"Bearer {token}"}]}]
            if not self._warned_no_http:
                self._warned_no_http = True
                logger.warning("--mcp-port: the agent does not advertise MCP over HTTP (mcpCapabilities.http): "
                               "declaring the local stdio server instead")
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return [{"name": MCP_SERVER, "command": sys.executable, "args": ["-m", "briefling_acp", "mcp"],
                 "env": [{"name": SOCKET_ENV, "value": self.socket_path}, {"name": TOKEN_ENV, "value": token},
                         {"name": "PYTHONPATH", "value": pkg_parent}]}]

    async def _start_socket(self) -> None:
        if self.socket_path is None:
            self.socket_path = os.path.join(socket_dir(), "mcp.sock")
        d = os.path.dirname(self.socket_path)
        os.makedirs(d, mode=0o700, exist_ok=True)
        os.chmod(d, 0o700)  # macOS ignores a socket's own mode: the directory is the gate
        try:
            os.unlink(self.socket_path)  # left by a previous run
        except FileNotFoundError:
            pass
        if self.mcp_tcp:
            await self._start_tcp()
            return
        old = os.umask(0o177)
        try:
            self.socket_server = await asyncio.start_unix_server(self._on_socket, path=self.socket_path,
                                                                 limit=SOCKET_LINE_MAX)
        finally:
            os.umask(old)
        os.chmod(self.socket_path, 0o600)

    async def _start_tcp(self) -> None:
        """The Unix socket's stand-in: 127.0.0.1 on a free port, and at the socket's path a file {port, key} that only
        this user can read (private directory; Windows: the user profile's own ACL). Any local process can open the port,
        so every call must carry the key, the token-less fallback included."""
        self.socket_key = secrets.token_urlsafe(32)
        self.socket_server = await asyncio.start_server(self._on_socket, "127.0.0.1", 0, limit=SOCKET_LINE_MAX)
        port = self.socket_server.sockets[0].getsockname()[1]
        tmp = self.socket_path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"port": port, "key": self.socket_key}, f)
        os.replace(tmp, self.socket_path)

    # -- self-update (selfupdate.py) ----------------------------------------------------

    async def bridge_report(self) -> Dict[str, Any]:
        """`subscribe.bridge`: this version, why it will not update by itself, and the version it was updated from
        (first connection after a self-update only: the hub posts one notice)."""
        # tools: the briefling tools this bridge gives its agent (protocol/agentcaps.ts: Settings › Agents, warnings)
        out: Dict[str, Any] = {"version": __version__, "tools": sorted(tl.NAMES)}
        if self.update_path is not None:
            if self.install is None:
                self.install = await asyncio.get_running_loop().run_in_executor(None, selfupdate.Install.here)
            why = selfupdate.blocked(self.install, self.auto_update, __version__, selfupdate.read_state(self.update_path))
            if why:
                out["update"] = why
        if self.updated_from:
            out["updated_from"], self.updated_from = self.updated_from, None
        if self.flow is not None:   # who briefling pilots by default (docs/design-flow.md § 14-15), as the plugin says it
            no_uns = self.flow.no_uns()
            if no_uns:
                out["no_uns"] = no_uns
            if self.flow.auto:
                out["flow_auto"], out["uns"] = True, self.flow.uns()
        return out

    def on_release(self, release: Any) -> None:
        rel = selfupdate.valid_release(release)
        if not self.auto_update or rel is None or not selfupdate.is_newer(rel["version"], __version__):
            return
        if self.update_task is not None and not self.update_task.done():
            return  # one at a time
        self.update_task = asyncio.create_task(self._self_update(rel))

    async def _self_update(self, rel: Dict[str, str]) -> None:
        loop = asyncio.get_running_loop()
        if self.install is None:
            self.install = await loop.run_in_executor(None, selfupdate.Install.here)
        ok = await loop.run_in_executor(None, selfupdate.apply, self.install, rel, __version__, self.update_path)
        if not ok:
            return
        while self.running and (self.in_flight or self.turns):
            await asyncio.sleep(UPDATE_IDLE_POLL_S)
        if not self.running:
            return
        logger.info("restarting into bridge %s", rel["version"])
        self.restart, self.running = True, False
        if self.ws is not None and not self.ws.closed:
            await self.ws.close()  # ends the read loop; run() then closes the rest and returns

    async def _start_http(self) -> None:
        """The HTTP MCP server (`--mcp-port`): loopback only, whatever the host name the agent is given."""
        if self.mcp_port is None:
            return
        runner = web.AppRunner(mcp_http.app(lambda tok: self.tokens.get(tok), self.tool_call,
                                            lambda tok: self.shown(self.tokens.get(tok))), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", self.mcp_port)
        try:
            await site.start()
        except OSError:
            await runner.cleanup()
            raise
        self.mcp_runner = runner
        self.mcp_port = site._server.sockets[0].getsockname()[1]
        logger.info("briefling's MCP tools also served on http://127.0.0.1:%s%s (agent URL host: %s)",
                    self.mcp_port, mcp_http.PATH, self.mcp_host)

    async def _on_socket(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), 10)
            try:
                req = json.loads(line)
            except ValueError:
                req = None
            if not isinstance(req, dict):
                res = {"ok": False, "error": "bad_request"}
            elif self.socket_key and not secrets.compare_digest(str(req.get("key") or ""), self.socket_key):
                res = {"ok": False, "error": "forbidden", "detail": "wrong bridge key"}
            elif req.get("list") is True:  # tools/list of the stdio server: which optional tools this conversation gets
                res = {"ok": True, **self.shown(self._thread_of(str(req.get("token") or "")))}
            else:
                res = await self.tool_call(req)
            writer.write((json.dumps(res, ensure_ascii=False) + "\n").encode())
            await writer.drain()
        except (asyncio.TimeoutError, ConnectionError, asyncio.LimitOverrunError, ValueError):
            pass
        finally:
            writer.close()

    def mails_on(self, thread: Optional[str]) -> bool:
        """The mail tools for this conversation: unless its last deliver said the space's exchanges module is off."""
        return thread is None or thread not in self.mails_off

    def shown(self, thread: Optional[str]) -> Dict[str, bool]:
        """The optional tools of this conversation (tools.mcp_tools' flags): the mail tools unless its space's exchanges
        module is off, the shared files tools only when its files module is on."""
        return {"mails": self.mails_on(thread), "files": thread is not None and thread in self.files_on}

    def _thread_of(self, token: str) -> Optional[str]:
        if token:
            return self.tokens.get(token)
        # Server declared in the agent's own config (no token): only unambiguous with exactly one turn running.
        running = list(self.turns)
        return running[0] if len(running) == 1 else None

    async def tool_call(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """One call from the MCP server: check token, turn and arguments, send the frame, shape the hub's answer."""
        tool, args, token = req.get("tool"), req.get("args"), str(req.get("token") or "")
        if tool == tl.td.PASS_TOOL:  # a hub pass's result: the kind is the tool from here on (builder, errors, result)
            kind, data, perr = tl.td.pass_args(args, tl.PASS_KINDS)
            if perr:
                return tl.bad_args(kind or tool, perr)
            tool, args = kind, data
        if (tool not in tl.BUILD and tool not in tl.FLOW_CALLS) or not isinstance(args, dict):
            return {"ok": False, "error": "bad_request", "detail": "unknown tool"}
        thread = self._thread_of(token)
        if thread is None:
            if token:
                return {"ok": False, "error": "forbidden", "detail": "unknown token: restart this conversation's session"}
            return {"ok": False, "error": "no_turn", "detail": (
                "the bridge cannot tell which conversation this call belongs to: no turn, or several at once. "
                "This happens when briefling's MCP server comes from the agent's own config instead of the session.")}
        turn = self.turns.get(thread)
        if turn is None:
            return {"ok": False, "error": "no_turn", "detail": "Only during a turn triggered by a trusted human in this conversation."}
        if tool in tl.FLOW_CALLS:
            return await self.flow_tool(thread, tool, args)
        frame, err = tl.BUILD[tool](args)
        if err:
            return tl.bad_args(tool, err)
        early = STATUS_AFTER_S - (time.monotonic() - turn.started)
        if early > 0:  # like status: a frame right after turn.started can be handled first and refused no_turn (seen live)
            await asyncio.sleep(early)
        if tool == "turn_outcome":
            text = str(args.get("text") or "").strip()  # the answer written in the same step: posted with the turn's message
            if text:
                turn.text += ("\n\n" if turn.text.strip() else "") + text + "\n\n"  # later text: its own paragraph
            if frame["outcome"] == "waiting" and not turn.reply():
                return {"ok": False, "error": "no_text", "detail": NO_TEXT}
            if text or frame["outcome"] == "waiting":
                await turn.flush(force=True)  # the human sees the answer before the banner
        logger.info("tool %s in %s", tool, thread)
        if tool in ("space_file_put", "space_file_get"):  # the bridge moves the bytes itself
            try:
                return await (self.space_file_put(thread, frame) if tool == "space_file_put" else self.space_file_get(thread, frame))
            except HubRefused as e:
                return tl.refused(tool, e.code, e.detail)
            except (ConnectionError, asyncio.TimeoutError, aiohttp.ClientError):
                return dict(HUB_UNREACHABLE)
        if tool == "mail_import":  # one mail.import frame per mail, like the plugin
            try:
                return await tl.import_mails(self.request, thread, frame["mails"])
            except (ConnectionError, asyncio.TimeoutError):
                return dict(HUB_UNREACHABLE)
        try:
            if tool == "document_write" and tl.td.doc_by_upload(frame):  # past one WebSocket frame: the text by upload
                data = frame["text"].encode("utf-8", "surrogatepass")
                frame = tl.td.doc_upload_frame(frame, await self._upload_or_raise(thread, None, "document.txt", tl.td.DOC_UPLOAD_MIME, data))
            answer = await self.request({**frame, "thread": thread})
        except HubRefused as e:
            return tl.refused(tool, e.code, e.detail)
        except (ConnectionError, asyncio.TimeoutError, aiohttp.ClientError):
            return dict(HUB_UNREACHABLE)
        if tool == "attachment_get":
            return await self._attachment(frame["ids"][0], answer)
        return tl.result(tool, frame, answer)

    def local_file(self, path: str) -> Optional[str]:
        """`path` as the agent gave it (absolute, or relative to the agent's working directory), resolved, when it is a
        regular file INSIDE that working directory: the bridge may read more of the disk than a sandboxed agent, so it
        never reads a file for it outside the folder the agent was given (no ~/.ssh, no bridge credentials)."""
        root = os.path.realpath(self.cwd)
        real = os.path.realpath(os.path.join(root, os.path.expanduser(path)))
        if os.path.commonpath([root, real]) != root or not os.path.isfile(real):
            return None
        return real

    async def space_file_put(self, thread: str, frame: Dict[str, Any]) -> Dict[str, Any]:
        """space_file_put: a document published by its id, or a file of the working directory uploaded (the
        attachments' presigned form) then committed. Raises HubRefused / ConnectionError like request()."""
        if frame["type"] == "spacefile.commit":
            real = self.local_file(frame["path"])
            if real is None:
                return tl.bad_args("space_file_put", (
                    "path: a file inside your working directory (" + self.cwd + "), absolute or relative to it; the "
                    "bridge reads nothing outside it. Copy the file there first, or put a document by its id."))
            name = frame.get("name") or os.path.basename(real)
            mime = att.base_mime(mimetypes.guess_type(name)[0]) or "application/octet-stream"
            if os.path.getsize(real) > SF_READ_MAX:
                raise HubRefused("file_too_large")
            fid = await self._upload_or_raise(thread, real, name, mime)
            frame = tl.td.sf_commit_frame(frame, fid)
        answer = await self.request({**frame, "thread": thread})
        return tl.td.space_file_put_result(answer)

    async def space_file_get(self, thread: str, frame: Dict[str, Any]) -> Dict[str, Any]:
        """space_file_get: the hub's 10-minute link, then a text or an image as MCP content (attachments.read_one); any
        other type as the link itself (an agent in a sandbox fetches it there: no local path is handed out)."""
        answer = await self.request({**frame, "thread": thread})
        meta = tl.td.space_file_meta(answer)
        url, mime = answer.get("url"), att.base_mime(tl.td.sf_version_mime(answer))
        if not att.url_ok(url, self.ws_url) or self.session is None:
            return {**meta, "ok": False, "error": "not_found", "detail": "The hub gave no link this bridge fetches."}
        head = {"type": "text", "text": json.dumps(meta, ensure_ascii=False)}
        if mime in att.IMAGE_MIME or att.is_text(mime) or tl.td.sf_is_text(mime):
            ref = {"name": meta.get("name"), "mime": mime if mime in att.IMAGE_MIME or att.is_text(mime) else "text/plain"}
            read = await att.read_one(self.session, ref, url, proxy_for(url))
            if read.get("ok") is True and mime not in att.IMAGE_MIME:  # one text block: the file's facts, then its text
                return {"ok": True, "content": [{"type": "text", "text": head["text"] + "\n" + read["content"][0]["text"]}]}
            if read.get("ok") is True:
                return {"ok": True, "content": [head, read["content"][-1]]}  # the image block, after the facts
            return {**meta, **read}
        return {**meta, "link": url, "detail": ("Not a text nor an image: download it within 10 minutes from link "
                                                "(e.g. curl -o <name> '<link>'); space_file_get again gives a new link.")}

    async def _attachment(self, fid: str, answer: Dict[str, Any]) -> Dict[str, Any]:
        """attachment_get, once the hub gave (or not) a fresh URL: the bridge downloads it (attachments.read_one)."""
        urls = answer.get("urls") if isinstance(answer.get("urls"), dict) else {}
        refs = [f for f in (answer.get("files") or []) if isinstance(f, dict) and f.get("id") == fid]
        url = urls.get(fid)
        if not refs or not att.url_ok(url, self.ws_url) or self.session is None:
            return {"ok": False, "error": "not_found", "detail": (
                "No such attachment that you may read: check the id in the list at the top of the message "
                "(only attachments of the spaces you serve, whose member is the human of this turn).")}
        return await att.read_one(self.session, refs[0], url, proxy_for(url))

    # -- flow (flowrunner.py) ------------------------------------------------------------

    async def _flow_frame(self, frame: Dict[str, Any]) -> None:
        """A hub flow frame, in arrival order (flow.config before flow.pilot at a connection)."""
        kind = frame.get("type")
        async with self.flow_lock:
            if kind == "subscribed":
                await self.flow.report_all()
            elif kind == "flow.config":
                await self.flow.on_config(frame)
            elif kind == "flow.pause":
                await self.flow.on_pause(frame)
            elif kind == "flow.wake":
                self.flow.on_wake(frame)
            elif kind == "flow.pilot":
                await self.flow.on_pilot(frame)

    async def _flow_request(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return await self.request(frame, FLOW_REQUEST_S)
        except HubRefused as e:
            raise HubAnswer(e.code) from e

    async def _flow_inject(self, space: str, thread: str, title: str, text: str) -> None:
        """The task turn, in the issue thread's own ACP session (no human sent it: no author check)."""
        self.thread_space[thread] = space
        self.in_flight += 1
        self._spawn(self.run_turn(thread, None, (title, text)))

    async def _flow_blocked(self, thread: str, turn: Turn) -> None:
        """A task turn met a refused permission (perms.py): the task goes blocked on the board with the cause and the
        line to add to the agent's config, and the agent is paused, since every next task would hit the same wall.
        The cause goes to the hub in flow.state (`perm`, Workflow); Resume in briefling clears it."""
        host = self.flow.turns.get(thread) if self.flow is not None else None
        ref = str((host.engine.get("current") or {}).get("ref") or "") if host is not None else ""
        if host is None or not ref:
            return
        what, fix = turn.perm["what"], turn.perm["fix"]
        text = perms.note(self.agent_label(host.fs.agent), what, fix)
        if not turn.closed:
            try:
                await asyncio.to_thread(host.board_status, ref, "blocked", todo="a human: " + fix, note=text)
            except Exception as e:   # the board is unreachable: the pause and the cause in briefling still hold
                logger.warning("blocked status of %s not written: %s", ref, type(e).__name__)
        now = int(time.time())
        async with host.lock:
            host.state["perm"] = {"at": now, "ref": ref, "what": what, "fix": fix}
            host.engine["paused"] = {"ts": now, "by": "permission", "reason": ("refused permission: %s" % what)[:200]}
            host.engine["alerts"] = (host.engine.get("alerts") or [])[-199:] + [{"ts": now, "ref": ref, "msg": text[:300]}]
            host.save()
        logger.warning("flow %s/%s paused: %s refused in %s (%s)", host.fs.space, host.fs.agent, what, ref, fix)
        await self.flow.report(host, force=True)

    @staticmethod
    def agent_label(agent: str) -> str:
        return agent[:1].upper() + agent[1:] if agent else "the agent"

    async def flow_tool(self, thread: str, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """board_* (the host of the thread's space, in a worker thread: GitHub calls block, GitLab ones go through
        the hub from there) and flow_switch (on this loop)."""
        if tool == "flow_switch":
            if self.flow is None:
                return {"ok": False, "error": "no_flow", "detail": "this bridge runs no flow."}
            out = await self.flow.switch(str(args.get("link") or ""))
            return {"ok": False, "error": "refused", "detail": out["error"]} if out.get("error") else {"ok": True, **out}
        host = self.flow.host_of_space(self.thread_space.get(thread, "")) if self.flow is not None else None
        if host is None:
            return {"ok": False, "error": "no_flow",
                    "detail": f"{tool} only works in a thread of a space whose board this agent works (flow)."}
        call = tl.FLOW_CALLS[tool]
        try:
            out = {"ok": True, "result": await asyncio.to_thread(call, host, args)}
            if tool == "board_status" and args.get("state") in ("done", "blocked") and thread in self.turns:
                self.turns[thread].closed = True
            return out
        except FlowError as e:
            return {"ok": False, "error": "refused", "detail": str(e)}
        except Exception as e:  # GitHub / hub / config errors: the agent sees the cause, never a token
            logger.warning("%s failed: %s", tool, type(e).__name__)
            return {"ok": False, "error": "failed", "detail": f"{tool} failed: {type(e).__name__}: {str(e)[:300]}"}

    async def request(self, frame: Dict[str, Any], timeout: float = REQUEST_TIMEOUT_S) -> Dict[str, Any]:
        """Send a frame with a fresh client_id and wait for the hub's answer (or its `error` with that ref)."""
        cid = new_id()
        fut = asyncio.get_running_loop().create_future()
        self.waiting[cid] = fut
        try:
            if not await self.send({**frame, "client_id": cid}):
                raise ConnectionError("hub not connected")
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.waiting.pop(cid, None)
