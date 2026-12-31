"""source-first: route agents to expert sources per domain, without importing skills.

Surfaces (public `hermes_sdk` only):
- system prompt section: a one-line index of covered domains;
- bundled skill `source-first:consult` (not in the skill index, so no bloat);
- slash command `/refs <domain>`;
- CLI `hermes source-first list | show <domain> | check [--json] | usage [--days N] [--json]`;
- usage journal (ids only) of reminders and consultations, `journal_file: off` disables it;
- hook pre_llm_call: a once-per-session, per-domain consult hint when the task matches a domain's `topics`;
- hooks: a once-per-session, per-domain reminder when the agent writes a file of a
  covered domain without having consulted a source (`block` or `warn` mode).
"""
from __future__ import annotations

import json
import logging
import re
import threading
from functools import partial
from pathlib import Path
from typing import Any, Optional

from hermes_sdk import CliArgument, CliResult, Plugin, tool, turn
from hermes_sdk.hooks import AddContext, ReplaceResult, ToolBlock

from . import drift, journal, registry

log = logging.getLogger(__name__)
WRITE_TOOLS = ("write_file", "patch")
V4A_PATH = re.compile(r"\*\*\* (?:Update|Add) File: (.+)")
MODES = ("block", "warn", "off")


class Guard:
    """Per-session memory: domains consulted, domains already reminded."""

    def __init__(self, data: dict[str, Any], mode: str = "warn", journal_path: Any = None):
        self.data = data
        self.journal_path = journal_path
        self._logged: dict[str, set[tuple[str, str]]] = {}
        self.mode = mode if mode in MODES else "warn"
        self._consulted: dict[str, set[str]] = {}
        self._reminded: dict[str, set[str]] = {}
        self._hinted: dict[str, set[str]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def session(kw: dict[str, Any]) -> str:
        return str(kw.get("session_id") or kw.get("task_id") or "")

    @staticmethod
    def paths(tool_name: str, args: Any) -> list[str]:
        if not isinstance(args, dict):
            return []
        out = [args["path"]] if isinstance(args.get("path"), str) else []
        if tool_name == "patch" and isinstance(args.get("patch"), str):
            out += [m.strip() for m in V4A_PATH.findall(args["patch"])]
        return out

    def observe(self, tool_name: str = "", args: Any = None, **kw: Any) -> None:
        if tool_name in WRITE_TOOLS:
            return
        text = json.dumps(args, ensure_ascii=False, default=str)
        found = registry.consulted_domains(self.data, text)
        if found:
            sid = self.session(kw)
            with self._lock:
                self._consulted.setdefault(sid, set()).update(found)
                new = registry.consulted_sources(self.data, text) - self._logged.setdefault(sid, set())
                self._logged[sid] |= new
            for dom, src in sorted(new):
                journal.record(self.journal_path, "consult", sid, dom, src)

    def due(self, tool_name: str, args: Any, kw: dict[str, Any]) -> list[str]:
        """Domains to remind for this write (marks them reminded)."""
        if self.mode == "off" or tool_name not in WRITE_TOOLS:
            return []
        doms = []
        for p in self.paths(tool_name, args):
            doms += [d for d in registry.domains_for_path(self.data, p) if d not in doms]
        sid = self.session(kw)
        with self._lock:
            done = self._consulted.get(sid, set()) | self._reminded.get(sid, set())
            todo = [d for d in doms if d not in done]
            self._reminded.setdefault(sid, set()).update(todo)
        for dom in todo:
            journal.record(self.journal_path, "reminder", sid, dom)
        return todo

    def hint(self, user_message: Any = "", **kw: Any) -> Optional[str]:
        """A short consult hint, once per session and domain when the task matches `topics`."""
        if self.mode == "off" or not isinstance(user_message, str):
            return None
        sid = self.session(kw)
        with self._lock:
            seen = self._hinted.setdefault(sid, set())
            hit = [d for d in registry.topics_for_text(self.data, user_message)
                   if d not in seen and d not in self._consulted.get(sid, set())]
            seen.update(hit)
        if not hit:
            return None
        for dom in hit:
            journal.record(self.journal_path, "hint", sid, dom)
        lines = ["source-first: this task matches " + ", ".join(hit)
                 + ". Consult the sources below before relying on model memory; cite by link, copy nothing."]
        lines += [registry.describe(self.data, d) for d in hit]
        return "\n".join(lines)

    def message(self, domains: list[str]) -> str:
        lines = ["source-first: this write touches " + ", ".join(domains)
                 + " with no expert source consulted in this session."]
        for d in domains:
            lines.append(registry.describe(self.data, d))
        lines.append("Query the source for the capability at hand, apply what fits the local "
                     "project rules, cite it. One reminder per domain and session: the next write passes.")
        return "\n".join(lines)

    def refusal(self, tool_name: str = "", args: Any = None, **kw: Any) -> Optional[str]:
        """`block` mode: the message that refuses this write, once per session and domain."""
        if self.mode != "block":
            return None
        todo = self.due(tool_name, args, kw)
        return self.message(todo) if todo else None

    def annotate(self, tool_name: str = "", args: Any = None, result: Any = None,
                 **kw: Any) -> Optional[str]:
        """`warn` mode: the write result followed by the reminder, once per session and domain."""
        if self.mode != "warn" or not isinstance(result, str):
            return None
        todo = self.due(tool_name, args, kw)
        return result + "\n\n---\n" + self.message(todo) if todo else None


class State:
    """Settings, catalog, journal and reminder memory of one profile."""

    def __init__(self, services: Any):
        get = services.settings.get
        disabled = get("disabled_domains", []) or []
        try:
            self.data = registry.load(get("sources_file", "") or "", disabled)
        except Exception as exc:  # a broken user file must not break Hermes
            log.warning("source-first: %s; falling back to the default catalog", exc)
            self.data = registry.load("", disabled)
        self.journal_path = journal.resolve(str(get("journal_file", "") or ""),
                                            services.data_dir, services.profile_home)
        self.guard = Guard(self.data, get("reminder", "warn") or "warn", self.journal_path)


plugin = Plugin()
_states: dict[str, State] = {}
_states_lock = threading.Lock()


def _state(services: Any) -> State:
    key = str(services.profile_home)
    with _states_lock:
        if key not in _states:
            _states[key] = State(services)
        return _states[key]


@plugin.setup
def _setup(ctx):
    """Read settings at activation, so a reload picks up a changed configuration."""
    with _states_lock:
        _states.pop(str(ctx.services.profile_home), None)
    _state(ctx.services)


def _ids(event: Any) -> dict[str, Any]:
    return {"session_id": event.session_id, "task_id": event.task_id}


@plugin.on(tool.finished)
def _observe(ctx, event):
    _state(ctx.services).guard.observe(event.tool_name, event.args, **_ids(event))


@plugin.on(turn.before_start)
def _hint(ctx, event):
    text = _state(ctx.services).guard.hint(event.user_message, **_ids(event))
    return AddContext(text) if text else None


@plugin.on(tool.before_call)
def _refuse(ctx, event):
    try:
        guard = _state(ctx.services).guard
    except RuntimeError:  # call in flight while the plugin reloads: Hermes would turn the error into a refusal
        return None
    text = guard.refusal(event.tool_name, event.args, **_ids(event))
    return ToolBlock(text) if text else None


@plugin.on(tool.transform_result)
def _annotate(ctx, event):
    text = _state(ctx.services).guard.annotate(event.tool_name, event.args, event.result, **_ids(event))
    return ReplaceResult(text) if text else None


def _index(session, services) -> str:
    return registry.index_text(_state(services).data)


plugin.skill("consult", "skills/consult/SKILL.md")
plugin.system_prompt_section("source-first.index", _index, max_chars=600)


@plugin.command("refs", "Show expert sources for a domain")
def _refs(ctx, raw_args):
    return registry.describe(_state(ctx.services).data, (raw_args or "").strip())


JSON_FLAG = CliArgument("--json", "Machine-readable output", flag=True)


def _list(ctx, args):
    domains = _state(ctx.services).data.get("domains", {})
    return "\n".join(f"{name}: {dom.get('title', '')} ({len(dom.get('sources', []))} sources)"
                     for name, dom in sorted(domains.items()))


plugin.cli_command("source-first", "Expert sources registry")(_list)
plugin.cli_command("source-first list", "List covered domains")(_list)


@plugin.cli_command("source-first show", "Show the sources of a domain", arguments=(CliArgument("domain"),))
def _show(ctx, args):
    return registry.describe(_state(ctx.services).data, args["domain"])


@plugin.cli_command("source-first check", "Compare pinned sources with upstream", arguments=(JSON_FLAG,))
def _check(ctx, args):
    secret = ctx.services.secrets.get
    token = secret("GITHUB_TOKEN") or secret("GH_TOKEN")
    rows = drift.check(_state(ctx.services).data, fetch=partial(drift._fetch, token=token))
    text = json.dumps(rows, indent=2) if args["json"] else drift.render(rows)
    return CliResult(text, int(any(r["status"] == "error" for r in rows)))


@plugin.cli_command("source-first usage", "Sessions that consulted each source (journal)",
                    arguments=(CliArgument("--days", "Window in days (default 90)", kind=int, default=90), JSON_FLAG))
def _usage(ctx, args):
    state = _state(ctx.services)
    report = journal.usage(state.data, journal.read(state.journal_path), args["days"])
    return json.dumps(report, indent=2, ensure_ascii=False) if args["json"] else journal.render(report)
