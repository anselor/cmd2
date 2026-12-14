"""An MCP server which gives an agent the application's command prompt.

Mix [McpMixin][cmd2.mcp.McpMixin] into a [cmd2.Cmd][] subclass, ahead of ``Cmd`` in the bases. The
application then chooses how it serves agents:

- ``mcp_serve()``, in place of ``cmdloop()``, serves one agent over stdio. There is no interactive prompt.
- ``mcp_start()``, before ``cmdloop()``, serves agents over HTTP while a person uses the prompt.

Either way the agent gets one tool, named after the prompt, which runs a command line and returns its
output, and ``write_stdin`` to answer a command which asks for input. Commands always run on the main
thread, one at a time, whoever sent them.

This module needs the ``mcp`` extra: ``pip install cmd2[mcp]``.
"""

import contextlib
import hashlib
import io
import mimetypes
import queue
import re
import sys
import threading
from collections.abc import (
    Callable,
    Collection,
    Sequence,
)
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    TextIO,
)

import anyio
import uvicorn
import yaml
from mcp.server.context import ServerRequestContext
from mcp.server.extension import (
    Extension,
    MethodBinding,
    ResourceBinding,
)
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.resources import (
    BinaryResource,
    Resource,
    TextResource,
)
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    PaginatedRequestParams,
    RequestParams,
)
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI

from . import plugin
from .exceptions import EmptyStatement
from .string_utils import strip_style

if TYPE_CHECKING:  # pragma: no cover
    from .cmd2 import Cmd

    _Base = Cmd
else:
    _Base = object

# What the main prompt returns when an agent's line interrupts it. Nobody can type it.
_WAKE = "\x00mcp"

_INPUT_NOTE = "\n[The command is waiting for a line of input. Send it with write_stdin.]"
_NO_INPUT_NOTE = "[No command is waiting for input.]"

# Fields the Skills extension requires on its results. The skills are read once, but say nothing about caching.
_RESULT_FIELDS: dict[str, Any] = {"resultType": "complete", "ttlMs": 0, "cacheScope": "private"}


class _Capture(io.StringIO):
    """Collects the output of an agent's command, and copies it to the terminal when a person shares it."""

    def __init__(self, terminal: TextIO | None) -> None:
        super().__init__()
        self._terminal = terminal

    def write(self, s: str) -> int:
        self.show(s)
        return super().write(s)

    def show(self, s: str) -> None:
        """Write to the terminal only."""
        if self._terminal is not None:
            self._terminal.write(s)
            self._terminal.flush()

    def take(self) -> str:
        """Return what has been collected and start again."""
        text = self.getvalue()
        self.seek(0)
        self.truncate()
        return text


class _GetSkillParams(RequestParams):
    uri: str


class _Skills(Extension):
    """Serves skill directories as the MCP Skills extension specifies.

    Every file is read once, here, so the content served always matches the digest published for it.
    https://skills.extensions.modelcontextprotocol.io/specification/beta/skills
    """

    identifier = "io.modelcontextprotocol/skills"

    def __init__(self, skill_dirs: Sequence[Path]) -> None:
        self._skills: dict[str, dict[str, Any]] = {}
        self._files: list[ResourceBinding] = []

        for skill_dir in skill_dirs:
            root = f"skill://{skill_dir.name}"
            skill_md = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
            frontmatter = yaml.safe_load(skill_md.split("---", 2)[1])
            manifest = []

            for path in sorted(p for p in skill_dir.rglob("*") if p.is_file()):
                relative = path.relative_to(skill_dir).as_posix()
                uri = f"{root}/{relative}"
                data = path.read_bytes()
                manifest.append({"uri": uri, "digest": f"sha256:{hashlib.sha256(data).hexdigest()}", "size": len(data)})

                resource: Resource
                mime_type = mimetypes.guess_type(path.name)[0]
                try:
                    resource = TextResource(
                        uri=uri, name=relative, text=data.decode("utf-8"), mime_type=mime_type or "text/plain"
                    )
                except UnicodeDecodeError:
                    resource = BinaryResource(
                        uri=uri, name=relative, data=data, mime_type=mime_type or "application/octet-stream"
                    )
                if relative == "SKILL.md":
                    resource.name = frontmatter["name"]
                    resource.description = frontmatter["description"]
                self._files.append(ResourceBinding(resource))

            self._skills[f"{root}/SKILL.md"] = {"uri": f"{root}/SKILL.md", "frontmatter": frontmatter, "resources": manifest}

    def resources(self) -> Sequence[ResourceBinding]:
        return self._files

    def methods(self) -> Sequence[MethodBinding]:
        return [
            MethodBinding("skills/list", PaginatedRequestParams, self._list),
            MethodBinding("skills/get", _GetSkillParams, self._get),
        ]

    async def _list(self, _ctx: ServerRequestContext[Any, Any], _params: PaginatedRequestParams) -> dict[str, Any]:
        return {"skills": list(self._skills.values()), **_RESULT_FIELDS}

    async def _get(self, _ctx: ServerRequestContext[Any, Any], params: _GetSkillParams) -> dict[str, Any]:
        if params.uri not in self._skills:
            raise MCPError(INVALID_PARAMS, f"Unknown skill: {params.uri}")
        return {"skill": self._skills[params.uri], **_RESULT_FIELDS}


class McpMixin(_Base):
    """Adds an MCP server to a [cmd2.Cmd][] application.

    Example:
        class MyApp(McpMixin, cmd2.Cmd):
            mcp_commands = ("help", "shortcuts", "status")

    """

    mcp_commands: Collection[str] | None = ("help", "shortcuts")
    """Commands an agent may run. The default lets an agent read the help, so it can tell a person which
    command to run. None allows every command."""

    mcp_skills: Sequence[Path] = ()
    """Skill directories to publish, each holding a ``SKILL.md`` and named as its frontmatter names the skill."""

    mcp_tool_name: str | None = None
    """Name of the tool which runs commands. Defaults to the letters and digits of the prompt."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the mixin."""
        super().__init__(*args, **kwargs)

        # Lines from the agent for the main thread: command lines, and input for a running command.
        # None means the agent has gone.
        self._mcp_lines: queue.Queue[str | None] = queue.Queue()

        # Output from the main thread for the agent: one entry each time a command finishes or asks for input.
        self._mcp_replies: queue.Queue[str] = queue.Queue()

        # Held by the one tool call being served
        self._mcp_lock = threading.Lock()

        # Set while an agent's command runs
        self._mcp_capture: _Capture | None = None

        self._mcp_stdio = False  # mcp_serve() is running, so there is no prompt
        self._mcp_at_prompt = False  # The main prompt is waiting for a person
        self._mcp_typed = ""  # What a person had typed when an agent's line interrupted the prompt
        self._mcp_next = False  # The line _read_command_line() just returned is an agent's
        self._mcp_check = False  # The next statement parsed is an agent's own, and not one its command runs
        self._mcp_waiting = False  # An agent's command is waiting for input

        self._mcp_http: uvicorn.Server | None = None
        self._mcp_http_thread: threading.Thread | None = None

        self.register_postparsing_hook(self._mcp_postparsing_hook)

    def mcp_serve(self) -> int:
        """Serve one agent over stdio until it disconnects or a command stops the application.

        Call this in place of ``cmdloop()``. It runs the same loop, with its hooks, but takes each command
        from the agent. Application output which isn't a reply goes to stderr.

        :return: the application's exit code
        """
        server = self._mcp_build_server()

        def serve() -> None:
            try:
                anyio.run(server.run_stdio_async)
            finally:
                self._mcp_lines.put(None)

        saved_stdout = self.stdout
        self.stdout = sys.stderr
        self._mcp_stdio = True
        threading.Thread(target=serve, daemon=True).start()
        try:
            return self.cmdloop()
        finally:
            self._mcp_stdio = False
            self.stdout = saved_stdout

    def mcp_start(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Serve agents over HTTP, at ``http://{host}:{port}/mcp``, from a background thread.

        Call this before ``cmdloop()``, or from a command. An agent's command runs when the prompt is
        idle. It and its output are shown on the terminal, and the prompt returns when it finishes.
        This needs a terminal: a prompt reading from a pipe can't be interrupted.
        """
        app = self._mcp_build_server().streamable_http_app(host=host)
        config = uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=1)
        self._mcp_http = uvicorn.Server(config)
        self._mcp_http_thread = threading.Thread(target=self._mcp_http.run, daemon=True)
        self._mcp_http_thread.start()

    def mcp_stop(self) -> None:
        """Stop the server started by ``mcp_start()``."""
        if self._mcp_http is not None and self._mcp_http_thread is not None:
            self._mcp_http.should_exit = True
            self._mcp_http_thread.join()
            self._mcp_http = self._mcp_http_thread = None

    def _mcp_build_server(self) -> MCPServer:
        name = self.mcp_tool_name or re.sub(r"[^A-Za-z0-9_.-]", "", self.prompt) or "cmd2"
        description = (
            f"The command prompt of {name}, and the main interface to it. Each call runs one command line as "
            "if it were typed at the prompt and returns its output. The application keeps its state between calls.\n\n"
        )
        if self.mcp_commands is None:
            description += f"Commands: {', '.join(self.get_visible_commands())}.\n\n"
        else:
            description += (
                f"Commands you can run: {', '.join(sorted(self.mcp_commands))}. The application's other "
                "commands are for its user to run, so work out the command line and give it to them.\n\n"
            )
        description += (
            "Run `help` to list every command and `help <command>` for a command's arguments.\n\n"
            "If a command asks for input, the output ends with a note which says so. Answer with write_stdin."
        )

        def run(line: str) -> str:
            return self._mcp_send(line, is_input=False)

        def write_stdin(line: str) -> str:
            """Send a line of input to the command which is waiting for it. Returns the output which follows."""
            return self._mcp_send(line, is_input=True)

        server = MCPServer(name, log_level="WARNING", extensions=[_Skills(self.mcp_skills)] if self.mcp_skills else None)
        server.add_tool(run, name=name, description=description)
        server.add_tool(write_stdin)
        return server

    def _mcp_send(self, line: str, *, is_input: bool) -> str:
        """Give a line to the main thread and return the output it leads to. Runs on a server thread."""
        with self._mcp_lock:
            if is_input != self._mcp_waiting:
                return _NO_INPUT_NOTE if is_input else _INPUT_NOTE.strip()

            self._mcp_lines.put(line)
            while True:
                # Keep trying. The main thread may be between a command and the next prompt.
                self._mcp_wake()
                with contextlib.suppress(queue.Empty):
                    return self._mcp_replies.get(timeout=0.1)

    def _mcp_wake(self) -> None:
        """Make the idle main prompt return, so that the main thread takes the agent's line."""
        loop = self.main_session.app.loop
        if self._mcp_at_prompt and loop is not None:
            # The loop closes when the prompt finishes, which is as good as waking it.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._mcp_exit_prompt)

    def _mcp_exit_prompt(self) -> None:
        """End the main prompt. Runs on the prompt's event loop."""
        app = self.main_session.app
        if self._mcp_at_prompt and app.is_running and not app.is_done:
            self._mcp_typed = app.current_buffer.text
            app.exit(result=_WAKE)

    def _read_command_line(self, prompt: str) -> str:
        """Return the next command line, which is an agent's if one is waiting."""
        # An agent's command starts at the main prompt, and not where a command reads a continuation line.
        if self._mcp_capture is not None or prompt != self.prompt:
            return super()._read_command_line(prompt)

        while True:
            try:
                line = self._mcp_lines.get(block=self._mcp_stdio)
            except queue.Empty:
                self._mcp_at_prompt = True
                try:
                    typed = super()._read_command_line(prompt)
                finally:
                    self._mcp_at_prompt = False
                if typed != _WAKE:
                    return typed
            else:
                if line is None:
                    raise EOFError
                self._mcp_next = True
                return line

    def onecmd_plus_hooks(self, line: str, **kwargs: Any) -> bool:
        """Run a command line. An agent's has its output captured and sent back."""
        if not self._mcp_next:
            return super().onecmd_plus_hooks(line, **kwargs)
        self._mcp_next = False

        capture = _Capture(None if self._mcp_stdio else self.stdout)
        capture.show(f"[mcp] {line}\n")

        saved_stdout = self.stdout
        saved_allow_redirection = self.allow_redirection
        self.stdout = capture

        # Redirection and pipes would let an allowed command write files and run shell commands.
        self.allow_redirection = False
        self._mcp_capture = capture
        self._mcp_check = True
        try:
            with contextlib.redirect_stderr(capture):
                return super().onecmd_plus_hooks(line, **kwargs)
        finally:
            self.stdout = saved_stdout
            self.allow_redirection = saved_allow_redirection
            self._mcp_capture = None
            self._mcp_check = False
            self._mcp_replies.put(capture.take())

    def _mcp_postparsing_hook(self, data: plugin.PostparsingData) -> plugin.PostparsingData:
        """Refuse an agent's command which the application doesn't offer to agents."""
        if self._mcp_check:
            self._mcp_check = False
            command = data.statement.command
            if self.mcp_commands is not None and command not in self.mcp_commands:
                self.perror(f"{command} is not a command you can run. You can run: {', '.join(sorted(self.mcp_commands))}")
                raise EmptyStatement
        return data

    def _read_raw_input(
        self,
        prompt: Callable[[], ANSI | str] | ANSI | str,
        session: PromptSession[str],
        **prompt_kwargs: Any,
    ) -> str:
        """Read a line of input. While an agent's command runs, ask the agent for it."""
        capture = self._mcp_capture
        if capture is None:
            if session is self.main_session and self._mcp_typed:
                # Give back what the person was typing when an agent's line interrupted them
                prompt_kwargs["default"] = self._mcp_typed
                self._mcp_typed = ""
            return super()._read_raw_input(prompt, session, **prompt_kwargs)

        prompt_obj = prompt if isinstance(prompt, (ANSI, str)) else prompt()
        capture.write(strip_style(prompt_obj.value if isinstance(prompt_obj, ANSI) else prompt_obj))

        # End this tool call with the output so far. The agent's next call, write_stdin, supplies the line.
        self._mcp_waiting = True
        try:
            self._mcp_replies.put(capture.take() + _INPUT_NOTE)
            line = self._mcp_lines.get()
        finally:
            self._mcp_waiting = False
        if line is None:
            raise EOFError
        capture.show(f"{line}\n")
        return line
