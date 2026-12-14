"""Unit tests for the MCP mixin."""

import asyncio
import hashlib
import io
import threading
import time
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp_types import INVALID_PARAMS, Request
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from pydantic import TypeAdapter

import cmd2
from cmd2.mcp import McpMixin


class McpApp(McpMixin, cmd2.Cmd):
    mcp_commands = ("help", "ask")

    def do_ask(self, _: cmd2.Statement) -> None:
        self.poutput(f"Hello {self.read_input('Name? ')}")

    def do_secret(self, _: cmd2.Statement) -> None:
        self.poutput("the secret")


@pytest.fixture
def mcp_app() -> McpApp:
    app = McpApp()
    app.stdout = io.StringIO()
    return app


def agent_run(app: McpApp, *lines: str | None) -> list[str]:
    """Run an agent's command line as the command loop does. Return what the agent is sent.

    The lines after the first are the input which the command reads.
    """
    for line in lines:
        app._mcp_lines.put(line)
    app.onecmd_plus_hooks(app._read_command_line(app.prompt))

    replies = []
    while not app._mcp_replies.empty():
        replies.append(app._mcp_replies.get())
    return replies


def test_agent_command(mcp_app) -> None:
    (reply,) = agent_run(mcp_app, "help ask")
    assert "ask" in reply

    # The person at the terminal sees the command and its output
    terminal = mcp_app.stdout.getvalue()
    assert terminal.startswith("[mcp] help ask\n")
    assert reply in terminal


def test_agent_command_not_allowed(mcp_app) -> None:
    (reply,) = agent_run(mcp_app, "secret")
    assert "secret is not a command you can run" in reply
    assert "the secret" not in reply


def test_agent_shortcut_to_command_not_allowed(mcp_app) -> None:
    (reply,) = agent_run(mcp_app, "!echo hello")
    assert "shell is not a command you can run" in reply


def test_agent_all_commands_allowed(mcp_app) -> None:
    mcp_app.mcp_commands = None
    assert agent_run(mcp_app, "secret") == ["the secret\n"]


def test_agent_redirection_disabled(mcp_app, tmp_path) -> None:
    out_file = tmp_path / "out.txt"
    (reply,) = agent_run(mcp_app, f"help > {out_file}")
    assert reply
    assert not out_file.exists()
    assert mcp_app.allow_redirection


def test_agent_command_reads_input(mcp_app) -> None:
    prompt_reply, final_reply = agent_run(mcp_app, "ask", "World")
    assert prompt_reply.startswith("Name? ")
    assert "write_stdin" in prompt_reply
    assert final_reply == "Hello World\n"
    assert not mcp_app._mcp_waiting


def test_agent_gone(mcp_app) -> None:
    mcp_app._mcp_lines.put(None)
    with pytest.raises(EOFError):
        mcp_app._read_command_line(mcp_app.prompt)

    # A command which was reading input gets EOF
    replies = agent_run(mcp_app, "ask", None)
    assert "EOFError" in replies[-1]


def test_person_command_not_captured(mcp_app) -> None:
    with create_pipe_input() as pipe_input:
        mcp_app.main_session = PromptSession(input=pipe_input, output=DummyOutput())
        pipe_input.send_text("secret\n")
        line = mcp_app._read_command_line(mcp_app.prompt)

        # A continuation line is always the person's, even with an agent's line waiting
        mcp_app._mcp_lines.put("help")
        pipe_input.send_text("more\n")
        assert mcp_app._read_command_line(mcp_app.continuation_prompt) == "more"
        mcp_app._mcp_lines.get()

    mcp_app.onecmd_plus_hooks(line)
    assert mcp_app.stdout.getvalue() == "the secret\n"
    assert mcp_app._mcp_replies.empty()


def test_agent_line_interrupts_prompt(mcp_app) -> None:
    replies = []

    def send_once_person_has_typed() -> None:
        while mcp_app.main_session.default_buffer.text != "sec":
            time.sleep(0.01)
        replies.append(mcp_app._mcp_send("help ask", is_input=False))

    agent = threading.Thread(target=send_once_person_has_typed)

    with create_pipe_input() as pipe_input:
        mcp_app.main_session = PromptSession(input=pipe_input, output=DummyOutput())
        pipe_input.send_text("sec")
        agent.start()
        mcp_app.onecmd_plus_hooks(mcp_app._read_command_line(mcp_app.prompt))
        agent.join()
        assert "ask" in replies[0]

        # The next prompt starts with what they typed
        pipe_input.send_text("ret\n")
        assert mcp_app._read_command_line(mcp_app.prompt) == "secret"


def test_send_wrong_kind_of_line(mcp_app) -> None:
    assert "No command is waiting" in mcp_app._mcp_send("World", is_input=True)

    mcp_app._mcp_waiting = True
    assert "write_stdin" in mcp_app._mcp_send("help", is_input=False)
    assert mcp_app._mcp_lines.empty()


def test_tools(mcp_app) -> None:
    async def run() -> None:
        async with Client(mcp_app._mcp_build_server()) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert list(tools) == ["Cmd", "write_stdin"]
            assert "Commands you can run: ask, help." in tools["Cmd"].description

            # Stand in for the command loop, which takes the agent's line and runs it
            mcp_app._mcp_stdio = True
            call = asyncio.create_task(client.call_tool("Cmd", {"line": "ask"}))
            line = await asyncio.to_thread(mcp_app._read_command_line, mcp_app.prompt)
            command = asyncio.create_task(asyncio.to_thread(mcp_app.onecmd_plus_hooks, line))
            assert (await call).content[0].text.startswith("Name? ")

            result = await client.call_tool("write_stdin", {"line": "World"})
            assert result.content[0].text == "Hello World\n"
            await command

    asyncio.run(run())


def test_tool_names(mcp_app) -> None:
    mcp_app.mcp_commands = None
    mcp_app.mcp_tool_name = "console"

    async def run() -> None:
        (tool, _) = await mcp_app._mcp_build_server().list_tools()
        assert tool.name == "console"
        assert "Commands: " in tool.description
        assert "secret" in tool.description

    asyncio.run(run())


def test_skills(mcp_app, tmp_path) -> None:
    skill_dir = tmp_path / "my-skill"
    (skill_dir / "assets").mkdir(parents=True)
    skill_md = b"---\nname: my-skill\ndescription: Does things\n---\n\nDo the things.\n"
    (skill_dir / "SKILL.md").write_bytes(skill_md)
    logo = b"\xff\x00"
    (skill_dir / "assets" / "logo.bin").write_bytes(logo)
    mcp_app.mcp_skills = [skill_dir]

    uri = "skill://my-skill/SKILL.md"

    async def request(client: Client, method: str, **params: str) -> dict[str, Any]:
        return await client.session.send_request(Request[dict[str, Any], str](method=method, params=params), result_type)

    result_type = TypeAdapter(dict[str, Any])

    async def run() -> None:
        async with Client(mcp_app._mcp_build_server()) as client:
            assert client.server_capabilities.extensions == {"io.modelcontextprotocol/skills": {}}

            listing = await request(client, "skills/list")
            (skill,) = listing["skills"]
            assert skill["uri"] == uri
            assert skill["frontmatter"] == {"name": "my-skill", "description": "Does things"}
            assert skill["resources"] == [
                {"uri": uri, "digest": f"sha256:{hashlib.sha256(skill_md).hexdigest()}", "size": len(skill_md)},
                {"uri": "skill://my-skill/assets/logo.bin", "digest": f"sha256:{hashlib.sha256(logo).hexdigest()}", "size": 2},
            ]

            got = await request(client, "skills/get", uri=uri)
            assert got["skill"] == skill

            with pytest.raises(MCPError) as excinfo:
                await request(client, "skills/get", uri="skill://no/SKILL.md")
            assert excinfo.value.error.code == INVALID_PARAMS

            (resource, _) = (await client.list_resources()).resources
            assert (resource.name, resource.description, resource.mime_type) == ("my-skill", "Does things", "text/markdown")
            (content,) = (await client.read_resource(uri)).contents
            assert content.text == skill_md.decode()

    asyncio.run(run())


def test_mcp_serve(mcp_app, monkeypatch) -> None:
    async def agent_disconnects(_self: MCPServer) -> None:
        pass

    monkeypatch.setattr(MCPServer, "run_stdio_async", agent_disconnects)
    stdout = mcp_app.stdout

    assert mcp_app.mcp_serve() == 0
    assert mcp_app.stdout is stdout
    assert not mcp_app._mcp_stdio


def test_mcp_start_and_stop(mcp_app) -> None:
    mcp_app.mcp_start(port=0)
    assert mcp_app._mcp_http_thread.is_alive()

    mcp_app.mcp_stop()
    assert mcp_app._mcp_http is None

    # Stopping a server which isn't running does nothing
    mcp_app.mcp_stop()
