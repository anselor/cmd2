#!/usr/bin/env python
"""A cmd2 application which gives its prompt to an agent through an MCP server.

It needs the ``mcp`` extra: ``pip install cmd2[mcp]``

The application decides how it serves agents and which commands they may run.

Standalone, an MCP client starts the application and is the only one at the prompt:

    claude mcp add fleet -- python examples/mcp_server.py --mcp

Shared, a person uses the prompt and an agent connects to http://127.0.0.1:8000/mcp:

    python examples/mcp_server.py
    fleet> mcp start

    claude mcp add --transport http fleet http://127.0.0.1:8000/mcp

By default an agent may only run ``help`` and ``shortcuts``, so it can tell a person which command to
run. This application also lets it run ``status`` and ``rename``.
"""

import sys
from pathlib import Path

import cmd2
from cmd2.mcp import McpMixin


class Fleet(McpMixin, cmd2.Cmd):
    """Keeps track of a few ships."""

    mcp_commands = ("help", "shortcuts", "status", "rename")
    mcp_skills = (Path(__file__).parent / "skills" / "mcp-example",)

    def __init__(self) -> None:
        # The application reads its own command line, to look for --mcp
        super().__init__(allow_cli_args=False)
        self.prompt = "fleet> "
        self.ships = {"aurora": "docked", "borealis": "at sea"}

    def do_status(self, _: cmd2.Statement) -> None:
        """Show where each ship is."""
        for name, state in self.ships.items():
            self.poutput(f"{name}: {state}")

    def do_rename(self, args: cmd2.Statement) -> None:
        """Rename a ship. Asks for the new name."""
        if args.args not in self.ships:
            self.perror(f"No ship is named {args.args}")
            return
        self.ships[self.read_input("New name: ")] = self.ships.pop(args.args)

    def do_scuttle(self, args: cmd2.Statement) -> None:
        """Sink a ship. Agents can read this help, but only a person can run the command."""
        self.ships.pop(args.args, None)

    mcp_parser = cmd2.Cmd2ArgumentParser(description="Start or stop the MCP server.")
    mcp_parser.add_argument("action", choices=["start", "stop"])

    @cmd2.with_argparser(mcp_parser)
    def do_mcp(self, args) -> None:
        """Start or stop the MCP server."""
        if args.action == "start":
            self.mcp_start()
        else:
            self.mcp_stop()


if __name__ == "__main__":
    app = Fleet()
    sys.exit(app.mcp_serve() if "--mcp" in sys.argv[1:] else app.cmdloop())
