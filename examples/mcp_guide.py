#!/usr/bin/env python
"""A cmd2 application whose MCP server lets an agent guide a person, and change nothing.

It needs the ``mcp`` extra: ``pip install cmd2[mcp]``

A person uses the prompt. An agent connects to http://127.0.0.1:8000/mcp and can read the help, so it
can work out the commands and their syntax and tell the person what to type. It can't run the commands.

    python examples/mcp_guide.py

    claude mcp add --transport http fleet http://127.0.0.1:8000/mcp

This is what the mixin does by default: an agent may only run ``help`` and ``shortcuts``.
"""

import sys

import cmd2
from cmd2.mcp import McpMixin


class Fleet(McpMixin, cmd2.Cmd):
    """Keeps track of a few ships."""

    def __init__(self) -> None:
        super().__init__()
        self.prompt = "fleet> "
        self.ships = {"aurora": "dock", "borealis": "sea"}

    status_parser = cmd2.Cmd2ArgumentParser(description="Show where ships are.")
    status_parser.add_argument("ship", nargs="?", help="a ship's name. Shows every ship when omitted.")

    @cmd2.with_argparser(status_parser)
    def do_status(self, args) -> None:
        """Show where ships are."""
        for name, place in self.ships.items():
            if args.ship in (None, name):
                self.poutput(f"{name}: {place}")

    move_parser = cmd2.Cmd2ArgumentParser(description="Send a ship somewhere.")
    move_parser.add_argument("ship", help="a ship's name")
    move_parser.add_argument("--to", required=True, choices=["dock", "sea"], help="where to send it")
    move_parser.add_argument("--speed", type=int, default=10, help="speed in knots")

    @cmd2.with_argparser(move_parser)
    def do_move(self, args) -> None:
        """Send a ship somewhere."""
        self.ships[args.ship] = args.to


if __name__ == "__main__":
    app = Fleet()
    app.mcp_start()
    sys.exit(app.cmdloop())
