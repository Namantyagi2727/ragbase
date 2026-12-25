"""
Run the server over standard input and output. AI tools start it themselves:

    python /path/to/ragbase/mcp_server

Standard output carries only protocol messages; everything else goes to standard error.
"""

import logging
import os
import sys
from pathlib import Path


class _Stdout:
    """`print` goes to standard error. Only `.buffer`, which the MCP package writes to, is the real output."""

    def __init__(self, wire):
        self.buffer = wire

    def __getattr__(self, name):
        return getattr(sys.stderr, name)


def claim_stdout() -> None:
    """Keep the real output for the protocol, and point descriptor 1 (libraries, child processes) at stderr."""
    sys.stdout.flush()
    wire = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = _Stdout(wire)


def main(tools=None) -> None:
    claim_stdout()
    # Before ingest.py asks for INFO, which would log more than is needed here.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(name)s: %(message)s")
    # Don't ask Hugging Face for the models at every start. Building the index has downloaded the one that
    # reads documents. The one that sorts results may be missing, and then search_documents says so.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from mcp_server.server import build_server
    except ModuleNotFoundError as e:
        if e.name != "mcp":
            raise
        sys.exit("The MCP server needs one more package: pip install 'mcp>=2.3,<3'")
    from mcp_server.tools import DocumentTools

    build_server(tools or DocumentTools()).run()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # when started by path
    main()
