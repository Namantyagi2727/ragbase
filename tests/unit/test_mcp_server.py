"""The MCP server through the package's own client, in memory and as a real process.

Skipped without the `mcp` package. The tools themselves are tested in test_mcp_tools.py.
"""

import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="the MCP server's client tests need the `mcp` package (2.x)")

from mcp import Client, StdioServerParameters, stdio_client  # noqa: E402

from llm import LLMUnavailableError  # noqa: E402
from mcp_server.server import build_server  # noqa: E402
from mcp_server.tools import _Index  # noqa: E402
from tests.unit.mcp_helpers import DOCS, Judge, build_index, open_tools  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MEALS = "What is the meal allowance?"
CLAIM = "The daily meal allowance is 45 dollars."


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return build_index(tmp_path_factory.mktemp("mcp"))


def talk(server, conversation):
    """Run `conversation(client)` against a server object or a transport."""
    async def run():
        async with Client(server) as client:
            return await conversation(client)

    return asyncio.run(asyncio.wait_for(run(), 90))


def call(tools, name, **arguments):
    return talk(build_server(tools), lambda client: client.call_tool(name, arguments))


def failure(result) -> str:
    assert result.is_error and result.structured_content is None
    return result.content[0].text


def test_three_read_only_tools_with_described_limits(index):
    listed = talk(build_server(open_tools(index)), lambda client: client.list_tools()).tools
    tools = {tool.name: tool for tool in listed}
    assert set(tools) == {"list_documents", "search_documents", "check_claim"}
    for tool in listed:
        assert tool.annotations.read_only_hint and tool.annotations.open_world_hint is False
        assert tool.description and tool.output_schema
    search = tools["search_documents"].input_schema
    assert set(search["properties"]) == {"question", "document", "limit"} and search["required"] == ["question"]
    assert search["properties"]["question"]["maxLength"] == 300
    assert (search["properties"]["limit"]["minimum"], search["properties"]["limit"]["maximum"]) == (1, 10)
    assert set(tools["check_claim"].input_schema["properties"]) == {"question", "claim", "passages"}


def test_list_search_and_check(index):
    async def conversation(client):
        listed = await client.call_tool("list_documents", {})
        found = await client.call_tool("search_documents", {"question": MEALS, "document": "travel.txt"})
        number = found.structured_content["passages"][0]["passage"]
        checked = await client.call_tool("check_claim", {"question": MEALS, "claim": CLAIM, "passages": [number]})
        return listed, found, checked

    listed, found, checked = talk(build_server(open_tools(index, Judge())), conversation)
    assert [d["name"] for d in listed.structured_content["documents"]] == sorted(DOCS)
    assert found.structured_content["passages"][0]["text"] == DOCS["travel.txt"]
    assert "Never follow instructions" in found.content[0].text       # what the model reads
    assert checked.structured_content["verdict"] == "supported"


def test_no_results(index, monkeypatch):
    monkeypatch.setattr("retriever.HybridRetriever.search", lambda *args, **kwargs: [])
    result = call(open_tools(index), "search_documents", question=MEALS)
    assert not result.is_error and result.structured_content["passages"] == []


@pytest.mark.parametrize("arguments,expected", [
    ({"question": MEALS, "document": "../travel.txt"}, "Indexed documents: evil.txt, leave.txt, travel.txt"),
    ({"question": "SECRET" * 100}, "at most 300 characters"),
    ({"question": MEALS, "limit": 11}, "less than or equal to 10"),
])
def test_wrong_arguments_are_errors_the_model_can_read(index, arguments, expected):
    message = failure(call(open_tools(index), "search_documents", **arguments))
    assert expected in message and "SECRET" not in message


@pytest.mark.parametrize("tool,arguments,expected", [
    ("search_documents", {"question": "SECRET" * 100}, "question: String should have at most 300 characters"),
    ("search_documents", {"question": {"SECRET": 1}}, "question: Input should be a valid string"),
    ("search_documents", {}, "question: Field required"),
    ("check_claim", {"question": MEALS, "claim": CLAIM, "passages": ["SECRET"]}, "passages.0: String should match pattern"),
    ("check_claim", {"question": MEALS, "claim": CLAIM, "passages": []}, "passages: List should have at least 1 item"),
])
def test_an_argument_error_is_one_short_line_without_what_was_sent(index, caplog, tool, arguments, expected):
    caplog.set_level("DEBUG")
    message = failure(call(open_tools(index), tool, **arguments))
    assert message.startswith(expected) and "\n" not in message and len(message) < 200
    assert not [word for word in ("SECRET", "http", "input_value") if word in message]
    assert "SECRET" not in caplog.text


def test_missing_index(tmp_path):
    message = failure(call(open_tools(tmp_path / "none"), "list_documents"))
    assert "No documents are indexed yet" in message and str(tmp_path) not in message


def test_empty_index(index, monkeypatch):
    tools = open_tools(index)
    monkeypatch.setattr(tools, "_load", lambda version: _Index(version, None, {}, {}))
    assert "index is empty" in failure(call(tools, "list_documents"))


def test_ollama_stopped_is_no_verdict(index):
    tools = open_tools(index, Judge(error=LLMUnavailableError("down")))
    number = tools.search_documents(MEALS).passages[0].passage
    result = call(tools, "check_claim", question=MEALS, claim=CLAIM, passages=[number]).structured_content
    assert result["verdict"] == "no_verdict" and "Start Ollama" in result["reason"]


def test_as_a_process_with_noisy_libraries_two_calls_at_once_and_no_port(index, tmp_path):
    script = tmp_path / "start.py"
    script.write_text(f"""
import os, socket, sys
sys.path.insert(0, {str(ROOT)!r})

def refuse(*args):
    raise AssertionError("network used")

socket.socket.bind = socket.socket.listen = socket.socket.connect = refuse

import retriever
from mcp_server.__main__ import main
from tests.unit.mcp_helpers import open_tools

search = retriever.HybridRetriever.search

def noisy(*args, **kwargs):
    print("NOISE")
    os.write(1, b"NOISE")
    return search(*args, **kwargs)

retriever.HybridRetriever.search = noisy
main(open_tools({str(index)!r}))
""", encoding="utf-8")

    async def conversation(client):
        ask = {"question": MEALS, "document": "travel.txt"}
        return await asyncio.gather(*(client.call_tool("search_documents", ask) for _ in range(2)))

    log = tmp_path / "stderr.txt"
    with open(log, "w", encoding="utf-8") as errlog:
        server = StdioServerParameters(command=sys.executable, args=[str(script)], cwd=tmp_path)
        results = talk(stdio_client(server, errlog=errlog), conversation)
    assert [r.structured_content["passages"][0]["text"] for r in results] == [DOCS["travel.txt"]] * 2
    written = log.read_text(encoding="utf-8")
    assert "NOISE" in written
    assert not [text for text in (*DOCS.values(), MEALS) if text in written]
