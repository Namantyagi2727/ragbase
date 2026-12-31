"""The MCP server started the way an AI tool starts it, with the real search models. No LLM needed.

Skipped without the `mcp` package. Everything else is tested in tests/unit/test_mcp_*.py.
"""

import asyncio
import sys
from pathlib import Path

import pytest

import ingest

pytest.importorskip("mcp", reason="the MCP server's client tests need the `mcp` package (2.x)")

from mcp import Client, StdioServerParameters, stdio_client  # noqa: E402

pytestmark = pytest.mark.integration

SERVER = Path(__file__).resolve().parents[2] / "mcp_server"
QUESTION = "How much can I spend on food when travelling?"


def test_a_question_is_answered_with_its_source_from_any_folder(sample_corpus, tmp_path):
    index = tmp_path / "index"
    ingest.ingest_documents(ingest_dir=str(sample_corpus), index_dir=str(index))
    server = StdioServerParameters(
        command=sys.executable, args=[str(SERVER)], cwd=tmp_path,
        env={"RAGBASE_INDEX_DIR": str(index), "OLLAMA_BASE_URL": "http://127.0.0.1:9"})      # nothing answers there

    async def conversation():
        with open(tmp_path / "stderr.txt", "w", encoding="utf-8") as log:
            async with Client(stdio_client(server, errlog=log)) as client:
                documents = await client.call_tool("list_documents", {})
                found = await client.call_tool("search_documents", {"question": QUESTION, "limit": 2})
                best = found.structured_content["passages"][0]
                checked = await client.call_tool("check_claim", {
                    "question": QUESTION, "claim": "Travellers can spend some money on food.", "passages": [best["passage"]]})
                return documents, best, checked

    documents, best, checked = asyncio.run(asyncio.wait_for(conversation(), 180))
    assert "policy.txt" in {d["name"] for d in documents.structured_content["documents"]}
    assert best["document"] == "policy.txt" and best["place"] and best["text"]
    assert checked.structured_content["verdict"] == "no_verdict"
    assert "Start Ollama" in checked.structured_content["reason"]
