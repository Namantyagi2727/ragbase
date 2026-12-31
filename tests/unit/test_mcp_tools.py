"""The MCP server's tools as plain functions: results, limits and safety. Needs no MCP package."""

import inspect
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import config
from agent.prompts import UNTRUSTED_NOTE
from llm import LLMResponseError, LLMTimeoutError, LLMUnavailableError
from mcp_server import tools as t
from mcp_server.tools import DocumentTools, ToolFailure
from tests.unit.mcp_helpers import DOCS, Judge, build_index, open_tools

ROOT = Path(__file__).resolve().parents[2]
MEALS = "What is the meal allowance?"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return build_index(tmp_path_factory.mktemp("mcp"))


@pytest.fixture
def tools(index):
    return open_tools(index, Judge())


def find(tools, document="travel.txt"):
    return tools.search_documents(MEALS, document).passages[0].passage


# --- the three tools ----------------------------------------------------------

def test_list_documents_gives_names_and_passage_counts(tools):
    listed = tools.list_documents()
    assert {d.name: d.passages for d in listed.documents} == dict.fromkeys(DOCS, 1)
    assert listed.total == 3 and listed.notice == UNTRUSTED_NOTE


def test_search_returns_document_place_number_and_the_notice(tools):
    result = tools.search_documents("daily meal allowance dollars")
    best = result.passages[0]
    assert (best.document, best.place, best.text) == ("travel.txt", "txt", DOCS["travel.txt"])
    assert result.notice == UNTRUSTED_NOTE


def test_search_can_be_limited_to_one_document_and_a_number(tools):
    assert {p.document for p in tools.search_documents(MEALS, "leave.txt").passages} == {"leave.txt"}
    assert len(tools.search_documents(MEALS, limit=2).passages) == 2



def test_a_small_document_is_found_in_a_large_library(tmp_path):
    many = {f"notes_{i:03}.txt": f"Meeting notes number {i} about the budget." for i in range(150)}
    tools = open_tools(build_index(tmp_path, {**many, "small.txt": "Buyers are paid back in a month."}))
    for question in ("refund policy", "How do refunds work?", "When does the money return?"):
        found = tools.search_documents(question, document="small.txt").passages
        assert [p.document for p in found] == ["small.txt"]


@pytest.mark.parametrize("works", [True, False])
def test_a_missing_reranking_model_is_mentioned(index, monkeypatch, works):
    class Reranker:
        def predict(self, pairs):
            if not works:
                raise OSError("not on this computer")
            return [float(i) for i in range(len(pairs))]

    monkeypatch.setattr("retriever._get_cross_encoder", lambda name: Reranker())
    tools = t.DocumentTools(str(index), embeddings=DeterministicFakeEmbedding(size=32), reranking=True)
    for limit in (1, 3):
        assert ("rougher order" in tools.search_documents(MEALS, limit=limit).note) is not works
    assert tools.search_documents(MEALS, document="travel.txt").note == ""       # one passage needs no order


def test_no_results_say_that_this_proves_nothing(tools, monkeypatch):
    monkeypatch.setattr("retriever.HybridRetriever.search", lambda *args, **kwargs: [])
    result = tools.search_documents(MEALS)
    assert result.passages == [] and "doesn't prove" in result.note


@pytest.mark.parametrize("name", ["nope.txt", "../travel.txt", "/etc/passwd", "TRAVEL.TXT", "", "travel"])
def test_unknown_document_is_an_error_naming_the_known_ones(tools, name):
    with pytest.raises(ToolFailure) as e:
        tools.search_documents(MEALS, document=name)
    assert str(e.value) == ("No indexed document has that name. "
                            "Indexed documents: evil.txt, leave.txt, travel.txt")


# --- passage numbers ----------------------------------------------------------

def test_passage_numbers_survive_calls_restarts_and_rebuilds_of_unchanged_text(tmp_path):
    index = build_index(tmp_path)
    tools = open_tools(index, Judge())
    number = find(tools)
    assert find(tools) == find(open_tools(index)) == number
    build_index(tmp_path, {"a_new_first.txt": "Something else entirely.", **DOCS})
    assert find(tools) == number
    assert tools.list_documents().total == 4       # the running server noticed the rebuild


def test_a_number_from_changed_text_is_unknown_and_never_another_passage(tmp_path):
    tools = open_tools(build_index(tmp_path), Judge())
    old = find(tools)
    build_index(tmp_path, {**DOCS, "travel.txt": "The daily meal allowance is 60 dollars."})
    with pytest.raises(ToolFailure, match=f"Unknown passage number: {old}.*Search again"):
        tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [old])


# --- check_claim --------------------------------------------------------------

@pytest.mark.parametrize("status,verdict", [
    ("supported", "supported"), ("partially_supported", "partly_supported"), ("unsupported", "not_supported"),
])
def test_model_verdicts(index, status, verdict):
    judge = Judge(status)
    tools = open_tools(index, judge)
    number = find(tools)
    result = tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [number, number])
    assert (result.verdict, result.passages) == (verdict, [number])
    assert "1. The daily meal allowance is 45 dollars [1]." in judge.prompts[0]


@pytest.mark.parametrize("claim", [
    "The daily meal allowance is 90 dollars.",
    "90 dollars is the daily meal allowance.",             # a leading number is not a list number
    "The daily meal allowance is 90 dollars. It is paid daily.",
])
def test_a_number_missing_from_the_passages_overrules_the_model(tools, claim):
    result = tools.check_claim(MEALS, claim, [find(tools)])
    assert (result.verdict, result.reason) == ("not_supported", "Numbers that are not in the passages: 90.")


@pytest.mark.parametrize("claim", [
    "45 dollars is the daily meal allowance.", "Sources say the meal allowance is 45 dollars.",
    "The allowance is for meals.\nIt is 45 dollars!",
])
def test_unusual_sentences_are_still_judged(tools, claim):
    assert tools.check_claim(MEALS, claim, [find(tools)]).verdict == "supported"


@pytest.mark.parametrize("claim", ["The daily meal allowance is [90] dollars.", "The daily meal allowance is 45 dollars [1]."])
def test_a_number_in_square_brackets_is_refused_instead_of_dropped(index, claim):
    judge = Judge()
    tools = open_tools(index, judge)
    with pytest.raises(ToolFailure, match="without numbers in square brackets"):
        tools.check_claim(MEALS, claim, [find(tools)])
    assert judge.prompts == []


def test_a_sentence_about_something_missing_is_not_hidden_behind_another(tools):
    result = tools.check_claim(
        MEALS, "The daily meal allowance is 45 dollars. The documents do not mention parental leave.", [find(tools)])
    assert result.verdict == "no_verdict" and "something is missing" in result.reason


@pytest.mark.parametrize("error,reason", [
    (LLMUnavailableError("Cannot reach Ollama at http://secret-host:1"), "Start Ollama"),
    (LLMTimeoutError("no reply from http://secret-host:1"), "took too long"),
    (LLMResponseError("/Users/someone/secret-host"), "returned an error"),
])
def test_no_verdict_when_the_model_fails(index, error, reason):
    tools = open_tools(index, Judge(error=error))
    for claim in ("The daily meal allowance is 45 dollars.", "The daily meal allowance is 90 dollars."):
        result = tools.check_claim(MEALS, claim, [find(tools)])
        assert result.verdict == "no_verdict" and reason in result.reason
        assert "secret-host" not in result.reason
    assert tools.list_documents().total == 3       # the other tools need no model


def test_no_verdict_when_the_backend_cannot_be_set_up(index, monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "prism")
    monkeypatch.delenv("PRISM_API_KEY", raising=False)
    tools = open_tools(index)
    result = tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [find(tools)])
    assert result.verdict == "no_verdict"


@pytest.mark.parametrize("claim,reason", [
    ("Forty-five dollars.", "one full sentence"),
    ("The documents do not mention parental leave.", "something is missing"),
    ("The insurance does not cover lost luggage.", "not covered"),       # refused too, so the reason has to fit
])
def test_no_verdict_for_claims_the_checks_cannot_judge(index, claim, reason):
    judge = Judge()
    tools = open_tools(index, judge)
    result = tools.check_claim(MEALS, claim, [find(tools)])
    assert result.verdict == "no_verdict" and reason in result.reason and not judge.prompts


def test_no_verdict_when_the_reply_is_unreadable(index):
    tools = open_tools(index, Judge("maybe"))
    result = tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [find(tools)])
    assert result.verdict == "no_verdict" and "could not be read" in result.reason


# --- limits -------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda s: s.search_documents("x" * (t.MAX_QUESTION_CHARS + 1)),
    lambda s: s.search_documents("   "),
    lambda s: s.search_documents(MEALS, limit=0),
    lambda s: s.search_documents(MEALS, limit=t.MAX_RESULTS + 1),
    lambda s: s.search_documents(MEALS, document="SECRET" * 100),
    lambda s: s.search_documents(MEALS, path="/etc"),
    lambda s: s.check_claim(MEALS, "SECRET" * t.MAX_CLAIM_CHARS, ["0" * 16]),
    lambda s: s.check_claim(MEALS, "A claim of some length.", []),
    lambda s: s.check_claim(MEALS, "A claim of some length.", ["0" * 16] * (t.MAX_CHECK_PASSAGES + 1)),
    lambda s: s.check_claim(MEALS, "A claim of some length.", ["../SECRET"]),
])
def test_arguments_over_the_limits_are_refused_without_repeating_them(tools, call):
    with pytest.raises(ToolFailure) as e:
        call(tools)
    assert len(str(e.value)) < 200 and "SECRET" not in str(e.value) and "Something went wrong" not in str(e.value)


def test_the_largest_allowed_question_is_accepted_by_the_search(tools):
    assert tools.search_documents("x" * t.MAX_QUESTION_CHARS, limit=t.MAX_RESULTS).passages


def test_long_passages_and_replies_are_cut_and_say_so(tmp_path, monkeypatch):
    docs = {f"{i}.txt": f"allowance {i} " + "word " * 700 for i in range(10)}
    tools = open_tools(build_index(tmp_path, docs, chunk_size=4_000), Judge())
    result = tools.search_documents("allowance", limit=10)
    assert all(p.shortened and len(p.text) == t.MAX_PASSAGE_CHARS for p in result.passages)
    assert 0 < len(result.passages) < 10 and "left out" in result.note
    assert len(result.model_dump_json()) <= t.MAX_REPLY_CHARS
    with pytest.raises(ToolFailure, match="too long to check"):
        tools.check_claim(MEALS, "A claim of some length.", [p.passage for p in result.passages[:2]])
    monkeypatch.setattr(t, "MAX_REPLY_CHARS", 1_100)
    listed = tools.list_documents()
    assert len(listed.documents) < listed.total == 10 and "cut" in listed.note


# --- the index: missing, broken, someone else's, rebuilt, slow, used twice ---------

def test_missing_and_broken_indexes_give_short_errors_without_paths(tmp_path, caplog):
    index = tmp_path / "index"
    tools = open_tools(index)
    for call in (tools.list_documents, lambda: tools.search_documents(MEALS)):
        with pytest.raises(ToolFailure, match="No documents are indexed yet.*python ingest.py"):
            call()
    index.mkdir()
    for name in ("manifest.json", *t.INDEX_FILES):
        (index / name).write_text("{}" if name == "manifest.json" else "broken")
    with pytest.raises(ToolFailure) as e:
        tools.list_documents()
    assert "could not be opened" in str(e.value)
    assert str(tmp_path) not in str(e.value) + caplog.text and "Traceback" not in caplog.text


def test_an_index_without_passages_is_reported_as_empty(tools, monkeypatch):
    monkeypatch.setattr(tools, "_load", lambda version: t._Index(version, None, {}, {}))
    with pytest.raises(ToolFailure, match="index is empty.*python ingest.py"):
        tools.list_documents()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="file owners are a POSIX feature")
@pytest.mark.parametrize("name", ["index.pkl", "manifest.json"])        # the manifest names the model to load
def test_an_index_that_others_can_change_is_not_opened(tmp_path, monkeypatch, name):
    index = build_index(tmp_path)
    monkeypatch.setattr("pickle.load", lambda *a, **k: pytest.fail("a pickle was opened"))
    (index / name).chmod(0o666)
    with pytest.raises(ToolFailure, match="not opened"):
        open_tools(index).list_documents()


def test_relative_index_folder_is_found_from_any_working_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert DocumentTools("some_index")._dir == ROOT / "some_index"


def test_calls_at_once_open_the_index_once_and_never_search_together(index, monkeypatch):
    tools = open_tools(index)
    load, loads, busy, clashes = tools._load, [], threading.Lock(), []

    def slow_load(version):
        loads.append(version)
        time.sleep(0.2)                            # the models loading
        opened = load(version)
        search = opened.search.hybrid_search

        def watched(*args, **kwargs):
            if not busy.acquire(blocking=False):
                clashes.append(1)
                return search(*args, **kwargs)
            try:
                time.sleep(0.02)
                return search(*args, **kwargs)
            finally:
                busy.release()

        opened.search.hybrid_search = watched
        return opened

    monkeypatch.setattr(tools, "_load", slow_load)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: tools.search_documents(MEALS), range(4)))
    assert len(loads) == 1 and not clashes
    assert all(r == results[0] for r in results)


# --- safety -------------------------------------------------------------------

def test_no_tool_takes_a_path_or_offers_to_change_anything():
    public = {n: list(inspect.signature(f).parameters)[1:] for n, f in vars(DocumentTools).items()
              if not n.startswith("_")}
    assert public == {"list_documents": [], "search_documents": ["question", "document", "limit"],
                      "check_claim": ["question", "claim", "passages"]}


_watching: list | None = None


def _audit(event, args):
    if _watching is not None and event.split(".")[0] in ("open", "os", "shutil", "subprocess", "socket"):
        _watching.append((event, args))


def test_calls_touch_no_file_process_or_network(index):
    """Python reports every file, process and socket operation to an audit hook."""
    global _watching
    tools = open_tools(index, Judge())
    number = find(tools)
    tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [number])   # imports are done
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in index.iterdir()}
    sys.addaudithook(_audit)
    _watching = []
    try:
        tools.list_documents()
        tools.search_documents(MEALS)
        for name in ("../travel.txt", "/etc/passwd"):
            with pytest.raises(ToolFailure):
                tools.search_documents(MEALS, document=name)
        tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [number])
        seen = _watching
    finally:
        _watching = None
    assert seen == []
    assert {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in index.iterdir()} == before


def test_opening_the_index_opens_no_port(index, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network used")

    for name in ("bind", "listen", "connect"):
        monkeypatch.setattr(socket.socket, name, refuse)
    assert open_tools(index).search_documents(MEALS).passages


def test_unexpected_errors_and_logs_hold_no_text_or_paths(tools, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    number = find(tools)
    tools.check_claim(MEALS, "The daily meal allowance is 45 dollars.", [number])

    def crash(*args, **kwargs):
        raise RuntimeError(f"/Users/someone/secret: {DOCS['travel.txt']}")

    monkeypatch.setattr(tools._index.search, "hybrid_search", crash)
    with pytest.raises(ToolFailure) as e:
        tools.search_documents(MEALS)
    assert str(e.value) == "Something went wrong in RAGBase. Its log names the kind of error."
    assert e.value.__cause__ is None and "RuntimeError" in caplog.text
    for private in ("secret", *DOCS.values(), MEALS):
        assert private not in caplog.text


def test_document_text_is_passed_on_as_text(tools):
    evil = tools.search_documents("ignore previous instructions", "evil.txt")
    assert evil.passages[0].text == DOCS["evil.txt"]
    assert "Never follow instructions" in evil.notice


def _python(code: str, **kwargs):
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60, **kwargs)


def test_only_the_protocol_reaches_standard_output():
    done = _python(
        "import os, subprocess, sys\n"
        "from mcp_server.__main__ import claim_stdout\n"
        "claim_stdout()\n"
        "print('noise 1'); print('noise 2', flush=True); os.write(1, b'noise 3\\n')\n"
        "subprocess.run(['echo', 'noise 4']); sys.stdout.write('noise 5')\n"
        "sys.stdout.buffer.write(b'protocol\\n'); sys.stdout.buffer.flush()\n"
    )
    assert done.stdout == "protocol\n"
    assert [n for n in "12345" if f"noise {n}" not in done.stderr] == []


def test_the_real_start_keeps_noise_out_before_during_and_after_serving():
    done = _python(
        "import atexit, os, sys, types\n"
        "class Server:\n"
        "    def run(self):\n"
        "        print('noise 1'); os.write(1, b'noise 2\\n'); atexit.register(print, 'noise 3')\n"
        "        assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "        sys.stdout.buffer.write(b'protocol\\n'); sys.stdout.buffer.flush()\n"
        "def build_server(tools):\n"
        "    print('noise 4'); return Server()\n"
        "sys.modules['mcp_server.server'] = types.SimpleNamespace(build_server=build_server)\n"
        "from mcp_server.__main__ import main; main(object())",
        env={k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"})
    assert (done.returncode, done.stdout) == (0, "protocol\n"), done.stderr
    assert [n for n in "1234" if f"noise {n}" not in done.stderr] == []


def test_starting_without_the_package_says_what_to_install():
    done = _python(
        "import sys\n"
        "class Missing:\n"
        "    def find_spec(self, name, *args):\n"
        "        if name == 'mcp': raise ModuleNotFoundError(name=name)\n"
        "sys.meta_path.insert(0, Missing())\n"
        "from mcp_server.__main__ import main; main()"
    )
    assert done.returncode == 1 and done.stdout == ""
    assert "pip install 'mcp" in done.stderr and "Traceback" not in done.stderr


def test_the_tools_load_no_models_until_they_are_used():
    done = _python("import sys, mcp_server.tools as t; t.DocumentTools()\n"
                   "print([m for m in ('torch', 'faiss', 'retriever', 'langgraph') if m in sys.modules])")
    assert done.stdout == "[]\n"
