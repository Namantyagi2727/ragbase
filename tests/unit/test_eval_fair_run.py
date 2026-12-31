"""Question sets, fair runs, "paste everything" and what is measured, with a scripted model (no server)."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations, permutations

import httpx
import pytest

import config
from agent.team_prompts import Note
from answer_rules import ANSWER_LINE, SHARED_RULES
from evals import compare, dataset, judge, report, runner
from evals.__main__ import main as cli
from evals.meter import MeteredModel, PromptTooLongError, estimate_tokens
from llm.base import LLMError, LLMResponseError, LLMResult, LLMTimeoutError, LLMUnavailableError
from llm.ollama import OllamaChatModel
from llm.structured import complete_structured, parse_model
from tests.unit import eval_helpers as h

THREE = ["standard", "agentic", "everything"]


@pytest.fixture
def locked_file(tmp_path, monkeypatch):
    return h.make_set(tmp_path, monkeypatch)


# --- question sets ----------------------------------------------------------

def test_the_small_set_is_the_default_and_uses_the_apps_own_limits():
    cfg = runner.EvalConfig(out_dir="x")
    assert (cfg.question_set, cfg.part, cfg.fair, cfg.modes) == ("small", "dev", False, ["standard", "agentic"])
    assert (cfg.top_k, cfg.max_evidence, cfg.num_ctx) == (config.TOP_K, config.AGENT_MAX_EVIDENCE, config.LLM_NUM_CTX)
    assert (cfg.call_timeout_s, cfg.agent_timeout_s) == (config.LLM_TIMEOUT_S, config.AGENT_TIME_BUDGET_S)
    assert cfg.answer_tokens is cfg.think is cfg.sampling is None
    assert dataset.question_set().cases() == dataset.load_cases()


def test_a_named_set_has_its_own_corpus_cases_and_labels(locked_file, tmp_path):
    large = dataset.question_set("large")
    assert [c.id for c in large.cases()] == ["D1", "D2", "D3", "D4"]
    revision = {"version": "1.1.0", "kind": "optional_fact", "review_status": "approved", "rationale": "test",
                "fact_updates": {"f1": {"required": False}}}
    large.revisions_file.write_text("".join(json.dumps({**revision, "case_id": c}) + "\n" for c in ("D1", "L1")))
    assert not large.cases(labels="1.1")[0].expected_facts[0].required       # L1's revision is for the locked part
    assert large.cases(labels="1.0")[0].expected_facts[0].required
    assert dataset.case_problems(large.cases(), large.corpus_dir) == []


def test_an_unknown_set_is_named_in_the_message(locked_file, tmp_path, capsys):
    assert cli(["run", "--set", "huge", "--out", str(tmp_path / "x")]) == 3
    assert "unknown question set 'huge'; known: small, large" in capsys.readouterr().err


def test_a_changed_corpus_stops_the_run(locked_file, tmp_path):
    (tmp_path / "sets/large/corpus/alpha.txt").write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch for corpus/alpha.txt"):
        h.run(h.config_for(tmp_path))


# --- search settings --------------------------------------------------------

FINAL = {"chunk_size": 1200, "chunk_overlap": 150, "title_lines": True, "candidate_pool": 50, "reranking": True, "top_k": 12,
         "max_evidence": 12, "num_ctx": 12288, "answer_tokens": 1024, "search_device": "cpu"}


def test_a_fair_run_uses_the_final_search_settings_and_the_small_set_keeps_its_own(tmp_path):
    fair = asdict(runner.EvalConfig(out_dir="x", question_set="large"))
    assert {k: fair[k] for k in FINAL} == FINAL
    small = asdict(runner.EvalConfig(out_dir="x"))
    assert {k: small[k] for k in FINAL} == {
        "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP, "title_lines": False,
        "candidate_pool": config.CANDIDATE_POOL, "reranking": config.RERANKING_ENABLED, "top_k": config.TOP_K,
        "max_evidence": config.AGENT_MAX_EVIDENCE, "num_ctx": config.LLM_NUM_CTX, "answer_tokens": None, "search_device": None}
    own = runner.EvalConfig(out_dir="x", question_set="large", chunk_size=800, title_lines=False, reranking=False, candidate_pool=20)
    assert (own.chunk_size, own.title_lines, own.reranking, own.candidate_pool) == (800, False, False, 20)


def test_the_command_line_leaves_the_defaults_to_the_set(locked_file, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(runner, "preflight", lambda cfg: seen.append(asdict(cfg)) or "stop here")
    for args in ([], ["--set", "large"], ["--set", "large", "--no-title-lines", "--no-rerank", "--chunk-size", "800"]):
        assert cli(["run", "--out", str(tmp_path / "x"), "--model", "tiny", *args]) == 3
    small, fair, own = seen
    assert small == asdict(runner.EvalConfig(out_dir=str(tmp_path / "x"), generator_model="tiny"))
    assert {k: fair[k] for k in FINAL} == FINAL
    assert (own["title_lines"], own["reranking"], own["chunk_size"], own["chunk_overlap"]) == (False, False, 800, 150)


def test_the_search_settings_reach_the_index_and_the_retriever(locked_file, tmp_path, monkeypatch):
    seen = {}
    for module, name in ((runner.ingest, "ingest_documents"), (runner.r, "get_retriever")):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda real=real, name=name, **kw: seen.update({name: kw}) or real(**kw))
    h.run(h.config_for(tmp_path, modes=["standard"]))
    built, found = seen["ingest_documents"], seen["get_retriever"]
    assert (built["chunk_size"], built["chunk_overlap"], built["title_lines"], built["device"]) == (1200, 150, True, "cpu")
    assert (found["candidate_pool"], found["top_k"], found["device"]) == (50, 12, "cpu")
    texts = [c["text"] for c in runner.r.load_tfidf(str(tmp_path / "run/index"))[2]]
    assert sorted(t.split("\n")[0] for t in texts) == ["Alpha depot, 2025", "Beta depot, 2025"]


def test_a_set_without_titles_stops_before_any_model_call(locked_file, tmp_path):
    manifest = tmp_path / "sets/large/corpus/MANIFEST.json"
    data = json.loads(manifest.read_text())
    del data["titles"]["corpus/beta.txt"]
    manifest.write_text(json.dumps(data))
    server = h.Server()
    with pytest.raises(ValueError, match="no usable title .* beta.txt"):
        h.run(h.config_for(tmp_path), server)
    assert not server.prompts and not (tmp_path / "run/records.jsonl").exists()
    h.run(h.config_for(tmp_path, title_lines=False), server)


def test_the_slice_has_the_titles_of_the_full_documents():
    full, part = (runner.ingest.read_titles(str(dataset.SETS_DIR / name / "corpus")) for name in ("nist", "nist_slice"))
    files = runner.ingest.list_ingestible_files(str(dataset.SETS_DIR / "nist_slice/corpus"))
    assert files and part == {name: full[name] for name in files}


def _interrupted(tmp_path, **fields):
    cfg = h.config_for(tmp_path, modes=["standard"], **fields)
    with pytest.raises(KeyboardInterrupt):
        h.run(cfg, h.Server(fail_at=3, error=KeyboardInterrupt("power cut")))
    return cfg


@pytest.mark.parametrize("change", [{"chunk_size": 800}, {"chunk_overlap": 0}, {"title_lines": False}, {"candidate_pool": 20},
                                    {"search_device": "mps"}, {"num_ctx": 16384}])
def test_a_run_cannot_be_continued_with_other_search_settings(locked_file, tmp_path, change):
    _interrupted(tmp_path)
    with pytest.raises(ValueError, match=f"other settings .{next(iter(change))}"):
        h.run(h.config_for(tmp_path, modes=["standard"], **change))


def test_a_run_from_before_a_setting_existed_counts_as_run_without_it(locked_file, tmp_path):
    cfg = _interrupted(tmp_path)
    path = tmp_path / "run/config.json"
    saved = json.loads(path.read_text())
    del saved["config"]["title_lines"], saved["config"]["search_device"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="title_lines, search_device"):
        h.run(cfg)


@pytest.mark.parametrize("change", [{"chunk_size": 800}, {"chunk_overlap": 0}, {"title_lines": False}, {"embed_model": "other"},
                                    {"search_device": "mps"}])
def test_an_index_is_only_reused_with_the_settings_it_was_built_with(locked_file, tmp_path, monkeypatch, change):
    """The crash came after the index and before config.json, so only the index can tell."""
    built = []
    real = runner.ingest.ingest_documents
    monkeypatch.setattr(runner.ingest, "ingest_documents", lambda **kw: built.append(kw) or real(**kw))
    _interrupted(tmp_path)
    for name in ("config.json", "records.jsonl"):
        (tmp_path / "run" / name).unlink()
    server = h.Server()
    with pytest.raises(ValueError, match=f"index .* other settings .*{next(iter(change))}"):
        h.run(h.config_for(tmp_path, modes=["standard"], **change), server)
    assert not server.prompts
    h.run(h.config_for(tmp_path, modes=["standard"]), server)
    assert len(built) == 1


def test_an_index_of_other_documents_is_not_reused(locked_file, tmp_path):
    cfg = _interrupted(tmp_path)
    corpus = tmp_path / "sets/large/corpus"
    (corpus / "alpha.txt").write_text("The Alpha depot opens at 8.")
    data = json.loads((corpus / "MANIFEST.json").read_text())
    data["files"]["corpus/alpha.txt"] = hashlib.sha256((corpus / "alpha.txt").read_bytes()).hexdigest()
    (corpus / "MANIFEST.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="other settings .corpus"):
        h.run(cfg)


# --- order ------------------------------------------------------------------

def test_every_approach_gets_every_place_and_every_neighbour_equally_often():
    orders = [runner.turn_order(THREE, q, 1) for q in range(6)]
    assert len({tuple(o) for o in orders}) == 6
    for place in range(3):
        assert Counter(o[place] for o in orders) == dict.fromkeys(THREE, 2)
    for a, b in combinations(THREE, 2):
        assert sum(o.index(a) < o.index(b) for o in orders) == 3
    for q in range(6):                                                     # and once each over three repeats
        assert {runner.turn_order(THREE, q, r)[0] for r in (1, 2, 3)} == set(THREE)


FOUR = ["standard", "agentic", "team", "everything"]
LOCKED_TYPES = {"one place": 16, "two steps": 16, "several documents": 16, "comparing editions": 12, "conflict": 8, "no answer": 12}


def _uneven(orders):
    """How far places and direct neighbours are from equally often: the largest count minus the smallest, for each."""
    names = sorted(orders[0])
    places = Counter((place, name) for o in orders for place, name in enumerate(o))
    pairs = Counter(pair for o in orders for pair in zip(o, o[1:], strict=False))
    return (max(places[p, n] for p in range(len(names)) for n in names) - min(places[p, n] for p in range(len(names)) for n in names),
            max(pairs[a, b] for a, b in permutations(names, 2)) - min(pairs[a, b] for a, b in permutations(names, 2)))


def test_four_approaches_take_four_orders():
    orders = [runner.turn_order(FOUR, q, 1) for q in range(4)]
    assert len({tuple(o) for o in orders}) == 4 and _uneven(orders) == (0, 0)
    assert {pair for o in orders for pair in zip(o, o[1:], strict=False)} == set(permutations(FOUR, 2))   # each once
    for q in range(4):                                                     # and every place once over four repeats
        assert {runner.turn_order(FOUR, q, r)[0] for r in range(1, 5)} == set(FOUR)


def test_other_numbers_of_approaches_are_refused_until_someone_works_out_their_order():
    with pytest.raises(ValueError, match="no balanced order for 5"):
        runner.turn_order([*FOUR, "x"], 0, 1)


@pytest.mark.parametrize("number,overall,by_type", [(2, 0, 0), (3, 2, 2), (4, 0, 0)])
@pytest.mark.parametrize("mixed", [False, True])
def test_the_balance_over_the_80_locked_questions_and_within_each_type(number, overall, by_type, mixed):
    """With three approaches it takes six questions to use every order. 80 is no multiple of six, nor are most types."""
    modes = FOUR[:number]
    kinds = [kind for kind, n in LOCKED_TYPES.items() for _ in range(n)]
    if mixed:                                                              # the order of the file makes no difference
        random.Random(3).shuffle(kinds)
    cases = [dataset.Case.model_validate(h.case(f"Q{i}", f"Question {i}?", category="direct_factual")).model_copy(
        update={"category": kind}) for i, kind in enumerate(kinds)]
    orders = {}
    for _, c, mode, _ in runner.schedule(runner.EvalConfig(out_dir="x", modes=modes, repeats=1, fair=True), cases):
        orders.setdefault((c.id, c.category), []).append(mode)
    assert [q for q, _ in orders] == [c.id for c in cases]                 # still one question after the other
    assert max(_uneven(list(orders.values()))) <= overall
    for kind in LOCKED_TYPES:
        assert max(_uneven([o for (_, k), o in orders.items() if k == kind])) <= by_type


def test_documents_that_do_not_fit_are_left_out_of_the_turns(locked_file, tmp_path, monkeypatch):
    """Paste everything makes no model call then, so the balance has to hold among the others."""
    for name in ("alpha", "beta"):                                         # the documents fit, and then they don't
        cfg = h.config_for(tmp_path, modes=[*THREE, "no_documents"], out_dir=str(tmp_path / name))
        if name == "beta":
            real = runner.load_documents
            monkeypatch.setattr(runner, "load_documents", lambda folder, real=real: [
                d.model_copy(update={"page_content": d.page_content + " 1.2" * 3000}) for d in real(folder)])
        h.run(cfg)
    fits, too_long = (json.loads((tmp_path / name / "config.json").read_text())["order"] for name in ("alpha", "beta"))
    assert fits == {"in_turn": THREE, "after_them": ["no_documents"]}
    assert too_long == {"in_turn": ["standard", "agentic"], "after_them": ["everything", "no_documents"]}
    recs = [r for r in h.records(cfg)]
    assert {r["position"] for r in recs if r["mode"] == "everything"} == {3}
    assert Counter(r["position"] for r in recs if r["mode"] == "agentic") == {1: 2, 2: 2}
    assert all(r["status"] == "does_not_fit" for r in recs if r["mode"] == "everything")


def test_a_fair_run_pastes_everything_for_all_questions_or_for_none(locked_file, tmp_path):
    cases = dataset.question_set("large").cases()[:2]
    cases[1] = cases[1].model_copy(update={"question": "When? " * 40})
    docs = runner.load_documents(dataset.question_set("large").corpus_dir)
    probe = h.config_for(tmp_path, modes=["everything"], answer_tokens=100)
    short, long = (runner.everything_tokens(probe, c, docs) for c in cases)
    assert short < long
    for window, statuses in ((long + 100, {"answered"}), (long + 99, {"does_not_fit"})):
        cfg = h.config_for(tmp_path, modes=["everything"], answer_tokens=100, num_ctx=window, title_lines=False, out_dir=str(tmp_path / str(window)))
        h.run(cfg, cases=cases)
        assert {r["status"] for r in h.records(cfg)} == statuses


@pytest.mark.parametrize("questions,repeats", [(40, 3), (80, 1)])
def test_the_order_is_balanced_for_any_number_of_questions_and_repeats(questions, repeats):
    firsts = Counter(runner.turn_order(THREE, q, r)[0] for r in range(1, repeats + 1) for q in range(questions))
    assert max(firsts.values()) - min(firsts.values()) <= 1


def test_a_fair_run_finishes_one_question_before_the_next_and_the_old_order_is_kept():
    cases = [dataset.Case.model_validate(c) for c in h.DEV]
    fair = runner.EvalConfig(out_dir="x", modes=["no_documents", *THREE], repeats=1, fair=True)
    jobs = list(runner.schedule(fair, cases))
    assert jobs == list(runner.schedule(fair, cases))
    for i, c in enumerate(cases):
        block = jobs[4 * i:4 * i + 4]
        assert {j[1].id for j in block} == {c.id} and [j[3] for j in block] == [1, 2, 3, 4]
        assert block[-1][2] == "no_documents"                              # never between compared approaches
    old = list(runner.schedule(runner.EvalConfig(out_dir="x", repeats=2), cases[:2]))
    assert [(r, m, c.id) for r, c, m, _ in old] == [
        (r, m, c) for r in (1, 2) for m in ("standard", "agentic") for c in ("D1", "D2")]


# --- paste everything -------------------------------------------------------

def _everything(tmp_path, window):
    docs = runner.load_documents(dataset.question_set("large").corpus_dir)
    case = dataset.question_set("large").cases()[0]
    server = h.Server()
    cfg = h.config_for(tmp_path, num_ctx=window, answer_tokens=100)
    return runner.run_everything(case, docs, MeteredModel(server, window, "Request 1", 100), cfg), server


def test_a_prompt_exactly_at_the_limit_is_sent_and_one_token_more_does_not_fit(locked_file, tmp_path):
    too_big, server = _everything(tmp_path, 100)
    limit = too_big["estimated_tokens"] + 100
    assert too_big["status"] == "does_not_fit" and too_big["window"] == 100 and not server.prompts
    assert "error" not in too_big and "answer" not in too_big
    fits, server = _everything(tmp_path, limit)
    assert fits["status"] == "answered" and len(server.prompts) == 1
    over, server = _everything(tmp_path, limit - 1)
    assert over["status"] == "does_not_fit" and not server.prompts


def test_everything_holds_every_document_in_order_before_the_question(locked_file, tmp_path):
    rec, server = _everything(tmp_path, 8192)
    prompt = server.prompts[0][1]["content"]
    places = [prompt.index(x) for x in ('source="alpha.txt"', h.DOCS["alpha.txt"], 'source="beta.txt"',
                                        h.DOCS["beta.txt"], "When does the Alpha depot open")]
    assert places == sorted(places)
    assert rec["cited_ids"] == ["1"] and rec["citations"]["ok"] and rec["retrieval_calls"] == 0


def test_documents_that_would_be_left_out_stop_the_run(locked_file, tmp_path):
    corpus = dataset.question_set("large").corpus_dir
    (corpus / "empty.txt").write_text(" ")
    with pytest.raises(ValueError, match="empty.txt has no text"):
        runner.load_documents(corpus)


# --- measurements -----------------------------------------------------------

def _call(prompt_tokens, completion_tokens=10, window=4096, text="word " * 1000, **fields):
    class Model:
        backend, model = "fake", "m"

        def complete(self, messages, **kwargs):
            return LLMResult("ok", "m", "fake", prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, **fields)

    metered = MeteredModel(Model(), window)
    metered.complete([{"role": "user", "content": text}])
    return metered.calls[0]


def test_a_prompt_that_may_have_been_cut_is_flagged():
    assert not _call(1000)["prompt_may_be_cut"]
    assert _call(4086)["prompt_may_be_cut"]                                # the window is full
    assert _call(300)["prompt_may_be_cut"]                                 # far fewer tokens than were sent
    assert not _call(300, cached_prompt_tokens=700)["prompt_may_be_cut"]   # the rest was reused
    assert not _call(None)["prompt_may_be_cut"]                            # no count, but it surely fits
    assert _call(None, window=500)["prompt_may_be_cut"]


def test_the_estimate_runs_high_for_words_numbers_capitals_and_other_scripts():
    def pieces(text):
        return estimate_tokens([{"role": "user", "content": text}]) - estimate_tokens([{"role": "user", "content": ""}])

    assert pieces("The daily meal allowance") == 5
    assert pieces("12,345.67") == 9
    assert pieces("SECTION") == 3
    assert pieces("é日") == len("é日".encode())


def test_each_answer_records_its_times_its_place_and_what_the_server_said(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=[*THREE, "no_documents"])
    server = h.run(cfg)
    recs = h.records(cfg)
    assert len(recs) == 16
    for rec in recs:
        assert {"search_s", "model_s", "latency_s", "position", "over_app_time_limit"} <= rec.keys()
        assert not rec["prompt_may_be_cut"] and not rec["thinking_found"]
        for call in rec["calls"]:
            assert (call["prompt_s"], call["answer_s"], call["load_s"], call["stop_reason"]) == (0.5, 0.1, 0.0, "stop")
    searched = {rec["mode"] for rec in recs if rec["retrieval_calls"]}
    assert searched == {"standard", "agentic"}
    meta = json.loads((tmp_path / "run/config.json").read_text())
    assert meta["environment"]["model"] == {"name": "tiny:latest", "digest": "d" * 64}
    assert meta["config"]["num_ctx"] == 12288 and meta["config"]["call_timeout_s"] == 600
    assert meta["config"]["max_evidence"] == meta["config"]["top_k"] == 12 and meta["config"]["think"] is False
    assert meta["everything"] == {"documents": ["alpha.txt", "beta.txt"], "pieces": 2, "documents_before_question": True}
    # one warm-up, which is no record, and one second read per "everything" answer
    assert meta["runtime"][0]["warm_up"]["estimated_tokens"] and server.prompts[0][-1]["content"] == runner.REREAD_QUESTION
    assert len(server.prompts) == 1 + sum(rec["llm_calls"] for rec in recs) + 4


def test_only_the_calls_of_one_answer_share_a_first_line(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, repeats=2)
    server = h.run(cfg)
    lines = Counter(p[0]["content"].split("\n")[0] for p in server.prompts[1:])
    assert len(lines) == len(h.DEV) * 3 * 2 and all(line.startswith("Request ") for line in lines)
    # The second read repeats the line and the documents, so only the question is new to the server.
    prompts = [p for p in server.prompts if 'source="beta.txt"' in p[-1]["content"]]
    first = next(p for i, p in enumerate(prompts) if runner.REREAD_QUESTION in prompts[i + 1][1]["content"])
    again = prompts[prompts.index(first) + 1]
    assert first[0] == again[0]
    assert first[1]["content"].split("\n\nQuestion:")[0] == again[1]["content"].split("\n\nQuestion:")[0]
    rec = next(x for x in h.records(cfg) if x["mode"] == "everything")
    assert rec["reread"]["prompt_s"] == 0.5 and rec["llm_calls"] == len(rec["calls"]) == 1


def test_the_bare_question_has_no_documents_and_no_rules(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["no_documents"], fair=False)
    server = h.run(cfg)
    assert server.prompts[0] == [{"role": "user", "content": h.DEV[0]["question"]}]


def test_every_approach_gets_the_same_instructions_in_a_fair_run(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=[*THREE, "no_documents"])
    server = h.run(cfg)
    answers = [p for p in server.prompts[1:] if len(p) == 2 and "You plan" not in p[0]["content"]]
    assert {p[0]["content"].split("\n\n", 1)[1] for p in answers} == {SHARED_RULES.system}
    assert all(p[1]["content"].endswith(f"\n\n{SHARED_RULES.closing}") for p in answers)
    bare = [p[0]["content"] for p in server.prompts[1:] if len(p) == 1]
    assert len(bare) == 4 and all(ANSWER_LINE in p and "evidence" not in p for p in bare)
    assert ANSWER_LINE in SHARED_RULES.closing
    meta = json.loads((tmp_path / "run/config.json").read_text())
    assert meta["instructions"]["closing"] == SHARED_RULES.closing


def test_thinking_in_an_answer_is_flagged(locked_file, tmp_path):
    class Thinker(h.Server):
        def complete(self, messages, **kwargs):
            result = super().complete(messages, **kwargs)
            result.text = "<think>Let me see.</think> It opens at 7 [1]."
            return result

    cfg = h.config_for(tmp_path, modes=["standard"])
    h.run(cfg, Thinker())
    assert all(rec["thinking_found"] for rec in h.records(cfg))


# --- limits -----------------------------------------------------------------

def test_the_limits_reach_the_server_the_same_way_for_every_model(monkeypatch):
    sent = []

    def handler(request):
        sent.append((json.loads(request.content), request.extensions["timeout"]["read"]))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    for cfg in (runner.EvalConfig(out_dir="x"), runner.EvalConfig(out_dir="x", fair=True, num_ctx=16384)):
        model = runner.default_model_factory(cfg)(1)
        model._transport = httpx.MockTransport(handler)
        model.complete([{"role": "user", "content": "hi"}])
    (app, app_timeout), (fair, fair_timeout) = sent
    assert app["options"] == {"temperature": config.LLM_TEMPERATURE, "num_ctx": config.LLM_NUM_CTX, "seed": 1001}
    assert set(app) == {"model", "messages", "stream", "options"} and app_timeout == config.LLM_TIMEOUT_S
    assert (fair["think"], fair["truncate"], fair["shift"], fair_timeout) == (False, False, False, 600)
    assert fair["options"] == {**runner.SAMPLING, "temperature": config.LLM_TEMPERATURE, "num_ctx": 16384,
                               "num_predict": 1024, "seed": 1001}


def test_both_agent_routes_get_the_same_passages_and_time_as_the_single_search(locked_file, tmp_path, monkeypatch):
    seen = []
    real = runner.run_agent
    monkeypatch.setattr(runner, "run_agent", lambda *a, settings: seen.append(settings) or real(*a, settings=settings))
    h.run(h.config_for(tmp_path, modes=["agentic"], top_k=7, agent_timeout_s=300))
    assert {(s.simple_k, s.max_evidence, s.time_budget_s) for s in seen} == {(7, 7, 300)}


def test_setups_that_would_not_be_fair_are_refused(locked_file, tmp_path):
    def problem(**fields):
        return runner.config_problem(h.config_for(tmp_path, **fields))

    assert problem() is None
    assert "as many passages" in problem(max_evidence=5)
    assert "can't return 13 passages" in problem(top_k=13)
    assert "original code" in problem(modes=["original", "standard"])
    assert "unknown mode(s) agent" in problem(modes=["agent"])


def test_the_candidate_pool_and_reranker_settings_reach_the_retriever(locked_file, tmp_path, monkeypatch):
    seen = {}
    real = runner.r.get_retriever
    monkeypatch.setattr(runner.r, "get_retriever", lambda **kw: seen.update(kw) or real(**kw))
    h.run(h.config_for(tmp_path, modes=["standard"], candidate_pool=33))
    assert seen["candidate_pool"] == 33 and seen["rerank_model"] == config.RERANK_MODEL


def test_earlier_replies_count_one_and_a_half_times():
    assert runner._earlier_reply(runner.EvalConfig(out_dir="x", fair=True)) == 1536


def test_a_window_too_small_for_the_longest_prompt_stops_before_any_question(locked_file, tmp_path):
    server = h.Server()
    with pytest.raises(ValueError, match="more than the window of 2,000"):
        h.run(h.config_for(tmp_path, num_ctx=2000), server)
    assert not server.prompts


def test_a_prompt_that_leaves_no_room_for_the_answer_is_never_sent():
    server = h.Server()
    messages = [{"role": "user", "content": "word " * 100}]
    needed = estimate_tokens(messages)
    MeteredModel(server, needed + 50, answer_room=50).complete(messages)
    with pytest.raises(PromptTooLongError, match="It was not sent"):
        MeteredModel(server, needed + 49, answer_room=50).complete(messages)
    assert len(server.prompts) == 1


def test_a_question_too_long_for_the_agents_search_is_refused(locked_file, tmp_path):
    cases = dataset.question_set("large").cases()
    at_limit, over = (cases[0].model_copy(update={"question": "x" * n}) for n in (300, 301))
    h.run(h.config_for(tmp_path, modes=["standard"]), cases=[at_limit])
    with pytest.raises(ValueError, match="1 question.* too long"):
        h.run(h.config_for(tmp_path, modes=["standard"], out_dir=str(tmp_path / "b")), cases=[cases[1], over])


def test_preflight_refuses_a_window_the_model_does_not_have(monkeypatch):
    monkeypatch.setattr(runner, "_installed_models", lambda timeout=3: [{"name": "tiny:latest"}])
    monkeypatch.setattr(runner.httpx, "post", lambda *a, **k: httpx.Response(
        200, json={"model_info": {"llama.context_length": 8192}}))
    assert runner.preflight(runner.EvalConfig(out_dir="x", generator_model="tiny", num_ctx=8192)) is None
    assert "8,192 tokens" in runner.preflight(runner.EvalConfig(out_dir="x", generator_model="tiny", num_ctx=8193))


# --- the team ---------------------------------------------------------------

class SentBack(h.Server):
    team = {**h.Server.team, "You check a draft answer": {
        "problems": ["Beta is missing."], "verdict": "send_back", "search_for": "When does the Beta depot open?"}}


def _team_config(tmp_path, **fields):
    return h.config_for(tmp_path, **{"modes": ["standard", "agentic", "team"], **fields})


def test_the_team_runs_under_the_same_conditions_and_its_work_is_saved(locked_file, tmp_path):
    cfg = _team_config(tmp_path)
    server = h.run(cfg, SentBack())
    recs = [r for r in h.records(cfg) if r["mode"] == "team"]
    assert len(recs) == 4 and not any(r["error"] for r in recs)
    rec = recs[0]
    work = [("lead", "split the question", 1, 0), ("researcher 1", "When does Alpha open?", 1, 1),
            ("researcher 2", "When does Beta open?", 1, 1), ("lead", "write the answer", 1, 0),
            ("checker", "check the answer", 1, 0), ("researcher 1", "When does the Beta depot open?", 1, 1),
            ("lead", "rewrite the answer", 1, 0)]
    assert [(a["name"], a["task"], a["llm_calls"], a["retrieval_calls"]) for a in rec["agents"]] == work
    assert [(c["agent"], c["task"]) for c in rec["calls"]] == [w[:2] for w in work]     # every call knows who made it
    assert rec["llm_calls"] == 7 and rec["retrieval_calls"] == 3 and rec["sent_back"] and rec["checker_verdict"] == "sent_back"
    assert rec["sent_back_by"] in ("checker", "both") and rec["checker_reply"]["problems"] == ["Beta is missing."]
    assert rec["passages_read"] == 2 and rec["passage_reads"] > 2 and rec["failures"] == [] and rec["researchers"] == 2
    assert rec["events"][0]["data"]["questions"] and rec["trace"][0].startswith("plan: ") and rec["plan"]
    assert rec["search_s"] >= 0 and rec["model_s"] >= 0 and rec["revision_count"] == 1
    assert "agent" not in next(r for r in h.records(cfg) if r["mode"] == "agentic")["calls"][0]
    answers = [p for p in server.prompts if SHARED_RULES.system in p[0]["content"]]
    assert all(p[1]["content"].endswith(SHARED_RULES.closing) for p in answers)
    assert len({p[0]["content"].split("\n")[0] for p in server.prompts if p[0]["content"].startswith("Request")}) == 12


def test_calls_are_tied_to_their_agents_when_a_reply_is_broken_or_an_agent_fails(locked_file, tmp_path):
    class Broken(SentBack):
        def complete(self, messages, **kwargs):
            result = super().complete(messages, **kwargs)
            if "You check a draft" in messages[0]["content"]:
                result.text = "no JSON"
            if "You are a researcher" in messages[0]["content"] and "Question: When does Beta open?" in messages[1]["content"]:
                raise LLMTimeoutError("slow")
            return result

    cfg = _team_config(tmp_path, modes=["team"], case_ids=["D1"])
    h.run(cfg, Broken())
    rec, = h.records(cfg)
    assert [c["agent"] for c in rec["calls"]] == ["lead", "researcher 1", "researcher 2", "lead", "checker", "checker"]
    assert [f["agent"] for f in rec["failures"]] == ["researcher 2", "checker"] and not rec["error"]
    assert rec["calls"][2]["error"] == "LLMTimeoutError"


def test_a_team_that_fails_is_saved_as_an_error(locked_file, tmp_path):
    class NoPlan(h.Server):
        team = {**h.Server.team, "You lead a team": {"nothing": 1}}

    cfg = _team_config(tmp_path, modes=["team"])
    h.run(cfg, NoPlan())
    assert all("the lead's plan failed" in r["error"] and r["failures"][0]["agent"] == "lead" for r in h.records(cfg))


def test_a_server_failure_inside_the_team_stops_the_run(locked_file, tmp_path):
    cfg = _team_config(tmp_path, modes=["team"])
    with pytest.raises(LLMUnavailableError, match="D1 .team."):            # a researcher's failure, which the team survives
        h.run(cfg, h.Server(fail_at=3, error=LLMUnavailableError("down")))
    assert not h.records(cfg)


def test_a_run_where_the_team_has_other_limits_is_refused(tmp_path, monkeypatch):
    assert runner.config_problem(_team_config(tmp_path)) is None
    assert "same limits" in runner.config_problem(_team_config(tmp_path, max_revisions=2))
    assert "can't return 13" in runner.config_problem(_team_config(tmp_path, modes=["team"], top_k=13))
    real = runner.team_settings
    for name, value in (("passages_per_search", 10), ("max_evidence", 20), ("time_budget_s", 900.0), ("answer_rules", None),
                        ("max_corrections", 0)):
        monkeypatch.setattr(runner, "team_settings", lambda cfg, n=name, v=value: replace(real(cfg), **{n: v}))
        assert "same limits" in runner.config_problem(_team_config(tmp_path))
        assert "same limits" in runner.config_problem(_team_config(tmp_path, modes=["standard", "team"]))


def test_the_window_check_covers_the_longest_prompt_of_every_member_of_the_team(tmp_path):
    chunks = [{"text": f"{i}.2 " * 150, "source": "a.txt", "loc": "txt", "chunk_id": str(i)} for i in range(20)]
    cfg = _team_config(tmp_path, modes=["team"])
    needed = runner.team_prompts(cfg, "Why? " * 60, runner.densest_passages(cfg, chunks))
    assert set(needed) == {"lead", "researcher", "checker"} and min(needed.values()) > 12 * 300
    longest = max(needed.values())
    case = dataset.Case.model_validate(h.case("D1", "Why? " * 60))
    runner.check_window(_team_config(tmp_path, modes=["team"], num_ctx=longest), [case], chunks)
    with pytest.raises(ValueError, match=f"{longest:,} tokens"):
        runner.check_window(_team_config(tmp_path, modes=["team"], num_ctx=longest - 1), [case], chunks)


def test_no_prompt_of_the_team_is_longer_than_the_window_check_says(locked_file, tmp_path):
    """The longest replies the answer limit allows, twice broken, with real prompts from the team itself."""
    words = "The depot opens at seven in the morning. " * 114                # about 1,024 tokens
    corpus = dataset.question_set("large").corpus_dir
    manifest = json.loads((corpus / "MANIFEST.json").read_text())
    for i in range(20):
        text = f"The Alpha and Beta depot number {i} opens at seven in the morning, and visitors sign in at the front desk. " * 7
        (corpus / f"d{i}.txt").write_text(text)
        manifest["files"][f"corpus/d{i}.txt"] = hashlib.sha256(text.encode()).hexdigest()
        manifest["titles"][f"corpus/d{i}.txt"] = f"Depot {i}, 2025"
    (corpus / "MANIFEST.json").write_text(json.dumps(manifest))

    class Wordy(SentBack):
        broken = ""

        def complete(self, messages, **kwargs):
            result = super().complete(messages, **kwargs)
            text = messages[0]["content"]
            if self.broken and self.broken in text:
                result.text = '{"verdict": "' + words
            elif SHARED_RULES.system in text:
                result.text = words + "[1]"
            return result

    longest = {}
    for role, start in (("lead", ""), ("researcher", "You are a researcher"), ("checker", "You check a draft")):
        cfg = _team_config(tmp_path, modes=["team"], case_ids=["D1"], out_dir=str(tmp_path / role), num_ctx=16384)
        server = Wordy()
        server.broken = start
        h.run(cfg, server)
        rec, = h.records(cfg)
        longest[role] = max(c["estimated_tokens"] for c in rec["calls"] if c["agent"].split()[0] == role) + 1024
        chunks = runner.r.load_tfidf(str(tmp_path / role / "index"))[2]
        said = runner.team_prompts(cfg, h.DEV[0]["question"], runner.densest_passages(cfg, chunks))
        assert longest[role] <= said[role], role


# --- crashes and resuming ---------------------------------------------------

def _keys(recs):
    return [(r["repeat"], r["case_id"], r["mode"], r["position"]) for r in recs]


def test_a_crash_keeps_the_saved_answers_and_resuming_repeats_none(locked_file, tmp_path):
    whole = h.config_for(tmp_path, out_dir=str(tmp_path / "whole"), repeats=2)
    h.run(whole)
    cfg = h.config_for(tmp_path, repeats=2)
    with pytest.raises(KeyboardInterrupt, match="power cut"):
        h.run(cfg, h.Server(fail_at=9, error=KeyboardInterrupt("power cut")))
    saved = h.records(cfg)
    assert 0 < len(saved) < 24
    with open(tmp_path / "run/records.jsonl", "a") as f:
        f.write('{"mode": "standard", "answ')                              # a line cut off in the middle
    h.run(cfg)
    assert h.records(cfg)[:len(saved)] == saved
    assert _keys(h.records(cfg)) == _keys(h.records(whole))                # same answers, same order


@pytest.mark.parametrize("fail_at", range(2, 7))
def test_a_dead_server_stops_a_fair_run_instead_of_counting_as_wrong_answers(locked_file, tmp_path, fail_at):
    cfg = h.config_for(tmp_path)
    server = h.Server(fail_at=fail_at, error=LLMUnavailableError("down"))
    try:
        h.run(cfg, server)
    except LLMUnavailableError as e:
        assert "Run the same command again" in str(e)
        assert len(server.prompts) == fail_at
    else:                                                                  # only the second read may fail quietly
        assert [r["reread"]["error"] for r in h.records(cfg) if "error" in r.get("reread", {})] == ["LLMUnavailableError"]
    assert not any(r.get("error") for r in h.records(cfg))


class Broken(h.Server):
    """A real Ollama client whose server answers with an HTTP error to one approach of one question."""

    def __init__(self, status, question="version 2?", works_in_between=True, said="runner stopped"):
        super().__init__()
        self.status, self.question, self.works, self.said = status, question, works_in_between, said
        self.down = False

    def complete(self, messages, **kwargs):
        if self.down or self.question in messages[-1]["content"]:
            self.down = not self.works
            self.prompts.append(messages)
            transport = httpx.MockTransport(lambda _: httpx.Response(self.status, json={"error": self.said}))
            return OllamaChatModel(model="tiny", transport=transport).complete(messages, **kwargs)
        return super().complete(messages, **kwargs)


@pytest.mark.parametrize("status", [400, 404, 500])
@pytest.mark.parametrize("mode", ["standard", "agentic"])
def test_a_server_error_stops_a_fair_run_and_is_only_saved_when_it_happens_again(locked_file, tmp_path, status, mode):
    cfg = h.config_for(tmp_path, modes=[mode])
    with pytest.raises(LLMUnavailableError, match="D2 .*wasn't saved"):
        h.run(cfg, Broken(status))
    assert [r["case_id"] for r in h.records(cfg)] == ["D1"]
    h.run(cfg, Broken(status))                                             # the same answer fails the same way
    recs = {r["case_id"]: r for r in h.records(cfg)}
    assert len(recs) == 4 and [q for q, r in recs.items() if r.get("error")] == ["D2"]
    attempt, = recs["D2"]["failed_attempts"]
    assert attempt["http_status"] == status and attempt["server_said"] == "runner stopped" and attempt["at"]
    assert any(c.get("http_status") == status for c in recs["D2"]["calls"])
    assert "failed_attempts" not in recs["D1"]


def test_an_answer_that_works_after_a_server_error_keeps_the_failed_attempt(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    with pytest.raises(LLMUnavailableError):
        h.run(cfg, Broken(500))
    with pytest.raises(LLMUnavailableError):                               # another failure, so not "again"
        h.run(cfg, Broken(404))
    h.run(cfg)
    rec = h.records(cfg)[1]
    assert not rec.get("error") and [a["http_status"] for a in rec["failed_attempts"]] == [500, 404]


def test_a_server_that_is_still_down_never_turns_into_a_wrong_answer(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    server = Broken(500, works_in_between=False)                           # nobody restarts it
    for _ in range(4):
        with pytest.raises(LLMError):
            h.run(cfg, server)
    assert _ids(cfg) == ["D1"]


def _reranker(monkeypatch, fails):
    """fails(query, number of the call) says when it breaks."""
    calls = []

    class Reranker:
        def predict(self, pairs):
            calls.append(pairs)
            if fails(pairs[0][0], len(calls)):
                raise RuntimeError("out of memory")
            return list(range(len(pairs)))

    monkeypatch.setattr(runner.r, "_get_cross_encoder", lambda name, **kw: Reranker())
    return calls


def test_a_sick_reranker_stops_a_fair_run_and_the_app_keeps_its_fallback(locked_file, tmp_path, monkeypatch):
    for mode in ("standard", "agentic", "team"):
        calls = _reranker(monkeypatch, lambda query, n: n > 5)
        cfg = h.config_for(tmp_path, modes=[mode], reranking=True, out_dir=str(tmp_path / mode))
        for _ in range(3):                                                 # also when it is sick from the start
            with pytest.raises(runner.RunStopped, match="RerankingError"):
                h.run(cfg)
        assert len(h.records(cfg)) <= 1 and calls
        assert not any(r.get("error") for r in h.records(cfg))
    h.run(h.config_for(tmp_path, modes=["standard"], reranking=True, fair=False, out_dir=str(tmp_path / "app")))


@pytest.mark.parametrize("mode", ["standard", "agentic", "team"])
def test_a_question_that_breaks_the_search_never_blocks_the_run(locked_file, tmp_path, monkeypatch, mode):
    _reranker(monkeypatch, lambda query, n: "version 2?" in query or query == "When does Alpha open?")
    cfg = h.config_for(tmp_path, modes=[mode, "no_documents"], reranking=True)
    assert _until_it_stays(cfg, h.Server, runner.RunStopped, accept_failures=mode == "team") is None
    recs = [r for r in h.records(cfg) if r["mode"] == mode]
    failed = [r for r in recs if r.get("error")]
    assert len(recs) == 4 and [r["case_id"] for r in failed] == (["D1", "D2", "D3", "D4"] if mode == "team" else ["D2"])
    assert all(runner.failure_kind(r) == "our own fault" and "RerankingError" in r["error"] for r in failed)
    fixed = [json.loads(line) for line in (tmp_path / "run/fixed_retrieval.jsonl").read_text().splitlines()]
    assert [(e["case_id"], e["texts"]) for e in fixed if e.get("error")] == [("D2", [])]


def test_a_fault_after_the_answer_does_not_block_the_run(locked_file, tmp_path, monkeypatch):
    """The second read of the documents isn't part of the answer."""
    class Odd(h.Server):
        def complete(self, messages, **kwargs):
            if runner.REREAD_QUESTION in messages[-1]["content"] and len(messages) == 2:
                raise ZeroDivisionError
            return super().complete(messages, **kwargs)

    cfg = h.config_for(tmp_path, modes=["everything"])
    h.run(cfg, Odd())
    assert [r["status"] for r in h.records(cfg)] == ["answered"] * 4


def test_the_window_check_uses_the_passages_with_the_most_tokens(tmp_path):
    plain, dense = ({"text": t, "source": "a.txt", "loc": "txt", "chunk_id": str(i)}
                    for i, t in enumerate(("word " * 160, "1.2 " * 150)))
    needed = estimate_tokens(runner.r.build_standard_messages("", runner.build_evidence(
        [runner.Document(page_content=dense["text"], metadata=dense)]), SHARED_RULES)) + 1024
    assert len(plain["text"]) > len(dense["text"])
    runner.check_window(h.config_for(tmp_path, top_k=1, modes=["standard"], num_ctx=needed), [], [plain, dense])
    with pytest.raises(ValueError, match="longest prompt"):
        runner.check_window(h.config_for(tmp_path, top_k=1, modes=["standard"], num_ctx=needed - 1), [], [plain, dense])


def test_a_prompt_that_is_too_long_counts_as_an_error_and_the_run_goes_on(locked_file, tmp_path):
    class Long(h.Server):
        def complete(self, messages, **kwargs):
            result = super().complete(messages, **kwargs)
            text = messages[0]["content"]
            if "You plan how to answer" in text:
                result.text = json.dumps({"route": "complex", "subqueries": [{"query": "alpha opens"}]})
            elif "You check whether" in text:
                result.text = '{"verdicts": [' + "1" * 8000
            return result

    cfg = h.config_for(tmp_path, modes=["standard", "agentic"], num_ctx=8192)
    h.run(cfg, Long())
    recs = h.records(cfg)
    failed = [r for r in recs if r.get("error")]
    assert len(recs) == 8 and {r["mode"] for r in failed} == {"agentic"} and len(failed) == 4
    assert all(r["error"].startswith("PromptTooLongError") and r["llm_calls"] >= 3 and r["latency_s"] >= 0 for r in failed)
    from evals import report
    assert report.build(tmp_path / "run")["summary"]["agentic"]["errors"] == 4


def test_saved_answers_are_never_rewritten_and_the_config_is_replaced_whole(locked_file, tmp_path, monkeypatch):
    cfg = h.config_for(tmp_path, modes=["standard"])
    with pytest.raises(KeyboardInterrupt):
        h.run(cfg, h.Server(fail_at=4, error=KeyboardInterrupt("power cut")))
    path = tmp_path / "run/records.jsonl"
    whole = path.read_bytes()
    path.write_bytes(whole + b'{"mode": "sta')

    def full(self, *args, **kwargs):
        if self.name in ("records.jsonl", "config.json"):
            open(self, "wb").close()
            raise OSError(28, "No space left on device")
        return real(self, *args, **kwargs)

    for name in ("write_bytes", "write_text"):
        real = getattr(type(path), name)
        monkeypatch.setattr(type(path), name, lambda self, *a, real=real, **k: full(self, *a, **k)
                            if self.name in ("records.jsonl", "config.json") else real(self, *a, **k))
    h.run(cfg)
    assert path.read_bytes().startswith(whole) and len(h.records(cfg)) == 4
    assert json.loads((tmp_path / "run/config.json").read_text())["cases"]


def test_every_start_of_a_fair_run_is_kept(locked_file, tmp_path, monkeypatch):
    cfg = h.config_for(tmp_path, modes=["standard"])
    for commit, works in (("one", False), ("two", True), ("three", True)):   # the third has nothing left to do
        monkeypatch.setattr(runner, "_git", lambda *a, commit=commit: commit if a[0] == "rev-parse" else "")
        if works:
            h.run(cfg)
        else:
            with pytest.raises(KeyboardInterrupt):
                h.run(cfg, h.Server(fail_at=4, error=KeyboardInterrupt("power cut")))
    starts = json.loads((tmp_path / "run/config.json").read_text())["starts"]
    assert [(s["commit"], s["ollama_version"], s["digest"]) for s in starts] == [("one", "test", "d" * 64), ("two", "test", "d" * 64)]


def test_a_reply_that_is_not_ollamas_format_is_the_servers_failure_and_not_the_models(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    with pytest.raises(LLMUnavailableError):
        h.run(cfg, h.Server(fail_at=2, error=LLMResponseError("Malformed response from Ollama")))
    assert not h.records(cfg)
    h.run(h.config_for(tmp_path, modes=["standard"], fair=False, out_dir=str(tmp_path / "app")),
          h.Server(fail_at=2, error=LLMResponseError("Malformed response from Ollama")))      # recorded as before


class Hanging(h.Server):
    """Doesn't answer some prompts in time. After `wedged_by`, it answers nothing until it is restarted (a new Server)."""

    def __init__(self, question="version 2?", longer_than=None, wedges=False, busy_for=0):
        super().__init__()
        self.question, self.longer_than, self.wedges, self.busy_for = question, longer_than, wedges, busy_for
        self.wedged = False

    def complete(self, messages, **kwargs):
        asked = self.question in messages[-1]["content"]
        too_long = self.longer_than is not None and estimate_tokens(messages) > self.longer_than
        busy, self.busy_for = self.wedged and self.busy_for > 0, self.busy_for - self.wedged
        if asked or too_long or busy or (self.wedged and self.wedges):
            self.wedged = True
            self.prompts.append(messages)
            raise LLMTimeoutError("Ollama did not respond within 600s")
        return super().complete(messages, **kwargs)


def _ids(cfg):
    return [r["case_id"] for r in h.records(cfg)]


@pytest.mark.parametrize("mode", ["standard", "agentic", "team"])
def test_a_server_that_hangs_on_long_prompts_never_saves_a_timeout(locked_file, tmp_path, mode):
    cfg = h.config_for(tmp_path, modes=[mode])
    for _ in range(4):
        server = Hanging(longer_than=300)                                  # the short warm-up works
        with pytest.raises(LLMUnavailableError, match="D1 .*restart it"):
            h.run(cfg, server)
        assert not h.records(cfg)
    asked = [p for p in server.prompts if "Alpha" in p[-1]["content"]]
    assert not asked                                                       # it was tested before D1 was asked again
    h.run(cfg)
    assert _ids(cfg) == ["D1", "D2", "D3", "D4"] and not any(r.get("error") for r in h.records(cfg))


def test_a_real_timeout_is_saved_when_a_neutral_prompt_of_the_same_length_works(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    server = Hanging()
    h.run(cfg, server)
    recs = {r["case_id"]: r for r in h.records(cfg)}
    assert len(recs) == 4 and [q for q, r in recs.items() if runner.failure_kind(r) == "timeout"] == ["D2"]
    failed = next(i for i, p in enumerate(server.prompts) if "version 2?" in p[-1]["content"])
    lengths = [estimate_tokens(p) for p in server.prompts[failed:failed + 2]]
    assert 0.9 * lengths[0] <= lengths[1] <= 1.1 * lengths[0]


@pytest.mark.parametrize("mode", ["standard", "agentic", "team"])
def test_a_question_that_wedges_the_server_never_blocks_the_run(locked_file, tmp_path, mode):
    cfg = h.config_for(tmp_path, modes=[mode])
    starts = 0
    while len(_ids(cfg) if (tmp_path / "run/records.jsonl").exists() else []) < 4:
        starts += 1
        assert starts < 6
        try:
            h.run(cfg, Hanging(wedges=True))                               # every start comes with a restarted server
        except LLMUnavailableError:
            pass
    recs = {r["case_id"]: r for r in h.records(cfg)}
    assert [q for q, r in recs.items() if "LLMTimeoutError" in json.dumps(r["calls"])] == ["D2"] and recs["D2"]["failed_attempts"]


def test_a_server_still_busy_with_the_abandoned_request_is_not_sick(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    h.run(cfg, Hanging(busy_for=2))
    assert len(h.records(cfg)) == 4 and runner.failure_kind(h.records(cfg)[1]) == "timeout"


def test_every_line_of_progress_counts_errors_and_timeouts(locked_file, tmp_path):
    lines = []
    h.run(h.config_for(tmp_path, modes=["standard"]), Hanging(), progress=lines.append)
    assert "D1" in lines[0] and "0 errors, 0 timeouts so far" in lines[0]
    assert "D2 timeout" in lines[1] and all("0 errors, 1 timeouts so far" in x for x in lines[1:])
    cfg = h.config_for(tmp_path, modes=["standard", "no_documents"])
    h.run(cfg, progress=lines.append)                                      # and keeps counting after a restart
    assert "0 errors, 1 timeouts so far" in lines[-1]


class TooLongForIt(h.Server):
    """Fails on every prompt above a size, as a server that runs out of memory does."""

    def __init__(self, limit, said="out of memory at 0x1234"):
        super().__init__()
        self.limit, self.said = limit, said

    def complete(self, messages, **kwargs):
        if estimate_tokens(messages) > self.limit:
            self.prompts.append(messages)
            raise LLMResponseError("Ollama returned HTTP 500", http_status=500, detail=self.said)
        return super().complete(messages, **kwargs)


def test_a_server_that_fails_on_all_long_prompts_never_saves_a_wrong_answer(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    for said in ("out of memory at 0x1234", "out of memory at 0x9999", "out of memory at 0x1111"):
        server = TooLongForIt(300, said)
        with pytest.raises(LLMUnavailableError):
            h.run(cfg, server)
        assert not h.records(cfg)
    failed, proof = (estimate_tokens(p) for p in server.prompts[-2:])      # a neutral prompt of about the same length
    assert 0.9 * failed <= proof <= 1.1 * failed
    assert "OK" in server.prompts[-1][-1]["content"] and "Alpha" not in server.prompts[-1][-1]["content"]


def test_only_the_same_message_counts_as_the_same_failure(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"], case_ids=["D2"])
    for said, saved in (("runner 11 stopped", 0), ("model is loading", 0), ("runner 22 stopped", 1)):
        server = Broken(500, said=said)
        if saved:
            h.run(cfg, server)
        else:
            with pytest.raises(LLMUnavailableError):
                h.run(cfg, server)
        assert len(h.records(cfg)) == saved


def test_a_question_that_kills_the_server_never_blocks_the_run(locked_file, tmp_path):
    """The server is gone after it, so only a test before asking again can show that it worked."""
    cfg = h.config_for(tmp_path, modes=["standard"])
    for _ in range(3):
        try:
            h.run(cfg, Broken(500, works_in_between=False))
        except LLMUnavailableError:
            pass
    assert _ids(cfg)[:2] == ["D1", "D2"] and runner.failure_kind(h.records(cfg)[1]) == "server"
    h.run(cfg)
    assert len(h.records(cfg)) == 4 and sum(bool(r.get("error")) for r in h.records(cfg)) == 1


def test_a_failure_with_another_message_every_time_does_not_block_the_run_either(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"], case_ids=["D2"])
    for said in ("runner alpha", "runner beta", "runner gamma"):
        try:
            h.run(cfg, Broken(500, said=said))
        except LLMUnavailableError:
            assert said != "runner gamma"
    assert len(h.records(cfg)) == 1


def _until_it_stays(cfg, server, exception=LLMUnavailableError, starts=20, **kwargs):
    """Start again and again. Returns the last message, or None if the run finished."""
    message = None
    for _ in range(starts):
        try:
            h.run(cfg, server(), **kwargs)
            return None
        except exception as e:
            message = str(e)
    return message


def test_one_bad_question_that_fails_in_every_approach_is_one_problem(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=[*FOUR, "no_documents"])
    assert _until_it_stays(cfg, lambda: Broken(500)) is None               # D2 fails five times in a row
    recs = h.records(cfg)
    assert len(recs) == 20 and {r["case_id"] for r in recs if r.get("error")} == {"D2"}


def test_three_different_questions_in_a_row_stop_the_run_until_someone_accepts_them(locked_file, tmp_path):
    # The bare question still works, so what fails is everything with documents.
    cfg = h.config_for(tmp_path, modes=["standard", "agentic", "no_documents"])
    broken = lambda: Broken(500, question="Question:")                     # noqa: E731
    message = _until_it_stays(cfg, broken)
    assert "3 different questions in a row" in message and "--accept-failures" in message
    assert {r["case_id"] for r in h.records(cfg) if r.get("error")} == {"D1", "D2"}
    assert _until_it_stays(cfg, broken, accept_failures=True) is None      # a way forward if the cause can't be removed
    assert len(h.records(cfg)) == 12
    starts = json.loads((tmp_path / "run/config.json").read_text())["starts"]
    assert starts[-1]["accept_failures"] and not starts[0].get("accept_failures")


def test_half_an_emoji_in_a_reply_changes_nothing_else(locked_file, tmp_path):
    class Emoji(SentBack):
        team = {"You lead a team": {"questions": [{"question": "When does \ud83d Alpha open?", "documents": []}]},
                "You are a researcher": {"notes": [{"passage": 1, "note": "It \ud83d says."}], "missing": "\ud83d", "search_again": "x \ud83d"},
                "You check a draft answer": {"problems": ["Beta \ud83d is missing."], "verdict": "send_back", "search_for": "Beta \ud83d?"}}

        def complete(self, messages, **kwargs):
            for m in messages:
                m["content"].encode()                                      # what sending it needs
            result = super().complete(messages, **kwargs)
            text = messages[0]["content"]
            if "You plan how" in text:
                result.text = json.dumps({"route": "complex", "subqueries": [{"query": "alpha \ud83d opens"}]})
            elif not any(start in text for start in self.team):
                result.text = "The Alpha depot opens at 7 \ud83d [1].\n\nAnswer: 7"
            return result

    cfg = h.config_for(tmp_path, modes=[*FOUR, "no_documents"])
    h.run(cfg, Emoji())
    recs = h.records(cfg)
    assert len(recs) == 20 and not any(r.get("error") for r in recs)
    assert all("\ufffd" in r["answer"] and "\ud83d" not in json.dumps(r, ensure_ascii=False) for r in recs)
    assert parse_model('{"note": "a \\ud83d b \\ud83d\\ude42", "passage": 1}', Note).note == "a \ufffd b \U0001f642"


def test_a_reply_nested_too_deeply_is_a_broken_reply(locked_file, tmp_path):
    reply = complete_structured(Fixed('{"a":' * 100_000 + "1" + "}" * 100_000), [{"role": "user", "content": "x"}], Note)
    assert reply.value is None and "invalid structured output" in reply.error


class Fixed:
    backend, model = "fake", "m"

    def __init__(self, text):
        self.text = text

    def complete(self, messages, **kwargs):
        return LLMResult(self.text, "m", "fake")


def test_a_fault_in_our_own_code_is_a_failed_attempt_and_is_shown_as_ours(locked_file, tmp_path, monkeypatch):
    real = runner.run_standard

    def faulty(case, *args, **kwargs):
        if case.id == "D2":
            raise KeyError(case.question)
        return real(case, *args, **kwargs)

    monkeypatch.setattr(runner, "run_standard", faulty)
    cfg = h.config_for(tmp_path, modes=["standard"])
    with pytest.raises(runner.RunStopped) as e:
        h.run(cfg)
    assert "D2" in str(e.value) and "KeyError" in str(e.value) and "Alpha" not in str(e.value)    # never the question
    assert [r["case_id"] for r in h.records(cfg)] == ["D1"]
    h.run(cfg)
    rec = h.records(cfg)[1]
    assert rec["error"].startswith("ProgramError: KeyError") and runner.failure_kind(rec) == "our own fault"
    assert "test_eval_fair_run.py" in rec["program_error"]["where"] and rec["failed_attempts"]
    app = h.config_for(tmp_path, modes=["standard"], fair=False, out_dir=str(tmp_path / "app"))
    with pytest.raises(KeyError):                                          # outside a fair run nothing changes
        h.run(app)


@pytest.mark.parametrize("rec,kind", [
    ({"error": None, "answer": "x"}, None),
    ({"answer": " "}, "broken reply"),
    ({"error": "PromptTooLongError: x"}, "prompt too long"),
    ({"error": "LLMTimeoutError: x"}, "timeout"),
    ({"error": "time budget of 600s exhausted before answer", "status": "timeout"}, "timeout"),
    ({"error": "the lead's plan failed: invalid structured output: x", "status": "failed"}, "broken reply"),
    ({"error": "the lead's answer failed: the answer was empty", "status": "failed"}, "broken reply"),
    ({"error": "LLMResponseError: x", "server_failed": True}, "server"),
    ({"error": "ProgramError: KeyError"}, "our own fault"),
    ({"error": "something else"}, "other"),
    ({"status": "does_not_fit"}, None),
])
def test_failures_are_told_apart(rec, kind):
    assert runner.failure_kind(rec) == kind


def test_a_resume_that_finds_other_passages_records_it_and_goes_on(locked_file, tmp_path):
    cfg = _interrupted(tmp_path)                                           # D1 is saved, D2 to D4 are not
    path = tmp_path / "run/fixed_retrieval.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    for e in entries[:2]:
        e["texts"][0] = "Another depot opens at 8."
    first = "".join(json.dumps(e) + "\n" for e in entries)
    path.write_text(first)
    h.run(cfg)
    assert len(h.records(cfg)) == 4 and path.read_text() == first          # what the first answers were made from stays
    change, = json.loads((tmp_path / "run/config.json").read_text())["search_changes"]
    assert change["case_ids"] == ["D2"] and change["at"]                   # D1 needed no search any more
    later, = [json.loads(line) for line in (tmp_path / "run/fixed_retrieval_changes.jsonl").read_text().splitlines()]
    assert later["case_id"] == "D2" and later["texts"] != entries[1]["texts"]


# --- the slice --------------------------------------------------------------

def test_the_slice_has_the_full_sets_development_questions_about_it():
    full, part = (dataset.question_set(name) for name in ("nist", "nist_slice"))
    lines = [line for line in full.cases_file.read_text().splitlines() if "slice" in json.loads(line)["tags"]]
    assert len(lines) == 4 and part.cases_file.read_text().splitlines() == lines
    assert dataset.case_problems(part.cases(), part.corpus_dir) == []


def test_a_set_without_a_questions_file_says_so(locked_file, tmp_path, capsys):
    (tmp_path / "sets/large/cases.jsonl").unlink()
    assert cli(["run", "--set", "large", "--model", "tiny", "--out", str(tmp_path / "x")]) == 3
    assert "The large set has no development questions" in capsys.readouterr().err


def test_a_folder_never_mixes_two_setups(locked_file, tmp_path):
    h.run(h.config_for(tmp_path, modes=["standard"]))
    h.run(h.config_for(tmp_path, modes=["standard", "everything"]))        # adding an approach is fine
    with pytest.raises(ValueError, match="other settings .num_ctx"):
        h.run(h.config_for(tmp_path, modes=["standard"], num_ctx=16384))


# --- reports ----------------------------------------------------------------

def test_reports_show_everything_and_keep_the_bare_question_out_of_comparisons(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=[*THREE, "no_documents"])
    h.run(cfg)
    out = report.build(tmp_path / "run")
    assert list(out["summary"]) == [*THREE, "no_documents"]
    assert not any("no_documents" in name for name in out["comparisons"])
    assert {"agentic_vs_everything", "everything_vs_standard"} <= out["comparisons"].keys()
    s = out["summary"]["everything"]
    assert s["keyword_correct"] == 1.0 and s["fact_evidence_cited"] == 1.0 and s["pool_size"] == 2
    assert s["mode_recall_at_k"] is None and s["first_read_p50_s"] == s["reread_p50_s"] == 0.5
    md = (tmp_path / "run/report.md").read_text()
    assert "Question set `large` (dev part) · fair conditions · window 12,288" in md
    assert "isn't part of any comparison" in md


def test_does_not_fit_is_neither_right_nor_wrong(locked_file, tmp_path, monkeypatch):
    text = "The Gamma depot is closed. " * 3000
    corpus = tmp_path / "sets/large/corpus"
    (corpus / "gamma.txt").write_text(text)
    cfg = h.config_for(tmp_path, title_lines=False)
    h.run(cfg)
    out = report.build(tmp_path / "run")
    s = out["summary"]["everything"]
    assert (s["does_not_fit"], s["n"], s["errors"], s["keyword_correct"]) == (4, 0, 0, None)
    assert list(out["comparisons"])[0] == "agentic_vs_standard" and "everything_vs_standard" not in out["comparisons"]
    assert "**Doesn't fit:** 4 time(s)" in (tmp_path / "run/report.md").read_text()
    cmp_ = compare.build([("a", tmp_path / "run"), ("b", tmp_path / "run")], tmp_path / "cmp", labels="1.0")
    assert cmp_["summary"]["everything@a"]["does_not_fit"] == 4 and cmp_["case_detail"]["everything"] == {}
    assert "Doesn't fit the window" in (tmp_path / "cmp/comparison.md").read_text()
    judged = judge.select_items(report.load_rows(tmp_path / "run")[1], 0, ["everything"], [], 7)
    assert judged == []


def test_a_question_missing_from_one_approach_does_not_break_the_comparison_table(locked_file, tmp_path):
    h.run(h.config_for(tmp_path))
    out = compare.build([("a", tmp_path / "run")], tmp_path / "cmp", labels="1.0")
    assert out["case_detail"]["everything"]["D1"] == {"a": "1/1"} and out["scorer_effect"] == {}


def test_the_team_appears_in_the_reports_of_runs_that_have_it(locked_file, tmp_path):
    for name, modes in (("with", ["standard", "agentic", "team"]), ("without", ["standard", "agentic"])):
        h.run(h.config_for(tmp_path, modes=modes, out_dir=str(tmp_path / name)), SentBack())
    out = report.build(tmp_path / "with")
    assert {"team_vs_standard", "team_vs_agentic"} <= set(out["comparisons"])
    assert out["team"]["checker_verdicts"] == {"sent_back": 4} and sum(out["team"]["sent_back_by"].values()) == 4 and out["team"]["passages_read"] == 2
    md = (tmp_path / "with/report.md").read_text()
    assert "## Team" in md and "one after another" in md and "| Metric | standard | agentic | team |" in md
    row = json.loads((tmp_path / "with/scored_rows.jsonl").read_text().splitlines()[0])
    assert "position" in row and any("agents" in json.loads(x) for x in (tmp_path / "with/scored_rows.jsonl").read_text().splitlines())
    without = report.build(tmp_path / "without")
    assert "team" not in without and "team" not in (tmp_path / "without/report.md").read_text().lower()
    both = compare.build([("a", tmp_path / "with"), ("b", tmp_path / "with")], tmp_path / "cmp", "1.0")
    assert set(both["team_comparisons"]) == {"team_vs_standard", "team_vs_agentic"} and "team@a" in both["summary"]
    assert "## Team vs the others" in (tmp_path / "cmp/comparison.md").read_text()
    old = compare.build([("a", tmp_path / "without")], tmp_path / "cmp2", "1.0")
    assert "team_comparisons" not in old and "team" not in (tmp_path / "cmp2/comparison.md").read_text().split("## Summary")[1].lower()


def test_the_commit_of_a_fair_run_does_not_get_longer_as_the_repository_grows(locked_file, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(runner, "_git", lambda *a: asked.append(a) or "")
    runner.environment(h.config_for(tmp_path))
    runner.environment(runner.EvalConfig(out_dir="x"))
    assert [a for a in asked if a[0] == "rev-parse"] == [("rev-parse", "--short=12", "HEAD"), ("rev-parse", "--short", "HEAD")]
