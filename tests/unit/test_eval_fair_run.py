"""Question sets, fair runs, "paste everything" and what is measured, with a scripted model (no server)."""

import json
from collections import Counter
from itertools import combinations

import httpx
import pytest

import config
from answer_rules import ANSWER_LINE, SHARED_RULES
from evals import compare, dataset, judge, report, runner
from evals.__main__ import main as cli
from evals.meter import MeteredModel, PromptTooLongError, estimate_tokens
from llm.base import LLMResponseError, LLMResult, LLMUnavailableError
from llm.ollama import OllamaChatModel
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
    assert meta["config"]["num_ctx"] == 8192 and meta["config"]["call_timeout_s"] == 600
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


# --- crashes and resuming ---------------------------------------------------

def _keys(recs):
    return [(r["repeat"], r["case_id"], r["mode"], r["position"]) for r in recs]


def test_a_crash_keeps_the_saved_answers_and_resuming_repeats_none(locked_file, tmp_path):
    whole = h.config_for(tmp_path, out_dir=str(tmp_path / "whole"), repeats=2)
    h.run(whole)
    cfg = h.config_for(tmp_path, repeats=2)
    with pytest.raises(RuntimeError, match="power cut"):
        h.run(cfg, h.Server(fail_at=9, error=RuntimeError("power cut")))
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

    def __init__(self, status, question="version 2?", works_in_between=True):
        super().__init__()
        self.status, self.question, self.works = status, question, works_in_between
        self.down = False

    def complete(self, messages, **kwargs):
        if self.down or self.question in messages[-1]["content"]:
            self.down = not self.works
            self.prompts.append(messages)
            transport = httpx.MockTransport(lambda _: httpx.Response(self.status, json={"error": "runner stopped"}))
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
    for _ in range(3):
        with pytest.raises(LLMUnavailableError):
            h.run(cfg, Broken(500, works_in_between=False))
    assert [r["case_id"] for r in h.records(cfg)] == ["D1"]


def test_a_failed_reranker_stops_a_fair_run_and_the_app_keeps_its_fallback(locked_file, tmp_path, monkeypatch):
    calls = []

    class Reranker:
        def predict(self, pairs):
            calls.append(pairs)
            if len(calls) > 5:
                raise RuntimeError("out of memory")
            return list(range(len(pairs)))

    monkeypatch.setattr(runner.r, "_get_cross_encoder", lambda name: Reranker())
    for mode in ("standard", "agentic"):
        calls.clear()
        cfg = h.config_for(tmp_path, modes=[mode], reranking=True, out_dir=str(tmp_path / mode))
        with pytest.raises(runner.r.RerankingError):
            h.run(cfg)
        assert [r["case_id"] for r in h.records(cfg)] == ["D1"]
    h.run(h.config_for(tmp_path, modes=["standard"], reranking=True, fair=False, out_dir=str(tmp_path / "app")))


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

    cfg = h.config_for(tmp_path, modes=["standard", "agentic"])
    h.run(cfg, Long())
    recs = h.records(cfg)
    failed = [r for r in recs if r.get("error")]
    assert len(recs) == 8 and {r["mode"] for r in failed} == {"agentic"} and len(failed) == 4
    assert all(r["error"].startswith("PromptTooLongError") and r["llm_calls"] >= 3 and r["latency_s"] >= 0 for r in failed)
    from evals import report
    assert report.build(tmp_path / "run")["summary"]["agentic"]["errors"] == 4


def test_saved_answers_are_never_rewritten_and_the_config_is_replaced_whole(locked_file, tmp_path, monkeypatch):
    cfg = h.config_for(tmp_path, modes=["standard"])
    with pytest.raises(RuntimeError):
        h.run(cfg, h.Server(fail_at=4, error=RuntimeError("power cut")))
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
            with pytest.raises(RuntimeError):
                h.run(cfg, h.Server(fail_at=4, error=RuntimeError("power cut")))
    starts = json.loads((tmp_path / "run/config.json").read_text())["starts"]
    assert [(s["commit"], s["ollama_version"], s["digest"]) for s in starts] == [("one", "test", "d" * 64), ("two", "test", "d" * 64)]


def test_other_model_errors_are_recorded_as_before(locked_file, tmp_path):
    cfg = h.config_for(tmp_path, modes=["standard"])
    h.run(cfg, h.Server(fail_at=2, error=LLMResponseError("Malformed response from Ollama")))
    assert [bool(r.get("error")) for r in h.records(cfg)] == [True, False, False, False]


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
    assert "Question set `large` (dev part) · fair conditions · window 8,192" in md
    assert "isn't part of any comparison" in md


def test_does_not_fit_is_neither_right_nor_wrong(locked_file, tmp_path, monkeypatch):
    text = "The Gamma depot is closed. " * 3000
    corpus = tmp_path / "sets/large/corpus"
    (corpus / "gamma.txt").write_text(text)
    cfg = h.config_for(tmp_path)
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
