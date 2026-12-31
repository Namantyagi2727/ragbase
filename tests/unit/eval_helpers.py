"""A made-up question set and a scripted model for testing the evaluation runner without a server."""

import hashlib
import json

import httpx
from langchain_core.embeddings import DeterministicFakeEmbedding

from evals import dataset, lock, runner
from evals.meter import estimate_tokens
from llm.base import LLMResult

DOCS = {
    "alpha.txt": "The Alpha depot opens at 7 in the morning and closes at 6 in the evening.",
    "beta.txt": "The Beta depot opens at 9 in the morning. Visitors must sign in at the front desk.",
}
SECRET = "Which depot keeps the zanzibar ledger?"      # appears only in the locked questions


def case(cid, question, **fields):
    fact = {"id": "f1", "statement": "Alpha opens at 7.", "keywords": [["7"]],
            "evidence": [{"source": "alpha.txt", "quote": "The Alpha depot opens at 7"}]}
    return {"id": cid, "category": "direct_factual", "question": question, "answerable": "yes",
            "expected_facts": [fact], "reference_answer": "7", "review_status": "approved", **fields}


DEV = [case(f"D{i}", f"When does the Alpha depot open, version {i}?") for i in range(1, 5)]
LOCKED = [case(f"L{i}", f"{SECRET} Part {i}") for i in range(1, 4)]


def write_locked(root, path, cases, repeats=1, modes=("standard", "agentic", "everything"), **settings):
    """Write a locked question file, and what the set's manifest says about it."""
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    manifest = root / "corpus" / "MANIFEST.json"
    data = json.loads(manifest.read_text())
    data["locked"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "repeats": repeats, "modes": list(modes),
                      "models": 3, "settings": lock.locked_settings(config_for(root)) | settings}
    manifest.write_text(json.dumps(data))


def make_set(tmp_path, monkeypatch):
    """The set "large", with its locked questions outside the set's folder. Returns that file's path."""
    root = tmp_path / "sets" / "large"
    (root / "corpus").mkdir(parents=True)
    for name, text in DOCS.items():
        (root / "corpus" / name).write_text(text)
    files = {f"corpus/{n}": hashlib.sha256(t.encode()).hexdigest() for n, t in DOCS.items()}
    titles = {f"corpus/{n}": f"{n.split('.')[0].title()} depot, 2025" for n in DOCS}
    (root / "corpus" / "MANIFEST.json").write_text(json.dumps({"version": "0.1", "files": files, "titles": titles}))
    (root / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in DEV))
    locked_file = tmp_path / "private.jsonl"
    write_locked(root, locked_file, LOCKED)
    monkeypatch.setattr(dataset, "SETS_DIR", tmp_path / "sets")
    monkeypatch.setattr(lock, "RUNS_FILE", tmp_path / "locked_runs.json")
    monkeypatch.setattr(lock, "_git", lambda *a: "" if a[0] == "status" else "abc1234")
    monkeypatch.setattr(runner, "PAUSE_S", 0, raising=False)
    monkeypatch.setattr(runner, "_installed_models", lambda timeout=3: [{"name": "tiny:latest", "digest": "d" * 64}])
    monkeypatch.setattr(runner.httpx, "get", lambda *a, **k: httpx.Response(200, json={"version": "test"}))
    return locked_file


def no_network(*args, **kwargs):
    raise httpx.ConnectError("no network in tests")


class Server:
    """Plays the model server: answers every kind of prompt and keeps the prompts it was sent."""

    backend, model, seed = "fake", "tiny", None
    # What the team's agents reply, by the start of their instructions.
    team = {"You lead a team": {"questions": [{"question": "When does Alpha open?", "documents": []},
                                              {"question": "When does Beta open?", "documents": ["beta.txt"]}]},
            "You are a researcher": {"notes": [{"passage": 1, "note": "It says when."}], "missing": "", "search_again": ""},
            "You check a draft answer": {"problems": [], "verdict": "accept", "search_for": ""}}

    def __init__(self, fail_at=None, error=None):
        self.prompts = []
        self.fail_at, self.error = fail_at, error     # raise `error` on the call with this number

    def complete(self, messages, *, json_schema=None, temperature=None, timeout_s=None):
        self.prompts.append(messages)
        if len(self.prompts) == self.fail_at:
            raise self.error
        text = messages[0]["content"]
        role = next((start for start in self.team if start in text), None)
        if role:
            reply = json.dumps(self.team[role])
        elif "You plan how to answer" in text:
            reply = json.dumps({"route": "simple"})
        else:
            reply = "The Alpha depot opens at 7 in the morning [1]."
        return LLMResult(text=reply, model=self.model, backend=self.backend, is_mock=True,
                         prompt_tokens=int(estimate_tokens(messages) * 0.8), completion_tokens=12,
                         load_s=0.0, prompt_s=0.5, answer_s=0.1, stop_reason="stop", thinking=False)


def config_for(tmp_path, **fields):
    return runner.EvalConfig(**{"out_dir": str(tmp_path / "run"), "question_set": "large", "generator_model": "tiny",
                                "modes": ["standard", "agentic", "everything"], "repeats": 1, "reranking": False,
                                "embed_model": "fake", **fields})


def run(cfg, server=None, **kwargs):
    server = server or Server()
    runner.run(cfg, model_factory=lambda repeat: server, embeddings=DeterministicFakeEmbedding(size=16),
               progress=kwargs.pop("progress", lambda _: None), **kwargs)
    return server


def records(cfg):
    with open(f"{cfg.out_dir}/records.jsonl") as f:
        return [json.loads(line) for line in f]
