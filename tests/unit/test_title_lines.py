"""The optional title line at the top of every passage, and the choice of device for the search models."""

import json
import re

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import ingest
import retriever as r
from evals.dataset import SETS_DIR

TITLE = "Meal Policy, 2025"


def _docs(tmp_path, titles=None, texts=None):
    d = tmp_path / "docs"
    d.mkdir(exist_ok=True)
    texts = texts or {"a.txt": "\n\n".join(f"Paragraph {i} about meals and hotels. " * 3 for i in range(8))}
    for name, text in texts.items():
        (d / name).write_text(text, encoding="utf-8")
    if titles is not None:
        (d / "MANIFEST.json").write_text(json.dumps({"titles": titles}), encoding="utf-8")
    return d


def _chunks(docs, index, **kw):
    fake = DeterministicFakeEmbedding(size=8)
    ingest.ingest_documents(str(docs), 200, 20, "fake", str(index), embeddings=fake, **kw)
    return r.load_tfidf(str(index))[2]


def test_titles_in_the_manifest_change_nothing_unless_asked_for(tmp_path):
    plain = _chunks(_docs(tmp_path), tmp_path / "one")
    titled = _chunks(_docs(tmp_path, {"corpus/a.txt": TITLE}), tmp_path / "two")
    assert plain == titled
    assert "title_lines" not in ingest.read_manifest(str(tmp_path / "two"))


def test_every_passage_gets_the_line_once_and_keeps_its_own_text(tmp_path):
    docs = _docs(tmp_path, {"corpus/a.txt": TITLE})
    plain = _chunks(docs, tmp_path / "off")
    titled = _chunks(docs, tmp_path / "on", title_lines=True)
    assert [c["text"] for c in titled] == [f"{TITLE}\n{c['text']}" for c in plain]
    assert len({c["chunk_id"] for c in titled}) == len(titled)
    assert ingest.read_manifest(str(tmp_path / "on"))["title_lines"] is True
    vs = r.load_vectorstore(str(tmp_path / "on"), embeddings=DeterministicFakeEmbedding(size=8))
    for c in titled:      # meaning search and the passages handed to the reranker and the model
        assert vs.docstore.search(c["chunk_id"]).page_content == c["text"]
    vectorizer = r.load_tfidf(str(tmp_path / "on"))[0]
    assert "2025" in vectorizer.vocabulary_ and "policy" in vectorizer.vocabulary_


@pytest.mark.parametrize("opening", [
    "Meal Policy, 2025\nScope and purpose.",                  # starts with the line itself
    "Company Meal Policy\nEdition: 2025 (first issue)\n",     # says all of it in its first lines
])
def test_a_passage_that_opens_with_the_title_is_left_alone(tmp_path, opening):
    docs = _docs(tmp_path, {"corpus/a.txt": TITLE}, {"a.txt": opening})
    [chunk] = _chunks(docs, tmp_path / "on", title_lines=True)
    assert chunk["text"] == opening.strip()


def test_words_far_into_a_passage_do_not_count_as_its_title(tmp_path):
    text = "Scope.\nPurpose.\nOwners.\nThe meal policy of 2025."
    docs = _docs(tmp_path, {"corpus/a.txt": TITLE}, {"a.txt": text})
    [chunk] = _chunks(docs, tmp_path / "on", title_lines=True)
    assert chunk["text"] == f"{TITLE}\n{text}"


@pytest.mark.parametrize("titles", [None, {}, {"corpus/a.txt": "  "}, {"corpus/a.txt": "two\nlines"},
                                    {"corpus/a.txt": "x" * 121}])
def test_a_missing_or_unusable_title_stops_the_build(tmp_path, titles):
    docs = _docs(tmp_path, titles)
    with pytest.raises(ValueError, match="title"):
        _chunks(docs, tmp_path / "on", title_lines=True)
    assert not (tmp_path / "on" / ingest.MANIFEST_FILE).exists()


def test_every_nist_file_has_a_short_title_with_its_year():
    corpus = SETS_DIR / "nist" / "corpus"
    titles = ingest.read_titles(str(corpus))
    assert sorted(titles) == ingest.list_ingestible_files(str(corpus))
    for name, title in titles.items():
        assert re.search(r"20(17|25)", name).group() in title and len(title) <= 80


# --- device ------------------------------------------------------------------

@pytest.mark.parametrize("kw, expected", [({}, {}), ({"device": "cpu"}, {"model_kwargs": {"device": "cpu"}})])
def test_the_embedding_model_is_loaded_on_the_chosen_device(tmp_path, monkeypatch, kw, expected):
    loaded = []

    def load(model_name, **options):
        loaded.append(options)
        return DeterministicFakeEmbedding(size=8)

    monkeypatch.setattr(ingest, "HuggingFaceEmbeddings", load)
    monkeypatch.setattr(r, "HuggingFaceEmbeddings", load)
    index = str(tmp_path / "idx")
    ingest.ingest_documents(str(_docs(tmp_path)), index_dir=index, **kw)
    r.get_retriever(index, reranking=False, **kw)
    assert loaded == [expected, expected]


@pytest.mark.parametrize("device, expected", [(None, {}), ("cpu", {"device": "cpu"})])
def test_the_reranker_is_loaded_on_the_chosen_device(tmp_path, monkeypatch, device, expected):
    import sentence_transformers

    loaded = []

    class Encoder:
        def __init__(self, name, **options):
            loaded.append(options)

        def predict(self, pairs):
            return list(range(len(pairs)))

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", Encoder)
    monkeypatch.setattr(r, "_cross_encoder_cache", {})
    _chunks(_docs(tmp_path), tmp_path / "idx")
    found = r.get_retriever(str(tmp_path / "idx"), top_k=2, embeddings=DeterministicFakeEmbedding(size=8),
                            device=device, rerank_fallback=False)
    found.search("meals")
    found.search("hotels")
    assert loaded == [expected]
