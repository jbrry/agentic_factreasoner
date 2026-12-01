import pytest

from agentic_factreasoner.config import Settings
from agentic_factreasoner.data import Answer, GoldAtom
from agentic_factreasoner.executor import Executor, Hit
from agentic_factreasoner.ledger import Ledger, active


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def query(self, text, chunk_query=None):
        self.queries.append((text, chunk_query))
        return self.hits


def _hit(i, text="page text"):
    return {"title": f"t{i}", "link": f"https://example.org/{i}", "snippet": f"s{i}", "text": text}


@pytest.fixture
def ex(tmp_path):
    return Executor(Settings(cache_dir=str(tmp_path)))


def test_search_drops_empty_text_and_assigns_ids(ex, monkeypatch):
    monkeypatch.setattr(ex, "_retriever", lambda: FakeRetriever([_hit(0), _hit(1, text=""), _hit(2)]))
    hits = ex.search("q", atom_id="a3", query_index=1, atom_text="the atom")
    assert [h.id for h in hits] == ["a3:q1:h0", "a3:q1:h2"]
    assert hits[0].query == "q" and hits[0].link == "https://example.org/0"


def test_write_query_appends_guidance(ex, monkeypatch):
    seen = []

    class QB:
        def run(self, text):
            seen.append(text)
            return "built"

    monkeypatch.setattr(ex, "_query_builder", lambda: QB())
    assert ex.write_query("Atom text.") == "built"
    ex.write_query("Atom text.", guidance="name the satellite")
    assert seen == ["Atom text.", "Atom text.\n\nSearch guidance: name the satellite"]


def test_assess_marks_empty_summary_irrelevant(ex, monkeypatch):
    class Summ:
        def run(self, texts, atom_text=None):
            return [{"summary": "relevant bit", "probability": 0.8}, {"summary": "", "probability": 0.0}]

    monkeypatch.setattr(ex, "_summarizer", lambda: Summ())
    hits = [Hit(id=f"a0:q0:h{i}", query="q", rank=i, title="", link="", snippet="", text="x") for i in range(2)]
    out = ex.assess("atom", hits)
    assert out == [
        {"hit_id": "a0:q0:h0", "relevant": True, "relevance": 0.8, "summary": "relevant bit"},
        {"hit_id": "a0:q0:h1", "relevant": False, "relevance": 0.0, "summary": ""},
    ]


def test_score_input_truncates_to_k_and_keeps_all_atoms(ex, monkeypatch):
    captured = {}
    monkeypatch.setattr(ex, "_fr_score", lambda data: captured.setdefault("data", data) and {"predictions": {}})
    answer = Answer(id="0-original", pair=0, side="original", question="Q?", text="A.",
                    atoms=[GoldAtom(id="a0", text="x", label="S"), GoldAtom(id="a1", text="y", label="NS")],
                    corruption_type="none")
    five = [Hit(id=f"a0:q0:h{i}", query="q", rank=i, title="t", link=f"l{i}", snippet="s", text="tx") for i in range(5)]
    ex.score(answer, {"a0": five})
    data = captured["data"]
    atoms = {a["id"]: a for a in data["atoms"]}
    assert atoms["a0"]["contexts"] == ["a0:q0:h0", "a0:q0:h1", "a0:q0:h2"]
    assert atoms["a1"]["contexts"] == []
    assert atoms["a1"]["label"] == "NS" and atoms["a1"]["original"] == "y"
    assert len(data["contexts"]) == 3 and data["input"] == "Q?" and data["output"] == "A."


def test_executor_steps_are_timed_and_tagged(ex, monkeypatch):
    monkeypatch.setattr(ex, "_retriever", lambda: FakeRetriever([_hit(0)]))
    led = Ledger()
    with active(led), led.scope(atom="a0"):
        ex.search("q", atom_id="a0", query_index=0, atom_text="x")
    t = [e for e in led.events if e["type"] == "timing"][0]
    assert (t["name"], t["step"], t["role"], t["atom"]) == ("search", "search", "executor", "a0")


def test_search_ranks_page_chunks_by_atom_text(ex, monkeypatch):
    fake = FakeRetriever([_hit(0)])
    monkeypatch.setattr(ex, "_retriever", lambda: fake)
    ex.search("built query", atom_id="a0", query_index=0, atom_text="The study used 142 FIA subplots.")
    assert fake.queries == [("built query", "The study used 142 FIA subplots.")]


def test_retriever_chunks_whole_pages(ex, monkeypatch):
    import fact_reasoner.core.retriever as r

    made = {}
    import types

    monkeypatch.setattr(r, "SourceRetriever", lambda **kw: made.update(kw) or types.SimpleNamespace(_fetch_page=lambda link, size: ""))
    ex._retriever()
    assert made["use_in_memory_vectorstore"] is True and made["fetch_text"] is True and made["top_k"] == 5


def test_threads_share_one_cpu_embedding_model(ex, monkeypatch):
    import threading

    import fact_reasoner.core.retriever as r

    class FakeSR:
        def __init__(self, chunk_embeddings=None, **kw):
            self.chunk_embeddings = chunk_embeddings or object()

        def _fetch_page(self, link, max_size):
            return ""

    monkeypatch.setattr(r, "SourceRetriever", FakeSR)
    got = []
    t = threading.Thread(target=lambda: got.append(ex._retriever().chunk_embeddings))
    t.start(); t.join()
    got.append(ex._retriever().chunk_embeddings)
    assert got[0] is got[1] is ex.chunk_embeddings
    from agentic_factreasoner.embeddings import CachedEmbeddings

    assert isinstance(ex.chunk_embeddings, CachedEmbeddings)
    assert ex.chunk_embeddings.inner._client.device.type == "cpu"
    assert len(ex.chunk_embeddings.embed_documents(["LiDAR, Sentinel-2 and NAIP imagery"])[0]) > 0


def test_page_text_is_cached_on_disk_across_executors(tmp_path, monkeypatch):
    import fact_reasoner.core.retriever as r

    calls = []

    class FakeSR:
        def __init__(self, **kw):
            self.chunk_embeddings = kw.get("chunk_embeddings")

        def _fetch_page(self, link, max_size):
            calls.append(link)
            return f"text of {link}"

    monkeypatch.setattr(r, "SourceRetriever", FakeSR)
    s = Settings(cache_dir=str(tmp_path))
    for _ in range(2):
        e = Executor(s)
        monkeypatch.setattr(Executor, "chunk_embeddings", None)
        assert e._retriever()._fetch_page("https://a.org", None) == "text of https://a.org"
    assert calls == ["https://a.org"]


def test_answer_with_no_passages_scores_without_fr(ex, monkeypatch):
    monkeypatch.setattr(ex, "_fr_score", lambda data: (_ for _ in ()).throw(AssertionError("FR must not run")))
    answer = Answer(id="0-original", pair=0, side="original", question="Q?", text="A.",
                    atoms=[GoldAtom(id="a0", text="x", label="S"), GoldAtom(id="a1", text="y", label="NS")],
                    corruption_type="none")
    res = ex.score(answer, {"a0": [], "a1": []})
    assert res["predictions"] == {"a0": "NS", "a1": "NS"}
    assert res["references"] == {"a0": "S", "a1": "NS"}
    assert res["factuality_score_per_atom"] == [{"a0": {"score": 0.5, "support": "NS"}}, {"a1": {"score": 0.5, "support": "NS"}}]
    assert res["no_contexts"] is True


def test_retriever_uses_exact_serper_cache(ex, monkeypatch):
    import types

    import fact_reasoner.core.retriever as r

    monkeypatch.setattr(r, "SourceRetriever", lambda **kw: types.SimpleNamespace(
        _fetch_page=lambda link, size: "", google_retriever=types.SimpleNamespace(exact_cache_match=False)))
    assert ex._retriever().google_retriever.exact_cache_match is True


def test_query_builder_fallback_is_recorded_and_drops_guidance(ex, monkeypatch):
    class QB:  # FactReasoner's QueryBuilder returns its input unchanged when it fails
        def run(self, text):
            return text

    monkeypatch.setattr(ex, "_query_builder", lambda: QB())
    led = Ledger()
    with active(led):
        assert ex.write_query("Atom text.") == "Atom text."
        assert ex.write_query("Atom text.", guidance="name the satellite") == "Atom text."
    assert [e["guidance"] for e in led.events if e["type"] == "query_fallback"] == [None, "name the satellite"]


def test_executor_client_rides_out_port_forward_restarts(ex):
    import asyncio

    b = ex.backend
    assert b._client.max_retries >= 8

    async def client():
        return b._async_client

    assert asyncio.run(client()).max_retries >= 8


def test_page_text_is_capped_before_chunking(tmp_path, monkeypatch):
    import fact_reasoner.core.retriever as r

    from agentic_factreasoner.executor import MAX_PAGE_CHARS

    class FakeSR:
        def __init__(self, **kw):
            pass

        def _fetch_page(self, link, max_size):
            return "x" * (MAX_PAGE_CHARS * 3)

    monkeypatch.setattr(r, "SourceRetriever", FakeSR)
    monkeypatch.setattr(Executor, "chunk_embeddings", None)
    e = Executor(Settings(cache_dir=str(tmp_path)))
    assert MAX_PAGE_CHARS == 200_000
    assert len(e._retriever()._fetch_page("https://big.org", None)) == MAX_PAGE_CHARS


def test_fr_modules_are_imported_before_any_worker_thread():
    """Lazy imports from 8 atom threads at once deadlocked on FactReasoner's import locks."""
    import subprocess
    import sys

    code = ("import sys; from agentic_factreasoner.config import Settings; "
            "from agentic_factreasoner.executor import Executor; Executor(Settings()); "
            "mods = ['fact_reasoner.core.retriever', 'fact_reasoner.core.query_builder', "
            "'fact_reasoner.core.summarizer', 'fact_reasoner.runner', 'fact_reasoner.backends']; "
            "missing = [m for m in mods if m not in sys.modules]; print(missing); sys.exit(1 if missing else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr[-500:]


def test_serper_refusal_is_a_fatal_run_error(ex, monkeypatch):
    """FactReasoner's SearchAPI calls sys.exit() on a Serper error (e.g. out of credits);
    in a worker thread that silently killed the thread and hung the run."""
    from agentic_factreasoner.executor import FatalRunError

    class Broke:
        def query(self, text, chunk_query=None):
            raise SystemExit()

    monkeypatch.setattr(ex, "_retriever", lambda: Broke())
    with pytest.raises(FatalRunError, match="Serper"):
        ex.search("q", atom_id="a0", query_index=0, atom_text="x")


def test_search_source_sde_selects_the_sde_retriever(tmp_path, monkeypatch):
    import fact_reasoner.core.retriever as r

    made = {}

    class FakeSR:
        def __init__(self, **kw):
            made.update(kw)

        def _fetch_page(self, link, max_size):
            return ""

    monkeypatch.setattr(r, "SourceRetriever", FakeSR)
    monkeypatch.setattr(Executor, "chunk_embeddings", None)
    Executor(Settings(cache_dir=str(tmp_path), search_source="sde"))._retriever()
    assert made["service_type"] == "sde"
    made.clear()
    Executor(Settings(cache_dir=str(tmp_path), search_source="serper"))._retriever()
    assert made["service_type"] == "google"


def test_search_source_comes_from_env(monkeypatch):
    monkeypatch.setenv("SEARCH_SOURCE", "sde")
    assert Settings().search_source == "sde"
    monkeypatch.setenv("SEARCH_SOURCE", "bing")
    with pytest.raises(ValueError):
        Settings()
