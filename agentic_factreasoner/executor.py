"""FactReasoner calls on granite: query building, Serper search, hit assessment, NLI + Merlin.

Both systems use this layer; they differ only in which hits reach ``score``.
Every call is tagged ``role="executor"`` with its step and timed in the active ledger.
"""

import asyncio
import contextlib
import functools
import threading

from pydantic import BaseModel

from .config import HITS_PER_SEARCH, K_NLI, Settings
from .data import Answer
from .ledger import current

NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
EXECUTOR_MAX_RETRIES = 8
# Page text kept before chunking (~50 pages). Some "pages" are books or data dumps (one was
# 898M characters); embedding every chunk of those on CPU dominated the run time.
MAX_PAGE_CHARS = 200_000


class FatalRunError(Exception):
    """A failure no retry can fix (e.g. Serper out of credits): stop the whole run."""


class PageCache:
    """Fetched page text on disk, keyed by (link, max_size), so repeats read the same pages."""

    def __init__(self, path: str):
        import os
        import sqlite3

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS pages (link TEXT, max_size INTEGER, text TEXT, PRIMARY KEY (link, max_size))")
        self._db.commit()

    def wrap(self, fetch):
        def cached(link, max_size):
            key = (link, -1 if max_size is None else max_size)
            with self._lock:
                row = self._db.execute("SELECT substr(text, 1, ?) FROM pages WHERE link=? AND max_size=?",
                                       (MAX_PAGE_CHARS, *key)).fetchone()
            if row is not None:
                return row[0]
            text = fetch(link, max_size)
            if isinstance(text, str):
                text = text[:MAX_PAGE_CHARS]
            if isinstance(text, str) and text:
                with self._lock:
                    self._db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?)", (*key, text))
                    self._db.commit()
            return text

        return cached


class Hit(BaseModel):
    id: str
    query: str
    rank: int
    title: str
    link: str
    snippet: str
    text: str


@contextlib.contextmanager
def _step(step: str):
    led = current()
    if led is None:
        yield
        return
    with led.scope(role="executor", step=step), led.timed(step):
        yield


class Executor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._local = threading.local()
        # Import FactReasoner here, in the constructing thread: first imports from several
        # atom threads at once deadlock on its circular module imports.
        import fact_reasoner.backends  # noqa: F401
        import fact_reasoner.core.query_builder  # noqa: F401
        import fact_reasoner.core.retriever  # noqa: F401
        import fact_reasoner.core.summarizer  # noqa: F401
        import fact_reasoner.runner  # noqa: F401

    # ---- components (one per thread where they hold per-loop clients) ----

    @functools.cached_property
    def backend(self):
        from fact_reasoner.backends import build_backend

        import openai

        # Sampling stays at the server default: no temperature is sent.
        backend = build_backend("vllm", model_id=self.settings.executor_model, base_url=self.settings.executor_url,
                                model_options={"extra_body": NO_THINKING})
        # The kubectl port-forward drops under load and comes back in ~3 s; Mellea's clients use
        # the OpenAI default of 2 quick retries. Its async clients are built lazily from these kwargs.
        backend._openai_client_kwargs["max_retries"] = EXECUTOR_MAX_RETRIES
        backend._client = openai.OpenAI(api_key=backend._api_key, base_url=backend._base_url,
                                        **backend._openai_client_kwargs)
        return backend

    def _query_builder(self):
        from fact_reasoner.core.query_builder import QueryBuilder

        return QueryBuilder(self.backend)

    def _summarizer(self):
        from fact_reasoner.core.summarizer import ContextSummarizer

        return ContextSummarizer(self.backend)

    @functools.cached_property
    def page_cache(self) -> PageCache:
        import os

        return PageCache(os.path.join(self.settings.cache_dir, "pages.sqlite"))

    @functools.cached_property
    def chunk_embeddings(self):
        """One chunk-embedding model on CPU, shared by every thread's retriever.

        Per-thread models on Apple's MPS crash when they embed at the same time.
        """
        from fact_reasoner.core.retriever import EMBEDDING_MODEL
        from langchain_huggingface import HuggingFaceEmbeddings

        # float32: the checkpoint loads as bfloat16, which CPU matmuls reject against float inputs.
        import os

        from .embeddings import CachedEmbeddings

        inner = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
                                      model_kwargs={"device": "cpu", "model_kwargs": {"torch_dtype": "float32"}})
        # Pages recur across atoms and repeats; embed each chunk once.
        return CachedEmbeddings(inner, os.path.join(self.settings.cache_dir, "chunk-embeddings.sqlite"))

    def _retriever(self):
        if not hasattr(self._local, "retriever"):
            from fact_reasoner.core.retriever import SourceRetriever

            # Whole pages are fetched, split into chunks, and the 3 chunks closest to the
            # atom become the passage (FactReasoner's in-memory vectorstore).
            service = "google" if self.settings.search_source == "serper" else "sde"
            self._local.retriever = SourceRetriever(service_type=service, top_k=HITS_PER_SEARCH,
                                                    cache_dir=self.settings.cache_dir, fetch_text=True,
                                                    use_in_memory_vectorstore=True,
                                                    chunk_embeddings=self.chunk_embeddings)
            r = self._local.retriever
            r._fetch_page = self.page_cache.wrap(r._fetch_page)
            # Exact Serper cache: the fuzzy default gives a rewritten query (a term or quotes
            # dropped) the original query's results.
            if getattr(r, "google_retriever", None) is not None:
                r.google_retriever.exact_cache_match = True
        return self._local.retriever

    @functools.cached_property
    def runner(self):
        from fact_reasoner.runner import FactualityRunner

        s = self.settings
        return FactualityRunner(
            self.backend, pipeline="factreasoner", pipeline_version=s.pipeline_version, service_type="google",
            cache_dir=s.cache_dir, top_k=K_NLI, merlin_path=s.merlin_path, nli_method=s.nli_method,
            nli_mode=s.nli_mode, nli_prompt=s.nli_prompt,
        )

    def _fr_score(self, data: dict) -> dict:
        pipeline = self.runner._make_pipeline(self.runner._build_context_retriever())
        pipeline.from_dict_with_contexts(data)
        asyncio.run(pipeline.build(
            has_atoms=True, has_contexts=True, revise_atoms=False, summarize_contexts=False,
            remove_duplicates=True, contexts_per_atom_only=False, rel_atom_context=True, rel_context_context=False,
        ))
        results, _ = pipeline.score()
        for k in ("query", "response", "topic"):
            results.pop(k, None)
        results["timing"] = dict(getattr(pipeline, "timing", {}))
        return results

    # ---- the calls ----

    def write_query(self, atom_text: str, guidance: str | None = None) -> str:
        text = atom_text if not guidance else f"{atom_text}\n\nSearch guidance: {guidance}"
        with _step("query"):
            query = self._query_builder().run(text)
        if query.strip() == text.strip():
            # FactReasoner's QueryBuilder returns its input unchanged on any failure (an
            # outage or a failed validation) and records nothing. Record it, and search the
            # atom itself rather than the guidance-laden prompt.
            led = current()
            if led is not None:
                led.event("query_fallback", guidance=guidance)
            return atom_text
        return query

    def search(self, query: str, atom_id: str, query_index: int, atom_text: str) -> list[Hit]:
        with _step("search"):
            try:
                raw = self._retriever().query(query, chunk_query=atom_text)
            except SystemExit as e:
                # FactReasoner's SearchAPI calls sys.exit() when Serper returns an error
                # payload (e.g. "Not enough credits"); in a worker thread that only killed
                # the thread and left the run hanging.
                raise FatalRunError("Serper refused the request (out of credits or a bad key?)") from e
        return [
            Hit(id=f"{atom_id}:q{query_index}:h{rank}", query=query, rank=rank, title=h.get("title") or "",
                link=h.get("link") or "", snippet=h.get("snippet") or "", text=h.get("text") or "")
            for rank, h in enumerate(raw) if (h.get("text") or "").strip()
        ]

    def assess(self, atom_text: str, hits: list[Hit]) -> list[dict]:
        with _step("assess"):
            out = self._summarizer().run([h.text for h in hits], atom_text=atom_text)
        return [
            {"hit_id": h.id, "relevant": bool(o.get("summary")), "relevance": float(o.get("probability") or 0.0) if o.get("summary") else 0.0,
             "summary": o.get("summary") or ""}
            for h, o in zip(hits, out)
        ]

    def score(self, answer: Answer, evidence: dict[str, list[Hit]]) -> dict:
        """NLI + Merlin over the gold atoms, each with at most K_NLI of its hits."""
        atoms, contexts = [], []
        for a in answer.atoms:
            hits = evidence.get(a.id, [])[:K_NLI]
            atoms.append({"id": a.id, "text": a.text, "original": a.text, "label": a.label, "contexts": [h.id for h in hits]})
            contexts += [{"id": h.id, "title": h.title, "text": h.text, "snippet": h.snippet, "link": h.link} for h in hits]
        if not contexts:
            # FactReasoner refuses an answer with no passages at all. Give every atom what it
            # gives an atom with no evidence inside a mixed answer: probability 0.5, NS.
            return {
                "predictions": {a.id: "NS" for a in answer.atoms},
                "references": {a.id: a.label for a in answer.atoms},
                "factuality_score_per_atom": [{a.id: {"score": 0.5, "support": "NS"}} for a in answer.atoms],
                "no_contexts": True,
            }
        data = {"input": answer.question, "output": answer.text, "atoms": atoms, "contexts": contexts}
        with _step("nli"):
            return self._fr_score(data)
