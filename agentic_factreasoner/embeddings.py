"""Chunk embeddings cached on disk by chunk text.

The same pages come back for many atoms of an answer and across repeats; FactReasoner
re-embeds every chunk of a page for every search. The vectors are deterministic, so
caching them changes nothing but run time.
"""

import array
import hashlib
import sqlite3
import threading

from langchain_core.embeddings import Embeddings


class CachedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, path: str):
        import os

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.inner = inner
        self._lock = threading.Lock()
        # One embedding batch at a time: each calling thread otherwise gets its own OpenMP
        # team, and dozens of concurrent batches grew the process past its memory limit.
        self._model_lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
        self._db.commit()

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        found: dict[str, list[float]] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})"
                for k, blob in self._db.execute(q, part):
                    found[k] = array.array("f", blob).tolist()
        missing = list(dict.fromkeys(k for k in keys if k not in found))
        if missing:
            text_of = dict(zip(keys, texts))
            with self._model_lock:
                vecs = self.inner.embed_documents([text_of[k] for k in missing])
            rows = [(k, array.array("f", v).tobytes()) for k, v in zip(missing, vecs)]
            with self._lock:
                self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
                self._db.commit()
            # Return exactly what was stored (float32), so cached and fresh calls agree.
            found.update({k: array.array("f", blob).tolist() for k, blob in rows})
        return [found[k] for k in keys]

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)
