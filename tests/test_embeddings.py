from langchain_core.embeddings import Embeddings

from agentic_factreasoner.embeddings import CachedEmbeddings


class Counting(Embeddings):
    def __init__(self):
        self.seen = []

    def embed_documents(self, texts):
        self.seen += texts
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 0.0]


def test_each_chunk_is_embedded_once(tmp_path):
    inner = Counting()
    emb = CachedEmbeddings(inner, str(tmp_path / "emb.sqlite"))
    assert emb.embed_documents(["aa", "bbb"]) == [[2.0, 1.0], [3.0, 1.0]]
    assert emb.embed_documents(["bbb", "cccc", "aa"]) == [[3.0, 1.0], [4.0, 1.0], [2.0, 1.0]]
    assert inner.seen == ["aa", "bbb", "cccc"]


def test_cache_persists_across_instances(tmp_path):
    path = str(tmp_path / "emb.sqlite")
    CachedEmbeddings(Counting(), path).embed_documents(["aa"])
    inner = Counting()
    assert CachedEmbeddings(inner, path).embed_documents(["aa"]) == [[2.0, 1.0]]
    assert inner.seen == []


def test_queries_are_not_cached_as_documents(tmp_path):
    emb = CachedEmbeddings(Counting(), str(tmp_path / "emb.sqlite"))
    emb.embed_documents(["aa"])
    assert emb.embed_query("aa") == [2.0, 0.0]


def test_inner_model_is_called_one_batch_at_a_time(tmp_path):
    import threading
    import time

    class Slow(Counting):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.peak = 0
            self.lock = threading.Lock()

        def embed_documents(self, texts):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            time.sleep(0.05)
            with self.lock:
                self.active -= 1
            return super().embed_documents(texts)

    inner = Slow()
    emb = CachedEmbeddings(inner, str(tmp_path / "emb.sqlite"))
    threads = [threading.Thread(target=emb.embed_documents, args=([f"t{i}"],)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert inner.peak == 1
