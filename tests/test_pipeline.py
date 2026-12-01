from agentic_factreasoner.config import Settings
from agentic_factreasoner.data import Answer, GoldAtom
from agentic_factreasoner.executor import Executor, Hit
from agentic_factreasoner import pipeline


def _answer():
    return Answer(id="0-original", pair=0, side="original", question="Q?", text="A.",
                  atoms=[GoldAtom(id="a0", text="x", label="S"), GoldAtom(id="a1", text="y", label="S")],
                  corruption_type="none")


def test_pipeline_keeps_first_k_and_scores_atoms_without_hits(monkeypatch):
    ex = Executor(Settings())
    monkeypatch.setattr(ex, "write_query", lambda text, guidance=None: f"q:{text}")

    def search(query, atom_id, query_index, atom_text=None):
        assert atom_text in {"x", "y"}
        n = 5 if atom_id == "a0" else 0
        return [Hit(id=f"{atom_id}:q0:h{i}", query=query, rank=i, title="", link=f"l{i}", snippet="", text="t") for i in range(n)]

    monkeypatch.setattr(ex, "search", search)
    scored = {}
    monkeypatch.setattr(ex, "score", lambda answer, evidence: scored.update(evidence) or {"predictions": {"a0": "S", "a1": "NS"}})
    out = pipeline.run_answer(ex, _answer())
    assert out["evidence"] == {"a0": ["a0:q0:h0", "a0:q0:h1", "a0:q0:h2"], "a1": []}
    assert out["queries"] == {"a0": "q:x", "a1": "q:y"}
    assert set(scored) == {"a0", "a1"} and scored["a1"] == []
    assert out["results"]["predictions"] == {"a0": "S", "a1": "NS"}
