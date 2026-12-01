import json

from agentic_factreasoner.config import Settings
from agentic_factreasoner.data import agent_view, load_answers


def test_load_answers():
    answers = load_answers(Settings().data_path)
    assert len(answers) == 100
    ids = {a.id for a in answers}
    assert {"0-original", "0-corrupted"} <= ids
    assert all(atom.label in {"S", "NS"} for a in answers for atom in a.atoms)
    assert len(load_answers(Settings().data_path, limit_pairs=2)) == 4


def test_agent_view_has_no_labels():
    raw = [json.loads(line) for line in open(Settings().data_path)]
    for a in load_answers(Settings().data_path, limit_pairs=3):
        view = agent_view(a)
        assert set(view) == {"question", "text", "atoms"}
        assert all(set(atom) == {"id", "text"} for atom in view["atoms"])
        dumped = json.dumps(view)
        row = raw[a.pair]
        assert row["domain_knowledge"] not in dumped
        assert row["concise_answer"] not in dumped
        assert row["corruption_type"] not in dumped
        assert '"label"' not in dumped
