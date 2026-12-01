"""System P: FactReasoner as a fixed sequence (query builder, Serper top K_NLI, NLI + Merlin)."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .config import K_NLI
from .data import Answer, GoldAtom
from .executor import Executor, Hit
from .ledger import current

ATOM_WORKERS = 8


def pipeline_evidence(ex: Executor, atom: GoldAtom) -> tuple[str, list[Hit]]:
    query = ex.write_query(atom.text)
    return query, ex.search(query, atom_id=atom.id, query_index=0, atom_text=atom.text)[:K_NLI]


def _atom(ex: Executor, atom: GoldAtom):
    led = current()
    if led is None:
        return pipeline_evidence(ex, atom)
    with led.scope(atom=atom.id), led.timed("atom"):
        return pipeline_evidence(ex, atom)


def run_answer(ex: Executor, answer: Answer) -> dict:
    import contextvars

    with ThreadPoolExecutor(max_workers=ATOM_WORKERS) as pool:
        futures = [pool.submit(contextvars.copy_context().run, _atom, ex, a) for a in answer.atoms]
        per_atom = [f.result() for f in futures]
    evidence = {a.id: hits for a, (_, hits) in zip(answer.atoms, per_atom)}
    results = ex.score(answer, evidence)
    return {
        "evidence": {aid: [h.id for h in hits] for aid, hits in evidence.items()},
        "evidence_links": {aid: [h.link for h in hits] for aid, hits in evidence.items()},
        "queries": {a.id: q for a, (q, _) in zip(answer.atoms, per_atom)},
        "results": results,
    }


def main(argv=None):
    from dotenv import load_dotenv

    from .config import Settings
    from .data import load_answers
    from .ledger import Ledger, active, install_usage_capture, summary

    load_dotenv()
    ap = argparse.ArgumentParser(description="Run system P on one answer (live check).")
    ap.add_argument("--answer", default="0-original")
    args = ap.parse_args(argv)
    settings = Settings()
    install_usage_capture()
    answer = next(a for a in load_answers(settings.data_path) if a.id == args.answer)
    led = Ledger()
    with active(led), led.scope(answer=answer.id):
        out = run_answer(Executor(settings), answer)
    preds = out["results"]["predictions"]
    for a in answer.atoms:
        print(f"{a.id} gold={a.label} pred={preds.get(a.id)} n_ctx={len(out['evidence'][a.id])} q={out['queries'][a.id]!r}")
    print(json.dumps(summary(led.usage), indent=1))


if __name__ == "__main__":
    main()
