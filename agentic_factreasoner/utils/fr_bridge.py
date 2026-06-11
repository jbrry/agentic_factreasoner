from typing import Dict, List

from fact_reasoner.core.base import Atom, Context

from agentic_factreasoner.tools.sde_search import SearchContext


def to_fr_atoms_and_contexts(
    claims: list,
    reranked: Dict[str, List[SearchContext]],
) -> tuple[Dict[str, Atom], Dict[str, Context]]:
    """Convert agentic pipeline results to FactReasoner Atom/Context objects."""
    fr_atoms: Dict[str, Atom] = {}
    fr_contexts: Dict[str, Context] = {}

    for i, claim in enumerate(claims):
        atom_id = f"a_{i}"
        atom = Atom(id=atom_id, text=claim.text)
        fr_atoms[atom_id] = atom

        atom_ctxts: List[Context] = []
        for j, ctx in enumerate(reranked.get(claim.id, [])):
            cid = f"c_{i}_{j}"
            context = Context(
                id=cid,
                atom=atom,
                text=ctx.content,
                title=ctx.title,
                link=ctx.url,
                snippet="",
            )
            fr_contexts[cid] = context
            atom_ctxts.append(context)

        atom.add_contexts(atom_ctxts)

    return fr_atoms, fr_contexts
