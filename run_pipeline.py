"""
Integrated Agentic FactReasoner pipeline:
  1. Atomizer agent      — extracts verifiable atomic claims
  2. SDE search          — retrieves evidence contexts per claim
  3. Reranker agent      — selects top-k contexts per claim
  4. FactReasoner        — NLI + Merlin probabilistic scoring

Run with:
    uv run run_pipeline.py
"""

import asyncio
import json

import nest_asyncio
nest_asyncio.apply()
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from fact_reasoner.assessor import FactReasoner
from fact_reasoner.core.atomizer import Atomizer
from fact_reasoner.core.nli import NLIExtractor
from fact_reasoner.core.reviser import Reviser
from mellea.backends import ModelOption
from mellea.backends.openai import OpenAIBackend

from agentic_factreasoner.agents.atomizer import AtomizationMode, atomize
from agentic_factreasoner.agents.reranker import rerank
from agentic_factreasoner.tools.sde_search import SearchContext, _process_claim
from agentic_factreasoner.utils.fr_bridge import to_fr_atoms_and_contexts

load_dotenv()

# --- Config ------------------------------------------------------------------
QUERY = "Tell me about the search for water on Mars"
TOPIC = "Water on Mars"
RESPONSE = (
    "Craters such as Eberswalde and Jezero on Mars contain fan-shaped deltas, "
    "indicating that rivers once flowed into standing bodies of water. "
    "Gale Crater, explored by Curiosity, preserves layered lake sediments. "
    "Opportunity rover discovered extensive sulfate-rich sedimentary rocks at "
    "Meridiani Planum, evidence of evaporating acidic waters. "
    "The north and south polar caps on Mars hold thick ice sheets composed mainly "
    "of water ice. "
    "In 2018, Mars Express radar detected bright reflections beneath the south "
    "polar ice cap, interpreted as a subglacial liquid water lake."
)

TOP_K_RERANK = 3
RESULTS_PER_QUERY = 3
MERLIN_PATH = "/Users/jbarry/work_projects/nasa_contrib/merlin/build/merlin"

# --- NLI backend (OpenAI) ----------------------------------------------------
backend = OpenAIBackend(
    model_id="gpt-4.1-mini",
    model_options={ModelOption.MAX_NEW_TOKENS: 2048},
)
nli_extractor = NLIExtractor(backend)

# --- FactReasoner (NLI + Merlin only) ----------------------------------------
pipeline = FactReasoner(
    atom_extractor=Atomizer(backend),
    atom_reviser=Reviser(backend),
    nli_extractor=nli_extractor,
    merlin_path=MERLIN_PATH,
)


async def main() -> None:
    # 1. [AGENT] Atomizer
    print("[Pipeline] Atomizing response (VERIFIABLE mode)...")
    atoms_result = await atomize(RESPONSE, mode=AtomizationMode.VERIFIABLE)
    claims = atoms_result.claims
    print(f"[Pipeline] {len(claims)} verifiable claims extracted")
    for c in claims:
        print(f"  {c.id}: {c.text[:80]}")

    # 2. SDE search — query builder agent + direct HTTP
    print("\n[Pipeline] Searching SDE for each claim...")
    raw_results = await asyncio.gather(
        *[_process_claim(c.id, c.text, RESULTS_PER_QUERY) for c in claims]
    )
    atom_contexts: Dict[str, List[SearchContext]] = dict(raw_results)
    for cid, ctxs in atom_contexts.items():
        print(f"  {cid}: {len(ctxs)} contexts retrieved")

    # 3. [AGENT] Reranker
    print(f"\n[Pipeline] Reranking to top-{TOP_K_RERANK} per claim...")
    claim_text_map = {c.id: c.text for c in claims}
    rerank_tasks = {
        cid: rerank(claim_text_map[cid], ctxs, top_k=TOP_K_RERANK)
        for cid, ctxs in atom_contexts.items()
        if ctxs
    }
    rerank_results = await asyncio.gather(*rerank_tasks.values(), return_exceptions=True)
    reranked: Dict[str, List[SearchContext]] = {}
    for cid, result in zip(rerank_tasks.keys(), rerank_results):
        if isinstance(result, Exception):
            print(f"  [ERROR] Reranker failed for {cid}: {result}")
            reranked[cid] = atom_contexts[cid][:TOP_K_RERANK]
        else:
            reranked[cid] = result
        print(f"  {cid}: {len(reranked[cid])} contexts after reranking")
    for cid in atom_contexts:
        if cid not in reranked:
            reranked[cid] = []

    # 4. Convert to FactReasoner Atom/Context objects
    print("\n[Pipeline] Converting to FactReasoner objects...")
    fr_atoms, fr_contexts = to_fr_atoms_and_contexts(claims, reranked)
    print(f"  {len(fr_atoms)} atoms, {len(fr_contexts)} contexts")

    atoms_without_contexts = [aid for aid, a in fr_atoms.items() if not a.get_contexts()]
    if atoms_without_contexts:
        print(f"  [INFO] {len(atoms_without_contexts)} atoms have no contexts — will score as NS")

    if not fr_atoms or not fr_contexts:
        print("[Pipeline] No atoms or contexts to process. Exiting.")
        return

    # 5. [FACTREASONER] NLI + Markov Network + Merlin
    print("\n[Pipeline] Running NLI + Merlin via FactReasoner...")
    pipeline.atoms = fr_atoms
    pipeline.contexts = fr_contexts

    await pipeline.build(
        query=QUERY,
        response=RESPONSE,
        topic=TOPIC,
        has_atoms=True,
        has_contexts=True,
        revise_atoms=False,
        remove_duplicates=False,
        summarize_contexts=False,
        rel_atom_context=True,
        rel_context_context=False,
    )

    # 6. Score
    results, marginals = pipeline.score()

    print("\n[Pipeline] Marginals:")
    for m in marginals:
        print(f"  {m}")

    print("\n[Pipeline] Results:")
    for k, v in results.items():
        if k not in ("marginals", "factuality_score_per_atom"):
            print(f"  {k}: {v}")

    print("\n[Pipeline] Per-atom scores:")
    for entry in results.get("factuality_score_per_atom", []):
        for aid, info in entry.items():
            atom_text = fr_atoms[aid].text[:70] if aid in fr_atoms else "?"
            print(f"  {aid} [{info['support']} {info['score']:.3f}]: {atom_text}")

    # 7. Save output
    output_file = Path(__file__).resolve().parent / "pipeline_output.json"
    output = pipeline.to_json()
    output["results"] = results
    with open(output_file, "w") as fp:
        json.dump(output, fp, indent=4)
    print(f"\nOutput saved to {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
