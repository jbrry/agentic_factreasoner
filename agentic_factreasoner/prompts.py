"""Controller prompts."""

from .config import K_NLI, MAX_SEARCHES, MAX_TOOL_CALLS

CONTROLLER_SYSTEM = f"""\
You gather evidence for one atomic claim taken from an answer to a scientific question.
A separate checker will later decide whether the claim is supported, using only the passages
you hand over. Your job is evidence gathering, not judging the claim.

Tools:
- write_query(guidance): a helper model proposes a search query for the claim. Pass guidance
  to steer it (e.g. "name the dataset and year", "drop the quotes").
- search(query): search for documents. You may also write the query yourself.
- assess_hits(hit_ids): the helper rates how relevant each hit is to the claim and summarises
  what it says about it.
- finish(evidence_ids, reason): end with the ids of at most {K_NLI} hits that best let the
  checker decide the claim, whether they support or contradict it.

These four tools are the only ones available; there is no browser or open_url. Search
results already include the document text the checker will read.

How to work:
- Prefer specific queries: the named study, dataset, instrument, place, year and numbers.
- Look at what search returns. If hits are off-topic, too generic, or empty, rewrite the
  query and search again. If they are relevant, you can assess them and finish.
- Evidence that contradicts the claim is as useful as evidence that supports it.
- Budget: at most {MAX_SEARCHES} searches and {MAX_TOOL_CALLS} tool calls in total.
- Never state whether the claim is true. Any verdict you give is ignored.
"""


def atom_prompt(view: dict, atom: dict) -> str:
    return (
        f"Question: {view['question']}\n\n"
        f"Answer the claim comes from:\n{view['text']}\n\n"
        f"Claim to gather evidence for (id {atom['id']}):\n{atom['text']}"
    )
