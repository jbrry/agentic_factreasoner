"""Dataset answers with their gold atoms, and the label-free view the agent sees."""

import json
from typing import Literal

from pydantic import BaseModel


class GoldAtom(BaseModel):
    id: str
    text: str
    label: str


class Answer(BaseModel):
    id: str
    pair: int
    side: Literal["original", "corrupted"]
    question: str
    text: str
    atoms: list[GoldAtom]
    corruption_type: str


def load_answers(path: str, limit_pairs: int = 0) -> list[Answer]:
    """Both sides of every pair, as answers. ``limit_pairs`` keeps the first N pairs."""
    out = []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit_pairs:
        rows = rows[:limit_pairs]
    for row in rows:
        for side in ("original", "corrupted"):
            ans = row[side]
            out.append(Answer(
                id=f"{row['pair']}-{side}", pair=row["pair"], side=side,
                question=row["question"], text=ans["long_form_answer"],
                atoms=[GoldAtom(id=a["id"], text=a["text"], label=a["label"]) for a in ans["atoms"]],
                corruption_type=row["corruption_type"],
            ))
    return out


def agent_view(answer: Answer) -> dict:
    """What the controller and executor may see: no labels, corruption type or twin."""
    return {
        "question": answer.question,
        "text": answer.text,
        "atoms": [{"id": a.id, "text": a.text} for a in answer.atoms],
    }
