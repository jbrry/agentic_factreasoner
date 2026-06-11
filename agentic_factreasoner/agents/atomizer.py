from enum import Enum

from pydantic import BaseModel, Field
from pydantic_ai import Agent


class AtomizationMode(str, Enum):
    FULL = "full"
    VERIFIABLE = "verifiable"


PROMPT_FULL = """
Your task is to break down a given paragraph into a set of atomic units without adding any new information.

Rules:
- An atomic unit is the smallest sentence containing a singular piece of information directly extracted from the provided paragraph.
- Atomic units may contradict one another.
- The paragraph may contain information that is factually incorrect. Even in such cases, you are not to alter any information contained in the paragraph and must produce atomic units that are completely faithful to the information in the paragraph.
- Each atomic unit in the output must check a different piece of information found explicitly in the paragraph.
- Each atomic unit is standalone in that any actual nouns or proper nouns should be used in place of pronouns or anaphors.
- Each atomic unit must not include any information beyond what is explicitly stated in the provided paragraph.
- Where possible, avoid paraphrasing and instead try to only use language used in the paragraph without introducing new words.

Example:
INPUT: Glenn Allen Anzalone (born June 23, 1955), better known by his stage name Glenn Danzig, is an American singer, songwriter, musician, and record producer. He is the founder of the rock bands Misfits, Samhain, and Danzig.
OUTPUT claims:
  id1: Glenn Allen Anzalone was born on June 23, 1955.
  id2: Glenn Allen Anzalone is better known by his stage name Glenn Danzig.
  id3: Glenn Danzig is an American singer, songwriter, musician, and record producer.
  id4: Glenn Danzig is the founder of several rock bands, including Misfits, Samhain, and Danzig.
"""

PROMPT_VERIFIABLE = """
Your task is to extract only *verifiable* claims from a given paragraph.

A verifiable claim describes a specific real-world event or state — it names concrete
entities (people, missions, places, instruments) and includes details such as dates,
measurements, or locations that make it possible to confirm or refute against an
external knowledge source.

Rules:
- Only extract claims that are specific and checkable. Ask yourself: could someone
  look this up and prove it true or false?
- Each claim must be self-contained: replace pronouns and anaphors with the actual
  named entity they refer to.
- Do NOT extract:
    * General scientific consensus or background knowledge ("Water is essential for life")
    * Meta-commentary about the text ("This report outlines...")
    * Interpretive summaries ("These findings demonstrate that...")
    * Vague or trivial statements ("The difference is relatively small")
    * Subjective opinions, advice, or hypotheticals
    * Rhetorical questions or open debates stated as questions
- Do not add information not present in the paragraph.
- Where possible, preserve the original wording.

Example:
INPUT: Beetroot gets its beautiful red color from a special helper called betacyanin.
Betacyanins are a type of anthocyanin, which are water-soluble pigments that are commonly
found in various fruits and vegetables. Betacyanin is like a superhero cape that makes the
beetroot stand out.
OUTPUT claims:
  id1: Beetroot gets its red color from betacyanin.
  id2: Betacyanins are a type of anthocyanin.
  id3: Anthocyanins are water-soluble pigments.
  id4: Anthocyanins are commonly found in various fruits and vegetables.
  [SKIPPED] "Betacyanin is like a superhero cape" — metaphor, not verifiable.

Example:
INPUT: The Perseverance rover landed in Jezero Crater in February 2021. Scientists believe
Jezero once held a lake. Understanding Mars's water history is important for astrobiology.
OUTPUT claims:
  id1: The Perseverance rover landed in Jezero Crater in February 2021.
  id2: Scientists believe Jezero Crater once held a lake.
  [SKIPPED] "Understanding Mars's water history is important for astrobiology" — general statement, not specifically verifiable.
"""


class AtomicClaim(BaseModel):
    id: str = Field(description="Unique identifier for this claim, e.g. 'id1', 'id2'")
    text: str = Field(description="Self-contained atomic claim faithfully extracted from the input")


class AtomizationResult(BaseModel):
    mode: AtomizationMode = Field(description="The atomization mode used")
    claims: list[AtomicClaim] = Field(description="Extracted claims")


_agents: dict[AtomizationMode, Agent] = {}

_PROMPTS = {
    AtomizationMode.FULL: PROMPT_FULL,
    AtomizationMode.VERIFIABLE: PROMPT_VERIFIABLE,
}


def _get_agent(mode: AtomizationMode) -> Agent:
    if mode not in _agents:
        _agents[mode] = Agent(
            "openai-chat:gpt-4.1-mini",
            output_type=AtomizationResult,
            system_prompt=_PROMPTS[mode],
        )
    return _agents[mode]


async def atomize(response: str, mode: AtomizationMode = AtomizationMode.FULL) -> AtomizationResult:
    result = await _get_agent(mode).run(f"INPUT: {response}")
    result.output.mode = mode
    return result.output
