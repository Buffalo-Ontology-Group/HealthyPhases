"""The pair prompts: they judge two claims, not a chunk.

Two prompts, each for its own candidate pairs (:attr:`PairPrompt.pairs`):

- ``pair_judgement`` (``templates/pair_judgement.txt``): two effects (a
  subject increases, decreases or has no effect on a target): every pair of
  two relations, and of a relation and a pass-1 argument that states an
  effect;
- ``pair_judgement_mixed`` (``templates/pair_judgement_mixed.txt``): a pair
  with a conditional statement or a one-end statement in it (#1265). It also
  shows the kind of each claim and the claim as one sentence.

So a pair is judged by one prompt only, and the pairs that ``pair_judgement``
judged before the other kinds of claims existed are never sent again.

Each text has a placeholder per field of each claim (:data:`PLACEHOLDERS`). Like a chunk prompt, its id is its
name and a hash of its text, and each version is stored in ``prompts`` with
its text, so a judgement names the exact text the model saw. Its output key
(:data:`~phases_v2.prompts.domain.PAIR_JUDGEMENT_OUTPUT_KEY`) is never offered
as a chunk prompt: it has no ``{chunk_text}``, and the extraction stage, Runs,
Prompts, the playground and the coverage report leave it out.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from phases_v2 import identity
from phases_v2.ports import RowStore
from phases_v2.prompts.domain import CHUNK_PLACEHOLDER, PAIR_JUDGEMENT_OUTPUT_KEY

NAME = "pair_judgement"
MIXED_NAME = "pair_judgement_mixed"
#: The fields of each claim every pair prompt shows.
FIELDS = ("subject", "participant", "direction", "target", "quote", "paper")
#: Fields a pair prompt can show too: the kind of the claim (``effect``,
#: ``conditional``, ``statement``) and the claim as one sentence.
EXTRA_FIELDS = ("kind", "statement")
RENDERED_FIELDS = (*FIELDS, *EXTRA_FIELDS)
PLACEHOLDERS = tuple(
    f"{{claim_{side}_{name}}}" for side in ("a", "b") for name in FIELDS
)
#: Which candidate pairs a prompt judges: two effects, or the pairs with a
#: conditional or a statement in them.
EFFECT_PAIRS = "effect"
MIXED_PAIRS = "mixed"
PAIR_CLASSES = (EFFECT_PAIRS, MIXED_PAIRS)
_PLACEHOLDER = re.compile(r"\{claim_([ab])_([a-z]+)\}")
_TEMPLATES = Path(__file__).parent / "templates"
_FILE = _TEMPLATES / "pair_judgement.txt"
_MIXED_FILE = _TEMPLATES / "pair_judgement_mixed.txt"


@dataclass(frozen=True)
class PairPrompt:
    name: str
    template: str
    output_key: str = PAIR_JUDGEMENT_OUTPUT_KEY
    #: The candidate pairs it judges (:data:`PAIR_CLASSES`). Not in the id:
    #: the name and the text are.
    pairs: str = EFFECT_PAIRS

    def __post_init__(self) -> None:
        if self.pairs not in PAIR_CLASSES:
            raise ValueError(f"pairs must be one of {', '.join(PAIR_CLASSES)}")
        missing = [p for p in PLACEHOLDERS if p not in self.template]
        if missing:
            raise ValueError(
                f"pair prompt {self.name!r} lacks {', '.join(missing)}: the "
                "model would not see both claims"
            )
        if CHUNK_PLACEHOLDER in self.template:
            raise ValueError(f"pair prompt {self.name!r} must not ask for a chunk")
        if self.output_key != PAIR_JUDGEMENT_OUTPUT_KEY:
            raise ValueError(
                f"a pair prompt answers with {PAIR_JUDGEMENT_OUTPUT_KEY!r}"
            )

    @property
    def prompt_id(self) -> str:
        return identity.prompt_id(self.name, self.template)

    def rendered_for(
        self, claim_a: Mapping[str, object], claim_b: Mapping[str, object]
    ) -> str:
        """The text sent to the model. ``claim_a`` and ``claim_b`` map each
        of :data:`RENDERED_FIELDS` to its value; an absent or empty value
        shows as "(not stated)".

        One pass over the template: a value that contains a placeholder is
        never filled in again.
        """
        claims = {"a": claim_a, "b": claim_b}

        def value(match: re.Match[str]) -> str:
            side, name = match.groups()
            if name not in RENDERED_FIELDS:
                return match.group(0)
            text = claims[side].get(name)
            text = " ".join(str(text).split()) if text is not None else ""
            return text or "(not stated)"

        return _PLACEHOLDER.sub(value, self.template)


@lru_cache(maxsize=1)
def pair_prompt() -> PairPrompt:
    """The current version of the pair prompt of two effects."""
    return PairPrompt(name=NAME, template=_FILE.read_text())


@lru_cache(maxsize=1)
def mixed_pair_prompt() -> PairPrompt:
    """The current version of the pair prompt of the pairs with a
    conditional or a statement in them."""
    return PairPrompt(
        name=MIXED_NAME, template=_MIXED_FILE.read_text(), pairs=MIXED_PAIRS
    )


def current_pair_prompts() -> tuple[PairPrompt, ...]:
    """The current pair prompts, one per class of pairs: the links of these
    prompts are the links that show."""
    return (pair_prompt(), mixed_pair_prompt())


def register_pair_prompt(
    store: RowStore, prompt: PairPrompt, *, already_registered: Collection[str] = ()
) -> bool:
    """Store ``prompt`` in ``prompts`` unless its id is in
    ``already_registered``. Returns whether it wrote. Shared (no owner)."""
    if prompt.prompt_id in already_registered:
        return False
    store.write_rows(
        "prompts",
        [
            {
                "prompt_id": prompt.prompt_id,
                "name": prompt.name,
                "prompt_sha256": identity.prompt_sha256(prompt.template),
                "template": prompt.template,
                "output_key": prompt.output_key,
                "registered_at": datetime.now(UTC),
                "owner_id": None,
            }
        ],
    )
    return True
