"""The pair prompt: it judges two claims, not a chunk.

Its text lives in ``templates/pair_judgement.txt``, with a placeholder per
field of each claim (:data:`PLACEHOLDERS`). Like a chunk prompt, its id is its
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
#: The fields of each claim the prompt shows.
FIELDS = ("subject", "participant", "direction", "target", "quote", "paper")
PLACEHOLDERS = tuple(
    f"{{claim_{side}_{name}}}" for side in ("a", "b") for name in FIELDS
)
_PLACEHOLDER = re.compile(r"\{claim_([ab])_([a-z]+)\}")
_FILE = Path(__file__).parent / "templates" / "pair_judgement.txt"


@dataclass(frozen=True)
class PairPrompt:
    name: str
    template: str
    output_key: str = PAIR_JUDGEMENT_OUTPUT_KEY

    def __post_init__(self) -> None:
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
        of :data:`FIELDS` to its value; an absent or empty value shows as
        "(not stated)".

        One pass over the template: a value that contains a placeholder is
        never filled in again.
        """
        claims = {"a": claim_a, "b": claim_b}

        def value(match: re.Match[str]) -> str:
            side, name = match.groups()
            if name not in FIELDS:
                return match.group(0)
            text = claims[side].get(name)
            text = " ".join(str(text).split()) if text is not None else ""
            return text or "(not stated)"

        return _PLACEHOLDER.sub(value, self.template)


@lru_cache(maxsize=1)
def pair_prompt() -> PairPrompt:
    """The current version of the pair prompt."""
    return PairPrompt(name=NAME, template=_FILE.read_text())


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
