"""The terms that OntoChimp keeps for one project key."""

import re
from dataclasses import dataclass, field

from ontochimp.domain.errors import InvalidKeyError

#: OntoChimp stores project keys as SQL integers.
PROJECT_KEY_MIN = 1
PROJECT_KEY_MAX = 2_147_483_647

_DIGITS = re.compile(r"[0-9]{1,10}")


@dataclass(frozen=True)
class Term:
    """One term, and for each model whether that model found it.

    A model that OntoChimp did not report for this term is not in
    ``found_by``.
    """

    term: str
    found_by: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectTerms:
    """The terms of one project key. ``models`` are the model names in the
    order that they first occur in OntoChimp's answer."""

    project_key: int
    count: int
    models: tuple[str, ...]
    terms: tuple[Term, ...]


def parse_project_key(raw: object) -> int:
    """The project key in ``raw`` (an int, or a text of digits).

    Raises ``InvalidKeyError`` for anything else, or for a key out of the
    range ``PROJECT_KEY_MIN`` to ``PROJECT_KEY_MAX``.
    """
    if isinstance(raw, bool):
        value = None
    elif isinstance(raw, int):
        value = raw
    elif isinstance(raw, str) and _DIGITS.fullmatch(raw):
        value = int(raw)
    else:
        value = None
    if value is None or not PROJECT_KEY_MIN <= value <= PROJECT_KEY_MAX:
        raise InvalidKeyError(
            "The project key must be a whole number from "
            f"{PROJECT_KEY_MIN} to {PROJECT_KEY_MAX}."
        )
    return value
