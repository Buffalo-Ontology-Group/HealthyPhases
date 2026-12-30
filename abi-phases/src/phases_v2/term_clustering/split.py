"""The split of an "If X, then Y." statement into its two halves.

This module imports neither scikit-learn nor scipy: the app reads the halves
of a cluster's statements with it, and must not load them when it starts. It is the one copy of the split; ``domain.py`` uses it too.
"""

from __future__ import annotations

import re

# Greedy first group: split on the LAST ", then", so an antecedent with commas
# of its own ("If A, B and C, then D") stays whole. A few statements close the
# antecedent with a dash, put the comma inside a closing quote (the quote stays
# with the antecedent), or put a comma after "then".
FORM = re.compile(
    r"^\s*If\s+(.*)[,—–]([\'\"’”]?)\s*then,?\s+(.*?)\s*\.?\s*$",
    re.IGNORECASE | re.DOTALL,
)
# Only when no comma comes before any "then" ("If X (45+) then Y"); the
# split refuses it otherwise. The split is at the FIRST "then": a consequent
# often goes on with "and then".
FORM_NO_COMMA = re.compile(
    r"^\s*If\s+(.*?)\s+then,?\s+(.*?)\s*\.?\s*$", re.IGNORECASE | re.DOTALL
)


def split_sentence(text: str) -> tuple[str, str] | None:
    """The antecedent and the consequent of "If X, then Y.", or None."""
    if m := FORM.match(text):
        antecedent, consequent = m.group(1).strip() + m.group(2), m.group(3).strip()
    elif (m := FORM_NO_COMMA.match(text)) and "," not in m.group(1):
        antecedent, consequent = m.group(1).strip(), m.group(2).strip()
    else:
        return None
    return (antecedent, consequent) if antecedent and consequent else None


def normalize_part(text: str) -> str:
    """The key that makes two spellings of a half one half: case, spacing and
    the final period are folded. The display text is kept as it is."""
    return re.sub(r"\s+", " ", text).strip().rstrip(".").casefold()
