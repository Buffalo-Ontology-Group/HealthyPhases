"""The split of a conditional statement, "If X, then Y.", into its two halves.

The ``conditional_statement`` prompt asks for exactly that form, so the split
is a regular expression. X (the antecedent) and Y (the consequent) are the
subject and the target of a ``conditional`` claim (``disagreements.domain``).

This file uses only the standard library: the offline script
``scripts/term_clustering/split_conditionals.py``, which runs outside the
project environment, loads it by its path.
"""

from __future__ import annotations

import re

# Greedy first group: split on the LAST ", then" so antecedents containing
# their own commas ("If A, B and C, then D") stay whole. A few items close the
# antecedent with a dash instead of a comma, put the comma inside a closing
# quote ("'innocence,' then"; the quote stays with the antecedent), or follow
# "then" with a comma.
FORM = re.compile(
    r"^\s*If\s+(.*)[,—–]([\'\"’”]?)\s*then,?\s+(.*?)\s*\.?\s*$",
    re.IGNORECASE | re.DOTALL,
)
# Only when there is no comma before any "then" ("If X (45+) then Y"). The
# split is at the FIRST "then": a consequent often goes on with "and then".
FORM_NO_COMMA = re.compile(
    r"^\s*If\s+(.*?)\s+then,?\s+(.*?)\s*\.?\s*$", re.IGNORECASE | re.DOTALL
)


def split_sentence(text: str) -> tuple[str, str] | None:
    """The antecedent and the consequent of "If X, then Y.", or None."""
    if m := FORM.match(text):
        antecedent, consequent = m.group(1).strip() + m.group(2), m.group(3).strip()
    elif m := FORM_NO_COMMA.match(text):
        antecedent, consequent = m.group(1).strip(), m.group(2).strip()
    else:
        return None
    return (antecedent, consequent) if antecedent and consequent else None
