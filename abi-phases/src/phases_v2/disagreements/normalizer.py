"""The claim-end normalizer: one subject or target text to the end it names.

Papers name one process in many ways: "experiencing loneliness", "onset of
loneliness", "loneliness". A claim about "lower positive affect" is a claim
about positive affect in the other direction. The normalizer removes these
words at the start of a text, so that the same end gets the same text and the
embedding compares what the claims are about.

It is a pure function with a name and a version. Its id is derived from the
name, the version and the word lists (as ``identity.chunker_id`` does), so a
changed list is a new normalizer and the claims made under the old one can be
told apart.

The rules, in order, applied again until nothing changes:

- lower case, trim, one space between words, no final period;
- remove a leading article ("a", "an", "the");
- remove a process wrapper ("experiencing", "onset of", ...);
- remove a negative word ("lower", "lack of", ...) and reverse the direction;
- remove a positive word ("higher", "increased", "more", ...) with no change.

A word is removed only when text stays after it: "experiencing" alone stays
"experiencing". A ``no-effect`` claim stays ``no-effect``: reversing no effect
gives no effect.

A conditional statement, "If X, then Y.", has the direction ``if-then``. Its
halves go through the same rules, so that "If people spend time alone, then
..." and "spending time alone increases ..." can meet. When the words of one
half reverse it ("If lower X, then Y"), the direction becomes
``if-then-reversed``: Y goes with less of X. Two reversed halves cancel.

A statement (a pass-1 conclusion with no effect) has one end: its text, only
cleaned (:func:`normalize_statement`). The word rules are for the start of a
process name, not of a sentence: "No gender differences were found" must keep
its "no".

These rules give the same ends as before for every relation: the id does not
change, so the claims, ends and pairs made before stay valid.

These are the words of English papers about processes. They are not a glossary
of one field: they name quantity and occurrence, not what is measured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from phases_v2.identity import normalizer_id

NAME = "claim_end"
VERSION = "1"

INCREASES = "increases"
DECREASES = "decreases"
NO_EFFECT = "no-effect"
#: "If X, then Y.": X goes with Y.
IF_THEN = "if-then"
#: A conditional whose halves' words reverse it: Y goes with less of X.
IF_THEN_REVERSED = "if-then-reversed"
EFFECT_DIRECTIONS = (INCREASES, DECREASES, NO_EFFECT)
DIRECTIONS = (*EFFECT_DIRECTIONS, IF_THEN)

ARTICLES: tuple[str, ...] = ("a", "an", "the")

#: Words that say a process happens, not what the process is.
WRAPPERS: tuple[str, ...] = (
    "experiencing",
    "experience of",
    "experiences of",
    "onset of",
    "occurrence of",
    "development of",
    "developing",
    "emergence of",
    "feeling",
    "feeling of",
    "feelings of",
    "sense of",
    "presence of",
    "level of",
    "levels of",
    "symptoms of",
    "risk of",
    "likelihood of",
    "engaging in",
    "engagement in",
    "reporting",
    "having",
)

#: Words that say "less of": removed, and the direction is reversed.
NEGATIVE: tuple[str, ...] = (
    "lower",
    "low",
    "lowered",
    "reduced",
    "reducing",
    "reduction in",
    "reduction of",
    "reductions in",
    "decreased",
    "decreasing",
    "decrease in",
    "decrease of",
    "decreases in",
    "decline in",
    "declining",
    "diminished",
    "less",
    "fewer",
    "lack of",
    "lacking",
    "absence of",
    "loss of",
    "poor",
    "poorer",
    "insufficient",
    "inadequate",
    "limited",
    "not",
    "no",
)

#: Words that say "more of": removed with no change of direction.
POSITIVE: tuple[str, ...] = (
    "higher",
    "high",
    "increased",
    "increasing",
    "increase in",
    "increase of",
    "increases in",
    "greater",
    "more",
    "elevated",
    "enhanced",
    "enhancing",
    "heightened",
)

NORMALIZER_ID = normalizer_id(
    NAME,
    VERSION,
    {
        "articles": list(ARTICLES),
        "wrappers": list(WRAPPERS),
        "negative": list(NEGATIVE),
        "positive": list(POSITIVE),
    },
)

_SPACES = re.compile(r"\s+")


def _prefix(words: tuple[str, ...]) -> re.Pattern[str]:
    # Longest first, so "lack of" is tried before "lack" would be, and a word
    # must be followed by a space: "low-income" does not start with "low".
    alternatives = sorted(words, key=len, reverse=True)
    return re.compile(r"^(?:" + "|".join(map(re.escape, alternatives)) + r") (?=\S)")


_ARTICLE = _prefix(ARTICLES)
_WRAPPER = _prefix(WRAPPERS)
_NEGATIVE = _prefix(NEGATIVE)
_POSITIVE = _prefix(POSITIVE)


@dataclass(frozen=True)
class End:
    """A normalized end, and whether its words reversed the direction."""

    text: str
    reversed: bool


@dataclass(frozen=True)
class NormalizedClaim:
    subject: str
    target: str
    direction: str


def clean(text: str) -> str:
    """Lower case, trimmed, one space between words, no final period."""
    cleaned = _SPACES.sub(" ", (text or "").lower()).strip()
    return cleaned.rstrip(".").rstrip()


def normalize_end(text: str) -> End:
    """The end one subject or target text names."""
    current = clean(text)
    reversed_ = False
    while True:
        for pattern, reverses in (
            (_ARTICLE, False),
            (_WRAPPER, False),
            (_NEGATIVE, True),
            (_POSITIVE, False),
        ):
            match = pattern.match(current)
            if match:
                current = current[match.end() :]
                reversed_ ^= reverses
                break
        else:
            return End(current, reversed_)


_REVERSED = {
    INCREASES: DECREASES,
    DECREASES: INCREASES,
    IF_THEN: IF_THEN_REVERSED,
    IF_THEN_REVERSED: IF_THEN,
}


def reverse(direction: str) -> str:
    return _REVERSED.get(direction, direction)


def normalize_statement(text: str) -> str:
    """The one end of a statement: its text, cleaned. Raises ``ValueError``
    when it is empty."""
    cleaned = clean(text)
    if not cleaned:
        raise ValueError("The statement is empty once cleaned")
    return cleaned


def normalize_claim(subject: str, target: str, direction: str) -> NormalizedClaim:
    """Both ends of a claim, and its direction once their words are removed.

    "Lower X increases Y" says "X decreases Y"; two negative words cancel.
    Raises ``ValueError`` for an unknown direction or an empty end.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction {direction!r}; expected {DIRECTIONS}")
    subject_end = normalize_end(subject)
    target_end = normalize_end(target)
    for name, end in (("subject", subject_end), ("target", target_end)):
        if not end.text:
            # An empty end would pair every such claim with every other one,
            # at score 1, and send "" to the embedder.
            raise ValueError(f"The {name} is empty once normalized")
    normalized = (
        reverse(direction) if subject_end.reversed != target_end.reversed else direction
    )
    return NormalizedClaim(subject_end.text, target_end.text, normalized)
