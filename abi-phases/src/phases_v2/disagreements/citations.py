"""Read a citation as a paper writes it, and find the cited work.

The ``arguments`` prompt copies the citation of a ``cited`` claim as the text
writes it: "Smith et al., 2010", "(Smith & Lee, 2010; Wong, 2012)",
"Simard, J., & Volicer, L. (2020)", "[27][,][28]", "Qu et al [19]". Only an
author-year citation names a work that can be found without the reference list:
its first author's surname and its year. A numbered citation stays text (#1257,
decision 7: the reference lists are out of scope).

:func:`parse_citation` gives the kind of a citation and its references;
:func:`matching_works` the works among the citing paper's references whose
first author has that surname and whose year is that year. The caller resolves
a citation only when it names exactly one reference and exactly one work
matches.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: How a citation is written.
AUTHOR_YEAR = "author_year"
NUMBERED = "numbered"
#: An author with no year ("Qu et al." alone): nothing to match a work with.
AUTHOR_ONLY = "author_only"
EMPTY = "empty"

_YEAR = re.compile(r"(?<![\d/.-])((?:1[5-9]|20)\d{2})[a-z]?(?![\d/])")
#: "p. 232", "pp. 1-2": lower case only, so "Brakes P. 2019" keeps its year.
_PAGES = re.compile(r"\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?")
#: Initials after a surname ("Martin RA", "Yang X. F.", "Österlind J.").
_INITIALS = re.compile(r"^(?:[A-Z]{1,3}\.?|(?:[A-Z]\.){1,3})$")
#: What may come before the first author: the end of an earlier citation.
_LEADING = re.compile(r"^[\s()\[\]{},;:\"“”.]+")
_ET_AL = re.compile(r"\bet\.?\s*al\b\.?", re.I)
#: Where the first author's name ends.
_NAME_END = re.compile(r",|;|\s(?:and|&)\s|\s&|&\s|\(|\[", re.I)
#: Lower-case words that belong to a surname.
_PARTICLES = frozenset(
    "van von der den de del della di da dos das du la le ten ter op het y".split()
)
_DIGITS = re.compile(r"\d")
#: Words that lead a citation in, before the first author.
_LEAD_IN = re.compile(
    r"^\W*(?:e\.\s?g\.|i\.\s?e\.|see(?:\s+also)?|cf\.?|reviewed\s+in|as\s+cited\s+in"
    r"|for\s+(?:a\s+)?reviews?,?\s+see)[,:]?\s*",
    re.I,
)
_LETTER = re.compile(r"[^\W\d_]")


@dataclass(frozen=True)
class Reference:
    """One author-year reference: the first author's surname, as written,
    and the year."""

    surname: str
    year: int


@dataclass(frozen=True)
class Citation:
    kind: str
    references: tuple[Reference, ...] = ()


def fold(text: str) -> str:
    """Lower case, no accents, no apostrophes; hyphens and dots are spaces.
    "O’Luanaigh" and "O'luanaigh" fold to the same text."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[’'`´]", "", text.lower())
    text = re.sub(r"[-‐–.]", " ", text)
    return " ".join(text.split())


def _surname(author: str) -> str | None:
    """The first author's surname in the text before a year: the last run
    of capitalized words (and particles) before the first separator."""
    author = _LEAD_IN.sub("", _LEADING.sub("", author))
    author = _ET_AL.sub(" ", author)
    author = _NAME_END.split(author, maxsplit=1)[0]
    words = [w.strip('()[]{}:"“”') for w in author.split()]
    words = [w for w in words if w]
    run: list[str] = []
    for word in reversed(words):
        if word[:1].isupper() and _LETTER.search(word):
            run.insert(0, word)
        elif run and word.lower() in _PARTICLES:
            run.insert(0, word)
        elif run:
            break
    while len(run) > 1 and _INITIALS.match(run[-1]):
        run.pop()
    # A run of initials alone is not a surname.
    if not run or all(len(w.rstrip(".")) <= 1 for w in run):
        return None
    return " ".join(run)


def parse_citation(text: str | None) -> Citation:
    """The kind of a citation and its author-year references, in order."""
    text = _PAGES.sub(" ", text or "").strip()
    if not text:
        return Citation(EMPTY)
    references: list[Reference] = []
    named = False
    # "Pauly, T.; Lay, J.C.; Hoppmann, C.A. (2017)": a part with a name and
    # no year starts the author list of the next part that has a year.
    first: str | None = None
    for part in text.split(";"):
        author: str | None = None
        cursor = 0
        for match in _YEAR.finditer(part):
            before = part[cursor : match.start()]
            surname = _surname(before) if _LETTER.search(before) else None
            if first is not None:
                surname, first = first, None
            # "Smith, 2010, 2012": a year with no name before it is the
            # previous author's.
            author = surname or author
            if author:
                references.append(Reference(author, int(match.group(1))))
            cursor = match.end()
        if author is None and _LETTER.search(part) and (name := _surname(part)):
            named = True
            # "Smith et al.; Jones, 2010": an "et al." part is a whole
            # citation with no year, not the start of an author list.
            first = None if _ET_AL.search(part) else first or name
    if references:
        return Citation(AUTHOR_YEAR, tuple(dict.fromkeys(references)))
    # "Archbell et al. (38)": a name with a reference number is numbered. A
    # year with no name before it names nothing.
    if _DIGITS.search(text) and not _YEAR.search(text):
        return Citation(NUMBERED)
    if named:
        return Citation(AUTHOR_ONLY)
    return Citation(EMPTY)


_IN_TEXT_NAME = (
    r"[A-Z][^\s(),;]+(?:\s+(?:and|&)\s+[A-Z][^\s(),;]+)?(?:\s+et\.?\s*al\.?)?"
)
_IN_TEXT_YEAR = r"(?:1[5-9]|20)\d{2}(?!\d)"
#: Citations written inside a quote: a bracketed number list; a name before
#: a parenthesis that starts with a year ("Smith et al. (2010)"); or a
#: parenthesis where a name (a capitalized word, an initial or "et al.")
#: comes just before a year ("(Smith & Lee, 2010)"). "(N=1850)" and
#: "(Wave 2, 2016)" are not citations.
_IN_TEXT = re.compile(
    rf"{_IN_TEXT_NAME}\s*\(\s*{_IN_TEXT_YEAR}[^()]*\)"
    rf"|(?:{_IN_TEXT_NAME}\s*)?\("
    rf"(?=[^()]*?(?:[A-Z][^\W\d_]*['’-]?[^\W\d_]+|[A-Z]\.|et\.?\s*al\.?)"
    rf"\.?,?\s*{_IN_TEXT_YEAR})[^()]*\)"
    r"|\[\d+(?:\s*[-–,]\s*\d+)*\](?:\s*\[?[,–-]?\]?\s*\[\d+(?:\s*[-–,]\s*\d+)*\])*",
)


def citations_in(text: str | None) -> str | None:
    """The citations a quote writes, joined with "; ", or ``None``.
    "induce loneliness[27][,][28]" gives "[27][,][28]"."""
    found = [m.group(0).strip() for m in _IN_TEXT.finditer(text or "")]
    return "; ".join(found) if found else None


def first_author_matches(surname: str, name: str) -> bool:
    """Whether an author's display name has this surname: "Ann van Deurzen"
    and "van Deurzen, Ann" have "van Deurzen"; "Ann Smith" has "Smith"."""
    wanted = fold(surname)
    if not wanted:
        return False
    if "," in name:
        return fold(name.split(",", 1)[0]) == wanted
    folded = fold(name)
    return folded == wanted or folded.endswith(" " + wanted)


def matching_works(reference: Reference, works: list[dict]) -> list[dict]:
    """The works whose first author has the reference's surname and whose
    year is the reference's year. ``works``: ``publication_year`` and
    ``authorships`` (in OpenAlex order, the first author first)."""
    found = []
    for work in works:
        authors = work.get("authorships") or []
        if (
            authors
            and work.get("publication_year") == reference.year
            and first_author_matches(reference.surname, authors[0].get("name") or "")
        ):
            found.append(work)
    return found
