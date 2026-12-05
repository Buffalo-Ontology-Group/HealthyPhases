"""The precision sample sheet: judged pairs for the team to label, and the
precision of the judged links that the labels give.

Pure functions, no store and no call. ``precision_sample.py`` reads the judged
pairs at a pinned snapshot and writes two files with :func:`draw_sample`,
:func:`sheet_rows` and :func:`answers_file`; ``precision_report.py`` reads them
back, with the labels, through :func:`read_labels` and :func:`report`.

- **Strata.** A judged pair is in the stratum of its score band
  (:func:`~phases_v2.disagreements.domain.score_band`) and its judged link
  (``supports``, ``contradicts``, ``undermines``, ``none``). The sample takes
  the same number from each stratum, or all of a stratum that has fewer
  (:func:`allocate`), so that each band and each link type has enough rows to
  estimate.
- **Same sample.** Inside a stratum, the pairs with the lowest
  ``sha256(seed, judgement_id)`` are taken, and the sheet's rows are in the
  order of a second hash. The same judged pairs (the same snapshot) and the
  same seed give the same sheet, in any order of the input rows.
- **Two files.** The sheet has the claims, quotes, papers and score, and empty
  label columns. The model's answers (link, direction, end matches, arguers,
  reason) and the size of each stratum go in a separate file, so that they do
  not guide the person who labels.
- **Precision.** A judged link (not ``none``) is correct when the label link is
  the same link. The sample takes more, in proportion, from the small strata,
  so every figure over more than one stratum (per band, per link type, at a
  threshold) weights each stratum by its size in the population
  (:class:`Estimate`), and says how much of the group has labels. Each
  stratum alone is a simple random sample: it is reported with its plain
  share and a 95 % Wilson interval. :func:`propose_threshold` gives the
  lowest band edge whose judged strata all have labels, with enough labelled
  links and a precision of at least the target.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from phases_v2.disagreements.domain import SCORE_BANDS, score_band

#: The judged links, as ``pair_judgements.link`` stores them.
LINKS = ("supports", "contradicts", "undermines", "none")
#: The judged links that ``claim_links`` stores: the ones whose precision counts.
JUDGED_LINKS = LINKS[:-1]
DEFAULT_SIZE = 150
DEFAULT_TARGET = 0.9
#: A threshold is proposed only when this many labelled links are at or above it.
DEFAULT_MIN_LABELLED = 10
#: The z value of a 95 % interval.
Z95 = 1.959963984540054

YES_NO = ("yes", "no")
#: The label columns of the sheet and the values each accepts (case and spaces
#: aside). An empty cell is "not labelled".
LABELS: dict[str, tuple[str, ...]] = {
    "ends_same": YES_NO,
    "link": LINKS,
    "a_only_reported": YES_NO,
    "b_only_reported": YES_NO,
}
#: The columns of the sheet, in order. ``notes`` is free text.
SHEET_COLUMNS = (
    "row",
    "pair_id",
    "paper_a",
    "claim_a",
    "participant_a",
    "quote_a",
    "paper_b",
    "claim_b",
    "participant_b",
    "quote_b",
    "score",
    *LABELS,
    "notes",
)
#: The model's answer fields that go in the answers file, not in the sheet.
ANSWER_COLUMNS = (
    "link",
    "direction",
    "subject_match",
    "target_match",
    "arguer_a",
    "arguer_b",
    "reason",
)


# --------------------------------------------------------------------------
# The sample
# --------------------------------------------------------------------------


def stratum(row: Mapping[str, Any]) -> tuple[str, str]:
    """``(score band, judged link)`` of a judged pair."""
    return score_band(float(row["match_score"])), str(row["link"])


def _rank(seed: int, *parts: str) -> str:
    return hashlib.sha256("\x00".join((str(seed), *parts)).encode()).hexdigest()


def allocate(population: Mapping[Any, int], size: int) -> dict[Any, int]:
    """How many to take from each stratum: the same number from each, or all of
    a stratum that has fewer, until ``size`` or the whole population is taken.

    What a small stratum cannot give is shared among the others. When
    ``size`` does not divide evenly, the strata first in sorted order take one
    more.
    """
    if size < 0:
        raise ValueError("size must not be negative")
    taken = {key: 0 for key in population}
    left = min(size, sum(population.values()))
    while left:
        open_ = sorted(key for key in population if taken[key] < population[key])
        share, extra = divmod(left, len(open_))
        for index, key in enumerate(open_):
            more = min(share + (index < extra), population[key] - taken[key])
            taken[key] += more
            left -= more
    return taken


@dataclass(frozen=True)
class Stratum:
    band: str
    link: str
    population: int
    sampled: int


@dataclass
class Sample:
    seed: int
    size: int
    strata: list[Stratum]
    #: The judged pairs taken, in the order of the sheet.
    pairs: list[dict[str, Any]]


def band_order() -> list[str]:
    """The score bands, highest first, as :func:`score_band` names them."""
    return [score_band(edge) for edge in SCORE_BANDS] + [score_band(-math.inf)]


def draw_sample(
    rows: Iterable[Mapping[str, Any]], *, seed: int, size: int = DEFAULT_SIZE
) -> Sample:
    """About ``size`` of the judged pairs ``rows``, stratified by score band and
    judged link. Each row needs ``judgement_id``, ``match_score`` and ``link``.
    """
    by_stratum: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        if row["link"] not in LINKS:
            raise ValueError(
                f"judgement {row['judgement_id']} has link {row['link']!r}, "
                f"not one of {', '.join(LINKS)}"
            )
        if row["judgement_id"] in seen:
            raise ValueError(f"judgement {row['judgement_id']} is there twice")
        seen.add(row["judgement_id"])
        by_stratum[stratum(row)].append(row)
    counts = allocate({key: len(group) for key, group in by_stratum.items()}, size)
    taken: list[dict[str, Any]] = []
    for key, group in by_stratum.items():
        ranked = sorted(group, key=lambda r: _rank(seed, r["judgement_id"]))
        taken += [dict(r) for r in ranked[: counts[key]]]
    taken.sort(key=lambda r: _rank(seed, "order", r["judgement_id"]))
    bands = band_order()
    strata = [
        Stratum(band, link, len(by_stratum[(band, link)]), counts[(band, link)])
        for band, link in sorted(
            by_stratum, key=lambda k: (bands.index(k[0]), LINKS.index(k[1]))
        )
    ]
    return Sample(seed=seed, size=size, strata=strata, pairs=taken)


def claim_text(subject: Any, direction: Any, target: Any) -> str:
    """A claim as one line: "spending time alone increases experiencing loneliness"."""
    return " ".join(str(part).strip() for part in (subject, direction, target) if part)


def sheet_rows(sample: Sample) -> list[dict[str, Any]]:
    """The rows of the sheet: the claims, quotes, papers and score, and empty
    label columns. None of the model's answers."""
    rows = []
    for number, pair in enumerate(sample.pairs, start=1):
        row: dict[str, Any] = {"row": number, "pair_id": pair["pair_id"]}
        for side in ("a", "b"):
            row[f"paper_{side}"] = pair[f"{side}_paper"]
            # A conditional reads as its sentence ("If X, then Y."); a
            # statement has only a subject, its conclusion.
            row[f"claim_{side}"] = (
                pair[f"{side}_statement"]
                if pair.get(f"{side}_kind") == "conditional"
                and pair.get(f"{side}_statement")
                else claim_text(
                    pair[f"{side}_subject"],
                    pair[f"{side}_direction"],
                    pair[f"{side}_target"],
                )
            )
            row[f"participant_{side}"] = pair[f"{side}_participant"] or ""
            row[f"quote_{side}"] = pair[f"{side}_quote"] or ""
        row["score"] = f"{float(pair['match_score']):.4f}"
        row.update({column: "" for column in (*LABELS, "notes")})
        rows.append(row)
    return rows


def answers_file(sample: Sample, provenance: Mapping[str, Any]) -> dict[str, Any]:
    """The content of the answers file: the provenance of the sample (snapshot,
    model, prompt, rule, seed), each stratum's size, and the model's answer
    for each row of the sheet."""
    pairs = []
    for number, pair in enumerate(sample.pairs, start=1):
        band, _ = stratum(pair)
        pairs.append(
            {
                "row": number,
                "pair_id": pair["pair_id"],
                "judgement_id": pair["judgement_id"],
                "claim_a_id": pair["claim_a_id"],
                "claim_b_id": pair["claim_b_id"],
                "score": float(pair["match_score"]),
                "band": band,
                **{column: pair[column] for column in ANSWER_COLUMNS},
            }
        )
    return {
        **provenance,
        "seed": sample.seed,
        "size": sample.size,
        "strata": [asdict(s) for s in sample.strata],
        "pairs": pairs,
    }


def write_sheet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the sheet; refuse a file that is there (it may hold labels)."""
    # utf-8-sig: spreadsheet programs then read the quotes' accents right.
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# The labels
# --------------------------------------------------------------------------


class SheetError(ValueError):
    """The sheet cannot be read: no header, or a column is missing."""


@dataclass(frozen=True)
class BadLabel:
    #: The line of the CSV file (the header is line 1), and the value of the
    #: sheet's ``row`` column, which stays right when the sheet is sorted.
    line: int
    row: str
    pair_id: str
    column: str
    value: str
    problem: str


@dataclass
class Labels:
    #: Valid labels by pair id; a column that is empty or bad is left out.
    by_pair: dict[str, dict[str, str]] = field(default_factory=dict)
    bad: list[BadLabel] = field(default_factory=list)


def read_labels(path: Path, pair_ids: Iterable[str]) -> Labels:
    """The labels of the sheet at ``path``. ``pair_ids``: the pairs of the
    answers file. A value outside a column's values, a pair that is not in the
    answers file, and a pair that is there twice are reported in ``bad``; only
    the cells that are valid count. A row whose cells are all empty (a
    spreadsheet program can save some) is ignored."""
    known = set(pair_ids)
    labels = Labels()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [
            c for c in ("pair_id", *LABELS) if c not in (reader.fieldnames or [])
        ]
        if missing:
            raise SheetError(f"{path}: no column {', '.join(missing)}")
        for line, raw in enumerate(reader, start=2):
            # Cells past the header are under the key None, as a list.
            cells = [v for k, v in raw.items() if k is not None]
            cells += raw.get(None) or []
            if not any((v or "").strip() for v in cells):
                continue
            pair_id = (raw.get("pair_id") or "").strip()
            row_number = (raw.get("row") or "").strip()

            def bad(column: str, value: str, problem: str) -> None:
                labels.bad.append(
                    BadLabel(line, row_number, pair_id, column, value, problem)
                )

            if pair_id not in known:
                bad("pair_id", pair_id, "not in the answers file")
                continue
            if pair_id in labels.by_pair:
                bad("pair_id", pair_id, "a second row of this pair")
                continue
            row: dict[str, str] = {}
            for column, allowed in LABELS.items():
                value = (raw.get(column) or "").strip()
                if not value:
                    continue
                if value.lower() not in allowed:
                    bad(column, value, f"not one of {', '.join(allowed)}")
                    continue
                row[column] = value.lower()
            labels.by_pair[pair_id] = row
    return labels


# --------------------------------------------------------------------------
# The figures
# --------------------------------------------------------------------------

Key = tuple[str, str]


def wilson(correct: int, total: int, z: float = Z95) -> tuple[float, float] | None:
    """The Wilson score interval of ``correct / total``; None when ``total`` is 0."""
    if total == 0:
        return None
    p = correct / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


@dataclass
class Share:
    """``hits`` of ``labelled`` in one stratum, with its 95 % Wilson interval.

    Inside a stratum the sample is a simple random sample, so the plain share
    and its interval estimate the stratum."""

    labelled: int = 0
    hits: int = 0

    @property
    def value(self) -> float | None:
        return self.hits / self.labelled if self.labelled else None

    @property
    def interval(self) -> tuple[float, float] | None:
        return wilson(self.hits, self.labelled)

    def add(self, hit: bool) -> None:
        self.labelled += 1
        self.hits += int(hit)

    def as_dict(self) -> dict[str, Any]:
        return {
            "labelled": self.labelled,
            "hits": self.hits,
            "value": self.value,
            "interval": self.interval,
        }


@dataclass
class Estimate:
    """A share over a group of strata, each stratum weighted by its size.

    The sample takes the same number from each stratum, so a plain share of
    the sample would count a rare stratum as much as a large one. Here
    ``value`` is the sum of ``population * share`` over the strata of the
    group that have labels, divided by their population. ``population`` is
    the size of all the strata of the group, ``estimated`` the size of those
    with labels: when they differ, part of the group is not measured."""

    population: int
    estimated: int
    labelled: int
    value: float | None

    @property
    def complete(self) -> bool:
        return self.population > 0 and self.estimated == self.population


def estimate(
    keys: Iterable[Key], population: Mapping[Key, int], shares: Mapping[Key, Share]
) -> Estimate:
    keys = [k for k in keys if k in population]
    measured = [k for k in keys if k in shares and shares[k].labelled]
    weight = sum(population[k] for k in measured)
    return Estimate(
        population=sum(population[k] for k in keys),
        estimated=weight,
        labelled=sum(shares[k].labelled for k in measured),
        value=(
            sum(population[k] * (shares[k].value or 0.0) for k in measured) / weight
            if weight
            else None
        ),
    )


@dataclass
class StratumFigures:
    band: str
    link: str
    population: int
    #: For a judged link: the label is that link. For ``none``: the label is
    #: ``none`` too.
    agreed: Share


PROPOSED = "proposed"


@dataclass
class ThresholdRow:
    """The judged links at or above ``threshold``: ``links`` of them in the
    population, ``links_estimated`` in strata with labels, ``labelled`` rows,
    and the precision weighted by stratum size."""

    threshold: float
    links: int
    links_estimated: int
    labelled: int
    precision: float | None
    #: ``proposed``, ``reaches the target``, or why it cannot be proposed.
    status: str = ""


def threshold_rows(
    population: Mapping[Key, int], shares: Mapping[Key, Share]
) -> list[ThresholdRow]:
    """For each band edge that has judged links, the precision of the links
    at or above it. ``population``: the size of each stratum. ``shares``: the
    labelled links of each stratum."""
    judged = [k for k in population if k[1] in JUDGED_LINKS]
    edges = sorted({_band_edge(band) for band, _ in judged} - {-math.inf})
    rows = []
    for edge in edges:
        found = estimate(
            [k for k in judged if _band_edge(k[0]) >= edge], population, shares
        )
        rows.append(
            ThresholdRow(
                threshold=edge,
                links=found.population,
                links_estimated=found.estimated,
                labelled=found.labelled,
                precision=found.value,
            )
        )
    return rows


def threshold_status(row: ThresholdRow, target: float, min_labelled: int) -> str:
    """Why ``row`` cannot be proposed, or ``reaches the target``."""
    if row.labelled == 0:
        return "no labels"
    if row.links_estimated < row.links:
        return f"{row.links - row.links_estimated} links in strata with no label"
    if row.labelled < min_labelled:
        return f"only {row.labelled} labelled links, fewer than {min_labelled}"
    if row.precision is None or row.precision < target:
        return "precision below the target"
    return "reaches the target"


def propose_threshold(
    rows: Iterable[ThresholdRow], target: float, min_labelled: int
) -> float | None:
    """The lowest threshold whose judged strata all have labels, with at least
    ``min_labelled`` labelled links and a precision of at least ``target``.
    It sets each row's ``status``. None when no threshold qualifies."""
    proposed = None
    for row in sorted(rows, key=lambda r: r.threshold):
        row.status = threshold_status(row, target, min_labelled)
        if row.status == "reaches the target" and proposed is None:
            row.status = PROPOSED
            proposed = row.threshold
    return proposed


@dataclass
class Report:
    labelled_pairs: int
    unlabelled_pairs: int
    bad: list[BadLabel]
    #: Every figure below except ``strata`` and ``confusion`` weights each
    #: stratum by its size (:class:`Estimate`).
    #: Precision of the judged links (supports, contradicts, undermines).
    links_by_band: dict[str, Estimate]
    links_by_type: dict[str, Estimate]
    #: The share of the model's ``none`` that the labels make ``none`` too.
    none_agreed: Estimate
    #: The share of pairs whose ends the labels make the same, by band.
    ends_same_by_band: dict[str, Estimate]
    #: The share of claims where the model's arguer (cited = only reported)
    #: is the label's.
    arguer_agreed: Estimate
    #: Each stratum: its size and the plain share of its labelled rows.
    strata: list[StratumFigures]
    #: What the labels make of each judged link (counts of the sample).
    confusion: dict[str, dict[str, int]]
    thresholds: list[ThresholdRow]
    target: float
    min_labelled: int
    proposed: float | None


def _band_edge(band: str) -> float:
    for edge in SCORE_BANDS:
        if score_band(edge) == band:
            return edge
    return -math.inf


REQUIRED_PAIR_KEYS = ("pair_id", "band", "link", "arguer_a", "arguer_b")
REQUIRED_STRATUM_KEYS = ("band", "link", "population")


def check_answers(answers: Any) -> None:
    """Raise ValueError when the answers file lacks what :func:`report` reads."""
    if not isinstance(answers, Mapping):
        raise ValueError("the answers file is not a JSON object")
    for key in ("pairs", "strata"):
        if not isinstance(answers.get(key), list):
            raise ValueError(f"the answers file has no list {key!r}")
    for name, items, keys in (
        ("pair", answers["pairs"], REQUIRED_PAIR_KEYS),
        ("stratum", answers["strata"], REQUIRED_STRATUM_KEYS),
    ):
        for index, item in enumerate(items):
            missing = [
                k for k in keys if not isinstance(item, Mapping) or k not in item
            ]
            if missing:
                raise ValueError(
                    f"{name} {index} of the answers file has no {', '.join(missing)}"
                )
    for index, item in enumerate(answers["pairs"]):
        if not all(isinstance(item[k], str) for k in ("pair_id", "band", "link")):
            raise ValueError(f"pair {index} of the answers file: a key is not text")
    for index, item in enumerate(answers["strata"]):
        population = item["population"]
        if (
            not isinstance(population, int)
            or isinstance(population, bool)
            or population < 0
            or not all(isinstance(item[k], str) for k in ("band", "link"))
        ):
            raise ValueError(f"stratum {index} of the answers file is not valid")
    strata = {(s["band"], s["link"]) for s in answers["strata"]}
    for pair in answers["pairs"]:
        if (pair["band"], pair["link"]) not in strata:
            raise ValueError(
                f"pair {pair['pair_id']} is in no stratum of the answers file"
            )


def report(
    answers: Mapping[str, Any],
    labels: Labels,
    *,
    target: float = DEFAULT_TARGET,
    min_labelled: int = DEFAULT_MIN_LABELLED,
) -> Report:
    """The precision figures of the labelled sheet, against the answers file."""
    if not 0.0 < target <= 1.0:
        raise ValueError("target must be above 0 and at most 1")
    if min_labelled < 1:
        raise ValueError("min_labelled must be at least 1")
    check_answers(answers)
    population = {
        (s["band"], s["link"]): int(s["population"]) for s in answers["strata"]
    }
    agreed: dict[Key, Share] = defaultdict(Share)
    ends: dict[Key, Share] = defaultdict(Share)
    arguer: dict[Key, Share] = defaultdict(Share)
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    labelled = 0
    for pair in answers["pairs"]:
        label = labels.by_pair.get(pair["pair_id"], {})
        if label:
            labelled += 1
        key = (pair["band"], pair["link"])
        if "link" in label:
            confusion[pair["link"]][label["link"]] += 1
            agreed[key].add(label["link"] == pair["link"])
        if "ends_same" in label:
            ends[key].add(label["ends_same"] == "yes")
        for side in ("a", "b"):
            column = f"{side}_only_reported"
            if column in label and pair[f"arguer_{side}"] in ("this_paper", "cited"):
                arguer[key].add(
                    (label[column] == "yes") == (pair[f"arguer_{side}"] == "cited")
                )
    bands = [b for b in band_order() if any(k[0] == b for k in population)]
    judged = [k for k in population if k[1] in JUDGED_LINKS]
    rows = threshold_rows(population, agreed)
    proposed = propose_threshold(rows, target, min_labelled)
    order = sorted(
        population, key=lambda k: (band_order().index(k[0]), LINKS.index(k[1]))
    )
    return Report(
        labelled_pairs=labelled,
        unlabelled_pairs=len(answers["pairs"]) - labelled,
        bad=labels.bad,
        links_by_band={
            b: estimate([k for k in judged if k[0] == b], population, agreed)
            for b in bands
            if any(k[0] == b for k in judged)
        },
        links_by_type={
            link: estimate([k for k in judged if k[1] == link], population, agreed)
            for link in JUDGED_LINKS
            if any(k[1] == link for k in judged)
        },
        none_agreed=estimate(
            [k for k in population if k[1] == "none"], population, agreed
        ),
        ends_same_by_band={
            b: estimate([k for k in population if k[0] == b], population, ends)
            for b in bands
        },
        arguer_agreed=estimate(population, population, arguer),
        strata=[
            StratumFigures(k[0], k[1], population[k], agreed.get(k, Share()))
            for k in order
        ],
        confusion={k: dict(confusion[k]) for k in LINKS if k in confusion},
        thresholds=rows,
        target=target,
        min_labelled=min_labelled,
        proposed=proposed,
    )
