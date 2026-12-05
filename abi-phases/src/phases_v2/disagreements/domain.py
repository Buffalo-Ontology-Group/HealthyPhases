"""Claims, their ends, and candidate pairs of claims from different papers.

The input of the pair judgements, in three steps, each incremental:

1. **Claims.** Each row of a source of one model becomes a claim (see
   :data:`~phases_v2.disagreements.interfaces.SOURCES`):

   - a ``probabilistic_relations`` row: an effect, its subject and target
     normalized (``normalizer``) into ends;
   - a pass-1 argument (``arguments``, the current ``arguments`` version): an
     effect when it gives a subject, a direction and a target; otherwise a
     statement, with its conclusion as its one end;
   - a conditional statement (``extracted_items`` of the current
     ``conditional_statement`` version): "If X, then Y." split
     (``conditionals``), X as subject, Y as target, direction ``if-then``.

   A ledger target per source and normalizer records the rows done, as
   ``projection.probabilistic`` does; claims are written before their keys.
2. **Ends.** Each distinct normalized text is one end, embedded once. Only the
   ends that the ledger does not hold are embedded, after an estimate of the
   tokens and the cost; above the cap, the run stops before any call.
3. **Candidates.** For each end, its ``k`` nearest ends above a threshold
   among the ends of each source of the rule: subjects among subjects,
   targets among targets, statements among statements. Each source has its
   own ``k`` neighbours, so many conditional halves do not push the ends of
   the relations out of a relation's neighbours, and a rule of the relations
   alone finds the pairs it found before the other sources. Two claims of one
   model, from different papers, are a candidate when their subjects are the
   same end or near, and their targets too; two statements when their ends
   are. The score is the lower similarity. Claims are found through their
   ends, so all pairs of claims are never compared.

Pairs are never removed: a pair found once stays a candidate, even if a later
run, with more ends, finds nearer ones. A changed rule (sources, k,
thresholds, normalizer, embedding model) gives new pair ids.

The domain imports no adapter: it gets its store, embedder and index as
arguments.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from phases_v2.disagreements.conditionals import split_sentence
from phases_v2.disagreements.interfaces import (
    ENDS_MODEL,
    KIND_CONDITIONAL,
    KIND_EFFECT,
    KIND_STATEMENT,
    SOURCE_ARGUMENT,
    SOURCE_CONDITIONAL,
    SOURCE_KEYS,
    SOURCE_PROMPTS,
    SOURCE_RELATION,
    SOURCES,
    ClaimStore,
    CostCapExceeded,
    EmbeddingModelMismatch,
    EndIndex,
    TokenCounter,
)
from phases_v2.disagreements.normalizer import (
    EFFECT_DIRECTIONS,
    IF_THEN,
    NORMALIZER_ID,
    normalize_claim,
    normalize_statement,
)
from phases_v2.identity import candidate_rule_id, claim_id, end_id, pair_id
from phases_v2.models.catalog import resolve
from phases_v2.projection.interfaces import Embedder

RULE_NAME = "claim_pairs"
RULE_VERSION = "1"
DEFAULT_K = 10
#: Provisional: it finds the known case. The task "Set the disagreement
#: threshold from the team's labels" sets it from the precision sample sheet
#: (README, "Precision sample sheet").
DEFAULT_THRESHOLD = 0.75
#: The Disagreements search shows only the links whose match score is at this
#: value or above. ``claim_links`` is upsert only: when a rule with a higher
#: threshold runs, the links of the pairs below it stay in the table, and this
#: filter hides them. Change the shown links here, in one place.
LINK_MIN_MATCH_SCORE = DEFAULT_THRESHOLD
#: USD; a run whose estimate is above it stops before any call.
DEFAULT_MAX_USD = 1.0
CLAIMS_BATCH = 2000
EMBED_BATCH = 128
#: Lower edges of the score bands in the report, highest first.
SCORE_BANDS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


@dataclass(frozen=True)
class CandidateRule:
    """What makes two claims a candidate. Every field is in the rule id.

    The embedding model and the normalizer are fixed: the claims are made
    with this module's normalizer, and the ends collection holds vectors of
    one model (:data:`ENDS_MODEL`). They are fields so that the rule id names
    them. The scope is not part of the rule: it only filters the pairs.

    ``sources``: the claims the rule pairs, in the order of
    :data:`~phases_v2.disagreements.interfaces.SOURCES`. A rule of the
    relations alone has the id it had before the other sources existed
    (``sources`` and ``statement_threshold`` are left out of its id), and
    finds the same pairs.
    """

    embedding_model: str = field(default=ENDS_MODEL, init=False)
    k: int = DEFAULT_K
    subject_threshold: float = DEFAULT_THRESHOLD
    target_threshold: float = DEFAULT_THRESHOLD
    normalizer_id: str = field(default=NORMALIZER_ID, init=False)
    sources: tuple[str, ...] = SOURCES
    #: Between the ends of two statements (sentences, not process names).
    statement_threshold: float = DEFAULT_THRESHOLD

    def __post_init__(self) -> None:
        if not 1 <= self.k <= 100:
            raise ValueError("k must be between 1 and 100")
        for name in ("subject_threshold", "target_threshold", "statement_threshold"):
            value = getattr(self, name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be above 0 and at most 1")
        unknown = sorted(set(self.sources) - set(SOURCES))
        if unknown or not self.sources:
            raise ValueError(
                f"sources must be some of {', '.join(SOURCES)}"
                + (f"; unknown: {', '.join(unknown)}" if unknown else "")
            )
        # One order, so that the same sources give the same id.
        object.__setattr__(
            self, "sources", tuple(s for s in SOURCES if s in self.sources)
        )

    @property
    def rule_id(self) -> str:
        params = asdict(self)
        if self.sources == (SOURCE_RELATION,):
            del params["sources"], params["statement_threshold"]
        else:
            params["sources"] = list(self.sources)
        return candidate_rule_id(RULE_NAME, RULE_VERSION, params)


@dataclass
class Estimate:
    ends: int = 0
    to_embed: int = 0
    tokens: int = 0
    usd: float = 0.0
    max_usd: float = DEFAULT_MAX_USD

    @property
    def over_cap(self) -> bool:
        return self.usd > self.max_usd


@dataclass
class Report:
    """What a run did. ``*_new`` counts what is new; ``*_written`` what was
    written, which is 0 in a dry run."""

    model_id: str
    rule_id: str
    dry_run: bool = False
    #: Source rows read, made into claims, and found invalid, by source.
    examined: dict[str, int] = field(default_factory=dict)
    claims_new_by_source: dict[str, int] = field(default_factory=dict)
    invalid_by_source: dict[str, int] = field(default_factory=dict)
    claims_new: int = 0
    claims_written: int = 0
    invalid: int = 0
    errors: dict[str, str] = field(default_factory=dict)
    ends_new: int = 0
    ends_written: int = 0
    #: Ends the ledger lists but the collection lacks: embedded again.
    ends_without_vector: int = 0
    estimate: Estimate = field(default_factory=Estimate)
    embedded: int = 0
    stopped: str = ""
    claims: int = 0
    claims_in_scope: int = 0
    candidates: int = 0
    pairs_new: int = 0
    pairs_written: int = 0
    claims_with_candidates: int = 0
    candidates_per_claim: float = 0.0
    max_candidates_per_claim: int = 0
    score_bands: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------


def claims_target(
    source: str = SOURCE_RELATION, normalizer: str = NORMALIZER_ID
) -> str:
    """The ledger target of the rows of ``source`` made into claims under a
    normalizer.

    A new normalizer makes every claim again: the claim ids stay, their ends
    change.
    """
    return f"claims_{source}_{normalizer}"


Ends = dict[str, str]


def _effect(subject: str, target: str, direction: str) -> tuple[dict[str, Any], Ends]:
    normalized = normalize_claim(subject, target, direction)
    subject_end, target_end = end_id(normalized.subject), end_id(normalized.target)
    return (
        {
            "subject_end_id": subject_end,
            "target_end_id": target_end,
            "normalized_direction": normalized.direction,
        },
        {subject_end: normalized.subject, target_end: normalized.target},
    )


def _statement(text: str) -> tuple[dict[str, Any], Ends]:
    normalized = normalize_statement(text)
    key = end_id(normalized)
    return (
        {"subject_end_id": key, "target_end_id": None, "normalized_direction": None},
        {key: normalized},
    )


def _base(row: dict[str, Any], source: str) -> dict[str, Any]:
    key = row[SOURCE_KEYS[source]]
    return {
        "claim_id": claim_id(source, key),
        "source": source,
        "source_id": key,
        "paper_id": row["paper_id"],
        "chunk_id": row["chunk_id"],
        "extraction_id": row["extraction_id"],
        "model_id": row["model_id"],
        "prompt_id": row["prompt_id"],
        "normalizer_id": NORMALIZER_ID,
    }


def claim_from_relation(relation: dict[str, Any]) -> tuple[dict[str, Any], Ends]:
    """The claim row of one relation, and its ends as ``{end_id: text}``.

    Raises ``ValueError`` for a direction the normalizer does not know.
    """
    if relation["direction"] not in EFFECT_DIRECTIONS:
        raise ValueError(
            f"Unknown direction {relation['direction']!r}; expected {EFFECT_DIRECTIONS}"
        )
    ends, texts = _effect(
        relation["subject_process"] or "",
        relation["target_process"] or "",
        relation["direction"],
    )
    return {
        **_base(relation, SOURCE_RELATION),
        "kind": KIND_EFFECT,
        "subject_text": relation["subject_process"],
        "participant_text": relation["subject_participant"],
        "target_text": relation["target_process"],
        "direction": relation["direction"],
        **ends,
        "quote": relation["evidence_text"],
        "statement": None,
    }, texts


def claim_from_argument(argument: dict[str, Any]) -> tuple[dict[str, Any], Ends]:
    """The claim of one pass-1 argument: an effect when the argument gives a
    subject, a direction and a target (the projection keeps all three or
    none), else a statement whose one end is the conclusion.

    Raises ``ValueError`` when the conclusion is empty, or for an effect the
    normalizer refuses (an unknown direction, an empty end).
    """
    conclusion = (argument.get("conclusion") or "").strip()
    if not conclusion:
        raise ValueError("The argument has no conclusion")
    subject, direction, target = (
        argument.get("subject"),
        argument.get("direction"),
        argument.get("target"),
    )
    if subject and direction and target:
        if direction not in EFFECT_DIRECTIONS:
            raise ValueError(f"Unknown direction {direction!r}")
        ends, texts = _effect(subject, target, direction)
        kind = KIND_EFFECT
    else:
        ends, texts = _statement(conclusion)
        subject, direction, target = conclusion, None, None
        kind = KIND_STATEMENT
    return {
        **_base(argument, SOURCE_ARGUMENT),
        "kind": kind,
        "subject_text": subject,
        "participant_text": None,
        "target_text": target,
        "direction": direction,
        **ends,
        "quote": argument.get("quote"),
        "statement": conclusion,
    }, texts


def claim_from_conditional(item: dict[str, Any]) -> tuple[dict[str, Any], Ends]:
    """The claim of one conditional statement: "If X, then Y." gives X as
    subject, Y as target and the direction ``if-then``. It has no quote: the
    prompt states the claim in its own words, so the sentence is not the
    paper's text.

    Raises ``ValueError`` for a sentence not in the form.
    """
    text = item.get("text") or ""
    halves = split_sentence(text)
    if halves is None:
        raise ValueError('The item is not in the form "If X, then Y."')
    antecedent, consequent = halves
    ends, texts = _effect(antecedent, consequent, IF_THEN)
    return {
        **_base(item, SOURCE_CONDITIONAL),
        "kind": KIND_CONDITIONAL,
        "subject_text": antecedent,
        "participant_text": None,
        "target_text": consequent,
        "direction": IF_THEN,
        **ends,
        "quote": None,
        "statement": " ".join(text.split()),
    }, texts


CLAIM_MAKERS = {
    SOURCE_RELATION: claim_from_relation,
    SOURCE_ARGUMENT: claim_from_argument,
    SOURCE_CONDITIONAL: claim_from_conditional,
}


def source_prompts(
    sources: Iterable[str], current: Callable[[str], str]
) -> dict[str, str | None]:
    """Source -> the prompt id its claims come from: the current version of
    the source's prompt (``current(name)``), or ``None`` (every prompt) for
    the relations."""
    return {
        source: current(SOURCE_PROMPTS[source]) if source in SOURCE_PROMPTS else None
        for source in sources
    }


def project_claims(
    store: ClaimStore,
    model_id: str,
    report: Report,
    *,
    source: str = SOURCE_RELATION,
    prompt_id: str | None = None,
    paper_ids: list[str] | None = None,
    dry_run: bool = False,
    batch_size: int | None = None,
    known_texts: Ends | None = None,
) -> tuple[list[dict[str, Any]], Ends]:
    """Make claims of the rows of ``source`` not done yet (of ``prompt_id``
    only, when given). Returns the new claims and the texts of their ends.

    Per batch: new ends, then claims, then the ledger keys. A failure between
    them makes the batch again on the next run, over the same keys.
    ``known_texts``: the ends this run made already, from other sources (in a
    dry run they are not written, so they are not known to the store).
    """
    batch_size = batch_size or CLAIMS_BATCH
    if not 1 <= batch_size <= 5000:
        raise ValueError("batch_size must be between 1 and 5000")
    if source in SOURCE_PROMPTS and not prompt_id:
        raise ValueError(
            f"{source} claims come from one version of the "
            f"{SOURCE_PROMPTS[source]!r} prompt: give its id"
        )
    make = CLAIM_MAKERS[source]
    key_column = SOURCE_KEYS[source]
    target = claims_target(source)
    seen: Ends = dict(known_texts or {})
    new_claims: list[dict[str, Any]] = []
    texts: Ends = {}
    cursor = ""
    while True:
        batch = store.outstanding(
            source, model_id, prompt_id, target, paper_ids, cursor, batch_size
        )
        if not batch:
            return new_claims, texts
        rows, keys, ends = [], [], {}
        for item in batch:
            report.examined[source] = report.examined.get(source, 0) + 1
            try:
                row, row_ends = make(item)
            except (ValueError, KeyError, TypeError) as error:
                report.invalid += 1
                report.invalid_by_source[source] = (
                    report.invalid_by_source.get(source, 0) + 1
                )
                if len(report.errors) < 20:
                    report.errors[item.get(key_column, "?")] = str(error)
                continue
            rows.append(row)
            keys.append(item[key_column])
            ends.update(row_ends)
        known = store.known_ends(sorted(ends))
        end_rows = [
            {"end_id": key, "text": text, "registered_at": datetime.now(UTC)}
            for key, text in sorted(ends.items())
            # An end of an earlier batch is known once written; in a dry
            # run it is not, so this run's own ends are left out too.
            if key not in known and key not in texts and key not in seen
        ]
        if not dry_run:
            store.write_ends(end_rows)
            store.write_claims(rows, target, keys)
            report.ends_written += len(end_rows)
            report.claims_written += len(rows)
        report.ends_new += len(end_rows)
        report.claims_new += len(rows)
        report.claims_new_by_source[source] = report.claims_new_by_source.get(
            source, 0
        ) + len(rows)
        new_claims.extend(rows)
        texts.update(ends)
        cursor = batch[-1][key_column]


# --------------------------------------------------------------------------
# Ends
# --------------------------------------------------------------------------


def estimate_embedding(
    texts: list[str], count_tokens: TokenCounter, usd_per_million: float, max_usd: float
) -> Estimate:
    tokens = count_tokens(texts) if texts else 0
    return Estimate(
        to_embed=len(texts),
        tokens=tokens,
        usd=tokens / 1e6 * usd_per_million,
        max_usd=max_usd,
    )


def embed_ends(
    ends: list[tuple[str, str]],
    store: ClaimStore,
    index: EndIndex,
    embedder: Embedder,
    *,
    batch_size: int | None = None,
) -> int:
    """Embed ``(end_id, text)`` pairs in batches; the ledger after the vectors.

    A failure keeps the batches done before it: the next run embeds the rest.
    """
    if not ends:
        return 0
    batch_size = batch_size or EMBED_BATCH
    index.ensure_collection(embedder.dimension)
    done = 0
    for start in range(0, len(ends), batch_size):
        batch = ends[start : start + batch_size]
        vectors = embedder.embed([text for _, text in batch])
        if len(vectors) != len(batch):
            raise ValueError(
                f"the embedder returned {len(vectors)} vectors for {len(batch)} ends"
            )
        index.store(batch, vectors)
        store.record_embedded([key for key, _ in batch])
        done += len(batch)
    return done


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------


def _pair(
    a: dict[str, Any],
    b: dict[str, Any],
    rule: CandidateRule,
    rule_id: str,
    subject_similarity: float,
    target_similarity: float | None,
    found_at: datetime,
) -> dict[str, Any]:
    first, second = sorted((a, b), key=lambda c: c["claim_id"])
    subject_similarity = round(float(subject_similarity), 6)
    if target_similarity is not None:
        target_similarity = round(float(target_similarity), 6)
    return {
        "pair_id": pair_id(a["claim_id"], b["claim_id"], rule_id),
        "rule_id": rule_id,
        "model_id": a["model_id"],
        "claim_a_id": first["claim_id"],
        "claim_b_id": second["claim_id"],
        "paper_a_id": first["paper_id"],
        "paper_b_id": second["paper_id"],
        "subject_similarity": subject_similarity,
        # NULL for two statements: they have one end each.
        "target_similarity": target_similarity,
        "score": (
            subject_similarity
            if target_similarity is None
            else min(subject_similarity, target_similarity)
        ),
        "k": rule.k,
        # Two statements were found with the statement threshold, on their
        # one end: it is their subject threshold, and they have no target.
        "subject_threshold": (
            rule.subject_threshold
            if target_similarity is not None
            else rule.statement_threshold
        ),
        "target_threshold": (
            rule.target_threshold if target_similarity is not None else None
        ),
        "normalizer_id": rule.normalizer_id,
        "embedding_model": rule.embedding_model,
        "found_at": found_at,
    }


def is_statement(claim: dict[str, Any]) -> bool:
    """A claim with one end. A relation claim written before ``kind``
    existed reads ``kind`` NULL: it is an effect."""
    return claim.get("kind") == KIND_STATEMENT


def find_candidates(
    claims: Iterable[dict[str, Any]],
    near_subjects: dict[str, list[tuple[str, float]]],
    near_targets: dict[str, list[tuple[str, float]]],
    rule: CandidateRule,
    found_at: datetime | None = None,
    near_statements: dict[str, list[tuple[str, float]]] | None = None,
) -> list[dict[str, Any]]:
    """Candidate pairs of ``claims``, in ``pair_id`` order.

    An end is always near itself, at similarity 1. Claims with two ends are
    looked up by their (subject, target) ends, so the work grows with the
    claims times the neighbours squared, not with the square of the claims.
    A statement is looked up by its one end, among statements only.
    """
    found_at = found_at or datetime.now(UTC)
    near_statements = near_statements or {}
    claims = list(claims)
    by_ends: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_statement: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for claim in claims:
        if is_statement(claim):
            by_statement[claim["subject_end_id"]].append(claim)
        else:
            by_ends[(claim["subject_end_id"], claim["target_end_id"])].append(claim)
    rule_id = rule.rule_id
    pairs: dict[str, dict[str, Any]] = {}

    def other(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return b["paper_id"] != a["paper_id"] and b["model_id"] == a["model_id"]

    for a in claims:
        if is_statement(a):
            ends = [
                (a["subject_end_id"], 1.0),
                *near_statements.get(a["subject_end_id"], []),
            ]
            for end, similarity in ends:
                for b in by_statement.get(end, ()):
                    if other(a, b):
                        key = pair_id(a["claim_id"], b["claim_id"], rule_id)
                        if key not in pairs:
                            pairs[key] = _pair(
                                a, b, rule, rule_id, similarity, None, found_at
                            )
            continue
        subjects = [
            (a["subject_end_id"], 1.0),
            *near_subjects.get(a["subject_end_id"], []),
        ]
        targets = [(a["target_end_id"], 1.0), *near_targets.get(a["target_end_id"], [])]
        for subject, subject_similarity in subjects:
            for target, target_similarity in targets:
                for b in by_ends.get((subject, target), ()):
                    if not other(a, b):
                        continue
                    key = pair_id(a["claim_id"], b["claim_id"], rule_id)
                    if key not in pairs:
                        pairs[key] = _pair(
                            a,
                            b,
                            rule,
                            rule_id,
                            subject_similarity,
                            target_similarity,
                            found_at,
                        )
    return [pairs[key] for key in sorted(pairs)]


def score_band(score: float) -> str:
    for edge, upper in zip(SCORE_BANDS, (None, *SCORE_BANDS)):
        if score >= edge:
            return "1.00" if upper is None else f"{edge:.2f}-{upper:.2f}"
    return f"<{SCORE_BANDS[-1]:.2f}"


def _summarize(
    report: Report, claims: list[dict[str, Any]], pairs: list[dict[str, Any]]
) -> None:
    per_claim: dict[str, int] = defaultdict(int)
    bands: dict[str, int] = defaultdict(int)
    for pair in pairs:
        per_claim[pair["claim_a_id"]] += 1
        per_claim[pair["claim_b_id"]] += 1
        bands[score_band(pair["score"])] += 1
    report.candidates = len(pairs)
    report.claims_with_candidates = len(per_claim)
    report.candidates_per_claim = (
        round(2 * len(pairs) / len(claims), 3) if claims else 0.0
    )
    report.max_candidates_per_claim = max(per_claim.values(), default=0)
    order = [score_band(edge) for edge in SCORE_BANDS] + [score_band(-math.inf)]
    report.score_bands = {band: bands[band] for band in order if band in bands}


# --------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------


def _role_ends(
    claims: Iterable[dict[str, Any]], sources: tuple[str, ...]
) -> dict[str, tuple[list[str], list[list[str]]]]:
    """For each role (subject, target, statement): every end in that role,
    and the ends of each source in it, the groups whose ``k`` nearest each
    end gets."""
    roles: dict[str, dict[str, set[str]]] = {
        role: {source: set() for source in sources}
        for role in ("subject", "target", "statement")
    }
    for claim in claims:
        source = claim.get("source") or SOURCE_RELATION
        if is_statement(claim):
            roles["statement"][source].add(claim["subject_end_id"])
        else:
            roles["subject"][source].add(claim["subject_end_id"])
            roles["target"][source].add(claim["target_end_id"])
    out = {}
    for role, by_source in roles.items():
        groups = [sorted(ends) for ends in by_source.values() if ends]
        out[role] = (sorted(set().union(*by_source.values())), groups)
    return out


def find_claim_pairs(
    store: ClaimStore,
    index: EndIndex,
    embedder: Embedder,
    count_tokens: TokenCounter,
    *,
    model_id: str,
    rule: CandidateRule,
    usd_per_million: float,
    max_usd: float = DEFAULT_MAX_USD,
    prompts: dict[str, str | None] | None = None,
    paper_ids: list[str] | None = None,
    dry_run: bool = False,
    estimate_only: bool = False,
    ends_only: bool = False,
    log: Callable[[str], None] = lambda _message: None,
) -> Report:
    """Claims, ends and candidate pairs of ``model_id``, in scope.

    ``prompts``: source -> the prompt id its claims come from (see
    :func:`source_prompts`); every source of ``rule`` other than the
    relations needs one. ``estimate_only`` stops after the estimate;
    ``ends_only`` after the embedding, before any pair, so that dry runs can
    compare rules first; ``dry_run`` writes nothing and makes no call, and
    finds candidates only when every end is embedded already. ``paper_ids``:
    both claims of a pair must be in it. The scope only filters the pairs:
    claims and ends are made for every row of the sources of the model, and
    the nearest ends are found among all of them.
    """
    if ends_only and (dry_run or estimate_only):
        raise ValueError("ends_only writes: it cannot be a dry run or an estimate")
    embedder_model = getattr(embedder, "model", rule.embedding_model)
    if embedder_model != rule.embedding_model:
        raise EmbeddingModelMismatch(
            f"The ends collection holds {rule.embedding_model} vectors; this "
            f"embedder uses {embedder_model}. Use {rule.embedding_model}, or "
            "give the other model a collection and a ledger target of its own."
        )
    prompts = {source: (prompts or {}).get(source) for source in rule.sources}
    lacking = [s for s in rule.sources if s in SOURCE_PROMPTS and not prompts[s]]
    if lacking:
        raise ValueError(
            "Give the prompt id of the claims of "
            + ", ".join(f"{s} ({SOURCE_PROMPTS[s]})" for s in lacking)
        )
    model = resolve(model_id).model_id
    report = Report(
        model_id=model, rule_id=rule.rule_id, dry_run=dry_run or estimate_only
    )
    # Claims, ends and nearest ends always cover the whole model: the k
    # nearest ends of an end are the same whatever the scope, so a scoped
    # run finds the pairs an unscoped run finds, restricted to the scope.
    new_claims: list[dict[str, Any]] = []
    new_texts: Ends = {}
    for source in rule.sources:
        made, texts = project_claims(
            store,
            model,
            report,
            source=source,
            prompt_id=prompts[source],
            dry_run=report.dry_run,
            known_texts=new_texts,
        )
        new_claims.extend(made)
        new_texts.update(texts)
    claims = {c["claim_id"]: c for c in store.claims(model, None, prompts)}
    claims.update({c["claim_id"]: c for c in new_claims})
    report.claims = len(claims)
    scope = None if paper_ids is None else set(paper_ids)
    in_scope = [c for c in claims.values() if scope is None or c["paper_id"] in scope]
    report.claims_in_scope = len(in_scope)

    roles = _role_ends(claims.values(), rule.sources)
    used = sorted(set().union(*(ends for ends, _ in roles.values())))
    embedded = store.embedded_ends()
    listed = [key for key in used if key in embedded]
    gone = index.missing(listed) if listed else set()
    report.ends_without_vector = len(gone)
    missing = [key for key in used if key not in embedded or key in gone]
    texts = store.end_texts([key for key in missing if key not in new_texts])
    texts.update(new_texts)
    lost = [key for key in missing if key not in texts]
    if lost:
        raise ValueError(
            f"{len(lost)} ends of claims have no text in claim_ends. Delete the "
            "ledger rows of the targets "
            f"{', '.join(repr(claims_target(s)) for s in rule.sources)} in "
            "projections, then run again: the claims and their ends are made "
            "again."
        )
    report.estimate = estimate_embedding(
        [texts[key] for key in missing], count_tokens, usd_per_million, max_usd
    )
    report.estimate.ends = len(used)
    log(
        f"Embedding estimate: {report.estimate.to_embed} of {len(used)} ends "
        f"({len(gone)} listed in the ledger but without a vector), "
        f"{report.estimate.tokens} tokens, USD {report.estimate.usd:.4f} "
        f"(cap USD {max_usd:.2f})"
    )
    if estimate_only:
        report.stopped = "estimate only"
        return report
    if report.estimate.over_cap:
        if not report.dry_run:
            raise CostCapExceeded(
                f"The estimate, USD {report.estimate.usd:.4f}, is above the cap "
                f"USD {max_usd:.2f}: no end was embedded. Raise the cap; the "
                "ends of every claim of the model are embedded, whatever the "
                "scope."
            )
        report.stopped = "estimate above the cap"
    if report.dry_run:
        if missing:
            report.stopped = report.stopped or (
                f"{len(missing)} ends are not embedded: no candidates in a dry run"
            )
            return report
    else:
        report.embedded = embed_ends(
            [(key, texts[key]) for key in missing], store, index, embedder
        )
        if ends_only:
            report.stopped = "ends only"
            return report

    thresholds = {
        "subject": rule.subject_threshold,
        "target": rule.target_threshold,
        "statement": rule.statement_threshold,
    }
    near: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for role, (ends, groups) in roles.items():
        near[role] = (
            index.nearest(ends, rule.k, thresholds[role], among=groups) if ends else {}
        )
    # Neighbours among all ends, claims in scope: the pairs of an unscoped
    # run whose two claims are in scope.
    pairs = find_candidates(
        in_scope,
        near["subject"],
        near["target"],
        rule,
        near_statements=near["statement"],
    )
    _summarize(report, in_scope, pairs)
    known = store.known_pairs(rule.rule_id)
    new_pairs = [pair for pair in pairs if pair["pair_id"] not in known]
    report.pairs_new = len(new_pairs)
    if not report.dry_run:
        store.write_pairs(new_pairs)
        report.pairs_written = len(new_pairs)
    return report
