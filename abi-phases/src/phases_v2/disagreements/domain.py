"""Claims, their ends, and candidate pairs of claims from different papers.

The input of the pair judgements, in three steps, each incremental:

1. **Claims.** Each ``probabilistic_relations`` row of one model becomes a
   claim, with its subject and target normalized (``normalizer``) into ends.
   A ledger target per normalizer records the relations done, as
   ``projection.probabilistic`` does; claims are written before their keys.
2. **Ends.** Each distinct normalized text is one end, embedded once. Only the
   ends that the ledger does not hold are embedded, after an estimate of the
   tokens and the cost; above the cap, the run stops before any call.
3. **Candidates.** For each end, its ``k`` nearest ends above a threshold:
   subjects among subjects, targets among targets. Two claims of one model,
   from different papers, are a candidate when their subjects are the same end
   or near, and their targets too. The score is the lower similarity. Claims
   are found through their ends, so all pairs of claims are never compared.

Pairs are never removed: a pair found once stays a candidate, even if a later
run, with more ends, finds nearer ones. A changed rule (k, thresholds,
normalizer, embedding model) gives new pair ids.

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

from phases_v2.disagreements.interfaces import (
    ENDS_MODEL,
    SOURCE_RELATION,
    ClaimStore,
    CostCapExceeded,
    EmbeddingModelMismatch,
    EndIndex,
    TokenCounter,
)
from phases_v2.disagreements.normalizer import NORMALIZER_ID, normalize_claim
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
    """

    embedding_model: str = field(default=ENDS_MODEL, init=False)
    k: int = DEFAULT_K
    subject_threshold: float = DEFAULT_THRESHOLD
    target_threshold: float = DEFAULT_THRESHOLD
    normalizer_id: str = field(default=NORMALIZER_ID, init=False)

    def __post_init__(self) -> None:
        if not 1 <= self.k <= 100:
            raise ValueError("k must be between 1 and 100")
        for name in ("subject_threshold", "target_threshold"):
            value = getattr(self, name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be above 0 and at most 1")

    @property
    def rule_id(self) -> str:
        return candidate_rule_id(RULE_NAME, RULE_VERSION, asdict(self))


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
    relations_examined: int = 0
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


def claims_target(normalizer: str = NORMALIZER_ID) -> str:
    """The ledger target of the relations made into claims under a normalizer.

    A new normalizer makes every claim again: the claim ids stay, their ends
    change.
    """
    return f"claims_{SOURCE_RELATION}_{normalizer}"


def claim_from_relation(
    relation: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """The claim row of one relation, and its ends as ``{end_id: text}``.

    Raises ``ValueError`` for a direction the normalizer does not know.
    """
    normalized = normalize_claim(
        relation["subject_process"] or "",
        relation["target_process"] or "",
        relation["direction"],
    )
    subject_end, target_end = end_id(normalized.subject), end_id(normalized.target)
    row = {
        "claim_id": claim_id(SOURCE_RELATION, relation["relation_id"]),
        "source": SOURCE_RELATION,
        "source_id": relation["relation_id"],
        "paper_id": relation["paper_id"],
        "chunk_id": relation["chunk_id"],
        "extraction_id": relation["extraction_id"],
        "model_id": relation["model_id"],
        "prompt_id": relation["prompt_id"],
        "subject_text": relation["subject_process"],
        "participant_text": relation["subject_participant"],
        "target_text": relation["target_process"],
        "direction": relation["direction"],
        "subject_end_id": subject_end,
        "target_end_id": target_end,
        "normalized_direction": normalized.direction,
        "quote": relation["evidence_text"],
        "normalizer_id": NORMALIZER_ID,
    }
    return row, {subject_end: normalized.subject, target_end: normalized.target}


def project_claims(
    store: ClaimStore,
    model_id: str,
    report: Report,
    *,
    paper_ids: list[str] | None = None,
    dry_run: bool = False,
    batch_size: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Make claims of the relations not done yet. Returns the new claims and
    the texts of their ends.

    Per batch: new ends, then claims, then the ledger keys. A failure between
    them makes the batch again on the next run, over the same keys.
    """
    batch_size = batch_size or CLAIMS_BATCH
    if not 1 <= batch_size <= 5000:
        raise ValueError("batch_size must be between 1 and 5000")
    target = claims_target()
    new_claims: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    cursor = ""
    while True:
        batch = store.outstanding_relations(
            model_id, target, paper_ids, cursor, batch_size
        )
        if not batch:
            return new_claims, texts
        rows, keys, ends = [], [], {}
        for relation in batch:
            report.relations_examined += 1
            try:
                row, row_ends = claim_from_relation(relation)
            except (ValueError, KeyError, TypeError) as error:
                report.invalid += 1
                if len(report.errors) < 20:
                    report.errors[relation.get("relation_id", "?")] = str(error)
                continue
            rows.append(row)
            keys.append(relation["relation_id"])
            ends.update(row_ends)
        known = store.known_ends(sorted(ends))
        end_rows = [
            {"end_id": key, "text": text, "registered_at": datetime.now(UTC)}
            for key, text in sorted(ends.items())
            # An end of an earlier batch is known once written; in a dry
            # run it is not, so this run's own ends are left out too.
            if key not in known and key not in texts
        ]
        if not dry_run:
            store.write_ends(end_rows)
            store.write_claims(rows, target, keys)
            report.ends_written += len(end_rows)
            report.claims_written += len(rows)
        report.ends_new += len(end_rows)
        report.claims_new += len(rows)
        new_claims.extend(rows)
        texts.update(ends)
        cursor = batch[-1]["relation_id"]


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


def find_candidates(
    claims: Iterable[dict[str, Any]],
    near_subjects: dict[str, list[tuple[str, float]]],
    near_targets: dict[str, list[tuple[str, float]]],
    rule: CandidateRule,
    found_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Candidate pairs of ``claims``, in ``pair_id`` order.

    An end is always near itself, at similarity 1. Claims are looked up by
    their (subject, target) ends, so the work grows with the claims times
    ``(k + 1)²``, not with the square of the claims.
    """
    found_at = found_at or datetime.now(UTC)
    claims = list(claims)
    by_ends: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for claim in claims:
        by_ends[(claim["subject_end_id"], claim["target_end_id"])].append(claim)
    rule_id = rule.rule_id
    pairs: dict[str, dict[str, Any]] = {}
    for a in claims:
        subjects = [
            (a["subject_end_id"], 1.0),
            *near_subjects.get(a["subject_end_id"], []),
        ]
        targets = [(a["target_end_id"], 1.0), *near_targets.get(a["target_end_id"], [])]
        for subject, subject_similarity in subjects:
            for target, target_similarity in targets:
                for b in by_ends.get((subject, target), ()):
                    if b["paper_id"] == a["paper_id"] or b["model_id"] != a["model_id"]:
                        continue
                    key = pair_id(a["claim_id"], b["claim_id"], rule_id)
                    if key in pairs:
                        continue
                    first, second = sorted((a, b), key=lambda c: c["claim_id"])
                    subject_similarity = round(float(subject_similarity), 6)
                    target_similarity = round(float(target_similarity), 6)
                    pairs[key] = {
                        "pair_id": key,
                        "rule_id": rule_id,
                        "model_id": a["model_id"],
                        "claim_a_id": first["claim_id"],
                        "claim_b_id": second["claim_id"],
                        "paper_a_id": first["paper_id"],
                        "paper_b_id": second["paper_id"],
                        "subject_similarity": subject_similarity,
                        "target_similarity": target_similarity,
                        "score": min(subject_similarity, target_similarity),
                        "k": rule.k,
                        "subject_threshold": rule.subject_threshold,
                        "target_threshold": rule.target_threshold,
                        "normalizer_id": rule.normalizer_id,
                        "embedding_model": rule.embedding_model,
                        "found_at": found_at,
                    }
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
    paper_ids: list[str] | None = None,
    dry_run: bool = False,
    estimate_only: bool = False,
    ends_only: bool = False,
    log: Callable[[str], None] = lambda _message: None,
) -> Report:
    """Claims, ends and candidate pairs of ``model_id``, in scope.

    ``estimate_only`` stops after the estimate; ``ends_only`` after the
    embedding, before any pair, so that dry runs can compare rules first;
    ``dry_run`` writes nothing and makes no call, and finds candidates only
    when every end is embedded already. ``paper_ids``: both claims of a pair
    must be in it. The scope only filters the pairs: claims and ends are made
    for every relation of the model, and the nearest ends are found among all
    of them.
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
    model = resolve(model_id).model_id
    report = Report(
        model_id=model, rule_id=rule.rule_id, dry_run=dry_run or estimate_only
    )
    # Claims, ends and nearest ends always cover the whole model: the k
    # nearest ends of an end are the same whatever the scope, so a scoped
    # run finds the pairs an unscoped run finds, restricted to the scope.
    new_claims, new_texts = project_claims(store, model, report, dry_run=report.dry_run)
    claims = {c["claim_id"]: c for c in store.claims(model, None)}
    claims.update({c["claim_id"]: c for c in new_claims})
    report.claims = len(claims)
    scope = None if paper_ids is None else set(paper_ids)
    in_scope = [c for c in claims.values() if scope is None or c["paper_id"] in scope]
    report.claims_in_scope = len(in_scope)

    used = sorted(
        {c["subject_end_id"] for c in claims.values()}
        | {c["target_end_id"] for c in claims.values()}
    )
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
            f"ledger rows of target {claims_target()!r} in projections, then run "
            "again: the claims and their ends are made again."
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

    everything = list(claims.values())
    subjects = sorted({c["subject_end_id"] for c in everything})
    targets = sorted({c["target_end_id"] for c in everything})
    near_subjects = (
        index.nearest(subjects, rule.k, rule.subject_threshold) if subjects else {}
    )
    near_targets = (
        index.nearest(targets, rule.k, rule.target_threshold) if targets else {}
    )
    # Neighbours among all ends, claims in scope: the pairs of an unscoped
    # run whose two claims are in scope.
    pairs = find_candidates(in_scope, near_subjects, near_targets, rule)
    _summarize(report, in_scope, pairs)
    known = store.known_pairs(rule.rule_id)
    new_pairs = [pair for pair in pairs if pair["pair_id"] not in known]
    report.pairs_new = len(new_pairs)
    if not report.dry_run:
        store.write_pairs(new_pairs)
        report.pairs_written = len(new_pairs)
    return report
