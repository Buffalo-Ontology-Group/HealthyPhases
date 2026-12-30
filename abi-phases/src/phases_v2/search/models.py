"""Domain value objects for reverse search.

Free of any storage/technology concern, like every other domain's models in
this module. Plain frozen dataclasses, not pydantic — the primary adapter is
what turns these into JSON (see ``app/adapters/primary/SearchAPI.py``), the
same split ``requests.interfaces.RunRequest`` uses.
"""

from __future__ import annotations

from dataclasses import dataclass

from phases_v2.search.search_payloads import canonical_payload_text


@dataclass(frozen=True)
class ItemLocation:
    """Where an extracted item lives in the corpus.

    The only location granularity the datasets record is the source paper and
    the chunk position within it (``chunk_seq``) — there are no page numbers or
    character offsets, so ``chunk_text`` is carried along so a researcher can
    ground the claim in context.
    """

    prompt_id: str | None = None
    prompt_name: str | None = None
    model_id: str | None = None
    chunk_id: str | None = None
    chunk_seq: int | None = None
    chunk_text: str | None = None
    paper_id: str | None = None
    paper_name: str | None = None
    source_path: str | None = None
    prompt_template: str | None = None


@dataclass(frozen=True)
class SearchHit:
    """A single reverse-search result."""

    item_id: str
    extracted_text: str
    score: float | None = None
    prompt_id: str | None = None
    prompt_name: str | None = None
    model_id: str | None = None
    chunk_id: str | None = None
    chunk_seq: int | None = None
    chunk_text: str | None = None
    paper_id: str | None = None
    paper_name: str | None = None
    source_path: str | None = None
    prompt_template: str | None = None

    relation_id: str | None = None
    subject_process: str | None = None
    subject_participant: str | None = None
    target_process: str | None = None
    direction: str | None = None
    evidence_text: str | None = None

    @classmethod
    def build(
        cls,
        *,
        item_id: str,
        extracted_text: str,
        location: ItemLocation | None,
        score: float | None = None,
    ) -> SearchHit:
        loc = location or ItemLocation()
        return cls(
            item_id=item_id,
            extracted_text=canonical_payload_text(extracted_text),
            score=score,
            prompt_id=loc.prompt_id,
            prompt_name=loc.prompt_name,
            model_id=loc.model_id,
            chunk_id=loc.chunk_id,
            chunk_seq=loc.chunk_seq,
            chunk_text=loc.chunk_text,
            paper_id=loc.paper_id,
            paper_name=loc.paper_name,
            source_path=loc.source_path,
            prompt_template=loc.prompt_template,
        )


@dataclass(frozen=True)
class SemanticMatch:
    """Raw output of the semantic index port, before location enrichment."""

    item_id: str
    text: str
    score: float


#: The ARGO names of the links the Disagreements search shows.
LINK_TYPES = ("supports", "contradicts", "undermines")
#: Who argues a claim: its paper's authors, a source the paper cites, or no
#: one the text names. A link with no arguer recorded is ``unattributed``.
ARGUERS = ("this_paper", "cited", "unattributed")


@dataclass(frozen=True)
class LinkQuery:
    """What the Disagreements search asks of the links port.

    ``tokens`` are the keyword terms the end texts must all contain (see
    :mod:`phases_v2.search.search_keywords`); ``end_scores`` the ends that
    are near the query by embedding, with their cosine similarity.
    ``matches_all`` is true for an empty query: every link matches.
    ``papers``: ``None`` is every paper; both papers of a link must be in it.
    """

    tokens: tuple[str, ...] = ()
    end_scores: tuple[tuple[str, float], ...] = ()
    matches_all: bool = False
    links: tuple[str, ...] = ()
    arguers: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    papers: tuple[str, ...] | None = None


@dataclass(frozen=True)
class LinkHit:
    """One Disagreements result: a judged link between claims A and B.

    ``link`` is the ARGO name of the link (``supports``, ``contradicts``,
    ``undermines``) and ``link_direction`` which claim bears on which
    (``a_to_b``, ``b_to_a`` or ``both``). ``match_score`` is how near the
    ends of the two claims are; ``query_score`` how near the query is to the
    nearest matched end, by embedding (``None`` for a match by words only or
    an empty query), and ``query_match`` how the query matched: ``words``,
    ``meaning``, ``words and meaning``, or ``None`` for an empty query.
    ``model_id`` and ``prompt_id`` are the model and the pair prompt that
    judged the link. ``a_arguer`` and ``b_arguer`` say who argues each claim:
    ``cited`` is a claim that the paper only reports. ``a_authors`` (and
    ``b_``) names the arguers where the ``arguers`` dataset knows them, with
    ``"; "``: the paper's authors for ``this_paper``, the cited work's for
    ``cited``; ``a_arguer_method`` says where the names come from
    (``openalex``, ``pubmed``, ``reference_match``). For a ``cited`` claim,
    ``a_citation`` is the citation as written, and ``a_cited_work_id``,
    ``_title`` and ``_year`` the cited work when it is resolved.
    """

    link_id: str
    link: str
    link_direction: str | None = None
    match_method: str | None = None
    match_score: float | None = None
    query_score: float | None = None
    query_match: str | None = None
    model_id: str | None = None
    prompt_id: str | None = None
    judgement_id: str | None = None
    reason: str | None = None
    subject_match: str | None = None
    target_match: str | None = None

    a_claim_id: str | None = None
    a_source: str | None = None
    a_kind: str | None = None
    a_statement: str | None = None
    a_subject: str | None = None
    a_direction: str | None = None
    a_target: str | None = None
    a_participant: str | None = None
    a_subject_end: str | None = None
    a_target_end: str | None = None
    a_quote: str | None = None
    a_arguer: str | None = None
    a_authors: str | None = None
    a_arguer_method: str | None = None
    a_citation: str | None = None
    a_cited_work_id: str | None = None
    a_cited_work_title: str | None = None
    a_cited_work_year: int | None = None
    a_paper_id: str | None = None
    a_paper_title: str | None = None
    a_pmid: str | None = None
    a_paper_name: str | None = None
    a_source_path: str | None = None
    a_chunk_id: str | None = None
    a_chunk_seq: int | None = None
    a_chunk_text: str | None = None

    b_claim_id: str | None = None
    b_source: str | None = None
    b_kind: str | None = None
    b_statement: str | None = None
    b_subject: str | None = None
    b_direction: str | None = None
    b_target: str | None = None
    b_participant: str | None = None
    b_subject_end: str | None = None
    b_target_end: str | None = None
    b_quote: str | None = None
    b_arguer: str | None = None
    b_authors: str | None = None
    b_arguer_method: str | None = None
    b_citation: str | None = None
    b_cited_work_id: str | None = None
    b_cited_work_title: str | None = None
    b_cited_work_year: int | None = None
    b_paper_id: str | None = None
    b_paper_title: str | None = None
    b_pmid: str | None = None
    b_paper_name: str | None = None
    b_source_path: str | None = None
    b_chunk_id: str | None = None
    b_chunk_seq: int | None = None
    b_chunk_text: str | None = None
