"""What finding candidate pairs needs, stated without naming a store.

The domain reads relations, writes claims, ends and pairs through
:class:`ClaimStore`; it embeds through the projection's :class:`Embedder`; it
stores vectors and asks for nearest ends through :class:`EndIndex`. The dataset
and Qdrant adapters live in ``adapters/secondary``; the in-memory ones used by
the domain tests live in ``fakes``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

#: Where a claim comes from: a ``probabilistic_relations`` row.
SOURCE_RELATION = "relation"
#: A pass-1 argument (``arguments``): its claim id is
#: ``identity.claim_id(SOURCE_ARGUMENT, argument_id)``.
SOURCE_ARGUMENT = "argument"
#: A conditional statement, "If X, then Y." (an ``extracted_items`` row of
#: the ``conditional_statement`` prompt): its claim id is
#: ``identity.claim_id(SOURCE_CONDITIONAL, item_id)``.
SOURCE_CONDITIONAL = "conditional"
SOURCES = (SOURCE_RELATION, SOURCE_ARGUMENT, SOURCE_CONDITIONAL)
#: The column of each source's rows that the claim id and the ledger use.
SOURCE_KEYS = {
    SOURCE_RELATION: "relation_id",
    SOURCE_ARGUMENT: "argument_id",
    SOURCE_CONDITIONAL: "item_id",
}
#: The prompt whose rows each source reads, when it reads one prompt only:
#: its current version. Relations come from every prompt that gives them.
SOURCE_PROMPTS = {
    SOURCE_ARGUMENT: "arguments",
    SOURCE_CONDITIONAL: "conditional_statement",
}

#: What a claim says (``claims.kind``). An effect: a subject increases,
#: decreases or has no effect on a target. A conditional: "If <subject>, then
#: <target>." A statement: one sentence, one end (a pass-1 conclusion that
#: states no effect). A statement is paired only with statements.
KIND_EFFECT = "effect"
KIND_CONDITIONAL = "conditional"
KIND_STATEMENT = "statement"
KINDS = (KIND_EFFECT, KIND_CONDITIONAL, KIND_STATEMENT)
#: The Qdrant collection of the normalized ends.
ENDS_COLLECTION = "phases_v2_claim_ends"
#: The ledger target of the ends already in :data:`ENDS_COLLECTION`.
VECTOR_CLAIM_ENDS = "vector_claim_ends"
#: The embedding model of every vector in :data:`ENDS_COLLECTION`. Neither the
#: collection nor the ledger records a model, so an embedder of another model
#: is refused: its vectors would be compared with these. Another model needs
#: a collection and a ledger target of its own.
ENDS_MODEL = "text-embedding-3-large"

#: Counts the tokens the embedding model reads for these texts.
TokenCounter = Callable[[list[str]], int]


class EmbeddingModelMismatch(Exception):
    """The embedder's model is not the one of the ends collection."""


class CostCapExceeded(Exception):
    """The estimate is above the cap: the run stopped before any call."""


class ClaimStore(Protocol):
    def outstanding(
        self,
        source: str,
        model_id: str,
        prompt_id: str | None,
        target: str,
        paper_ids: list[str] | None,
        after: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Rows of ``source`` (see :data:`SOURCES`) of ``model_id`` with no
        ledger key under ``target``, in the order of their key
        (:data:`SOURCE_KEYS`), after ``after``. ``prompt_id``: only the rows
        of that prompt version; ``None`` is every prompt. ``paper_ids``:
        ``None`` is every paper, ``[]`` is none.

        - ``relation``: ``probabilistic_relations`` (``relation_id``,
          ``subject_process``, ``subject_participant``, ``target_process``,
          ``direction``, ``evidence_text``, ...);
        - ``argument``: ``arguments`` (``argument_id``, ``conclusion``,
          ``quote``, ``subject``, ``direction``, ``target``, ...);
        - ``conditional``: the succeeded ``extracted_items`` (``item_id``,
          ``text``, ...).

        Each row also has ``extraction_id``, ``chunk_id``, ``paper_id``,
        ``prompt_id`` and ``model_id``."""
        ...

    def known_ends(self, end_ids: list[str]) -> set[str]:
        """The ones of ``end_ids`` that ``claim_ends`` already holds."""
        ...

    def write_ends(self, rows: list[dict[str, Any]]) -> None: ...

    def write_claims(
        self, rows: list[dict[str, Any]], target: str, keys: list[str]
    ) -> None:
        """Upsert the claims, then record ``keys`` under ``target``."""
        ...

    def claims(
        self,
        model_id: str,
        paper_ids: list[str] | None,
        sources: dict[str, str | None],
    ) -> list[dict[str, Any]]:
        """The claims of ``model_id`` in scope, of the sources named in
        ``sources`` (source -> prompt id, ``None`` for every prompt):
        ``claim_id``, ``source``, ``kind``, ``paper_id``, ``model_id``,
        ``subject_end_id``, ``target_end_id``, ``normalized_direction``."""
        ...

    def end_texts(self, end_ids: list[str]) -> dict[str, str]: ...

    def embedded_ends(self) -> set[str]:
        """End ids already in the vector collection (the ledger)."""
        ...

    def record_embedded(self, end_ids: list[str]) -> None: ...

    def known_pairs(self, rule_id: str) -> set[str]:
        """Pair ids already written under ``rule_id``."""
        ...

    def write_pairs(self, rows: list[dict[str, Any]]) -> None: ...


class EndIndex(Protocol):
    def ensure_collection(self, dimension: int) -> None: ...

    def store(self, ends: list[tuple[str, str]], vectors: list[Any]) -> None:
        """Upsert one vector per ``(end_id, text)``, keyed on the end id."""
        ...

    def missing(self, end_ids: list[str]) -> set[str]:
        """The ones of ``end_ids`` that have no vector: the ledger can list an
        end whose point is gone, for example after the collection was
        restored or emptied."""
        ...

    def nearest(
        self,
        end_ids: list[str],
        k: int,
        threshold: float,
        among: list[list[str]] | None = None,
    ) -> dict[str, list[tuple[str, float]]]:
        """For each of ``end_ids``, up to ``k`` other ends of each group of
        ``among`` (by default one group, ``end_ids``) with a cosine
        similarity of at least ``threshold``. An end found in several groups
        is listed once; the list is nearest first. An end is never its own
        neighbour. Raises if an end has no vector."""
        ...


#: How every link of ``claim_links`` was found: the candidate pairs of
#: ``claim_pairs``, by the nearest neighbours of the claim ends.
MATCH_METHOD_EMBEDDING_KNN = "embedding_knn"


class JudgementStore(Protocol):
    """What the pair judgements read and write.

    A pair row (:meth:`outstanding_pairs`) holds the pair (``pair_id``,
    ``rule_id``, ``model_id``, ``score``, ``claim_a_id``, ``claim_b_id``)
    and, for each claim, ``a_``/``b_`` + ``paper_id``, ``chunk_id``,
    ``source``, ``kind``, ``statement``, ``subject``, ``participant``,
    ``direction``, ``target``, ``quote`` and ``paper`` (the paper's title, or
    its file name).

    ``pairs`` is the class of pairs a prompt judges
    (``prompts.pair.PAIR_CLASSES``): ``effect``, two claims of kind
    ``effect``; ``mixed``, the others.
    """

    def outstanding_pairs(
        self,
        rule_id: str,
        model_id: str,
        prompt_id: str,
        paper_ids: list[str] | None,
        limit: int | None,
        pairs: str = "effect",
    ) -> list[dict[str, Any]]:
        """Candidate pairs of ``rule_id``, ``model_id`` and the class
        ``pairs`` whose two claims have no ``succeeded`` judgement for this
        model and prompt, whatever rule found them; in ``pair_id`` order.
        ``paper_ids``: both papers in it; ``None`` is every paper."""
        ...

    def count_pairs(
        self,
        rule_id: str,
        model_id: str,
        paper_ids: list[str] | None,
        pairs: str = "effect",
    ) -> int:
        """Candidate pairs of the class ``pairs`` in scope, judged or not."""
        ...

    def is_registered(self, prompt_id: str) -> bool: ...

    def register_prompt(self, prompt: Any) -> None:
        """Store a :class:`~phases_v2.prompts.pair.PairPrompt` in ``prompts``."""
        ...

    def write_batch(
        self, judgements: list[dict[str, Any]], links: list[dict[str, Any]]
    ) -> None:
        """Upsert ``judgements``, then ``links``. A link is never stored
        before its judgement: a failure between the two leaves judgements with
        no link, which :meth:`judgements_without_link` finds."""
        ...

    def judgements_without_link(
        self, model_id: str, prompt_id: str
    ) -> list[dict[str, Any]]:
        """Succeeded judgements of this model and prompt whose link is not
        ``none`` and that have no ``claim_links`` row: each judgement row
        with ``a_``/``b_`` + ``paper_id``, ``chunk_id`` and ``quote`` of its
        two claims."""
        ...

    def write_links(self, links: list[dict[str, Any]]) -> None: ...


class ArguerStore(Protocol):
    """What the arguers stage reads and writes (``disagreements.arguers``).

    It reads the claims of one model, the votes of the pair judgements, the
    paper's PubMed and OpenAlex records and the cited works, and it writes
    ``arguers``.
    """

    def argument_claims(self, model_id: str) -> list[dict[str, Any]]:
        """The ``arguments`` rows of ``model_id``: ``argument_id``,
        ``paper_id``, ``chunk_id``, ``arguer``, ``citation``, ``quote``."""
        ...

    def relation_claims(self, model_id: str) -> list[dict[str, Any]]:
        """The ``claims`` of source ``relation`` and of ``model_id`` that a
        succeeded pair judgement names: ``claim_id``, ``source_id``,
        ``paper_id``, ``chunk_id``, ``quote``."""
        ...

    def conditional_claims(self, model_id: str) -> list[dict[str, Any]]:
        """The ``claims`` of source ``conditional`` and of ``model_id`` that
        a succeeded pair judgement names: ``claim_id``, ``source_id``,
        ``paper_id``, ``chunk_id``, ``quote`` (NULL)."""
        ...

    def votes(self, model_id: str) -> dict[str, tuple[int, int]]:
        """For each claim that a succeeded judgement of ``model_id`` names:
        how many call it ``cited``, and how many ``this_paper``."""
        ...

    def papers(self, paper_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The records of these papers that PubMed or OpenAlex has: ``pmid``,
        ``pubmed_authors`` (names), ``work_id``, ``authorships``
        (``name``, ``author_id``, ``orcid``) and ``referenced_work_ids``.
        A paper with no record is absent."""
        ...

    def works(self, work_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The ``openalex.works`` rows of these ids: ``work_id``, ``title``,
        ``publication_year``, ``authorships``."""
        ...

    def missing_work_ids(self, work_ids: list[str]) -> set[str]:
        """The ones of ``work_ids`` in ``openalex.missing_works``: OpenAlex
        did not return them."""
        ...

    def digests(self, model_id: str) -> dict[str, str]:
        """``claim_id`` -> ``digest`` of the ``arguers`` rows of ``model_id``."""
        ...

    def write_arguers(self, rows: list[dict[str, Any]]) -> None: ...
