"""The ARGO graph: claims, arguments, arguers and the judged links.

Writes two named graphs under ``http://ontology.naas.ai/graph/phases/v2/``,
with the names of ARGO (``ontologies/argo.ttl``) and, where ARGO has none, of
``documents.owl#`` (``ontologies/documents.ttl``):

``arguments`` (:data:`~phases_v2.ontologies.vocabulary.ARGUMENTS_GRAPH`)

- Each claim (a relation or a conditional statement of ``claims``, or a
  pass-1 argument of ``arguments``) is an ARGO ``sentencecontent``, with its
  text and quote. A conditional's text is its sentence ("If X, then Y."). It
  is ``phases-doc:stated_in`` its chunk and its paper, and
  ``phases-doc:from_extraction`` its extraction (which gives the model and the
  prompt version in the ``extractions`` graph). BFO "generically depends on"
  is not used: its bearer must be an independent continuant, and chunks and
  papers are generically dependent continuants in ``documents.ttl``.
- Each claim is the conclusion (``hasConclusion``) of one ARGO ``argument``.
  A relation's quote is its premise (``hasPremise``); a conditional has no
  quote, so its argument has no premise. A pass-1 argument's
  premises are its premises, each with its quote, and its suppositions are
  suppositions (``hasSupposition``); with neither, its quote is its premise.
  Premises and suppositions are sentence contents named by their chunk and
  text, so one quote that states two relations is one premise of both.
- Each argument ``iscreatedby`` an ``actofargumentcreation``. Its premises,
  and its conclusion when it is a finding, take part in an
  ``actofaffirming``; its suppositions, and its conclusion when it is a
  hypothesis, in an ``actofaccepting`` (BFO "has participant").
- The arguers (``arguers``): the act of argument creation has the kind
  (``phases-doc:arguer_kind``), the citation and the cited work
  (``phases-doc:argued_in_work``); every act of the argument
  ``phases-doc:has_arguer`` the authors, where they are known. The model,
  prompt and chunk are provenance only, never arguers.
- Each paper has one ``complexargument``
  (``phases-doc:argument_of_paper``). Its proper parts
  (``properContinuantPartOf``) are the arguments of the claims its authors
  make: kind ``this_paper`` in ``arguers`` (a pass-1 argument with no
  ``arguers`` row yet keeps its own arguer), and no link that shows marks the
  claim cited. A cited claim, or one whose arguer is not known, is no part.
  The links never mark a conditional statement cited: it has no quote, and
  its arguer stays ``unattributed``, as in the Disagreements search.
- Each link of ``claim_links`` that shows (a current pair prompt, a match
  score of :data:`~phases_v2.disagreements.domain.LINK_MIN_MATCH_SCORE` or
  more, a judgement that still gives it) is ``supports``, ``contradicts`` or
  ``undermines`` between the two claims, in its direction (both ways for
  ``both``), with a ``phases-doc:LinkJudgement`` node: both claims, the link,
  its direction, the model, the prompt version and the match score.

``arguments-inferred`` (:data:`~phases_v2.ontologies.vocabulary.ARGUMENTS_INFERRED_GRAPH`)
  What the blueprint rules (:mod:`phases_v2.projection.blueprint`) give.

**How a run writes.** A claim's sentence content, argument, premises,
suppositions and acts come from rows that do not change (a relation, a saved
item), so they are written once, in batches, as in
:mod:`phases_v2.projection.graph`: the ``projections`` ledger (target
:data:`TARGET`, key the claim id) records each batch after its triples. The
rest changes when the data changes: a new ``arguers`` run can find a claim
cited, a recheck can change a link, a new threshold or prompt hides links.
The ledger is upsert only and cannot record that a triple went away, so this
part is compared with what the store holds and only the difference is
written: the triples that the datasets no longer give are removed, the new
ones inserted. The inferred graph is rebuilt in the same way from the rules.
A re-run on the same data writes nothing.

A change of the shape of the ledgered triples needs a new :data:`TARGET` and
an empty ``arguments`` graph (``CLEAR GRAPH``): the old triples are never
removed one by one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import rdflib
from rdflib import RDF, RDFS, XSD, Literal

from phases_v2.identity import claim_id as make_claim_id
from phases_v2.identity import content_id
from phases_v2.ontologies import vocabulary as v
from phases_v2.projection.blueprint import PAPER_LINKS, RULES
from phases_v2.projection.interfaces import (
    ArgumentGraphReader,
    GraphStore,
    ProjectionLedger,
)

#: The ledger target of the claims whose fixed triples are in the graph.
TARGET = "argo_claims_v1"
#: Claims per insert of the fixed triples (about 20 triples each).
CLAIM_BATCH = 500
#: Triples per insert or removal of the parts that change.
TRIPLE_BATCH = 5000

SOURCE_ARGUMENT = "argument"
SOURCE_CONDITIONAL = "conditional"
KIND_CONDITIONAL = "conditional"
THIS_PAPER = "this_paper"
CITED = "cited"
HYPOTHESIS = "hypothesis"
ARGO_LINKS = ("supports", "contradicts", "undermines")
DIRECTIONS = {"a_to_b": (True, False), "b_to_a": (False, True), "both": (True, True)}
_EFFECT = {"increases": "increases", "decreases": "decreases"}
_NO_EFFECT = "has no effect on"
_NUMERIC = {XSD.double, XSD.float, XSD.decimal, XSD.integer, XSD.int, XSD.long}

DOC = v.DOC
ARGO = v.ARGO

#: The triples of the ``arguments`` graph that change with the data, for the
#: comparison with the store. Every triple :func:`changing_triples` gives
#: matches one of these patterns, and no fixed triple does.
CHANGING_QUERY = f"""PREFIX argo: <{ARGO}>
PREFIX phases-doc: <{DOC}>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
CONSTRUCT {{ ?s ?p ?o }}
WHERE {{
  GRAPH <{v.ARGUMENTS_GRAPH}> {{
    {{
      ?s ?p ?o .
      VALUES ?p {{
        argo:supports argo:contradicts argo:undermines
        argo:properContinuantPartOf
        phases-doc:arguer_kind phases-doc:citation phases-doc:argued_in_work
        phases-doc:has_arguer
      }}
    }} UNION {{
      ?s rdf:type ?class .
      VALUES ?class {{
        phases-doc:Author phases-doc:Work phases-doc:LinkJudgement
        <{v.ARGO_COMPLEX_ARGUMENT}>
      }}
      ?s ?p ?o .
    }}
  }}
}}"""

INFERRED_QUERY = (
    "CONSTRUCT { ?s ?p ?o } WHERE { GRAPH "
    f"<{v.ARGUMENTS_INFERRED_GRAPH}> {{ ?s ?p ?o }} }}"
)


@dataclass
class ClaimGraph:
    """One claim: its fixed triples and what the changing part needs."""

    claim_id: str
    paper_id: str
    triples: list[tuple]
    #: The acts of its argument, which take the arguers.
    acts: list[rdflib.URIRef]
    #: A pass-1 argument's own arguer and citation, used until ``arguers``
    #: has a row for it.
    own_kind: str | None = None
    own_citation: str | None = None
    #: Whether the arguer votes of the links (``arguer_a``, ``arguer_b``) can
    #: mark it cited. Not for a conditional statement: it has no quote to
    #: read a citation from, so its arguer stays ``unattributed``, as in the
    #: Disagreements search.
    link_votes: bool = True


@dataclass
class ArgoReport:
    claims: int = 0
    projected: int = 0
    already_projected: int = 0
    links: int = 0
    #: Links that show but name a claim the graph does not hold.
    links_skipped: int = 0
    #: Arguments that are part of their paper's complex argument.
    paper_parts: int = 0
    changed_inserted: int = 0
    changed_removed: int = 0
    inferred: int = 0
    inferred_inserted: int = 0
    inferred_removed: int = 0
    #: Triples per rule, before the union.
    rules: dict[str, int] = field(default_factory=dict)
    dry_run: bool = False


# ---------------------------------------------------------------------------
# Fixed triples
# ---------------------------------------------------------------------------


def relation_text(row: dict[str, Any]) -> str:
    """A relation claim in words: "subject increases target"."""
    direction = row.get("direction") or ""
    verb = _EFFECT.get(direction, _NO_EFFECT if direction == "no-effect" else direction)
    text = " ".join(
        part for part in (row["subject_text"], verb, row["target_text"]) if part
    )
    participant = (row.get("participant_text") or "").strip()
    return f"{text} (in {participant})" if participant else text


def _content(
    triples: list[tuple],
    chunk_id: str,
    paper_id: str,
    text: str,
    quote: str | None = None,
) -> rdflib.URIRef:
    uri = v.content_uri(content_id(chunk_id, text))
    triples.extend(
        [
            (uri, RDF.type, ARGO.sentencecontent),
            (uri, DOC.statement_text, Literal(text)),
            (uri, DOC.stated_in, v.chunk_uri(chunk_id)),
            (uri, DOC.stated_in, v.paper_uri(paper_id)),
        ]
    )
    if quote:
        triples.append((uri, DOC.quote, Literal(quote)))
    return uri


def _claim_graph(
    claim: str,
    row: dict[str, Any],
    text: str,
    premises: list[tuple[str, str | None]],
    suppositions: list[str],
    affirmed: bool,
) -> ClaimGraph:
    """The sentence content of the claim and its argument: ``premises`` as
    (text, quote), ``suppositions`` as texts; the conclusion is affirmed for
    a finding and accepted for a hypothesis."""
    chunk, paper = row["chunk_id"], row["paper_id"]
    conclusion = v.claim_uri(claim)
    argument = v.claim_argument_uri(claim)
    creation = v.act_uri("creation", claim)
    triples: list[tuple] = [
        (conclusion, RDF.type, ARGO.sentencecontent),
        (conclusion, DOC.statement_text, Literal(text)),
        (conclusion, DOC.stated_in, v.chunk_uri(chunk)),
        (conclusion, DOC.stated_in, v.paper_uri(paper)),
        (argument, RDF.type, ARGO.argument),
        (argument, ARGO.hasConclusion, conclusion),
        (argument, ARGO.iscreatedby, creation),
        (creation, RDF.type, ARGO.actofargumentcreation),
    ]
    if row.get("quote"):
        triples.append((conclusion, DOC.quote, Literal(row["quote"])))
    if row.get("extraction_id"):
        triples.append(
            (conclusion, DOC.from_extraction, v.extraction_uri(row["extraction_id"]))
        )
    premise_uris = [
        _content(triples, chunk, paper, statement, quote)
        for statement, quote in premises
        if statement
    ]
    supposition_uris = [
        _content(triples, chunk, paper, text) for text in suppositions if text
    ]
    triples.extend((argument, ARGO.hasPremise, p) for p in premise_uris)
    triples.extend((argument, ARGO.hasSupposition, s) for s in supposition_uris)

    acts = [creation]
    for act, act_class, contents in (
        (
            "affirming",
            ARGO.actofaffirming,
            premise_uris + ([conclusion] if affirmed else []),
        ),
        (
            "accepting",
            ARGO.actofaccepting,
            supposition_uris + ([] if affirmed else [conclusion]),
        ),
    ):
        if not contents:
            continue
        uri = v.act_uri(act, claim)
        acts.append(uri)
        triples.append((uri, RDF.type, act_class))
        triples.extend((uri, v.HAS_PARTICIPANT, content) for content in contents)
    return ClaimGraph(claim, paper, triples, acts)


def relation_claim(row: dict[str, Any]) -> ClaimGraph:
    """A claim of ``claims`` (a relation, or a conditional statement): its
    quote, if any, is its premise. A conditional's text is its sentence."""
    quote = row.get("quote")
    conditional = row.get("kind") == KIND_CONDITIONAL and row.get("statement")
    graph = _claim_graph(
        row["claim_id"],
        row,
        row["statement"] if conditional else relation_text(row),
        premises=[(quote, None)] if quote else [],
        suppositions=[],
        affirmed=True,
    )
    graph.link_votes = row.get("source") != SOURCE_CONDITIONAL
    return graph


def argument_claim(row: dict[str, Any]) -> ClaimGraph:
    """A pass-1 argument of ``arguments``."""
    premises = [
        (premise.get("statement"), premise.get("quote"))
        for premise in row.get("premises") or []
    ]
    suppositions = list(row.get("suppositions") or [])
    if not premises and not suppositions and row.get("quote"):
        # ARGO: an argument has at least one premise or supposition.
        premises = [(row["quote"], None)]
    graph = _claim_graph(
        make_claim_id(SOURCE_ARGUMENT, row["argument_id"]),
        row,
        row["conclusion"],
        premises=premises,
        suppositions=suppositions,
        affirmed=row.get("status") != HYPOTHESIS,
    )
    graph.own_kind = row.get("arguer")
    graph.own_citation = row.get("citation")
    return graph


# ---------------------------------------------------------------------------
# Triples that change with the data
# ---------------------------------------------------------------------------


def arguer_triples(
    claim: ClaimGraph, arguer: dict[str, Any] | None, cited_by_link: bool
) -> tuple[list[tuple], bool]:
    """The arguers of one claim, and its place in its paper's complex
    argument. Returns the triples and whether the claim is a part.

    The kind is the ``arguers`` row's (else a pass-1 argument's own), and
    ``cited`` when a link that shows says so. Names, the citation and the
    cited work come only from a row of that same kind: a stale
    ``this_paper`` row never puts the paper's authors on a cited claim.
    """
    kind = (arguer or {}).get("kind") or claim.own_kind
    if cited_by_link:
        kind = CITED
    if not kind:
        return [], False
    creation = v.act_uri("creation", claim.claim_id)
    triples: list[tuple] = [(creation, DOC.arguer_kind, Literal(kind))]
    row = arguer if arguer and arguer.get("kind") == kind else None
    citation = (row or {}).get("citation") or (
        claim.own_citation if claim.own_kind == kind else None
    )
    if kind == CITED and citation:
        triples.append((creation, DOC.citation, Literal(citation)))
    if row is not None:
        work_id = row.get("cited_work_id") if kind == CITED else None
        scope = work_id or claim.paper_id
        for author in row.get("authors") or []:
            name = (author.get("name") or "").strip()
            if not name and not author.get("author_id"):
                continue
            uri = v.author_uri(author.get("author_id"), scope, name)
            triples.append((uri, RDF.type, DOC.Author))
            if name:
                triples.append((uri, RDFS.label, Literal(name)))
            if author.get("orcid"):
                triples.append((uri, DOC.orcid, Literal(author["orcid"])))
            triples.extend((act, DOC.has_arguer, uri) for act in claim.acts)
        if work_id:
            work = v.work_uri(work_id)
            triples.extend(
                [
                    (creation, DOC.argued_in_work, work),
                    (work, RDF.type, DOC.Work),
                ]
            )
            if row.get("cited_work_title"):
                triples.append((work, RDFS.label, Literal(row["cited_work_title"])))
            if row.get("cited_work_year") is not None:
                triples.append(
                    (work, DOC.publication_year, Literal(int(row["cited_work_year"])))
                )
    if kind != THIS_PAPER:
        return triples, False
    paper_argument = v.paper_argument_uri(claim.paper_id)
    triples.extend(
        [
            (
                v.claim_argument_uri(claim.claim_id),
                ARGO.properContinuantPartOf,
                paper_argument,
            ),
            (paper_argument, RDF.type, v.ARGO_COMPLEX_ARGUMENT),
            (paper_argument, DOC.argument_of_paper, v.paper_uri(claim.paper_id)),
        ]
    )
    return triples, True


def link_triples(link: dict[str, Any]) -> list[tuple]:
    """One judged link: the ARGO link between the two claims, in its
    direction, and the judgement that gives it."""
    a, b = v.claim_uri(link["claim_a_id"]), v.claim_uri(link["claim_b_id"])
    name = link["argo_name"]
    if name not in ARGO_LINKS or link["direction"] not in DIRECTIONS:
        raise ValueError(
            f"Link {link['link_id']}: {name!r} {link['direction']!r} is not an ARGO link"
        )
    forward, backward = DIRECTIONS[link["direction"]]
    triples: list[tuple] = []
    if forward:
        triples.append((a, ARGO[name], b))
    if backward:
        triples.append((b, ARGO[name], a))
    judgement = v.judgement_uri(link["judgement_id"])
    triples.extend(
        [
            (judgement, RDF.type, DOC.LinkJudgement),
            (judgement, DOC.claim_a, a),
            (judgement, DOC.claim_b, b),
            (judgement, DOC.link_name, Literal(name)),
            (judgement, DOC.link_direction, Literal(link["direction"])),
            (judgement, DOC.judged_by_model, Literal(link["model_id"])),
            (judgement, DOC.judged_with_prompt, Literal(link["prompt_id"])),
            (judgement, DOC.match_score, Literal(float(link["match_score"]))),
        ]
    )
    for column, predicate in (
        ("match_method", DOC.match_method),
        ("subject_match", DOC.subject_match),
        ("target_match", DOC.target_match),
    ):
        if link.get(column):
            triples.append((judgement, predicate, Literal(link[column])))
    return triples


def changing_triples(
    claims: dict[str, ClaimGraph],
    arguers: dict[str, dict[str, Any]],
    links: list[dict[str, Any]],
    report: ArgoReport,
) -> set[tuple]:
    shown = [
        link
        for link in links
        if link["claim_a_id"] in claims and link["claim_b_id"] in claims
    ]
    report.links = len(shown)
    report.links_skipped = len(links) - len(shown)
    cited = {
        link[f"claim_{side}_id"]
        for link in shown
        for side in ("a", "b")
        if link.get(f"arguer_{side}") == CITED
        and claims[link[f"claim_{side}_id"]].link_votes
    }
    triples: set[tuple] = set()
    for claim in claims.values():
        found, part = arguer_triples(
            claim, arguers.get(claim.claim_id), claim.claim_id in cited
        )
        triples.update(found)
        report.paper_parts += part
    for link in shown:
        triples.update(link_triples(link))
    return triples


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _term_key(term: Any) -> Any:
    """A term as the comparison sees it: a number by its value, since a store
    can give back another lexical form ("0.8" and "8.0E-1")."""
    if isinstance(term, Literal) and term.datatype in _NUMERIC:
        return ("number", term.toPython())
    return term


def _key(triple: tuple) -> tuple:
    return tuple(_term_key(term) for term in triple)


def _batches(triples: Iterable[tuple], size: int) -> Iterable[list[tuple]]:
    ordered = sorted(triples, key=lambda t: tuple(term.n3() for term in t))
    for start in range(0, len(ordered), size):
        yield ordered[start : start + size]


def sync_graph(
    store: GraphStore,
    graph_uri: str,
    wanted: set[tuple],
    held: set[tuple],
    *,
    dry_run: bool = False,
    batch_size: int = TRIPLE_BATCH,
) -> tuple[int, int]:
    """Make the part of ``graph_uri`` that ``held`` holds equal to
    ``wanted``: remove what is held and not wanted, then insert what is
    wanted and not held. Returns (inserted, removed)."""
    want = {_key(t): t for t in wanted}
    have = {_key(t): t for t in held}
    insert = [want[k] for k in want.keys() - have.keys()]
    remove = [have[k] for k in have.keys() - want.keys()]
    if not dry_run:
        for batch in _batches(remove, batch_size):
            store.remove(graph_uri, batch)
        for batch in _batches(insert, batch_size):
            store.insert(graph_uri, batch)
    return len(insert), len(remove)


def project_argo(
    *,
    reader: ArgumentGraphReader,
    store: GraphStore,
    ledger: ProjectionLedger,
    prompt_ids: Sequence[str],
    min_match_score: float,
    dry_run: bool = False,
    claim_batch: int = CLAIM_BATCH,
    triple_batch: int = TRIPLE_BATCH,
    log: Callable[[str], None] = lambda message: None,
) -> ArgoReport:
    """Project the claims, arguments, arguers and links of the datasets into
    the ``arguments`` graph, then rebuild ``arguments-inferred`` from the
    blueprint rules. ``prompt_ids`` (the current pair prompts) and
    ``min_match_score`` choose the links that show, as the Disagreements
    search does."""
    report = ArgoReport(dry_run=dry_run)
    graphs = [relation_claim(row) for row in reader.claims()]
    graphs += [argument_claim(row) for row in reader.arguments()]
    claims = {graph.claim_id: graph for graph in graphs}
    report.claims = len(claims)

    graph_uri = str(v.ARGUMENTS_GRAPH)
    done = ledger.projected_keys(TARGET)
    outstanding = [claims[key] for key in sorted(claims.keys() - done)]
    report.already_projected = len(claims) - len(outstanding)
    log(
        f"ARGO graph: {len(outstanding)} claims to write, {report.already_projected} written"
    )
    for start in range(0, len(outstanding), claim_batch):
        batch = outstanding[start : start + claim_batch]
        if not dry_run:
            store.insert(graph_uri, [t for claim in batch for t in claim.triples])
            ledger.record(TARGET, [claim.claim_id for claim in batch])
        report.projected += len(batch)

    arguers = {row["claim_id"]: row for row in reader.arguers()}
    links = reader.links(prompt_ids, min_match_score)
    wanted = changing_triples(claims, arguers, links, report)
    report.changed_inserted, report.changed_removed = sync_graph(
        store,
        graph_uri,
        wanted,
        store.construct(CHANGING_QUERY),
        dry_run=dry_run,
        batch_size=triple_batch,
    )
    log(
        f"ARGO graph: {report.links} links, {report.paper_parts} paper parts; "
        f"{report.changed_inserted} triples in, {report.changed_removed} out"
    )

    inferred: set[tuple] = set()
    for name, query in RULES.items():
        found = store.construct(query)
        report.rules[name] = len(found)
        inferred |= found
    report.inferred = len(inferred)
    report.inferred_inserted, report.inferred_removed = sync_graph(
        store,
        str(v.ARGUMENTS_INFERRED_GRAPH),
        inferred,
        store.construct(INFERRED_QUERY),
        dry_run=dry_run,
        batch_size=triple_batch,
    )
    log(
        f"ARGO inferred: {report.inferred} triples; "
        f"{report.inferred_inserted} in, {report.inferred_removed} out"
    )
    return report


def paper_links(store: GraphStore) -> list[dict[str, str]]:
    """The links between the complex arguments of two papers, as paper ids
    and the ARGO local name."""
    paper = f"{v.URN}:paper:"
    return [
        {
            "paper_b": str(paper_b).removeprefix(paper),
            "link": str(link).removeprefix(str(ARGO)),
            "paper_a": str(paper_a).removeprefix(paper),
        }
        for paper_b, link, paper_a in store.select(PAPER_LINKS)
    ]
