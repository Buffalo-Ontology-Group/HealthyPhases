"""The RDF vocabulary this module projects into.

The class and property URIs are **the same ones ``phases`` uses** — the
``documents.owl#`` namespace — even though the two modules write to different
named graphs and keep separate copies of the TTL. Graphs are separate so
neither can disturb the other; vocabulary is shared so a Composer query written
against v1's shapes works against v2's graphs by changing only the GRAPH clause.

The TTL files beside this module are its own copy, so the module stays
self-sufficient. Unlike v1 nothing is generated at import time: these are the
handful of terms the projector actually emits, and a test checks each one
against the TTL rather than trusting this list.
"""

from __future__ import annotations

import rdflib

from phases_v2.identity import named_author_id

# Shared with `phases`. Changing this would fork the vocabulary.
DOC = rdflib.Namespace("http://purl.obolibrary.org/obo/phases/documents.owl#")

# This module's own graphs, distinct from v1's `phases/papers` and
# `phases/extractions`.
GRAPH_BASE = "http://ontology.naas.ai/graph/phases/v2"
PAPERS_GRAPH = rdflib.URIRef(f"{GRAPH_BASE}/papers")
EXTRACTIONS_GRAPH = rdflib.URIRef(f"{GRAPH_BASE}/extractions")

# Instance URIs. The local name is the content-addressed id, which is what
# makes re-projecting the same row produce byte-identical triples.
URN = "urn:phases:v2"


def paper_uri(paper_id: str) -> rdflib.URIRef:
    return rdflib.URIRef(f"{URN}:paper:{paper_id}")


def chunk_uri(chunk_id: str) -> rdflib.URIRef:
    return rdflib.URIRef(f"{URN}:chunk:{chunk_id}")


def extraction_uri(extraction_id: str) -> rdflib.URIRef:
    return rdflib.URIRef(f"{URN}:extraction:{extraction_id}")


def item_uri(item_id: str) -> rdflib.URIRef:
    return rdflib.URIRef(f"{URN}:item:{item_id}")


# ---------------------------------------------------------------------------
# Arguments: ARGO terms (``argo.ttl``, see ``ARGO_NOTICE.md``) and the terms
# of our own that ARGO lacks (``documents.ttl``).
# ---------------------------------------------------------------------------

#: ARGO's IRIs, as its file gives them. They are not stable, but they are
#: ARGO's: never invent one.
ARGO = rdflib.Namespace("http://www.github/argumentsontology/")
#: The one ARGO class whose IRI uses "#" and not "/".
ARGO_COMPLEX_ARGUMENT = rdflib.URIRef(
    "http://www.github/argumentsontology#complexargument"
)
OBO = rdflib.Namespace("http://purl.obolibrary.org/obo/")
#: BFO 2020 "has participant": a process (an act) and a continuant in it.
HAS_PARTICIPANT = OBO.BFO_0000057

#: Claims, arguments, arguers and the judged links between claims.
ARGUMENTS_GRAPH = rdflib.URIRef(f"{GRAPH_BASE}/arguments")
#: What the blueprint rules infer from ``ARGUMENTS_GRAPH``, rebuilt each run.
ARGUMENTS_INFERRED_GRAPH = rdflib.URIRef(f"{GRAPH_BASE}/arguments-inferred")

#: The OpenAlex IRIs of works and authors, used as they are.
OPENALEX = "https://openalex.org/"


def claim_uri(claim_id: str) -> rdflib.URIRef:
    """A claim, as an ARGO sentence content. ``claim_id`` is
    ``identity.claim_id``: a relation claim, or a pass-1 argument."""
    return rdflib.URIRef(f"{URN}:claim:{claim_id}")


def claim_argument_uri(claim_id: str) -> rdflib.URIRef:
    """The one ARGO argument whose conclusion is the claim."""
    return rdflib.URIRef(f"{URN}:argument:{claim_id}")


def act_uri(act: str, claim_id: str) -> rdflib.URIRef:
    """An act of the claim's argument: ``creation``, ``affirming`` or
    ``accepting``."""
    return rdflib.URIRef(f"{URN}:act:{act}:{claim_id}")


def content_uri(content_id: str) -> rdflib.URIRef:
    """A premise or a supposition: ``identity.content_id``."""
    return rdflib.URIRef(f"{URN}:content:{content_id}")


def paper_argument_uri(paper_id: str) -> rdflib.URIRef:
    """The complex argument of a paper: the arguments of its own claims."""
    return rdflib.URIRef(f"{URN}:paper-argument:{paper_id}")


def judgement_uri(judgement_id: str) -> rdflib.URIRef:
    return rdflib.URIRef(f"{URN}:judgement:{judgement_id}")


def work_uri(work_id: str) -> rdflib.URIRef:
    """An OpenAlex work: its OpenAlex IRI, from the IRI or the short id."""
    if work_id.startswith(("http://", "https://")):
        return rdflib.URIRef(work_id)
    return rdflib.URIRef(f"{OPENALEX}{work_id}")


def author_uri(author_id: str | None, scope: str, name: str) -> rdflib.URIRef:
    """An author: the OpenAlex IRI when known. Else a name is all there is,
    and two people can share one, so the IRI is the name within ``scope``
    (the paper or the cited work that names the author)."""
    if author_id:
        return work_uri(author_id)
    return rdflib.URIRef(f"{URN}:author:{named_author_id(scope, name)}")
