"""Content-addressed identifiers for every row the pipeline writes.

One id does four jobs: dataset primary key, vector id, the local name of an RDF
URI, and the Dagster run key for a request. That is what lets each stage be
idempotent without coordinating anything — re-running derives the same ids and
upserts over its own rows.

Every id is therefore restricted to characters that are safe in all four
places: letters, digits, underscore and hyphen.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_SHORT = 12


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _join(*parts: str) -> str:
    """Length-delimit before joining.

    Plain concatenation lets ("ab", "c") and ("a", "bc") collide. Prefixing
    each part with its length makes the encoding unambiguous whatever the
    parts contain, rather than relying on a separator they happen to avoid.
    """
    return "|".join(f"{len(part)}:{part}" for part in parts)


def _slug(value: str) -> str:
    """A readable, URI-safe stem for ids a human will read in a dataset."""
    cleaned = _UNSAFE.sub("-", value.strip()).strip("-_")
    return cleaned or "unnamed"


def paper_id(content: bytes) -> str:
    """Identity of a paper is its content, so the same file found at two
    locations is one paper and is never extracted twice."""
    return _sha256(content)


def chunker_id(name: str, version: str, params: dict[str, Any]) -> str:
    """Changing any parameter yields a new chunker, and therefore new chunks.

    That is deliberate: chunks produced under different settings are not
    interchangeable, so they must not share an identity.
    """
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    digest = _sha256(_join(name, version, canonical).encode())[:_SHORT]
    return f"{_slug(name)}_{_slug(version)}_{digest}"


def chunk_id(paper: str, chunker: str, seq: int) -> str:
    return _sha256(_join(paper, chunker, str(seq)).encode())


def prompt_id(name: str, template: str) -> str:
    """Editing a template's text produces a new id, so work done under the old
    text stays attributable to the exact text that produced it."""
    return f"{_slug(name)}_{_sha256(template.encode())[:_SHORT]}"


def prompt_sha256(template: str) -> str:
    return _sha256(template.encode())


def extraction_id(chunk: str, model: str, prompt: str) -> str:
    """The unit of work: one chunk, one model, one prompt version."""
    return _sha256(_join(chunk, model, prompt).encode())


def item_id(extraction: str, seq: int) -> str:
    return _sha256(_join(extraction, str(seq)).encode())


def normalizer_id(name: str, version: str, params: dict[str, Any]) -> str:
    """Same rule as :func:`chunker_id`: a changed word list is a new
    normalizer, so ends made under it are told apart from the earlier ones."""
    return chunker_id(name, version, params)


def claim_id(source: str, source_id: str) -> str:
    """A claim the pairing reads, named by where it comes from: a relation,
    and later a pass-1 argument or a conditional half."""
    return _sha256(_join("claim", source, source_id).encode())


def end_id(text: str) -> str:
    """One normalized subject or target text. The text alone names it, so two
    normalizers that give the same text share the end and its embedding."""
    return _sha256(_join("end", text).encode())


def candidate_rule_id(name: str, version: str, params: dict[str, Any]) -> str:
    """The rule that found a candidate pair: k, thresholds, normalizer and
    embedding model. A changed rule finds new pairs, with new ids."""
    return chunker_id(name, version, params)


def pair_id(claim_a: str, claim_b: str, rule: str) -> str:
    """Two claims under one candidate rule. The claim ids are sorted, so the
    pair has one id whichever claim found the other."""
    first, second = sorted((claim_a, claim_b))
    return _sha256(_join("pair", first, second, rule).encode())


def judgement_id(claim_a: str, claim_b: str, model: str, prompt: str) -> str:
    """The unit of work of the pair judgements: two claims, one model, one
    prompt version. The claim ids are sorted, so (B, A) is the same unit as
    (A, B); the candidate rule that found the pair is not part of it, so a
    pair that two rules find is judged once."""
    first, second = sorted((claim_a, claim_b))
    return _sha256(_join("judgement", first, second, model, prompt).encode())


def link_id(judgement: str) -> str:
    """The link one judgement gives: a judgement gives at most one."""
    return _sha256(_join("link", judgement).encode())


def content_id(chunk: str, text: str) -> str:
    """A premise or a supposition: a sentence content stated in a chunk. The
    same text in one chunk is one content, whichever argument uses it (ARGO:
    one sentence content can be a premise in several arguments)."""
    return _sha256(_join("content", chunk, " ".join(text.split())).encode())


def named_author_id(scope: str, name: str) -> str:
    """An author known by name only, within the paper or the work that names
    them: two people can share a name, so a name alone names no one."""
    return _sha256(_join("author", scope, name).encode())
