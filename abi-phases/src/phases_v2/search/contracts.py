"""Reusable port-contract checks.

Any concrete :class:`ISemanticIndexPort` / :class:`IExtractedItemsPort`
implementation can be validated against these, given a store seeded with the
canonical fixture below. Real adapter tests seed their backing store with
:func:`canonical_items` and then call the ``assert_*`` helpers.
"""

from __future__ import annotations

from phases_v2.search.interfaces import IExtractedItemsPort, ISemanticIndexPort
from phases_v2.search.models import ItemLocation

CANONICAL_QUERY = "solitude and stress"


def canonical_items():
    """The fixture every adapter contract test should seed.

    Imported lazily by callers; returns ``FakeItem``-shaped records that real
    adapters translate into their own storage rows.
    """
    from phases_v2.search.fakes import FakeItem

    return [
        FakeItem(
            "item-effects",
            "Solitude reduces stress.",
            ItemLocation(
                prompt_id="prompt-effects-hash",
                prompt_name="solitude_effects",
                model_id="openai/gpt-5-mini",
                chunk_id="chunk-1",
                chunk_seq=1,
                chunk_text="In several studies solitude reduces stress.",
                paper_id="paper-a",
                paper_name="a.pdf",
            ),
            similarity=0.91,
        ),
        FakeItem(
            "item-causes",
            "Isolation increases loneliness.",
            ItemLocation(
                prompt_id="prompt-causes-hash",
                prompt_name="solitude_causes",
                model_id="openai/gpt-5-mini",
                chunk_id="chunk-2",
                chunk_seq=2,
                chunk_text="Prolonged isolation increases loneliness over time.",
                paper_id="paper-b",
                paper_name="b.pdf",
            ),
            similarity=0.55,
        ),
    ]


def assert_semantic_index_contract(index: ISemanticIndexPort) -> None:
    results = index.search(CANONICAL_QUERY, k=10)
    assert results, "semantic search returned no results for the canonical query"

    ids = [r.item_id for r in results]
    assert "item-effects" in ids
    for r in results:
        assert r.item_id, "every match must carry an item_id"
        assert isinstance(r.score, float)

    # k is an upper bound.
    assert len(index.search(CANONICAL_QUERY, k=1)) <= 1

    # Threshold filters low-similarity hits.
    high = index.search(CANONICAL_QUERY, k=10, score_threshold=0.9)
    assert all(r.score >= 0.9 for r in high)


def assert_extracted_items_contract(items: IExtractedItemsPort) -> None:
    # resolve_locations
    locs = items.resolve_locations(["item-effects", "item-causes", "missing"])
    assert "missing" not in locs
    effects = locs["item-effects"]
    assert effects.prompt_name == "solitude_effects"
    assert effects.chunk_seq == 1
    assert effects.paper_name == "a.pdf"
    assert effects.chunk_text

    # keyword_search: all tokens required (case-insensitive)
    hits = items.keyword_search(["solitude", "stress"], prompts=None, limit=10)
    assert [h[0] for h in hits] == ["item-effects"]

    none = items.keyword_search(["loneliness", "stress"], prompts=None, limit=10)
    assert none == []

    # keyword_search: prompt facet
    only_causes = items.keyword_search(
        ["isolation"], prompts=["solitude_causes"], limit=10
    )
    assert [h[0] for h in only_causes] == ["item-causes"]
    assert (
        items.keyword_search(["isolation"], prompts=["solitude_effects"], limit=10)
        == []
    )

    # list_prompts
    assert set(items.list_prompts()) >= {"solitude_causes", "solitude_effects"}


# -- the Disagreements search --------------------------------------------

#: The pair prompt whose links the canonical rows hold, and an older one.
LINKS_PROMPT = "pair_judgement_current"
OLD_LINKS_PROMPT = "pair_judgement_older"
#: The current pair prompt of the pairs with a conditional or a statement.
MIXED_LINKS_PROMPT = "pair_judgement_mixed_current"
LINKS_MODEL = "openai/gpt-4.1-mini"
#: The lowest match score of a link that shows, for the canonical rows.
LINKS_MIN_MATCH_SCORE = 0.4
#: The ends of the canonical claims, by id.
CANONICAL_ENDS = {
    "end-alone": "spending time alone",
    "end-lonely": "loneliness",
    "end-quiet": "spending quiet time alone",
    "end-stress": "stress",
    "end-wellbeing": "well-being",
}


def _claim(key, paper, subject, direction, target, quote, chunk):
    return {
        "claim_id": key,
        "source": "relation",
        "source_id": f"relation-{key}",
        "paper_id": paper,
        "chunk_id": chunk,
        "extraction_id": f"extraction-{key}",
        "model_id": LINKS_MODEL,
        "prompt_id": "probabilistic_processes_x",
        "subject_text": subject,
        "participant_text": "person",
        "target_text": f"experiencing {target}" if target == "loneliness" else target,
        "direction": direction,
        "subject_end_id": {
            "spending time alone": "end-alone",
            "spending quiet time alone": "end-quiet",
            "stress": "end-stress",
        }[subject],
        "target_end_id": {
            "loneliness": "end-lonely",
            "well-being": "end-wellbeing",
            "stress": "end-stress",
        }[target],
        "normalized_direction": direction,
        "quote": quote,
        "normalizer_id": "normalizer_x",
    }


def _link(key, a, b, link, score, arguers=("this_paper", "this_paper"), **extra):
    claims = {c["claim_id"]: c for c in (*_CLAIMS, *_SOURCE_CLAIMS)}
    first, second = claims[a], claims[b]
    return {
        "link_id": f"link-{key}",
        "judgement_id": f"judgement-{key}",
        "argo_name": link,
        "direction": "both",
        "match_method": "embedding_knn",
        "match_score": score,
        "pair_id": f"pair-{key}",
        "rule_id": "claim_pairs_x",
        "model_id": LINKS_MODEL,
        "prompt_id": LINKS_PROMPT,
        "claim_a_id": a,
        "claim_b_id": b,
        "paper_a_id": first["paper_id"],
        "paper_b_id": second["paper_id"],
        "chunk_a_id": first["chunk_id"],
        "chunk_b_id": second["chunk_id"],
        "quote_a": first["quote"],
        "quote_b": second["quote"],
        "arguer_a": arguers[0],
        "arguer_b": arguers[1],
        "subject_match": "same",
        "target_match": "same",
        "linked_at": None,
    } | extra


_CLAIMS = [
    _claim(
        "claim-1",
        "paper-1",
        "spending time alone",
        "increases",
        "loneliness",
        "Time alone made them lonely.",
        "chunk-1",
    ),
    _claim(
        "claim-2",
        "paper-2",
        "spending quiet time alone",
        "decreases",
        "loneliness",
        "Quiet time alone eased loneliness.",
        "chunk-2",
    ),
    _claim(
        "claim-3",
        "paper-2",
        "spending time alone",
        "increases",
        "loneliness",
        "Being alone can of course induce loneliness[27][,][28]",
        "chunk-2",
    ),
    _claim(
        "claim-4",
        "paper-3",
        "stress",
        "decreases",
        "well-being",
        "Stress lowered well-being.",
        "chunk-3",
    ),
    _claim(
        "claim-5",
        "paper-1",
        "stress",
        "increases",
        "well-being",
        "Stress raised well-being.",
        "chunk-1",
    ),
]


def _arguer(key, kind, method, names, **extra):
    """An ``arguers`` row of one canonical claim."""
    claim = {c["claim_id"]: c for c in _CLAIMS}[key]
    authors = [
        {"name": n, "author_id": None, "orcid": None}
        for n in (names or "").split("; ")
        if n
    ]
    return {
        "claim_id": key,
        "source": "relation",
        "source_id": claim["source_id"],
        "paper_id": claim["paper_id"],
        "chunk_id": claim["chunk_id"],
        "model_id": LINKS_MODEL,
        "kind": kind,
        "kind_from": "pair_judgements",
        "authors": authors,
        "author_names": names,
        "method": method,
        "resolver": "arguers_x",
        "digest": f"digest-{key}",
    } | extra


def canonical_link_rows() -> dict[str, list[dict]]:
    """The datasets every links-port contract test seeds: three papers,
    five claims, and the links of two pair prompts.

    - ``link-undermines`` (0.95): paper 1's claim against paper 2's.
    - ``link-cited`` (0.90): paper 1's claim supported by a claim that paper 2
      only reports (``cited``).
    - ``link-stress`` (0.80): two claims on stress, in papers 3 and 1.
    - ``link-echo`` (0.50): paper 2's cited claim again, with paper 3's;
      this judgement calls it ``this_paper``, but it stays ``cited``.
    - ``link-old``: the same claims as ``link-undermines``, judged by an
      older pair prompt: never shown.

    The ``arguers`` rows (#1263) name the arguers of three claims: claim 1,
    its paper's authors from OpenAlex; claim 3, cited, "[27][,][28]", with no
    names (a numbered citation); claim 4, its paper's authors from PubMed.
    Claims 2 and 5 have no row: their arguer comes from the links.

    Four more rows of ``claim_links`` are never links, and their arguers
    must not count (each would mark a shown claim ``cited``):

    - ``link-low`` (0.30): below :data:`LINKS_MIN_MATCH_SCORE`.
    - ``link-stale`` (0.97): its judgement now gives no link.
    - ``link-changed`` (0.96): its judgement now gives another link type.
    - ``link-orphan`` (0.98): one of its claims is no longer in ``claims``.
    """
    cited = ("cited", "cited")
    links = [
        _link("undermines", "claim-1", "claim-2", "undermines", 0.95),
        _link("cited", "claim-1", "claim-3", "supports", 0.9, ("this_paper", "cited")),
        _link("stress", "claim-4", "claim-5", "contradicts", 0.8),
        _link("echo", "claim-3", "claim-4", "supports", 0.5),
        _link(
            "old",
            "claim-1",
            "claim-2",
            "contradicts",
            0.99,
            prompt_id=OLD_LINKS_PROMPT,
        ),
        _link("low", "claim-2", "claim-4", "supports", 0.3, cited),
        _link("stale", "claim-1", "claim-5", "supports", 0.97, cited),
        _link("changed", "claim-2", "claim-5", "supports", 0.96, cited),
        _link("orphan", "claim-4", "claim-1", "contradicts", 0.98, cited)
        | {"claim_b_id": "claim-gone"},
    ]
    # What the judgements say now, where it differs from the link row.
    judged = {
        "link-stale": ("succeeded", "none"),
        "link-changed": ("succeeded", "contradicts"),
    }
    return {
        "arguers": [
            _arguer("claim-1", "this_paper", "openalex", "Ann Smith; Bo Lee"),
            _arguer(
                "claim-3",
                "cited",
                "unresolved",
                None,
                citation="[27][,][28]",
                unresolved_reason="numbered",
            ),
            _arguer("claim-4", "this_paper", "pubmed", "Lin M"),
        ],
        "papers": [
            {
                "paper_id": "paper-1",
                "file_name": "alone.pdf",
                "storage_prefix": "phases_v2",
                "storage_key": "solitude/alone.pdf",
                "content_sha256": "sha-1",
            },
            {
                "paper_id": "paper-2",
                "file_name": "sha-2.pdf",
                "storage_prefix": "pubmed/papers",
                "storage_key": "PMC2/sha-2.pdf",
                "content_sha256": "sha-2",
            },
            {
                "paper_id": "paper-3",
                "file_name": "stress.pdf",
                "storage_prefix": "phases_v2",
                "storage_key": "gero/stress.pdf",
                "content_sha256": "sha-3",
            },
        ],
        "chunks": [
            {
                "chunk_id": f"chunk-{n}",
                "paper_id": f"paper-{n}",
                "seq": n,
                "text": f"Chunk {n}.",
            }
            for n in (1, 2, 3)
        ],
        "claims": list(_CLAIMS),
        "claim_ends": [
            {"end_id": key, "text": text} for key, text in CANONICAL_ENDS.items()
        ],
        "claim_links": links,
        "pair_judgements": [
            {
                "judgement_id": link["judgement_id"],
                "claim_a_id": link["claim_a_id"],
                "claim_b_id": link["claim_b_id"],
                "model_id": LINKS_MODEL,
                "prompt_id": link["prompt_id"],
                "status": judged.get(link["link_id"], ("succeeded",))[0],
                "reason": f"Reason for {link['link_id']}.",
                "link": judged.get(link["link_id"], (None, link["argo_name"]))[1],
            }
            for link in links
        ],
    }


def fake_claim_links(
    rows: dict[str, list[dict]],
    prompt_id: str | tuple[str, ...] = LINKS_PROMPT,
    min_match_score: float = LINKS_MIN_MATCH_SCORE,
):
    """A :class:`FakeClaimLinks` holding the links that ``rows`` hold, chosen
    and joined as the dataset adapter does (no PubMed tables: no title, no
    PMID)."""
    from phases_v2.search.fakes import FakeClaimLinks, FakeLink
    from phases_v2.search.models import LinkHit
    from phases_v2.search.paths import source_folder

    papers = {row["paper_id"]: row for row in rows["papers"]}
    chunks = {row["chunk_id"]: row for row in rows["chunks"]}
    claims = {row["claim_id"]: row for row in rows["claims"]}
    ends = {row["end_id"]: row["text"] for row in rows["claim_ends"]}
    judgements = {row["judgement_id"]: row for row in rows["pair_judgements"]}
    reasons = {key: row["reason"] for key, row in judgements.items()}

    prompt_ids = (prompt_id,) if isinstance(prompt_id, str) else tuple(prompt_id)

    def shown(link) -> bool:
        judgement = judgements.get(link["judgement_id"], {})
        return (
            link["prompt_id"] in prompt_ids
            and link["match_score"] >= min_match_score
            and judgement.get("status") == "succeeded"
            and judgement.get("link") == link["argo_name"]
            and link["claim_a_id"] in claims
            and link["claim_b_id"] in claims
        )

    links = [link for link in rows["claim_links"] if shown(link)]
    # One arguer per claim: cited when its arguers row or a link that shows
    # says so; else the row's kind; else the links' answer. The links'
    # answer does not count for a conditional statement: it has no quote.
    votes: dict[str, set] = {}
    for link in links:
        for side in ("a", "b"):
            key = link[f"claim_{side}_id"]
            found = votes.setdefault(key, set())
            if claims[key].get("source") != "conditional":
                found.add(link[f"arguer_{side}"])
    stored = {row["claim_id"]: row for row in rows.get("arguers", [])}
    arguer = {}
    named: dict[str, dict] = {}
    for claim, found in votes.items():
        kind = stored.get(claim, {}).get("kind")
        arguer[claim] = (
            "cited"
            if "cited" in found or kind == "cited"
            else kind or ("this_paper" if "this_paper" in found else "unattributed")
        )
        row = stored.get(claim) if arguer[claim] == kind else None
        cited = row if row and kind == "cited" else {}
        named[claim] = {
            "authors": (row or {}).get("author_names"),
            "arguer_method": (row or {}).get("method"),
            "citation": cited.get("citation"),
            "cited_work_id": cited.get("cited_work_id"),
            "cited_work_title": cited.get("cited_work_title"),
            "cited_work_year": cited.get("cited_work_year"),
        }
    out = []
    for link in links:
        sides: dict = {}
        four: dict[str, str] = {}
        for side in ("a", "b"):
            claim = claims[link[f"claim_{side}_id"]]
            paper = papers.get(link[f"paper_{side}_id"], {})
            chunk = chunks.get(link[f"chunk_{side}_id"], {})
            for end in (claim["subject_end_id"], claim["target_end_id"]):
                if end is not None:  # a statement has one end
                    four[end] = ends[end]
            sides |= {
                f"{side}_claim_id": claim["claim_id"],
                f"{side}_source": claim["source"],
                f"{side}_kind": claim.get("kind") or "effect",
                f"{side}_statement": claim.get("statement"),
                f"{side}_subject": claim["subject_text"],
                f"{side}_direction": claim["direction"],
                f"{side}_target": claim["target_text"],
                f"{side}_participant": claim["participant_text"],
                f"{side}_subject_end": ends[claim["subject_end_id"]],
                f"{side}_target_end": ends.get(claim["target_end_id"]),
                f"{side}_quote": link[f"quote_{side}"],
                f"{side}_arguer": arguer[claim["claim_id"]],
                **{
                    f"{side}_{name}": value
                    for name, value in named[claim["claim_id"]].items()
                },
                f"{side}_paper_id": link[f"paper_{side}_id"],
                f"{side}_paper_name": paper.get("file_name"),
                f"{side}_source_path": source_folder(
                    paper.get("storage_prefix"), paper.get("storage_key")
                ),
                f"{side}_chunk_id": link[f"chunk_{side}_id"],
                f"{side}_chunk_seq": chunk.get("seq"),
                f"{side}_chunk_text": chunk.get("text"),
            }
        hit = LinkHit(
            link_id=link["link_id"],
            link=link["argo_name"],
            link_direction=link["direction"],
            match_method=link["match_method"],
            match_score=link["match_score"],
            model_id=link["model_id"],
            prompt_id=link["prompt_id"],
            judgement_id=link["judgement_id"],
            reason=reasons.get(link["judgement_id"]),
            subject_match=link["subject_match"],
            target_match=link["target_match"],
            **sides,
        )
        out.append(FakeLink(hit, four))
    return FakeClaimLinks(out)


def assert_claim_links_contract(port) -> None:
    """``port`` holds :func:`canonical_link_rows`, for :data:`LINKS_PROMPT`
    and :data:`LINKS_MIN_MATCH_SCORE`."""
    from phases_v2.search.models import LinkQuery

    def ids(query, limit=10, offset=0):
        hits, total = port.links_page(query, limit, offset)
        return [h.link_id for h in hits], total

    # An empty query lists every link of the prompt, best match score first.
    # Never a row below the minimum match score, a row whose judgement no
    # longer gives this link, or a row with a missing claim.
    every = LinkQuery(matches_all=True)
    assert ids(every) == (
        ["link-undermines", "link-cited", "link-stress", "link-echo"],
        4,
    )
    # Pages: the same order, cut.
    assert ids(every, 2, 0) == (["link-undermines", "link-cited"], 4)
    assert ids(every, 2, 2) == (["link-stress", "link-echo"], 4)

    # Words: every token in one end, quoted phrases as whole words.
    assert ids(LinkQuery(tokens=("loneliness",))) == (
        ["link-undermines", "link-cited", "link-echo"],
        3,
    )
    assert ids(LinkQuery(tokens=("time", "alone"))) == (
        ["link-undermines", "link-cited", "link-echo"],
        3,
    )
    # "quie" is part of a word, not a whole word.
    assert ids(LinkQuery(tokens=("quie",))) == (["link-undermines"], 1)
    assert ids(LinkQuery(tokens=('"quie"',))) == ([], 0)
    assert ids(LinkQuery(tokens=('"quiet  time"',))) == (["link-undermines"], 1)
    assert ids(LinkQuery(tokens=("alone", "stress"))) == ([], 0)
    assert ids(LinkQuery(tokens=("well",))) == (["link-stress", "link-echo"], 2)

    # Meaning: the ends near the query; the nearest end of a link scores it.
    hits, total = port.links_page(
        LinkQuery(end_scores=(("end-wellbeing", 0.7), ("end-quiet", 0.65))), 10, 0
    )
    # Equal query scores: the higher match score first.
    assert [(h.link_id, h.query_score, h.query_match) for h in hits] == [
        ("link-stress", 0.7, "meaning"),
        ("link-echo", 0.7, "meaning"),
        ("link-undermines", 0.65, "meaning"),
    ]
    # Words come before meaning.
    hits, _ = port.links_page(
        LinkQuery(tokens=("stress",), end_scores=(("end-quiet", 0.9),)), 10, 0
    )
    assert [(h.link_id, h.query_match) for h in hits] == [
        ("link-stress", "words"),
        ("link-echo", "words"),
        ("link-undermines", "meaning"),
    ]
    hits, _ = port.links_page(
        LinkQuery(tokens=("quiet",), end_scores=(("end-quiet", 0.9),)), 10, 0
    )
    assert [(h.link_id, h.query_score, h.query_match) for h in hits] == [
        ("link-undermines", 0.9, "words and meaning")
    ]
    # Nothing to match.
    assert ids(LinkQuery()) == ([], 0)
    # A query reads the same links as an empty query: claim 5's ends match
    # link-stale and link-changed by words and by meaning, but they are not
    # links.
    assert ids(LinkQuery(tokens=("stress",), end_scores=(("end-stress", 0.9),))) == (
        ["link-stress", "link-echo"],
        2,
    )

    # Filters.
    assert ids(LinkQuery(matches_all=True, links=("supports", "undermines"))) == (
        ["link-undermines", "link-cited", "link-echo"],
        3,
    )
    # Every claim of a link must have one of the arguers. Claim 3 is cited in
    # link-cited, so link-echo is not a link between the papers' own claims.
    assert ids(LinkQuery(matches_all=True, arguers=("this_paper",))) == (
        ["link-undermines", "link-stress"],
        2,
    )
    assert ids(LinkQuery(matches_all=True, arguers=("cited",))) == ([], 0)
    assert ids(LinkQuery(matches_all=True, arguers=("cited", "this_paper")))[1] == 4
    assert ids(LinkQuery(matches_all=True, models=("openai/gpt-5-mini",))) == ([], 0)
    assert ids(LinkQuery(matches_all=True, models=(LINKS_MODEL,)))[1] == 4
    # Both papers of a link must be in scope.
    assert ids(LinkQuery(matches_all=True, papers=("paper-1", "paper-2"))) == (
        ["link-undermines", "link-cited"],
        2,
    )
    assert ids(LinkQuery(matches_all=True, papers=("paper-1",))) == ([], 0)
    assert ids(LinkQuery(matches_all=True, papers=())) == ([], 0)

    # Each result: both claims, their papers, chunks and arguers.
    supports = port.links_page(LinkQuery(matches_all=True, links=("supports",)), 10, 0)
    [cited, echo] = supports[0]
    # A claim that one link marks cited is cited in every link.
    assert (echo.link_id, echo.a_claim_id, echo.a_arguer) == (
        "link-echo",
        "claim-3",
        "cited",
    )
    assert cited.link == "supports"
    assert cited.reason == "Reason for link-cited."
    assert (cited.model_id, cited.prompt_id) == (LINKS_MODEL, LINKS_PROMPT)
    assert (cited.a_arguer, cited.b_arguer) == ("this_paper", "cited")
    assert cited.b_quote == "Being alone can of course induce loneliness[27][,][28]"
    assert (cited.a_subject, cited.a_direction, cited.a_target) == (
        "spending time alone",
        "increases",
        "experiencing loneliness",
    )
    assert (cited.a_subject_end, cited.a_target_end) == (
        "spending time alone",
        "loneliness",
    )
    assert cited.a_participant == "person"
    # The arguers: claim 1's paper's authors; claim 3 is cited, with its
    # citation and no names; claim 5 has no arguers row.
    assert (cited.a_authors, cited.a_arguer_method) == ("Ann Smith; Bo Lee", "openalex")
    assert (cited.b_authors, cited.b_arguer_method) == (None, "unresolved")
    assert cited.b_citation == "[27][,][28]" and cited.b_cited_work_id is None
    assert cited.a_citation is None
    assert (echo.b_authors, echo.b_arguer_method) == ("Lin M", "pubmed")
    [stress] = port.links_page(
        LinkQuery(matches_all=True, links=("contradicts",)), 10, 0
    )[0]
    assert (stress.b_claim_id, stress.b_arguer, stress.b_authors) == (
        "claim-5",
        "this_paper",
        None,
    )
    assert (cited.a_paper_id, cited.a_paper_name) == ("paper-1", "alone.pdf")
    assert cited.a_source_path == "phases_v2/solitude"
    assert cited.b_source_path == "pubmed/papers/PMC2"
    assert (cited.b_chunk_id, cited.b_chunk_seq, cited.b_chunk_text) == (
        "chunk-2",
        2,
        "Chunk 2.",
    )


# -- claims of the other sources (#1265) -------------------------------------

SOURCE_ENDS = {
    "end-cond-subject": "adults spend time alone",
    "end-cond-target": "adults feel loneliness",
    "end-restorative": "solitude can be restorative",
}


def _source_claim(key, paper, source, kind, chunk, **values):
    return {
        "claim_id": key,
        "source": source,
        "source_id": f"{source}-{key}",
        "paper_id": paper,
        "chunk_id": chunk,
        "extraction_id": f"extraction-{key}",
        "model_id": LINKS_MODEL,
        "prompt_id": f"{source}_x",
        "participant_text": None,
        "normalized_direction": values.get("direction"),
        "normalizer_id": "normalizer_x",
        "kind": kind,
    } | values


_SOURCE_CLAIMS = [
    # A pass-1 argument that states an effect.
    _source_claim(
        "claim-6", "paper-3", "argument", "effect", "chunk-3",
        subject_text="spending time alone", direction="increases",
        target_text="loneliness", subject_end_id="end-alone",
        target_end_id="end-lonely", quote="We found that time alone raised loneliness.",
        statement="Time alone increases loneliness.",
    ),
    # A conditional statement: no quote.
    _source_claim(
        "claim-7", "paper-3", "conditional", "conditional", "chunk-3",
        subject_text="adults spend time alone", direction="if-then",
        target_text="adults feel loneliness", subject_end_id="end-cond-subject",
        target_end_id="end-cond-target", quote=None,
        statement="If adults spend time alone, then adults feel loneliness.",
    ),
    # Two statements: one end each.
    _source_claim(
        "claim-8", "paper-1", "argument", "statement", "chunk-1",
        subject_text="Solitude can be restorative.", direction=None,
        target_text=None, subject_end_id="end-restorative", target_end_id=None,
        quote="Solitude can be restorative.", statement="Solitude can be restorative.",
    ),
    _source_claim(
        "claim-9", "paper-2", "argument", "statement", "chunk-2",
        subject_text="Solitude can be restorative.", direction=None,
        target_text=None, subject_end_id="end-restorative", target_end_id=None,
        quote="Time alone restores.", statement="Solitude can be restorative.",
    ),
]  # fmt: skip


def source_link_rows() -> dict[str, list[dict]]:
    """:func:`canonical_link_rows` and the claims of the other sources:

    - ``link-argument`` (0.93): paper 1's relation supported by paper 3's
      pass-1 argument (pair prompt :data:`LINKS_PROMPT`: two effects).
    - ``link-conditional`` (0.91): paper 1's relation and paper 3's
      conditional statement (:data:`MIXED_LINKS_PROMPT`). Its judgement
      calls the conditional ``cited``: that answer does not count, the
      conditional has no quote. It is ``unattributed``.
    - ``link-statements`` (0.88): two statements, one end each.
    """
    rows = canonical_link_rows()
    links = [
        _link("argument", "claim-1", "claim-6", "supports", 0.93),
        _link("conditional", "claim-1", "claim-7", "supports", 0.91,
              ("this_paper", "cited"), prompt_id=MIXED_LINKS_PROMPT),
        _link("statements", "claim-8", "claim-9", "supports", 0.88,
              prompt_id=MIXED_LINKS_PROMPT),
    ]  # fmt: skip
    rows["claims"] = [*rows["claims"], *_SOURCE_CLAIMS]
    rows["claim_ends"] = [
        *rows["claim_ends"],
        *({"end_id": key, "text": text} for key, text in SOURCE_ENDS.items()),
    ]
    rows["claim_links"] = [*rows["claim_links"], *links]
    rows["pair_judgements"] = [
        *rows["pair_judgements"],
        *(
            {
                "judgement_id": link["judgement_id"],
                "claim_a_id": link["claim_a_id"],
                "claim_b_id": link["claim_b_id"],
                "model_id": LINKS_MODEL,
                "prompt_id": link["prompt_id"],
                "status": "succeeded",
                "reason": f"Reason for {link['link_id']}.",
                "link": link["argo_name"],
            }
            for link in links
        ),
    ]
    rows["arguers"] = [
        *rows["arguers"],
        {
            "claim_id": "claim-7",
            "source": "conditional",
            "source_id": "conditional-claim-7",
            "paper_id": "paper-3",
            "chunk_id": "chunk-3",
            "model_id": LINKS_MODEL,
            "kind": "unattributed",
            "kind_from": "conditional_statement",
            "authors": [],
            "author_names": None,
            "method": "unresolved",
            "unresolved_reason": "no_quote",
            "resolver": "arguers_x",
            "digest": "digest-claim-7",
        },
    ]
    return rows


def assert_source_links_contract(port) -> None:
    """``port`` holds :func:`source_link_rows`, for :data:`LINKS_PROMPT` and
    :data:`MIXED_LINKS_PROMPT`, and :data:`LINKS_MIN_MATCH_SCORE`."""
    from phases_v2.search.models import LinkQuery

    def hits(query):
        found, total = port.links_page(query, 20, 0)
        assert total == len(found)
        return {h.link_id: h for h in found}

    every = hits(LinkQuery(matches_all=True))
    assert set(every) == {
        "link-undermines", "link-cited", "link-stress", "link-echo",
        "link-argument", "link-conditional", "link-statements",
    }  # fmt: skip
    argument = every["link-argument"]
    assert (argument.a_source, argument.b_source) == ("relation", "argument")
    assert (argument.a_kind, argument.b_kind) == ("effect", "effect")
    assert argument.a_statement is None
    assert argument.b_statement == "Time alone increases loneliness."
    assert argument.prompt_id == LINKS_PROMPT

    conditional = every["link-conditional"]
    assert (conditional.b_source, conditional.b_kind) == ("conditional", "conditional")
    assert conditional.b_direction == "if-then" and conditional.b_quote is None
    assert conditional.b_statement.startswith("If adults spend time alone")
    # The link says cited, but a conditional has no quote: unattributed.
    assert conditional.b_arguer == "unattributed"
    assert conditional.a_arguer == "this_paper"
    assert conditional.prompt_id == MIXED_LINKS_PROMPT

    statements = every["link-statements"]
    assert (statements.a_kind, statements.b_kind) == ("statement", "statement")
    assert statements.a_target is None and statements.a_target_end is None
    assert statements.a_subject_end == "solitude can be restorative"

    # The tab finds a link between a relation and a conditional by the
    # conditional's own ends, and the statements by their one end.
    assert "link-conditional" in hits(LinkQuery(tokens=("adults",)))
    assert set(hits(LinkQuery(tokens=("restorative",)))) == {"link-statements"}
    assert set(hits(LinkQuery(end_scores=(("end-cond-target", 0.8),)))) == {
        "link-conditional"
    }
    # Who argues each claim: a filter on unattributed finds the conditional.
    assert set(hits(LinkQuery(matches_all=True, arguers=("unattributed",)))) == set()
    assert "link-conditional" in hits(
        LinkQuery(matches_all=True, arguers=("this_paper", "unattributed"))
    )
