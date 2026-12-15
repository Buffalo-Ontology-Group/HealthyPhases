"""Candidate terms from a collection's "If X, then Y." statements.

Each statement is split into its antecedent X and its consequent Y. The
distinct halves are embedded one time, reduced with UMAP and clustered with
HDBSCAN: each cluster is a candidate term, and each statement is an edge from
its antecedent's cluster to its consequent's. Whole statements, with the
vectors search already has, are clustered the same way as a baseline.
``README.md`` in this package gives the method and its reasons.

The run is idempotent. Its id comes from the collection, the model, the prompt
version, the parameters and the statements it read, so the same inputs find
their succeeded run and write nothing. The halves' vectors go through the
projection's ledger, so a half is never embedded two times.

Nothing here imports an adapter: the statements, vectors, tokens, numerics
and results come through the ports in ``interfaces.py``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics import adjusted_rand_score

from phases_v2 import identity
from phases_v2.projection.interfaces import (
    Embedder,
    ProjectionLedger,
    ProjectionReport,
    VectorDoc,
    VectorSink,
)
from phases_v2.projection.vectors import PROJECTION_BATCH_SIZE, project_docs
from phases_v2.term_clustering.interfaces import (
    DOMAIN,
    FAILED,
    HALVES,
    HALVES_COLLECTION,
    HALVES_LEDGER,
    MEASUREMENT,
    METHODOLOGICAL,
    PRICE_PER_MILLION_TOKENS,
    RUNNING,
    RUNNING_TIMEOUT,
    SENTENCES,
    SENTENCES_COLLECTION,
    SUCCEEDED,
    Clusterer,
    CostAboveLimit,
    Estimate,
    Parameters,
    ResultStore,
    RunInProgress,
    RunInputs,
    Selection,
    SelectionError,
    Statement,
    StatementSource,
    TokenCounter,
    VectorReader,
)

Log = Callable[[str], None]


def _quiet(_message: str) -> None:
    return None


# --------------------------------------------------------------------------
# The split
# --------------------------------------------------------------------------

# Greedy first group: split on the LAST ", then", so an antecedent with commas
# of its own ("If A, B and C, then D") stays whole. A few statements close the
# antecedent with a dash, put the comma inside a closing quote (the quote stays
# with the antecedent), or put a comma after "then".
FORM = re.compile(
    r"^\s*If\s+(.*)[,—–]([\'\"’”]?)\s*then,?\s+(.*?)\s*\.?\s*$",
    re.IGNORECASE | re.DOTALL,
)
# Only when no comma comes before any "then" ("If X (45+) then Y"); the
# split refuses it otherwise. The split is at the FIRST "then": a consequent
# often goes on with "and then".
FORM_NO_COMMA = re.compile(
    r"^\s*If\s+(.*?)\s+then,?\s+(.*?)\s*\.?\s*$", re.IGNORECASE | re.DOTALL
)


def split_sentence(text: str) -> tuple[str, str] | None:
    """The antecedent and the consequent of "If X, then Y.", or None."""
    if m := FORM.match(text):
        antecedent, consequent = m.group(1).strip() + m.group(2), m.group(3).strip()
    elif (m := FORM_NO_COMMA.match(text)) and "," not in m.group(1):
        antecedent, consequent = m.group(1).strip(), m.group(2).strip()
    else:
        return None
    return (antecedent, consequent) if antecedent and consequent else None


def normalize_part(text: str) -> str:
    """The key that makes two spellings of a half one half: case, spacing and
    the final period are folded. The display text is kept as it is."""
    return re.sub(r"\s+", " ", text).strip().rstrip(".").casefold()


@dataclass(frozen=True)
class Conditional:
    statement: Statement
    antecedent: str
    consequent: str
    antecedent_key: str
    consequent_key: str


def parse(statements: Iterable[Statement]) -> tuple[list[Conditional], int]:
    """The statements in the "If X, then Y." form, and how many are not."""
    parsed: list[Conditional] = []
    unparsed = 0
    for statement in statements:
        halves = split_sentence(statement.text or "")
        if halves is None:
            unparsed += 1
            continue
        antecedent, consequent = halves
        parsed.append(
            Conditional(
                statement,
                antecedent,
                consequent,
                normalize_part(antecedent),
                normalize_part(consequent),
            )
        )
    return parsed, unparsed


@dataclass
class Half:
    """One distinct half, with the statements and papers that use it."""

    half_id: str
    key: str
    #: The first spelling met, in statement order.
    text: str
    as_antecedent: int = 0
    as_consequent: int = 0
    statement_ids: list[str] = field(default_factory=list)
    paper_ids: list[str] = field(default_factory=list)


def distinct_halves(conditionals: Iterable[Conditional]) -> list[Half]:
    """Every distinct half, in key order."""
    by_key: dict[str, Half] = {}
    statements: dict[str, dict[str, None]] = {}
    papers: dict[str, set[str]] = {}
    for c in conditionals:
        for key, text, role in (
            (c.antecedent_key, c.antecedent, "antecedent"),
            (c.consequent_key, c.consequent, "consequent"),
        ):
            half = by_key.get(key)
            if half is None:
                half = by_key[key] = Half(identity.term_half_id(key), key, text)
                statements[key] = {}
                papers[key] = set()
            if role == "antecedent":
                half.as_antecedent += 1
            else:
                half.as_consequent += 1
            statements[key][c.statement.item_id] = None
            papers[key].add(c.statement.paper_id)
    out = []
    for key in sorted(by_key):
        half = by_key[key]
        half.statement_ids = list(statements[key])
        half.paper_ids = sorted(papers[key])
        out.append(half)
    return out


def fingerprint(statements: Iterable[Statement]) -> str:
    """sha256 of the statements read: item id and text, in item id order."""
    digest = hashlib.sha256()
    for s in sorted(statements, key=lambda s: s.item_id):
        digest.update(f"{len(s.item_id)}:{s.item_id}|{len(s.text)}:{s.text}\n".encode())
    return digest.hexdigest()


def ids_fingerprint(ids: Iterable[str]) -> str:
    """sha256 of a set of ids, in sorted order."""
    digest = hashlib.sha256()
    for item_id in sorted(ids):
        digest.update(f"{len(item_id)}:{item_id}\n".encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Clusters: keywords, central members, merges, tree, kinds
# --------------------------------------------------------------------------

# Hedges the prompt asks for; they would otherwise top every keyword list.
HEDGES = frozenset(
    {
        "may",
        "might",
        "tend",
        "tends",
        "likely",
        "often",
        "generally",
        "typically",
        "usually",
    }
)


def normalise(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length, in place when ``vectors`` is float32."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(norms == 0, 1, norms)
    return vectors


def node(label: int) -> str:
    return f"C{label}"


def class_tfidf(
    texts: list[str], labels: np.ndarray, top: int = 8
) -> dict[int, list[str]]:
    """Class-based TF-IDF: one document per cluster, the idf across clusters."""
    clusters = sorted(set(labels.tolist()) - {-1})
    if not clusters:
        return {}
    docs = [" ".join(t for t, lab in zip(texts, labels) if lab == c) for c in clusters]
    vectoriser = CountVectorizer(
        stop_words=sorted(ENGLISH_STOP_WORDS | HEDGES), ngram_range=(1, 2), min_df=1
    )
    try:
        counts = vectoriser.fit_transform(docs).astype(np.float64).tocsr()
    except ValueError:  # only stop words: no vocabulary at all
        return {c: [] for c in clusters}
    row_sums = np.asarray(counts.sum(axis=1)).ravel()
    col_sums = np.asarray(counts.sum(axis=0)).ravel()
    words_per_class = counts.sum() / len(clusters)
    idf = np.log1p(words_per_class / np.maximum(col_sums, 1))
    vocab = vectoriser.get_feature_names_out()
    out: dict[int, list[str]] = {}
    for k, c in enumerate(clusters):
        row = counts.getrow(k)
        scores = row.data / max(row_sums[k], 1) * idf[row.indices]
        order = np.argsort(-scores, kind="stable")[:top]
        out[c] = [str(vocab[row.indices[i]]) for i in order if scores[i] > 0]
    return out


def handle(keywords: list[str], n: int = 3) -> str:
    """A short name from the top keywords, without words a bigram already shows."""
    picked: list[str] = []
    for word in keywords:
        if any(word in p.split() or p in word.split() for p in picked):
            continue
        picked.append(word)
        if len(picked) == n:
            break
    return " / ".join(picked)


def central_members(unit: np.ndarray, members: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` members nearest their centroid, nearest first."""
    centroid = unit[members].mean(axis=0)
    similarity = unit[members] @ centroid
    return members[np.argsort(-similarity, kind="stable")[:k]]


def centroids(unit: np.ndarray, labels: np.ndarray) -> tuple[list[int], np.ndarray]:
    ids = sorted(set(labels.tolist()) - {-1})
    if not ids:
        return [], np.zeros((0, unit.shape[1]), dtype=np.float32)
    return ids, normalise(np.vstack([unit[labels == c].mean(axis=0) for c in ids]))


def merge_groups(ids: list[int], C: np.ndarray, threshold: float) -> dict[int, int]:
    """Cluster -> the smallest cluster of its group: clusters whose centroids are
    at ``threshold`` cosine similarity or more, closed under transitivity."""
    parent = {c: c for c in ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(ids) > 1:
        sims = C @ C.T
        for i, j in zip(*np.nonzero(np.triu(sims >= threshold, k=1))):
            a, b = find(ids[i]), find(ids[j])
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {c: find(c) for c in ids}


def relabel(labels: np.ndarray, group: dict[int, int]) -> np.ndarray:
    out = labels.copy()
    for c, g in group.items():
        out[labels == c] = g
    return out


@dataclass
class TreeNode:
    node: str
    level: int
    #: The merged terms (their smallest cluster) under this node.
    terms: list[int]
    members: np.ndarray
    keywords: list[str]
    parent: str | None = None


def build_tree(
    unit: np.ndarray,
    merged: np.ndarray,
    texts: list[str],
    cuts: Iterable[float],
    top: int = 8,
) -> list[TreeNode]:
    """Average-linkage over the merged terms' centroids, cut at each cosine
    distance in ``cuts``. Level 0 is the terms; a parent groups two or more
    nodes of the level below."""
    gids, G = centroids(unit, merged)
    keywords = class_tfidf(texts, merged, top)
    nodes = [
        TreeNode(node(g), 0, [g], np.flatnonzero(merged == g), keywords.get(g, []))
        for g in gids
    ]
    if len(gids) < 2:
        return nodes
    Z = linkage(pdist(G, metric="cosine"), method="average")
    by_node = {n.node: n for n in nodes}
    top_of = {g: node(g) for g in gids}
    for level, cut in enumerate(cuts, start=1):
        assignment = fcluster(Z, t=cut, criterion="distance")
        parents: dict[int, list[int]] = {}
        for g, a in zip(gids, assignment):
            parents.setdefault(int(a), []).append(g)
        labels = relabel(merged, {g: int(a) for g, a in zip(gids, assignment)})
        level_keywords = class_tfidf(texts, labels, top)
        for a, terms in sorted(parents.items()):
            if len({top_of[g] for g in terms}) < 2:
                continue  # a parent over one node says nothing new
            name = f"L{level}:{a}"
            parent = TreeNode(
                name,
                level,
                terms,
                np.flatnonzero(labels == a),
                level_keywords.get(a, []),
            )
            nodes.append(parent)
            by_node[name] = parent
            for g in terms:
                child = by_node[top_of[g]]
                if child.parent is None and child.level < level:
                    child.parent = name
                top_of[g] = name
    return nodes


# Words about how a study was done or analysed, not about what it found:
# statistics, design and sampling, qualitative method, procedure.
METHOD_TERMS = re.compile(
    r"\b("
    r"model fit|fit ind\w*|goodness[- ]of[- ]fit|rmsea|cfi|tli|srmr|chi[- ]?squared?|aic|bic|"
    r"regression\w*|coefficients?|correlat\w*|covariates?|controll?(ed|ing)? for|adjust(ed|ing)? for|"
    r"multilevel|hierarchical linear|structural equation|sem|latent (class|profile|growth|variable)\w*|"
    r"factor (loadings?|analys[ie]s|structure|model)|loadings?|invarian\w*|reliabilit\w*|cronbach\w*|"
    r"internal consistency|validity|imputation|imputed|missing data|attrition|outliers?|"
    r"sample sizes?|statistical(ly)?|significan(t|tly|ce)|p[- ]values?|confidence intervals?|"
    r"effect sizes?|odds ratios?|hazard ratios?|standard (error|deviation)s?|variances?|"
    r"estimates?|estimated|estimation|parameters?|analys[ie]s|analy[sz]ed|robust(ness)?|"
    r"sensitivity analys[ie]s|bootstrap\w*|cross[- ]sectional|longitudinal design|study design|"
    r"generali[sz]ab\w*|limitations?|findings|researchers?|"
    r"qualitative|quantitative|thematic\w*|themes?|cod(ed|ing)|codes|interviews?|interviewed|"
    r"semi[- ]structured|phenomenolog\w*|grounded theory|"
    r"informed consent|consent|ethic(s|al) (approval|committee)|recruit(ed|ment)|respondents?|"
    r"response rate|surveys?|surveyed|excluded|exclusion criteria|inclusion criteria|"
    r"retrospective(ly)?|recall bias|self[- ]reports?"
    r")\b",
    re.IGNORECASE,
)
# Words about instruments and their scores: information about a construct,
# not the construct itself.
MEASUREMENT_TERMS = re.compile(
    r"\b(scales?|subscales?|items?|scores?|scored|scoring|questionnaires?|inventory|instruments?|"
    r"measures?|measured|measurement|cut[- ]?offs?|psychometric\w*|indicates?|indicating)\b",
    re.IGNORECASE,
)


def share_matching(texts: list[str], pattern: re.Pattern) -> float:
    if not texts:
        return 0.0
    return sum(1 for t in texts if pattern.search(t)) / len(texts)


def term_kind(texts: list[str], threshold: float = 0.5) -> tuple[str, float, float]:
    """The kind of a cluster from its texts, with the two shares behind it.

    A word-list flag for review, not a judgement. Methodological wins over
    measurement: a cluster about a scale's reliability is about the method.
    """
    method = share_matching(texts, METHOD_TERMS)
    measure = share_matching(texts, MEASUREMENT_TERMS)
    if method >= threshold:
        return METHODOLOGICAL, method, measure
    if measure >= threshold:
        return MEASUREMENT, method, measure
    return DOMAIN, method, measure


# --------------------------------------------------------------------------
# Stability across seeds
# --------------------------------------------------------------------------


def mapped_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Map each cluster of ``b`` to its majority cluster in ``a``: the share of
    the points both clustered that land there."""
    both = (a >= 0) & (b >= 0)
    if not both.any():
        return float("nan")
    hits = 0
    for label in np.unique(b[both]):
        _values, counts = np.unique(a[both & (b == label)], return_counts=True)
        hits += counts.max()
    return float(hits / both.sum())


def compare(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    both = (a >= 0) & (b >= 0)
    return {
        "clustered_in_both": float(both.mean()) if len(both) else float("nan"),
        "b_to_a": mapped_agreement(a, b),
        "a_to_b": mapped_agreement(b, a),
        "ari": float(adjusted_rand_score(a[both], b[both]))
        if both.any()
        else float("nan"),
    }


def cluster_stability(labels: np.ndarray, others: list[np.ndarray]) -> dict[int, float]:
    """Per cluster of ``labels``: the share of its members that each other run
    puts in one cluster (its majority), on the members both runs clustered,
    averaged over the other runs. Empty when there is no other run."""
    out: dict[int, float] = {}
    if not others:
        return out
    for c in sorted(set(labels.tolist()) - {-1}):
        shares = []
        for other in others:
            mapped = other[(labels == c) & (other >= 0)]
            if len(mapped):
                shares.append(np.bincount(mapped).max() / len(mapped))
            else:
                shares.append(0.0)
        out[c] = float(np.mean(shares))
    return out


# --------------------------------------------------------------------------
# Relations
# --------------------------------------------------------------------------


@dataclass
class Relation:
    source: int
    target: int
    statement_ids: list[str]
    paper_count: int

    @property
    def self_loop(self) -> bool:
        return self.source == self.target


def aggregate_relations(
    conditionals: Iterable[Conditional], label_of_key: dict[str, int]
) -> list[Relation]:
    """Each statement whose two halves are clustered is an edge from the
    antecedent's cluster to the consequent's. Strongest first: papers, then
    statements. Self-loops are kept, and marked."""
    statements: dict[tuple[int, int], list[str]] = {}
    papers: dict[tuple[int, int], set[str]] = {}
    for c in conditionals:
        src = label_of_key.get(c.antecedent_key, -1)
        dst = label_of_key.get(c.consequent_key, -1)
        if src < 0 or dst < 0:
            continue
        statements.setdefault((src, dst), []).append(c.statement.item_id)
        papers.setdefault((src, dst), set()).add(c.statement.paper_id)
    relations = [
        Relation(src, dst, statements[(src, dst)], len(papers[(src, dst)]))
        for src, dst in statements
    ]
    relations.sort(
        key=lambda r: (-r.paper_count, -len(r.statement_ids), r.source, r.target)
    )
    return relations


def paper_spread(paper_counts: Iterable[int]) -> dict[str, int]:
    bins = {"1": (1, 1), "2": (2, 2), "3-5": (3, 5), "6+": (6, 10**9)}
    counts = list(paper_counts)
    return {name: sum(lo <= n <= hi for n in counts) for name, (lo, hi) in bins.items()}


# --------------------------------------------------------------------------
# One variant, clustered
# --------------------------------------------------------------------------


@dataclass
class Points:
    """What a variant clusters: one row of ``vectors`` per member."""

    variant: str
    ids: list[str]
    texts: list[str]
    vectors: np.ndarray
    statement_ids: list[list[str]]
    paper_ids: list[list[str]]
    as_antecedent: list[int] | None = None
    as_consequent: list[int] | None = None
    #: The halves' normalised keys, which the statements' halves map to.
    keys: list[str] | None = None


@dataclass
class Clustering:
    labels: np.ndarray
    probabilities: np.ndarray
    coords: np.ndarray
    #: The labels of every seed, the first one included.
    by_seed: dict[int, np.ndarray]


def cluster_points(
    points: Points, clusterer: Clusterer, p: Parameters, log: Log = _quiet
) -> Clustering:
    """UMAP + HDBSCAN at each seed, and the 2-D map at the first seed.

    ``points.vectors`` become unit length (in place for float32), which
    ``describe_variant`` needs.
    """
    unit = points.vectors = normalise(points.vectors)
    by_seed: dict[int, np.ndarray] = {}
    first: tuple[np.ndarray, np.ndarray] | None = None
    for seed in p.seeds:
        reduced = clusterer.reduce(
            unit,
            dimensions=p.umap_dimensions,
            neighbours=p.neighbours,
            min_dist=p.min_dist,
            seed=seed,
        )
        labels, probabilities = clusterer.discover(reduced, p.min_cluster_size)
        by_seed[seed] = np.asarray(labels)
        if first is None:
            first = (np.asarray(labels), np.asarray(probabilities, dtype=float))
        log(
            f"{points.variant}: seed {seed}: "
            f"{len(set(by_seed[seed].tolist()) - {-1})} clusters, "
            f"{float((by_seed[seed] >= 0).mean()):.0%} clustered"
        )
    assert first is not None
    coords = clusterer.reduce(
        unit,
        dimensions=2,
        neighbours=p.neighbours,
        min_dist=p.map_min_dist,
        seed=p.seeds[0],
    )
    log(f"{points.variant}: map done")
    return Clustering(first[0], first[1], np.asarray(coords, dtype=float), by_seed)


def _float(value: float) -> float | None:
    return None if value is None or np.isnan(value) else round(float(value), 6)


def _distinct(lists: Iterable[list[str]]) -> set[str]:
    out: set[str] = set()
    for values in lists:
        out.update(values)
    return out


@dataclass
class VariantResult:
    clusters: list[dict[str, Any]]
    members: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    counts: dict[str, Any]


def describe_variant(
    run_id: str,
    points: Points,
    clustering: Clustering,
    p: Parameters,
    conditionals: list[Conditional] | None = None,
) -> VariantResult:
    """The rows and counts of one clustered variant.

    ``points.vectors`` must already be unit length (``cluster_points`` makes
    them so). With ``conditionals`` (the halves variant), it adds the
    relations, the merges and the tree.
    """
    unit = points.vectors
    labels = clustering.labels
    texts = points.texts
    variant = points.variant
    seeds = list(clustering.by_seed)
    others = [clustering.by_seed[s] for s in seeds[1:]]
    keywords = class_tfidf(texts, labels, p.keywords)
    stability = cluster_stability(labels, others)
    ids = sorted(set(labels.tolist()) - {-1})

    term_of: dict[int, int] = {c: c for c in ids}
    term_similarity: dict[int, float] = {c: 1.0 for c in ids}
    parent_of: dict[str, str | None] = {}
    tree: list[TreeNode] = []
    counts: dict[str, Any] = {}
    if conditionals is not None:
        cids, C = centroids(unit, labels)
        term_of = merge_groups(cids, C, p.merge_threshold)
        index = {c: i for i, c in enumerate(cids)}
        term_similarity = {
            c: float(C[index[c]] @ C[index[g]]) for c, g in term_of.items()
        }
        merged = relabel(labels, term_of)
        tree = build_tree(unit, merged, texts, p.tree_cuts, p.keywords)
        parent_of = {n.node: n.parent for n in tree}
        absorbed = sum(1 for c, g in term_of.items() if c != g)
        counts["merges"] = {
            "groups": len({g for c, g in term_of.items() if c != g}),
            "absorbed": absorbed,
            "terms": len(ids) - absorbed,
        }
        counts["tree"] = {
            f"level_{level}": sum(1 for n in tree if n.level == level)
            for level in range(1, len(p.tree_cuts) + 1)
        }

    clusters: list[dict[str, Any]] = []
    kinds: Counter[str] = Counter()
    paper_counts: list[int] = []

    def node_row(
        name: str, level: int, members: np.ndarray, words: list[str]
    ) -> dict[str, Any]:
        member_texts = [texts[i] for i in members]
        kind, method, measure = term_kind(member_texts, p.kind_share)
        central = central_members(unit, members, p.central_members)
        papers = _distinct(points.paper_ids[i] for i in members)
        return {
            "run_id": run_id,
            "variant": variant,
            "node": name,
            "level": level,
            "size": int(len(members)),
            "statement_count": len(_distinct(points.statement_ids[i] for i in members)),
            "paper_count": len(papers),
            "keywords": words,
            "handle": handle(words),
            "central_members": [points.ids[i] for i in central],
            "x": _float(clustering.coords[members, 0].mean()),
            "y": _float(clustering.coords[members, 1].mean()),
            "kind": kind,
            "method_share": round(method, 4),
            "measurement_share": round(measure, 4),
        }

    for c in ids:
        members = np.flatnonzero(labels == c)
        row = node_row(node(c), 0, members, keywords.get(c, []))
        term = term_of[c]
        row |= {
            "label": c,
            "term": node(term),
            "term_similarity": _float(term_similarity[c]),
            "parent": parent_of.get(node(term)),
            "stability": _float(stability[c]) if c in stability else None,
        }
        clusters.append(row)
        kinds[row["kind"]] += 1
        paper_counts.append(row["paper_count"])
    for n in tree:
        if n.level == 0:
            continue
        row = node_row(n.node, n.level, n.members, n.keywords)
        row |= {"parent": n.parent, "children": [node(g) for g in n.terms]}
        clusters.append(row)

    seeds_clustered = np.sum(np.vstack(list(clustering.by_seed.values())) >= 0, axis=0)
    members_rows = []
    for i, member_id in enumerate(points.ids):
        members_rows.append(
            {
                "run_id": run_id,
                "variant": variant,
                "member_id": member_id,
                "text": texts[i],
                "cluster": node(int(labels[i])) if labels[i] >= 0 else None,
                "probability": _float(clustering.probabilities[i]),
                "x": _float(clustering.coords[i, 0]),
                "y": _float(clustering.coords[i, 1]),
                "as_antecedent": points.as_antecedent[i]
                if points.as_antecedent
                else None,
                "as_consequent": points.as_consequent[i]
                if points.as_consequent
                else None,
                "statement_count": len(points.statement_ids[i]),
                "paper_count": len(points.paper_ids[i]),
                "statement_ids": points.statement_ids[i],
                "paper_ids": points.paper_ids[i],
                "seeds_clustered": int(seeds_clustered[i]),
            }
        )

    n = len(labels)
    clustered = int((labels >= 0).sum())
    sizes = sorted((int((labels == c).sum()) for c in ids), reverse=True)
    counts |= {
        "points": n,
        "clusters": len(ids),
        "clustered": clustered,
        "noise": n - clustered,
        "clustered_share": round(clustered / n, 4) if n else 0.0,
        "size_min": sizes[-1] if sizes else 0,
        "size_median": float(np.median(sizes)) if sizes else 0.0,
        "size_max": sizes[0] if sizes else 0,
        "paper_spread": paper_spread(paper_counts),
        "kinds": dict(sorted(kinds.items())),
        "stability": {
            "seeds": seeds,
            "clustered_in_every_seed": round(
                float((seeds_clustered == len(seeds)).mean()), 4
            )
            if n
            else 0.0,
            "pairs": [
                {"a": a, "b": b}
                | {
                    k: _float(v)
                    for k, v in compare(
                        clustering.by_seed[a], clustering.by_seed[b]
                    ).items()
                }
                for a, b in combinations(seeds, 2)
            ],
        },
    }

    relation_rows: list[dict[str, Any]] = []
    if conditionals is not None:
        label_of_key = {key: int(label) for key, label in zip(_keys(points), labels)}
        relations = aggregate_relations(conditionals, label_of_key)
        between = [r for r in relations if not r.self_loop]
        counts["relations"] = {
            "statements": len(conditionals),
            "statements_with_both_ends_clustered": sum(
                len(r.statement_ids) for r in relations
            ),
            "edges": len(relations),
            "self_loops": len(relations) - len(between),
            "edges_2_papers": sum(r.paper_count >= 2 for r in between),
            "edges_3_papers": sum(r.paper_count >= 3 for r in between),
        }
        relation_rows = [
            {
                "run_id": run_id,
                "source": node(r.source),
                "target": node(r.target),
                "rank": rank,
                "statement_count": len(r.statement_ids),
                "paper_count": r.paper_count,
                "self_loop": r.self_loop,
                "statement_ids": r.statement_ids,
            }
            for rank, r in enumerate(relations, start=1)
        ]
    return VariantResult(clusters, members_rows, relation_rows, counts)


def _keys(points: Points) -> list[str]:
    if points.keys is None:
        raise ValueError("the halves variant needs the halves' keys")
    return points.keys


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------


@dataclass
class Plan:
    """What a run would read, embed and cost, before it writes anything."""

    run_id: str
    snapshot: int
    collection_papers: int
    ingested_papers: int
    statements: int
    unparsed: int
    papers: int
    chunks: int
    halves: int
    estimate: Estimate
    #: The status of a run with these inputs, if there is one.
    existing_status: str | None
    #: Statements in the form that have a sentence vector: the baseline's points.
    sentences_with_vector: int = 0
    #: Halves the ledger holds but Qdrant lost; the estimate counts them.
    halves_lost: int = 0
    #: The part of the estimate for the halves the ledger lacks, without the
    #: lost ones; None when no half is lost (it is then the whole estimate).
    missing: Estimate | None = None

    @property
    def missing_estimate(self) -> Estimate:
        """What embedding the halves the ledger lacks costs.

        The run embeds these first; the lost halves come after, with their own
        estimate, so the run counts each half one time.
        """
        return self.missing if self.missing is not None else self.estimate


@dataclass
class RunReport:
    run_id: str
    status: str
    #: False when a succeeded run with the same inputs was found.
    written: bool
    plan: Plan
    counts: dict[str, Any] = field(default_factory=dict)
    embedded: int = 0


@dataclass
class _Prepared:
    plan: Plan
    selection: Selection
    conditionals: list[Conditional]
    halves: list[Half]
    existing: dict[str, Any] | None
    #: Item ids of the statements in the form that have a sentence vector.
    with_vector: list[str]


def _estimate(
    texts: list[str], halves: int, counter: TokenCounter, max_usd: float
) -> Estimate:
    tokens = counter.count(texts) if texts else 0
    return Estimate(
        halves=halves,
        already_embedded=halves - len(texts),
        to_embed=len(texts),
        tokens=tokens,
        usd=round(tokens / 1e6 * PRICE_PER_MILLION_TOKENS, 6),
        max_usd=max_usd,
    )


def _prepare(
    inputs: RunInputs,
    source: StatementSource,
    counter: TokenCounter,
    ledger: ProjectionLedger,
    reader: VectorReader,
    store: ResultStore,
) -> _Prepared:
    selection = source.select(
        inputs.collection_id,
        inputs.model_id,
        inputs.prompt_id,
        inputs.chunker_id,
        inputs.snapshot,
    )
    conditionals, unparsed = parse(selection.statements)
    halves = distinct_halves(conditionals)
    item_ids = [c.statement.item_id for c in conditionals]
    present = reader.present(SENTENCES_COLLECTION, item_ids) if item_ids else []
    with_vector = [item_id for item_id, ok in zip(item_ids, present) if ok]
    run_id = identity.term_clustering_run_id(
        inputs.collection_id,
        inputs.model_id,
        inputs.prompt_id,
        inputs.chunker_id,
        inputs.parameters.as_dict(),
        fingerprint(selection.statements),
        ids_fingerprint(with_vector),
    )
    existing = store.run(run_id)
    done = ledger.projected_keys(HALVES_LEDGER)
    missing = [h for h in halves if h.half_id not in done]
    # The ledger can hold halves that Qdrant lost: the run embeds them again,
    # so the estimate counts them too. Ids only: no vector is read.
    held = [h for h in halves if h.half_id in done]
    stored = (
        reader.present(HALVES_COLLECTION, [h.half_id for h in held]) if held else []
    )
    lost = [h for h, ok in zip(held, stored) if not ok]
    plan = Plan(
        run_id=run_id,
        snapshot=selection.snapshot,
        collection_papers=selection.collection_papers,
        ingested_papers=selection.ingested_papers,
        statements=len(selection.statements),
        unparsed=unparsed,
        papers=len({c.statement.paper_id for c in conditionals}),
        chunks=len({c.statement.chunk_id for c in conditionals}),
        halves=len(halves),
        estimate=_estimate(
            [h.text for h in missing + lost], len(halves), counter, inputs.max_cost_usd
        ),
        existing_status=existing["status"] if existing else None,
        sentences_with_vector=len(with_vector),
        halves_lost=len(lost),
        missing=(
            _estimate(
                [h.text for h in missing], len(halves), counter, inputs.max_cost_usd
            )
            if lost
            else None
        ),
    )
    return _Prepared(plan, selection, conditionals, halves, existing, with_vector)


def plan_run(
    inputs: RunInputs,
    *,
    source: StatementSource,
    counter: TokenCounter,
    ledger: ProjectionLedger,
    reader: VectorReader,
    store: ResultStore,
) -> Plan:
    """What a run with ``inputs`` would read and cost. Writes nothing."""
    return _prepare(inputs, source, counter, ledger, reader, store).plan


def embed_halves(
    halves: list[Half],
    *,
    embedder: Embedder,
    sink: VectorSink,
    ledger: ProjectionLedger,
    dimension: int,
) -> int:
    """Embed the halves the ledger does not hold yet. Returns how many."""
    if embedder.dimension != dimension:
        raise ValueError(
            f"The embedder gives {embedder.dimension} dimensions; the run "
            f"expects {dimension}."
        )
    sink.ensure_collection(HALVES_COLLECTION, embedder.dimension)
    report = project_docs(
        target=HALVES_LEDGER,
        collection=HALVES_COLLECTION,
        docs=[_half_doc(h) for h in halves],
        embedder=embedder,
        sink=sink,
        ledger=ledger,
        report=ProjectionReport(),
    )
    return report.projected


def _half_doc(half: Half) -> VectorDoc:
    return VectorDoc(half.half_id, half.text, {"half_id": half.half_id})


def _halves_as_points(halves: list[Half], vectors: np.ndarray) -> Points:
    return Points(
        HALVES,
        [h.half_id for h in halves],
        [h.text for h in halves],
        vectors,
        [h.statement_ids for h in halves],
        [h.paper_ids for h in halves],
        [h.as_antecedent for h in halves],
        [h.as_consequent for h in halves],
        [h.key for h in halves],
    )


def halves_points(
    halves: list[Half],
    *,
    reader: VectorReader,
    embedder: Embedder,
    sink: VectorSink,
    counter: TokenCounter,
    dimension: int,
    max_usd: float,
    log: Log = _quiet,
) -> tuple[Points, Estimate | None]:
    """The halves' vectors, read back from the vector store.

    A half the ledger holds but the store lost (a collection deleted or
    restored from an older copy) is embedded again here, within ``max_usd``;
    the ledger already records it. Returns the points and, when halves were
    embedded again, their estimate.
    """
    ids = [h.half_id for h in halves]
    vectors, found = reader.read(HALVES_COLLECTION, ids, dimension)
    lost = [h for h, ok in zip(halves, found) if not ok]
    if not lost:
        return _halves_as_points(halves, vectors), None

    estimate = _estimate([h.text for h in lost], len(halves), counter, max_usd)
    if estimate.above_limit:
        raise CostAboveLimit(estimate)
    log(
        f"{len(lost)} halves are in the ledger but have no vector in "
        f"{HALVES_COLLECTION}; embedding them again"
    )
    sink.ensure_collection(HALVES_COLLECTION, embedder.dimension)
    for start in range(0, len(lost), PROJECTION_BATCH_SIZE):
        batch = lost[start : start + PROJECTION_BATCH_SIZE]
        embedded = embedder.embed([h.text for h in batch])
        if len(embedded) != len(batch):
            raise ValueError(
                f"The embedder gave {len(embedded)} vectors for {len(batch)} halves."
            )
        sink.store(HALVES_COLLECTION, [_half_doc(h) for h in batch], embedded)

    vectors, found = reader.read(HALVES_COLLECTION, ids, dimension)
    if not found.all():
        raise RuntimeError(
            f"{int((~found).sum())} halves still have no vector in "
            f"{HALVES_COLLECTION} after they were embedded again. Check that "
            "the collection can be written, then run again."
        )
    return _halves_as_points(halves, vectors), estimate


def sentence_points(
    statements: list[Statement], reader: VectorReader, dimension: int
) -> tuple[Points, int]:
    """The statements that have a vector, and how many have none."""
    ids = [s.item_id for s in statements]
    vectors, found = reader.read(SENTENCES_COLLECTION, ids, dimension)
    kept = [s for s, ok in zip(statements, found) if ok]
    return (
        Points(
            SENTENCES,
            [s.item_id for s in kept],
            [s.text for s in kept],
            vectors[found],
            [[s.item_id] for s in kept],
            [[s.paper_id] for s in kept],
        ),
        int((~found).sum()),
    )


def baseline_variant(
    run_id: str,
    statements: list[Statement],
    with_vector: list[str],
    *,
    reader: VectorReader,
    clusterer: Clusterer,
    p: Parameters,
    log: Log = _quiet,
) -> VariantResult:
    """The whole-statement baseline, on the statements that have a vector.

    With too few of them to reduce (a collection extracted but not projected
    yet), the baseline is skipped and the counts say why: the halves result
    does not depend on it.
    """
    chosen = set(with_vector)
    points, _ = sentence_points(
        [s for s in statements if s.item_id in chosen], reader, p.embedding_dimension
    )
    without_vector = len(statements) - len(points.ids)
    if len(points.ids) <= p.neighbours:
        reason = (
            f"{len(points.ids)} of {len(statements)} statements have a vector in "
            f"{SENTENCES_COLLECTION}; the baseline needs more than {p.neighbours}"
        )
        log(f"{SENTENCES}: skipped: {reason}")
        return VariantResult(
            [],
            [],
            [],
            {
                "skipped": reason,
                "points": len(points.ids),
                "without_vector": without_vector,
            },
        )
    baseline = describe_variant(
        run_id, points, cluster_points(points, clusterer, p, log), p
    )
    baseline.counts["without_vector"] = without_vector
    return baseline


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _check_can_start(prepared: _Prepared, inputs: RunInputs, now: datetime) -> None:
    """Refuse a run that cannot start; nothing is written before this."""
    p = inputs.parameters
    existing = prepared.existing
    if existing is not None and existing.get("status") == RUNNING:
        started = existing.get("started_at")
        if started is not None and now - _as_utc(started) < RUNNING_TIMEOUT:
            raise RunInProgress(prepared.plan.run_id, _as_utc(started))
    if prepared.plan.estimate.above_limit:
        raise CostAboveLimit(prepared.plan.estimate)
    if not prepared.conditionals:
        raise SelectionError(
            f"Collection {inputs.collection_id} has no statements in the "
            f"'If X, then Y.' form from {inputs.model_id} with prompt "
            f"{inputs.prompt_id} at snapshot {prepared.plan.snapshot}."
        )
    if len(prepared.halves) <= p.neighbours:
        raise SelectionError(
            f"Collection {inputs.collection_id} gives {len(prepared.halves)} "
            f"distinct halves; a run needs more than {p.neighbours}."
        )


def run_clustering(
    inputs: RunInputs,
    *,
    source: StatementSource,
    counter: TokenCounter,
    embedder: Embedder,
    sink: VectorSink,
    ledger: ProjectionLedger,
    reader: VectorReader,
    clusterer: Clusterer,
    store: ResultStore,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Log = _quiet,
) -> RunReport:
    """Select, embed, cluster both variants and write the results.

    A succeeded run with the same id ends the call at once: nothing is
    embedded and nothing is written. A run with the same id that started less
    than :data:`RUNNING_TIMEOUT` ago and has no end status raises
    :class:`RunInProgress`. Above the cost limit it raises
    :class:`CostAboveLimit` before any write. Any later failure marks the run
    failed, with the error, and raises; a new call with the same inputs
    starts it again, and deletes the rows of the earlier attempt before it
    writes its own.
    """
    p = inputs.parameters
    prepared = _prepare(inputs, source, counter, ledger, reader, store)
    plan, conditionals, halves = prepared.plan, prepared.conditionals, prepared.halves
    log(
        f"run {plan.run_id}: snapshot {plan.snapshot}, {plan.statements} statements "
        f"({plan.unparsed} not in the form), {plan.halves} halves; embedding "
        f"{plan.estimate.to_embed} halves, {plan.estimate.tokens} tokens, "
        f"USD {plan.estimate.usd:.4f}"
    )
    existing = prepared.existing
    if existing is not None and existing.get("status") == SUCCEEDED:
        log(f"run {plan.run_id} already succeeded; nothing to do")
        return RunReport(
            plan.run_id, SUCCEEDED, False, plan, existing.get("counts") or {}
        )
    _check_can_start(prepared, inputs, now())

    row: dict[str, Any] = {
        "run_id": plan.run_id,
        "collection_id": inputs.collection_id,
        "snapshot_id": plan.snapshot,
        "model_id": inputs.model_id,
        "prompt_id": inputs.prompt_id,
        "chunker_id": inputs.chunker_id,
        "parameters": p.as_dict(),
        "selection_sha256": fingerprint(prepared.selection.statements),
        "status": RUNNING,
        "requested_by": inputs.requested_by,
        "started_at": now(),
    }
    store.write_run(row)
    try:
        embedded = embed_halves(
            halves,
            embedder=embedder,
            sink=sink,
            ledger=ledger,
            dimension=p.embedding_dimension,
        )
        log(f"embedded {embedded} halves")
        # Only the missing halves were embedded here; the lost ones come
        # next, with their own estimate, within what the limit leaves.
        first = plan.missing_estimate
        spent = first.usd if embedded else 0.0
        points, again = halves_points(
            halves,
            reader=reader,
            embedder=embedder,
            sink=sink,
            counter=counter,
            dimension=p.embedding_dimension,
            max_usd=inputs.max_cost_usd - spent,
            log=log,
        )
        embedding = {
            "model": p.embedding_model,
            "halves": plan.halves,
            "embedded": embedded,
            "embedded_again": again.to_embed if again else 0,
            "tokens": (first.tokens if embedded else 0)
            + (again.tokens if again else 0),
            "usd": round(spent + (again.usd if again else 0.0), 6),
        }
        clustering = cluster_points(points, clusterer, p, log)
        result = describe_variant(plan.run_id, points, clustering, p, conditionals)
        del points, clustering

        baseline = baseline_variant(
            plan.run_id,
            [c.statement for c in conditionals],
            prepared.with_vector,
            reader=reader,
            clusterer=clusterer,
            p=p,
            log=log,
        )

        store.clear(plan.run_id)
        store.write_clusters(result.clusters + baseline.clusters)
        store.write_members(result.members + baseline.members)
        store.write_relations(result.relations)
        counts = {
            "collection_papers": plan.collection_papers,
            "ingested_papers": plan.ingested_papers,
            "statements": plan.statements,
            "unparsed": plan.unparsed,
            "papers": plan.papers,
            "chunks": plan.chunks,
            "halves": plan.halves,
            "antecedents": len({c.antecedent_key for c in conditionals}),
            "consequents": len({c.consequent_key for c in conditionals}),
            "variants": {HALVES: result.counts, SENTENCES: baseline.counts},
        }
        store.write_run(
            row
            | {
                "status": SUCCEEDED,
                "finished_at": now(),
                "counts": counts,
                "embedding": embedding,
                "cost_usd": embedding["usd"],
            }
        )
    except Exception as error:
        store.write_run(
            row
            | {
                "status": FAILED,
                "error": f"{type(error).__name__}: {error}",
                "finished_at": now(),
            }
        )
        raise
    log(f"run {plan.run_id} succeeded")
    return RunReport(
        plan.run_id,
        SUCCEEDED,
        True,
        plan,
        counts,
        embedded + embedding["embedded_again"],
    )


def sweep(
    inputs: RunInputs,
    sizes: Iterable[int],
    *,
    source: StatementSource,
    counter: TokenCounter,
    embedder: Embedder,
    sink: VectorSink,
    ledger: ProjectionLedger,
    reader: VectorReader,
    clusterer: Clusterer,
    store: ResultStore,
    log: Log = _quiet,
) -> tuple[Plan, list[dict[str, Any]]]:
    """Cluster the halves at several ``min_cluster_size`` values, to choose one.

    One reduction at the first seed serves every size. It embeds what is
    missing (within the cost limit), and writes no result.
    """
    p = inputs.parameters
    prepared = _prepare(inputs, source, counter, ledger, reader, store)
    plan, conditionals, halves = prepared.plan, prepared.conditionals, prepared.halves
    if plan.estimate.above_limit:
        raise CostAboveLimit(plan.estimate)
    if len(halves) <= p.neighbours:
        raise SelectionError(
            f"Collection {inputs.collection_id} gives {len(halves)} distinct "
            f"halves; a sweep needs more than {p.neighbours}."
        )
    embedded = embed_halves(
        halves,
        embedder=embedder,
        sink=sink,
        ledger=ledger,
        dimension=p.embedding_dimension,
    )
    points, _ = halves_points(
        halves,
        reader=reader,
        embedder=embedder,
        sink=sink,
        counter=counter,
        dimension=p.embedding_dimension,
        max_usd=inputs.max_cost_usd - (plan.missing_estimate.usd if embedded else 0.0),
        log=log,
    )
    unit = normalise(points.vectors)
    reduced = clusterer.reduce(
        unit,
        dimensions=p.umap_dimensions,
        neighbours=p.neighbours,
        min_dist=p.min_dist,
        seed=p.seeds[0],
    )
    rows = []
    for size in sizes:
        labels, _probabilities = clusterer.discover(reduced, size)
        labels = np.asarray(labels)
        ids = sorted(set(labels.tolist()) - {-1})
        papers = [
            len(_distinct(points.paper_ids[i] for i in np.flatnonzero(labels == c)))
            for c in ids
        ]
        relations = aggregate_relations(
            conditionals, {k: int(lab) for k, lab in zip(_keys(points), labels)}
        )
        between = [r for r in relations if not r.self_loop]
        sizes_sorted = sorted((int((labels == c).sum()) for c in ids), reverse=True)
        rows.append(
            {
                "min_cluster_size": size,
                "clusters": len(ids),
                "clustered_share": round(float((labels >= 0).mean()), 4),
                "paper_spread": paper_spread(papers),
                "largest": sizes_sorted[:3],
                "edges_2_papers": sum(r.paper_count >= 2 for r in between),
                "edges_3_papers": sum(r.paper_count >= 3 for r in between),
            }
        )
        log(f"min_cluster_size {size}: {rows[-1]}")
    return plan, rows
