"""The blueprint rules: links between claims lifted to arguments and papers.

The rule comes from the ARGO blueprint (Beverley et al., JOWO 2024; it is not
in the OWL file). From a link ``e L c`` between two sentence contents, where
``c`` is part of argument ``X`` and ``e`` is part of argument ``Y``:

    Y L c,   e L X,   Y L X

for ``L`` in ``supports``, ``opposes``, ``contradicts`` and ``undermines``.
``contradicts`` and ``undermines`` are sub-properties of ``opposes`` in ARGO,
so each of them also gives ``opposes``, at every level (``e opposes c`` too).

"Part of" is ``hasConclusion``, ``hasPremise`` or ``hasSupposition`` (sub-
properties of BFO "has continuant part" in ARGO). The same rule then goes up
one level, to the complex argument of each paper (``PX``, ``PY``): an argument
is part of its paper's complex argument only when the paper's authors make
its claim (``this_paper``). So:

    PY L c,  PY L X,  PY L PX,  e L PX,  Y L PX

"the argument of paper B contradicts the argument of paper A". A claim that a
paper only reports (``cited``) is in no complex argument, so it never gives a
link of the paper that cites it.

Each rule is a SPARQL CONSTRUCT that reads the asserted graph
(:data:`~phases_v2.ontologies.vocabulary.ARGUMENTS_GRAPH`) only. Its triples go
in :data:`~phases_v2.ontologies.vocabulary.ARGUMENTS_INFERRED_GRAPH`, which
:func:`phases_v2.projection.argo.project_argo` rebuilds from all the rules at
each run.
"""

from __future__ import annotations

from phases_v2.ontologies import vocabulary as v

#: The ARGO links the rules lift, as (asserted, lifted) pairs: each link lifts
#: as itself, and the sub-properties of ``opposes`` also as ``opposes``.
LIFTS: tuple[tuple[str, str], ...] = (
    ("supports", "supports"),
    ("opposes", "opposes"),
    ("contradicts", "contradicts"),
    ("contradicts", "opposes"),
    ("undermines", "undermines"),
    ("undermines", "opposes"),
)

_PREFIXES = f"""PREFIX argo: <{v.ARGO}>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
"""

_LIFTS = (
    "VALUES (?asserted ?lifted) { "
    + " ".join(f"(argo:{asserted} argo:{lifted})" for asserted, lifted in LIFTS)
    + " }"
)

#: "x is part of argument a": the parts ARGO gives an argument.
_PART = "argo:hasConclusion|argo:hasPremise|argo:hasSupposition"

_GRAPH = f"<{v.ARGUMENTS_GRAPH}>"
_COMPLEX = f"<{v.ARGO_COMPLEX_ARGUMENT}>"

#: ``e contradicts c`` (or ``undermines``) gives ``e opposes c``.
CLAIM_OPPOSES = f"""{_PREFIXES}
CONSTRUCT {{ ?e ?lifted ?c }}
WHERE {{
  {_LIFTS}
  GRAPH {_GRAPH} {{ ?e ?asserted ?c }}
  FILTER(?lifted != ?asserted)
}}"""

#: ``Y L c``, ``e L X`` and ``Y L X``.
ARGUMENT_LEVEL = f"""{_PREFIXES}
CONSTRUCT {{ ?y ?lifted ?c . ?e ?lifted ?x . ?y ?lifted ?x . }}
WHERE {{
  {_LIFTS}
  GRAPH {_GRAPH} {{ ?e ?asserted ?c }}
  OPTIONAL {{ GRAPH {_GRAPH} {{ ?x {_PART} ?c }} }}
  OPTIONAL {{ GRAPH {_GRAPH} {{ ?y {_PART} ?e }} }}
  FILTER(bound(?x) || bound(?y))
  FILTER(!bound(?x) || !bound(?y) || ?x != ?y)
}}"""

#: The same, up to the complex arguments of the papers: ``PY L c``,
#: ``PY L X``, ``PY L PX``, ``e L PX`` and ``Y L PX``.
PAPER_LEVEL = f"""{_PREFIXES}
CONSTRUCT {{
  ?py ?lifted ?c . ?py ?lifted ?x . ?py ?lifted ?px .
  ?e ?lifted ?px . ?y ?lifted ?px .
}}
WHERE {{
  {_LIFTS}
  GRAPH {_GRAPH} {{ ?e ?asserted ?c }}
  OPTIONAL {{ GRAPH {_GRAPH} {{
    ?x {_PART} ?c .
    OPTIONAL {{ ?x argo:properContinuantPartOf ?px . ?px rdf:type {_COMPLEX} . }}
  }} }}
  OPTIONAL {{ GRAPH {_GRAPH} {{
    ?y {_PART} ?e .
    OPTIONAL {{ ?y argo:properContinuantPartOf ?py . ?py rdf:type {_COMPLEX} . }}
  }} }}
  FILTER(bound(?px) || bound(?py))
  FILTER(!bound(?px) || !bound(?py) || ?px != ?py)
}}"""

#: Every rule, by name, in the order they run.
RULES: dict[str, str] = {
    "claim_opposes": CLAIM_OPPOSES,
    "argument_level": ARGUMENT_LEVEL,
    "paper_level": PAPER_LEVEL,
}

#: The links between the complex arguments of two papers, for reports.
PAPER_LINKS = f"""{_PREFIXES}
PREFIX phases-doc: <{v.DOC}>
SELECT ?paper_b ?link ?paper_a
WHERE {{
  GRAPH <{v.ARGUMENTS_INFERRED_GRAPH}> {{ ?pb ?link ?pa }}
  GRAPH {_GRAPH} {{
    ?pb rdf:type {_COMPLEX} ; phases-doc:argument_of_paper ?paper_b .
    ?pa rdf:type {_COMPLEX} ; phases-doc:argument_of_paper ?paper_a .
  }}
}}
ORDER BY ?paper_b ?paper_a ?link"""
