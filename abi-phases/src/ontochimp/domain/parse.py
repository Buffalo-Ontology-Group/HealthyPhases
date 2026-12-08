"""Change the answer of ``POST /ontochimp_retrieve_proj`` into ``ProjectTerms``.

The answer is::

    {"project_key": 156, "count": 6, "terms": [
        {"project_key": 156, "term_norm": "will to live",
         "<model 1>": 1, "<model 2>": 0}, ...]}

Each key of a term other than ``project_key`` and ``term_norm`` is a model
that OntoChimp ran, with 1 (the model found the term) or 0 (it did not). The
model names come from these keys, in the order that they first occur, so a
model that OntoChimp adds shows with no code change.
"""

from typing import Any

from ontochimp.domain.errors import UpstreamError
from ontochimp.domain.models import ProjectTerms, Term

#: The keys of a term that are not model names.
TERM_FIELDS = frozenset({"project_key", "term_norm"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _found(value: Any, position: int) -> bool:
    if isinstance(value, bool):
        return value
    if _is_int(value) and value in (0, 1):
        return value == 1
    raise UpstreamError(
        f"OntoChimp sent a model value that is not 0 or 1 (term {position})."
    )


def parse_project_terms(payload: Any, project_key: int) -> ProjectTerms:
    """The terms in ``payload``, the JSON answer for ``project_key``.

    Raises ``UpstreamError`` when the answer does not have the expected shape.
    """
    if not isinstance(payload, dict):
        raise UpstreamError("OntoChimp sent an answer that is not a JSON object.")
    raw_terms = payload.get("terms")
    if not isinstance(raw_terms, list):
        raise UpstreamError("OntoChimp sent an answer without a list of terms.")

    answered_key = payload.get("project_key", project_key)
    if not _is_int(answered_key):
        raise UpstreamError("OntoChimp sent a project key that is not a number.")
    if answered_key != project_key:
        raise UpstreamError("OntoChimp answered for a different project key.")

    count = payload.get("count", len(raw_terms))
    if not _is_int(count) or count < 0:
        raise UpstreamError("OntoChimp sent a count that is not a whole number.")

    models: dict[str, None] = {}  # an ordered set
    terms = []
    for position, raw in enumerate(raw_terms, start=1):
        if not isinstance(raw, dict):
            raise UpstreamError(
                f"OntoChimp sent a term that is not a JSON object (term {position})."
            )
        name = raw.get("term_norm")
        if not isinstance(name, str) or not name.strip():
            raise UpstreamError(
                f"OntoChimp sent a term without a name (term {position})."
            )
        found_by = {}
        for model, value in raw.items():
            if model in TERM_FIELDS:
                continue
            if not model.strip():
                raise UpstreamError(
                    f"OntoChimp sent a model without a name (term {position})."
                )
            found_by[model] = _found(value, position)
            models.setdefault(model, None)
        terms.append(Term(term=name.strip(), found_by=found_by))

    return ProjectTerms(
        project_key=answered_key,
        count=count,
        models=tuple(models),
        terms=tuple(terms),
    )
