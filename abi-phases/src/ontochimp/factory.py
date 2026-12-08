"""Read the OntoChimp URL, and build the terms lookup."""

from collections.abc import Callable
from urllib.parse import urlsplit

from naas_abi_core import logger

from ontochimp.application.terms import TermsLookup

#: The secret name of the OntoChimp API URL.
API_URL_SETTING = "ONTOCHIMP_API_URL"

#: Hosts on which plain http is accepted, for local tests.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def normalize_api_url(value: str | None) -> str | None:
    """``value`` without spaces and without a trailing ``/``; ``None`` when
    it is unset or empty.

    Raises ``ValueError`` when it is not an ``https://`` URL (``http://`` is
    accepted on a local host only), or when it has a user, a query or a
    fragment. The message does not contain the value.
    """
    if value is None or not value.strip():
        return None
    text = value.strip().rstrip("/")
    try:
        parts = urlsplit(text)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        raise ValueError(f"{API_URL_SETTING} is not a valid URL") from None
    if parts.scheme == "https":
        pass
    elif parts.scheme == "http":
        if host not in LOCAL_HOSTS:
            raise ValueError(f"{API_URL_SETTING} must start with https://")
    else:
        raise ValueError(f"{API_URL_SETTING} must start with https://")
    if not host:
        raise ValueError(f"{API_URL_SETTING} has no host")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError(
            f"{API_URL_SETTING} must not contain a user, a query or a fragment"
        )
    return text


def with_secrets(configuration, lookup: Callable[[str], str | None]):
    """``configuration`` with ``api_url`` read by name through ``lookup``
    (the engine's secret service) when the configuration leaves it unset.

    The module entry in config.yaml holds no ``{{ secret.NAME }}``: the
    engine stops at boot when a templated name is not in the secret store.
    Here a name that is not there, a lookup that fails or a value that is not
    a valid URL leaves ``api_url`` unset, and ``missing_settings`` reports it.
    """
    if configuration.api_url:
        return configuration
    try:
        value = lookup(API_URL_SETTING)
    except Exception as exc:  # noqa: BLE001 - any secret adapter failure
        logger.warning(
            f"ontochimp: could not read {API_URL_SETTING} from the secret "
            f"service ({type(exc).__name__}); it is treated as unset."
        )
        return configuration
    if not isinstance(value, str):
        return configuration
    try:
        api_url = normalize_api_url(value)
    except ValueError as exc:
        logger.warning(f"ontochimp: {exc}; it is treated as unset.")
        return configuration
    if api_url is None:
        return configuration
    return configuration.model_copy(update={"api_url": api_url})


def missing_settings(configuration) -> list[str]:
    """The names of the required settings that are unset."""
    return [] if configuration.api_url else [API_URL_SETTING]


def terms_lookup(configuration, *, session=None) -> TermsLookup:
    """The lookup on the OntoChimp client, or a lookup that says what is
    missing."""
    missing = missing_settings(configuration)
    if missing:
        return TermsLookup(None, missing)
    from ontochimp.adapters.secondary.ontochimp_http import OntochimpHttp

    return TermsLookup(OntochimpHttp(configuration.api_url, session=session))
