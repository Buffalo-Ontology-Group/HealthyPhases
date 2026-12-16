"""Production settings must not put secrets in logs or stored error messages.

At DEBUG the engine logs its configuration after secret templating, so the
``abi`` service defaults to a quieter level. DuckDB repeats the DuckLake catalog
DSN in a failed ATTACH's error, which Dagster stores, so the Postgres password
reaches libpq through ``PGPASSWORD`` instead of sitting in the DSN.
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _services() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def _environment(service: str) -> dict[str, str]:
    entries = _services()[service]["environment"]
    if isinstance(entries, dict):
        return {key: str(value) for key, value in entries.items()}
    return dict(entry.split("=", 1) for entry in entries)


def _default(value: str) -> str:
    """The value compose uses when the variable is unset: ``${NAME:-x}`` gives ``x``."""
    match = re.fullmatch(r"\$\{\w+:?-(.*)\}", value)
    return match.group(1) if match else value


def test_abi_does_not_log_at_debug_by_default() -> None:
    level = _environment("abi")["LOG_LEVEL"]
    assert _default(level).upper() != "DEBUG"
    assert level.startswith("${LOG_LEVEL"), "LOG_LEVEL must stay overridable"


def test_ducklake_catalog_has_no_password() -> None:
    config = yaml.safe_load((ROOT / "config.local.yaml").read_text())
    catalog = config["services"]["dataset"]["dataset_adapter"]["config"]["catalog"]
    assert "POSTGRES_PASSWORD" not in catalog
    assert not re.search(r"://[^/@]+:[^/@]+@", catalog), "the DSN must not carry a password"


def test_services_loading_the_engine_get_pgpassword() -> None:
    for service in ("abi", "dagster"):
        assert _environment(service).get("PGPASSWORD") == "${POSTGRES_PASSWORD}", service


def test_abi_gets_the_api_key_from_the_environment_file() -> None:
    """The key check reads the process environment; the dotenv adapter does not export `.env`.

    No default: a missing key must give an empty value, so the API refuses every key
    instead of accepting a well-known one.
    """
    assert _environment("abi").get("ABI_API_KEY") == "${ABI_API_KEY}"


# Services that still set a literal key. Remove a name when its own task fixes it.
_LITERAL_API_KEY_EXCEPTIONS = {"mcp-server"}


def test_no_service_sets_the_api_key_to_a_literal_value() -> None:
    literal = []
    for name, service in _services().items():
        entries = service.get("environment") or []
        if isinstance(entries, dict):
            entries = [f"{key}={value}" for key, value in entries.items()]
        for entry in entries:
            key, _, value = entry.partition("=")
            if key == "ABI_API_KEY" and not value.startswith("${"):
                literal.append(name)
    assert set(literal) == _LITERAL_API_KEY_EXCEPTIONS, literal
