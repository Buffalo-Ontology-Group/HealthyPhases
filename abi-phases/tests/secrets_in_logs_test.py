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


# Services that still set the key. Remove a name when its own task fixes it.
_API_KEY_EXCEPTIONS = {"mcp-server"}


def test_no_service_gets_the_api_key() -> None:
    """The ABI API key has all rights on a public host, so it is off on purpose.

    The API reads it from the process environment. A container without it
    refuses every key.
    """
    services = []
    for name, service in _services().items():
        entries = service.get("environment") or []
        if isinstance(entries, dict):
            entries = list(entries)
        if any(entry.partition("=")[0] == "ABI_API_KEY" for entry in entries):
            services.append(name)
    assert set(services) == _API_KEY_EXCEPTIONS, services


def test_no_service_loads_a_whole_environment_file() -> None:
    """``env_file: .env`` would hand a service the key with every other secret."""
    loading = [name for name, service in _services().items() if "env_file" in service]
    assert not loading, loading
