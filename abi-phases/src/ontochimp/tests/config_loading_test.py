"""Boot with and without ONTOCHIMP_API_URL in .env, as on production.

The engine renders config.yaml with Jinja, and ``{{ secret.NAME }}`` raises
when NAME is not in the secret store. These tests load the real configuration
files with the engine's own loader, then build the module on the dotenv
secret service.
"""

import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from naas_abi_core.engine.engine_configuration.EngineConfiguration import (
    EngineConfiguration,
    GlobalConfig,
)
from naas_abi_core.services.secret.adaptors.secondary.dotenv_secret_secondaryadaptor import (
    DotenvSecretSecondaryAdaptor,
)
from naas_abi_core.services.secret.Secret import Secret

from ontochimp import ABIModule, OntochimpConfiguration
from ontochimp.tests.conftest import Reply

ROOT = Path(__file__).resolve().parents[3]  # abi-phases/
CONFIG_FILES = ("config.yaml", "config.local.yaml")
API = "/ontochimp/api"
TOKEN = "ontochimp-test-token"


def secret_names(text: str) -> set[str]:
    return set(re.findall(r"secret\.([A-Za-z0-9_]+)", text))


def module_entry(text: str) -> str:
    match = re.search(r"\n  - module: ontochimp\n(?:(?!\n  - ).)*", text, re.S)
    assert match, "ontochimp module entry not found"
    return match.group(0)


def boot(config_file, env, tmp_path, monkeypatch):
    """Load ``config_file`` as the engine does, with only ``env`` in .env."""
    text = (ROOT / config_file).read_text()
    for name in secret_names(text) | {"ONTOCHIMP_API_URL"}:
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "deployment"
    home.mkdir()
    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    monkeypatch.chdir(home)  # the dotenv adapter reads ./.env
    monkeypatch.setattr(sys, "stdin", io.StringIO())  # no TTY to prompt on

    loaded = EngineConfiguration.from_yaml_content(text, base_dir=str(ROOT))

    (entry,) = [m for m in loaded.modules if m.module == "ontochimp"]
    assert entry.enabled
    configuration = OntochimpConfiguration(
        global_config=GlobalConfig.model_construct(), **(entry.config or {})
    )
    secret = Secret([DotenvSecretSecondaryAdaptor(path=str(home / ".env"))])
    services = SimpleNamespace(secret=secret)
    return ABIModule(SimpleNamespace(services=services), configuration)


def other_secrets(config_file: str) -> dict[str, str]:
    """A value for every secret that the file names. "1" parses as every
    type that the configuration asks for."""
    return dict.fromkeys(sorted(secret_names((ROOT / config_file).read_text())), "1")


def client_for(module) -> TestClient:
    app = FastAPI()
    module.api(app)
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", TOKEN)


@pytest.mark.parametrize("config_file", CONFIG_FILES)
def test_the_module_entry_holds_no_url_and_no_secret_template(config_file):
    entry = module_entry((ROOT / config_file).read_text())

    assert secret_names(entry) == set()
    assert "api_url" not in entry
    assert "://" not in entry
    (loaded,) = [
        m
        for m in yaml.safe_load((ROOT / config_file).read_text())["modules"]
        if m["module"] == "ontochimp"
    ]
    assert loaded == {"module": "ontochimp", "enabled": True}


@pytest.mark.parametrize("config_file", CONFIG_FILES)
def test_the_engine_starts_without_the_url(
    config_file, tmp_path, monkeypatch, log_messages
):
    module = boot(config_file, other_secrets(config_file), tmp_path, monkeypatch)
    module.on_initialized()
    client = client_for(module)

    assert client.get(f"{API}/settings").json() == {
        "configured": False,
        "missing": ["ONTOCHIMP_API_URL"],
    }
    refused = client.get(f"{API}/projects/156/terms")
    assert refused.status_code == 409
    assert "ONTOCHIMP_API_URL" in refused.json()["detail"]
    assert any(
        "ontochimp is not configured: set ONTOCHIMP_API_URL" in m for m in log_messages
    )


@pytest.mark.parametrize("config_file", CONFIG_FILES)
def test_the_engine_starts_with_the_url_and_serves_terms(
    config_file, tmp_path, monkeypatch, ontochimp, log_messages
):
    env = {**other_secrets(config_file), "ONTOCHIMP_API_URL": ontochimp.url + "/"}

    module = boot(config_file, env, tmp_path, monkeypatch)
    module.on_initialized()
    client = client_for(module)

    assert client.get(f"{API}/settings").json() == {"configured": True, "missing": []}
    terms = client.get(f"{API}/projects/156/terms").json()
    assert terms["count"] == 6
    assert terms["models"] == ["ModelA", "ModelB", "ModelC"]
    assert not any("ontochimp is not configured" in m for m in log_messages)
    assert not any(ontochimp.url in m for m in log_messages)


def test_a_failure_while_the_router_is_mounted_is_logged_not_raised(
    tmp_path, monkeypatch, log_messages
):
    module = boot(
        "config.local.yaml", other_secrets("config.local.yaml"), tmp_path, monkeypatch
    )

    class BrokenApp:
        def include_router(self, _router):
            raise RuntimeError("cannot mount")

    module.api(BrokenApp())

    assert any("Failed to mount the ontochimp API" in m for m in log_messages)


def test_the_module_reads_the_secret_service_through_the_engine(
    tmp_path, monkeypatch, ontochimp
):
    from naas_abi_core.engine.EngineProxy import EngineProxy

    env = {**other_secrets("config.local.yaml"), "ONTOCHIMP_API_URL": ontochimp.url}
    module = boot("config.local.yaml", env, tmp_path, monkeypatch)
    proxy = EngineProxy(module._engine, "ontochimp", ABIModule.dependencies)

    loaded = ABIModule(proxy, module._configuration)

    assert loaded.configuration.api_url == ontochimp.url


def test_an_unreachable_ontochimp_after_boot_gives_502(
    tmp_path, monkeypatch, ontochimp
):
    env = {**other_secrets("config.local.yaml"), "ONTOCHIMP_API_URL": ontochimp.url}
    module = boot("config.local.yaml", env, tmp_path, monkeypatch)
    ontochimp.handler = lambda _r: Reply(503, "down")

    response = client_for(module).get(f"{API}/projects/156/terms")

    assert response.status_code == 502
    assert ontochimp.url not in response.text
