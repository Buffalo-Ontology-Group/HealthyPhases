"""Members must be able to sign in with a code sent by email.

Nexus makes invited accounts with a random password that nobody is told, and
self-service sign-up is off. When ``auth_password_enabled`` is on, the pinned
nexus-web login page shows only the email and password form and hides the
email code, so invited members cannot sign in at all.
"""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _nexus_config(config_file: str) -> dict:
    config = yaml.safe_load((ROOT / config_file).read_text())
    for module in config["modules"]:
        nexus = (module.get("config") or {}).get("nexus_config")
        if nexus is not None:
            return nexus
    raise AssertionError(f"{config_file} has no nexus_config")


@pytest.mark.parametrize("config_file", ["config.yaml", "config.local.yaml"])
def test_members_sign_in_with_an_email_code(config_file: str) -> None:
    nexus = _nexus_config(config_file)
    assert nexus.get("auth_password_enabled", False) is False
    assert nexus.get("magic_link_allow_signup", False) is False
