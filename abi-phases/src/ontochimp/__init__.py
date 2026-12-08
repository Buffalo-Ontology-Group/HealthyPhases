"""OntoChimp terms: show the terms that OntoChimp keeps for a project key.

OntoChimp is a document analysis and ontology tool. This module calls one
route of its API, ``POST /ontochimp_retrieve_proj``, from our backend, and
serves the result to the Nexus app ``ontochimp:terms``. It never calls the
OntoChimp routes that write.

Configuration example (the URL is read from the secret service by the name
``ONTOCHIMP_API_URL``; see ``factory.with_secrets``):

    module: ontochimp
    enabled: true
"""

from naas_abi_core import logger
from naas_abi_core.module.Module import (
    BaseModule,
    ModuleConfiguration,
    ModuleDependencies,
)
from naas_abi_core.services.secret.Secret import Secret
from pydantic import ConfigDict, field_validator


class OntochimpConfiguration(ModuleConfiguration):
    #: Normally left out here and read from the secret service by name
    #: (``ABIModule.configuration``); a value set here wins. Keep it out of
    #: the config files in git: the repository is public.
    api_url: str | None = None

    # A validation error must not show the URL (pydantic adds the input to
    # its message, which goes to the boot log). Pydantic merges this with
    # the configuration of ModuleConfiguration (extra="forbid").
    model_config = ConfigDict(hide_input_in_errors=True)

    @field_validator("api_url")
    @classmethod
    def _normalized(cls, value: str | None) -> str | None:
        from ontochimp.factory import normalize_api_url

        return normalize_api_url(value)

    def __repr_args__(self):
        # The URL is not a secret value, but it stays out of logs.
        for name, value in super().__repr_args__():
            yield name, ("***" if name == "api_url" and value else value)


class ABIModule(BaseModule[OntochimpConfiguration]):
    Configuration = OntochimpConfiguration
    dependencies: ModuleDependencies = ModuleDependencies(modules=[], services=[Secret])

    _with_secrets: OntochimpConfiguration | None = None

    @property
    def configuration(self) -> OntochimpConfiguration:
        """The module configuration, with ``api_url`` read from the engine's
        secret service by name when it is unset. A name that is not in
        ``.env`` leaves it unset: the engine starts and the API answers 409."""
        if self._with_secrets is None:
            from ontochimp.factory import with_secrets

            self._with_secrets = with_secrets(
                self._configuration, self._engine.services.secret.get
            )
        return self._with_secrets

    def on_initialized(self) -> None:
        super().on_initialized()
        from ontochimp.factory import missing_settings

        missing = missing_settings(self.configuration)
        if missing:
            logger.warning("ontochimp is not configured: set " + ", ".join(missing))

    def api(self, app) -> None:
        """Mount the terms API. A failure is logged, not raised, so the rest
        of the engine still serves."""
        try:
            from ontochimp.adapters.primary.terms_api import router
            from ontochimp.factory import terms_lookup

            app.include_router(router(terms_lookup(self.configuration)))
            logger.debug("Mounted ontochimp API at /ontochimp/api")
        except Exception:  # noqa: BLE001
            logger.exception("Failed to mount the ontochimp API")
