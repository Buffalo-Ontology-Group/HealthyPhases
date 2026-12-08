.PHONY: install test test-app test-search test-pubmed test-pubmed-network test-psych-defgen test-psych-defgen-network test-ontochimp test-ontochimp-network test-terms lint build proto
install:
	uv sync

APP_TESTS = src/phases_v2/apps/workspace/tests
DEFINITIONS_APP_TESTS = src/psych_defgen/apps/definitions/tests
ONTOCHIMP_APP_TESTS = src/ontochimp/apps/terms/tests

test:
	uv run pytest tests src/phases_v2 src/pubmed src/openalex src/psych_defgen src/ontochimp
	node --test $(APP_TESTS)/*_test.cjs
	node --test $(DEFINITIONS_APP_TESTS)/*_test.cjs
	node --test $(ONTOCHIMP_APP_TESTS)/*_test.cjs

# The HealthyPhases workspace app on its own: manifest/packaging checks and browser logic.
test-app:
	uv run pytest src/phases_v2/apps/workspace
	node --test $(APP_TESTS)/*_test.cjs

test-search:
	uv run --with pytest pytest src/phases_v2/search src/phases_v2/app/adapters/primary/SearchAPI_test.py src/phases_v2/extraction/domain_test.py src/phases_v2/projection/probabilistic_test.py src/phases_v2/datasets/schemas_test.py src/phases_v2/orchestrations/PhasesV2Orchestration_test.py src/phases_v2/README_test.py
	node --test $(APP_TESTS)/search_test.cjs

# The term-clustering scripts carry their own dependencies (PEP 723); their
# tests need scikit-learn and scipy, which the project does not, so they run
# in a throwaway environment rather than in `make test`.
TERMS_DIR = scripts/term_clustering
TERMS_DEPS = --with pytest --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy

test-terms:
	uv run --no-project $(TERMS_DEPS) pytest $(TERMS_DIR)/tests -q

lint:
	uv run ruff check tests src/phases_v2 src/pubmed src/openalex src/psych_defgen src/ontochimp $(TERMS_DIR)

build:
	uv build

proto:
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/openalex/contracts/openalex_enrichment.pb openalex/contracts/openalex_enrichment.proto
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/pubmed/contracts/pubmed_publication.pb pubmed/contracts/pubmed_publication.proto
	uv run python src/phases_v2/extraction/contracts/extraction_generate.py
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/phases_v2/app/contracts/app_resources.pb phases_v2/app/contracts/app_resources.proto
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/phases_v2/app/contracts/pipeline_management.pb phases_v2/app/contracts/pipeline_management.proto
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/phases_v2/app/contracts/search.pb phases_v2/app/contracts/search.proto
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/phases_v2/app/contracts/prompt_playground.pb phases_v2/app/contracts/prompt_playground.proto
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/phases_v2/app/contracts/paper_results.pb phases_v2/app/contracts/paper_results.proto
	protoc -I src --descriptor_set_in=src/phases_v2/extraction/contracts/extraction_output.pb --include_imports --descriptor_set_out=src/phases_v2/disagreements/contracts/pair_judgement.pb phases_v2/disagreements/contracts/pair_judgement.proto

# Fast publisher and consumer contract checks; live agent/network tests are opt-in.
test-pubmed:
	uv run pytest src/pubmed src/phases_v2/sources
	node --test $(APP_TESTS)/library_test.cjs $(APP_TESTS)/runs_test.cjs

test-pubmed-network:
	PUBMED_NETWORK_TESTS=1 uv run pytest src/pubmed/tests/pubmed_network_test.py

.PHONY: test-openalex
test-openalex:
	uv run pytest src/openalex src/pubmed/tests/pubmed_library_test.py
	node --test $(APP_TESTS)/library_test.cjs

# The definition pipeline on fakes; the live check needs NCBI_EMAIL,
# OPENROUTER_API_KEY and OPENAI_API_KEY (NCBI_API_KEY optional).
test-psych-defgen:
	uv run pytest src/psych_defgen
	node --test $(DEFINITIONS_APP_TESTS)/*_test.cjs

test-psych-defgen-network:
	PSYCH_DEFGEN_NETWORK_TESTS=1 uv run pytest src/psych_defgen/tests/network_test.py -v -s

# The OntoChimp terms module on fakes; the live check reads ONTOCHIMP_API_URL
# from the environment and calls only the read route.
test-ontochimp:
	uv run pytest src/ontochimp
	node --test $(ONTOCHIMP_APP_TESTS)/*_test.cjs

test-ontochimp-network:
	ONTOCHIMP_NETWORK_TESTS=1 uv run pytest src/ontochimp/tests/network_test.py -v
