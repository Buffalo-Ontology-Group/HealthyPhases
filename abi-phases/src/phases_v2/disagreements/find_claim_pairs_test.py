import pytest

from phases_v2.disagreements import find_claim_pairs as script
from phases_v2.disagreements.domain import DEFAULT_K, DEFAULT_MAX_USD, DEFAULT_THRESHOLD


def test_defaults_are_the_provisional_rule_and_the_cap():
    args = script.parse(["--model", "openai/gpt-4.1-mini"])
    assert (args.k, args.threshold, args.max_usd) == (
        DEFAULT_K,
        DEFAULT_THRESHOLD,
        DEFAULT_MAX_USD,
    )
    assert args.paper_ids is None and args.collection_id is None
    assert not args.estimate and not args.dry_run and not args.ends_only


@pytest.mark.parametrize(
    "modes", [["--estimate", "--dry-run"], ["--dry-run", "--ends-only"]]
)
def test_modes_cannot_be_combined(capsys, modes):
    with pytest.raises(SystemExit):
        script.parse(["--model", "m", *modes])


def test_papers_and_a_collection_cannot_be_combined(capsys):
    with pytest.raises(SystemExit):
        script.parse(["--model", "m", "--paper", "p", "--collection", "c"])


def test_the_model_is_required(capsys):
    with pytest.raises(SystemExit):
        script.parse([])


def test_the_options_reach_the_stage(monkeypatch, capsys):
    import phases_v2
    from phases_v2.disagreements import factory
    from phases_v2.disagreements.domain import Report

    seen = {}

    def find_pairs(engine, **options):
        seen.update(options)
        return Report(model_id=options["model_id"], rule_id="r")

    monkeypatch.setattr(factory, "find_pairs", find_pairs)
    monkeypatch.setattr(
        phases_v2.ABIModule,
        "get_instance",
        classmethod(
            lambda cls: type("M", (), {"engine": None, "configuration": "c"})()
        ),
    )
    script.main(
        [
            "--model",
            "m",
            "--threshold",
            "0.7",
            "--target-threshold",
            "0.9",
            "--paper",
            "a",
            "--paper",
            "b",
            "--estimate",
        ]
    )
    assert (seen["subject_threshold"], seen["target_threshold"]) == (0.7, 0.9)
    assert seen["configuration"] == "c"
    assert seen["paper_ids"] == ["a", "b"] and seen["estimate_only"] is True
    assert '"rule_id": "r"' in capsys.readouterr().out


def test_an_explicit_zero_threshold_is_passed_on_not_replaced(monkeypatch, capsys):
    import phases_v2
    from phases_v2.disagreements import factory
    from phases_v2.disagreements.domain import Report

    seen = {}

    def find_pairs(engine, **options):
        seen.update(options)
        return Report(model_id=options["model_id"], rule_id="r")

    monkeypatch.setattr(factory, "find_pairs", find_pairs)
    monkeypatch.setattr(
        phases_v2.ABIModule,
        "get_instance",
        classmethod(
            lambda cls: type("M", (), {"engine": None, "configuration": None})()
        ),
    )
    script.main(["--model", "m", "--subject-threshold", "0"])
    assert seen["subject_threshold"] == 0.0
    assert seen["target_threshold"] == DEFAULT_THRESHOLD


def test_a_zero_threshold_is_refused_by_the_rule():
    from phases_v2.disagreements.domain import CandidateRule

    with pytest.raises(ValueError, match="subject_threshold"):
        CandidateRule(subject_threshold=0.0)
