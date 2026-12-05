import json

import pytest

from phases_v2.disagreements import judge_claim_pairs as script
from phases_v2.disagreements.judgement import DEFAULT_MAX_USD, DEFAULT_WORKERS


def test_defaults_are_the_current_rule_and_the_cap():
    args = script.parse(["--model", "openai/gpt-4.1-mini"])
    assert args.rule_id is None and args.limit is None and args.pairs is None
    assert (args.max_usd, args.workers) == (DEFAULT_MAX_USD, DEFAULT_WORKERS)
    assert not args.estimate and not args.dry_run


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "m", "--estimate", "--dry-run"],
        ["--model", "m", "--paper", "p", "--collection", "c"],
        [],
    ],
)
def test_wrong_options_are_refused(capsys, argv):
    with pytest.raises(SystemExit):
        script.parse(argv)


def test_the_options_reach_the_stage_and_the_report_is_one_json_line(
    monkeypatch, capsys
):
    import phases_v2
    from phases_v2.disagreements import judgement_factory
    from phases_v2.disagreements.judgement import Report

    seen = {}

    def judge_all(engine, **options):
        seen.update(options)
        return [
            Report(run_id="r", model_id=options["model_id"], prompt_id=p, rule_id="x")
            for p in ("p1", "p2")
        ]

    monkeypatch.setattr(judgement_factory, "judge_all", judge_all)
    monkeypatch.setattr(
        phases_v2.ABIModule,
        "get_instance",
        classmethod(
            lambda cls: type("M", (), {"engine": None, "configuration": "c"})()
        ),
    )
    script.main(
        ["--model", "m", "--max-usd", "8", "--limit", "20", "--dry-run", "--rule", "x",
         "--pairs", "mixed"]
    )  # fmt: skip
    assert seen["max_usd"] == 8.0 and seen["limit"] == 20
    assert seen["dry_run"] and not seen["estimate_only"]
    assert seen["rule_id"] == "x" and seen["configuration"] == "c"
    assert seen["pairs"] == "mixed"
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line)["prompt_id"] for line in lines] == ["p1", "p2"]
