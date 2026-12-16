"""The deploy workflow must hand the server the script as it is written.

With ``script_stop: true``, ``appleboy/ssh-action`` trims each line of the script
and adds a shell line after it. Inside a heredoc, those lines become part of the
document: Python loses its indentation and gets shell code, so the step always
fails.
"""

import re
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _ssh_steps():
    for workflow in sorted(WORKFLOWS.glob("*.y*ml")):
        for job in yaml.safe_load(workflow.read_text())["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("appleboy/ssh-action@"):
                    yield f"{workflow.name}: {step['name']}", step["with"]


def test_no_step_with_script_stop_has_a_heredoc() -> None:
    steps = dict(_ssh_steps())
    assert steps, "no SSH step found, so this test checks nothing"
    broken = [
        name
        for name, inputs in steps.items()
        if inputs.get("script_stop") and re.search(r"(?<!<)<<(?!<)", inputs["script"])
    ]
    assert not broken, broken
