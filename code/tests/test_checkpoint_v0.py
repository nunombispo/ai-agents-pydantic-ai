# tests/test_checkpoint_v0.py
"""The chapter 2-3 'bad version' still imports and runs, offline."""
import os
import subprocess
import sys
from pathlib import Path

V0 = Path(__file__).parent.parent / "checkpoints" / "ch03"

SCRIPT = """
import asyncio
from pydantic_ai.models.test import TestModel
from agent import agent
from comment import format_comment

async def main():
    with agent.override(model=TestModel()):
        result = await agent.run("Title: crash\\n\\nBody: it segfaults")
    print(format_comment(result.output))

asyncio.run(main())
"""


def run_v0(extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "PYTHONPATH")}
    env.update(extra_env)
    return subprocess.run([sys.executable, "-c", SCRIPT], cwd=V0, env=env,
                          capture_output=True, text=True, timeout=60)


def test_v0_needs_a_key_at_import_time():
    proc = run_v0({})
    assert proc.returncode != 0
    assert "ANTHROPIC_API_KEY" in proc.stderr  # the chapter 4 surprise


def test_v0_runs_with_test_model():
    proc = run_v0({"ANTHROPIC_API_KEY": "sk-ant-not-a-real-key"})
    assert proc.returncode == 0, proc.stderr
    assert "**[Maintainer Bot]** Automated triage:" in proc.stdout
