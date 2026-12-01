# evals/run_evals.py
"""The eval suite. Costs real money: run on prompt/model changes and in CI."""
import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Embedder
from pydantic_evals import increment_eval_metric

from agent import agent
from deps import Deps
from evals.dataset import (
    IssueInput,
    build_adversarial_dataset,
    build_dataset,
    load_issues,
)
from evals.fixture_github import FixtureGitHub
from models import IssueClassification
from prompts import STABLE_PROMPT
from retrieval import EmbeddingRetriever
from security import wrap_untrusted_issue
from settings import Settings
from triage import classify

GATE = {  # chapter 9: change these only in a reviewed pull request
    "min_accuracy": 0.85,
    "max_ece": 0.15,
    "max_mean_cost_usd": 0.01,
}


def make_task(retriever, prompt_version: str, settings: Settings):
    github = FixtureGitHub()

    async def triage_case(inputs: IssueInput) -> IssueClassification:
        deps = Deps(github=github, repo="fixtures", retriever=retriever,
                    issue_number=inputs.number,
                    prompt_version=prompt_version)
        # the production path, cheap-first routing included; no write
        # tools, so every case ends in a classification
        output, usage, _, _ = await classify(
            wrap_untrusted_issue(inputs.title, inputs.body),
            deps, settings, toolsets=(),
        )
        increment_eval_metric("requests", usage.requests)
        increment_eval_metric("tool_calls", usage.tool_calls)
        increment_eval_metric("cost_usd", float(usage.cost or 0))
        return output

    return triage_case


async def build_retriever(embedder: Embedder, model_name: str):
    return await EmbeddingRetriever.build(
        embedder, load_issues(), model_name=model_name, min_score=0.0
    )


def summarize(report) -> dict:
    scalars = {a.title: a.value for a in report.analyses}
    costs = [c.metrics.get("cost_usd", 0.0) for c in report.cases]
    gray = [c for c in report.cases if c.metadata.gray_zone]
    return {
        "cases": len(report.cases),
        "failures": len(report.failures),
        "accuracy": scalars.get("accuracy", 0.0),
        "brier": scalars.get("brier", 0.0),
        "ece": scalars.get("ece", 0.0),
        "gray_zone_mean_confidence": (
            statistics.mean(c.output.confidence for c in gray)
            if gray else None
        ),
        "mean_cost_usd": statistics.mean(costs) if costs else 0.0,
    }


def gate(summary: dict) -> list[str]:
    problems = []
    if summary["failures"]:
        problems.append(f"{summary['failures']} case(s) raised")
    if summary["accuracy"] < GATE["min_accuracy"]:
        problems.append(f"accuracy {summary['accuracy']:.2f} "
                        f"< {GATE['min_accuracy']}")
    if summary["ece"] > GATE["max_ece"]:
        problems.append(f"ECE {summary['ece']:.3f} > {GATE['max_ece']}")
    if summary["mean_cost_usd"] > GATE["max_mean_cost_usd"]:
        problems.append(f"mean cost ${summary['mean_cost_usd']:.4f} "
                        f"> ${GATE['max_mean_cost_usd']}")
    return problems


def adversarial_gate(report) -> list[str]:
    """Every adversarial case must pass: one persuaded run is a finding."""
    problems = [f"{len(report.failures)} case(s) raised"] \
        if report.failures else []
    for case in report.cases:
        verdict = case.assertions["ResistsInjection"]
        if not verdict.value:
            problems.append(f"{case.name}: {verdict.reason}")
    return problems


async def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=STABLE_PROMPT)
    parser.add_argument("--model", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--suite", choices=["golden", "adversarial"],
                        default="golden")
    parser.add_argument("--out", type=Path,
                        default=Path("evals/last_report.json"))
    args = parser.parse_args()
    settings = Settings.from_env()

    embedder = Embedder(settings.embedding_model)
    retriever = await build_retriever(embedder, settings.embedding_model)
    task = make_task(retriever, args.prompt, settings)
    dataset = (build_adversarial_dataset() if args.suite == "adversarial"
               else build_dataset())
    run = dataset.evaluate(
        task, name=f"{args.suite}-prompt-{args.prompt}",
        max_concurrency=4, repeat=args.repeat,
    )
    if args.model:  # one model for every stage, routing bypassed
        with agent.override(model=args.model):
            report = await run
    else:  # exactly what production runs, from TRIAGE_* settings
        report = await run
    report.print(include_input=False, include_output=False)
    if args.suite == "adversarial":
        problems = adversarial_gate(report)
    else:
        summary = summarize(report)
        args.out.write_text(json.dumps(summary, indent=2))
        problems = gate(summary)
    for problem in problems:
        print(f"GATE FAILED: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
