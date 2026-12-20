"""Build RunResult objects directly, without running a suite."""

from datetime import UTC, datetime

from yardstick.results import CaseInfo, ModelInfo, RunResult, Sample, ScorerInfo
from yardstick.scorers import ScoreResult

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def make_run(
    outcomes: dict[str, dict[str, list[float]]],
    *,
    suite: str = "demo",
    provider: str = "openai",
    threshold: float = 0.5,
) -> RunResult:
    """outcomes[model][case] is the list of per-repeat scores; a score >= threshold passes."""
    samples = []
    case_ids: list[str] = []
    for model, cases in outcomes.items():
        for case, scores in cases.items():
            if case not in case_ids:
                case_ids.append(case)
            for repeat, value in enumerate(scores):
                passed = value >= threshold
                samples.append(
                    Sample(
                        model=model,
                        case=case,
                        repeat=repeat,
                        output=f"output for {case}",
                        latency_s=0.5 + 0.01 * repeat,
                        input_tokens=100,
                        output_tokens=20,
                        stop_reason="end_turn",
                        scores=[ScoreResult(scorer="check", value=value, passed=passed)],
                        score=value,
                        passed=passed,
                    )
                )
    return RunResult(
        yardstick_version="test",
        suite=suite,
        suite_path="suite.yaml",
        suite_hash="abc",
        started_at=NOW,
        finished_at=NOW,
        repeats=max(len(s) for cases in outcomes.values() for s in cases.values()),
        seed=0,
        models=[ModelInfo(label=m, provider=provider, model=m) for m in outcomes],
        scorers=[ScorerInfo(name="check", type="exact", weight=1.0)],
        cases=[CaseInfo(id=c) for c in case_ids],
        samples=samples,
    )
