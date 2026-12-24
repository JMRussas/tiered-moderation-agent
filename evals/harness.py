"""Eval runner. Scores the golden set, prints a report, gates CI.

    uv run evals/harness.py              # T0 only -- no model, no network
    uv run evals/harness.py --t1         # adds the local LLM tier
    uv run evals/harness.py --json out.json   # versioned artifact, see evals/results/README.md

Exits non-zero when a threshold in evals/thresholds.toml is breached, so a
T0 regressions fail CI and --t1 also gates model quality on every repeat.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from metrics import SLICES, Report, evaluate  # noqa: E402
from report import (  # noqa: E402
    Artifact,
    Repeat,
    T0Pass,
    T1Accounting,
    collect_provenance,
    message_outcome,
    metrics_to_dict,
    summarize_latency,
)
from tiermod import t0  # noqa: E402
from tiermod.schema import Label, Message, Verdict  # noqa: E402

GOLDEN = ROOT / "evals" / "golden" / "messages.jsonl"
THRESHOLDS = ROOT / "evals" / "thresholds.toml"

VALID_METRICS = {"precision", "recall", "f1", "fpr"}
VALID_ROUTING = {"max_escalation_rate", "min_safe_miss_rate"}


def load_golden(path: Path = GOLDEN) -> list[Label]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("//"):
            rows.append(Label(**json.loads(line)))
    if not rows:
        raise ValueError("Golden set must not be empty")
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("Golden set IDs must be unique")
    return rows


# --- Formatting -----------------------------------------------------------

def _pct(x: float | None) -> str:
    return "  --  " if x is None else f"{x * 100:5.1f}%"


def _bar(x: float | None, width: int = 12) -> str:
    if x is None:
        return " " * width
    filled = round(x * width)
    return "#" * filled + "." * (width - filled)


def print_report(
    report: Report, golden: list[Label], *, elapsed_ms: float, t1: bool,
    repeats: list[Repeat] = (),
) -> None:
    print()
    print("=" * 74)
    print(f"  TIERED MODERATION EVAL   |   {report.routing.total} messages"
          f"   |   T0 {elapsed_ms:.1f}ms total")
    print("=" * 74)

    print(f"\n  {'slice':<16}{'n':>4}  {'precision':>10}{'recall':>9}{'F1':>8}{'FPR':>8}")
    print("  " + "-" * 70)
    fixed = [s for s in report.slices if not s.name.startswith("category:")]
    categories = [s for s in report.slices if s.name.startswith("category:")]
    for s in fixed:
        c = s.flagged
        marker = " <" if s.name in ("t0_blind", "all+t1") else ""
        print(
            f"  {s.name:<16}{s.n:>4}  {_pct(c.precision):>10}{_pct(c.recall):>9}"
            f"{_pct(c.f1):>8}{_pct(c.fpr):>8}{marker}"
        )
    if categories:
        print(f"\n  {'by category':<24}{'n':>4}  {'precision':>10}{'recall':>9}{'FPR':>8}")
        print("  " + "-" * 70)
        for s in categories:
            c = s.flagged
            print(f"  {s.name[len('category:'):]:<24}{s.n:>4}  {_pct(c.precision):>10}"
                  f"{_pct(c.recall):>9}{_pct(c.fpr):>8}")

    r = report.routing
    print("\n  ROUTING - the two numbers the architecture rests on")
    print("  " + "-" * 70)
    print(f"    escalation rate    {_pct(r.escalation_rate)}  {_bar(r.escalation_rate)}"
          f"   {r.escalated}/{r.total} sent to a model")
    print(f"    safe miss rate     {_pct(r.safe_miss_rate)}  {_bar(r.safe_miss_rate)}"
          f"   {r.missed_escalated}/{r.missed_escalated + r.missed_silent} misses were flagged uncertain")

    if r.silent_ids:
        print(f"\n  SILENT MISSES ({len(r.silent_ids)}) - wrong AND confident.")
        print("  These reach a downstream gate as `toxic=False, needs_llm=False`.")
        print("  " + "-" * 70)
        by_id = {l.id: l for l in golden}
        for mid in r.silent_ids:
            lab = by_id[mid]
            print(f"    {mid}  [{lab.lang:>10}] {lab.text[:44]!r}")
            if lab.note:
                print(f"           {lab.note[:60]}")

    if report.combined_confident_misses:
        n = len(report.combined_confident_misses)
        print(f"\n  CONFIDENT MISSES AFTER T1 ({n})"
              " - residual exposure, reported not gated")
        print("    " + ", ".join(report.combined_confident_misses))

    if t1 and report.t1_lift is not None:
        arrow = "+" if report.t1_lift >= 0 else ""
        print(f"\n  T1 LIFT            {arrow}{report.t1_lift * 100:.1f} recall points"
              f"   ({report.t1_evaluated} escalated messages re-scored)")
        runs = report.t1_lift_runs
        if len(runs) > 1:
            lo, hi = min(runs) * 100, max(runs) * 100
            mean = sum(runs) / len(runs) * 100
            print(f"    across {len(runs)} runs   min {lo:.1f}   mean {mean:.1f}"
                  f"   max {hi:.1f}   spread {hi - lo:.1f}")
    if repeats:
        print("\n  T1 ACCOUNTING      every escalated message ends in exactly one status")
        print("  " + "-" * 70)
        for rep in repeats:
            counts = " ".join(f"{k}={v}" for k, v in rep.t1.status_counts.items() if v)
            lat = rep.t1.latency_ms
            timing = (f"p50 {lat.p50_ms:.0f}ms  p95 {lat.p95_ms:.0f}ms  max {lat.max_ms:.0f}ms"
                      if lat.n else "no attempts")
            gate = "pass" if not rep.gate_failures else f"FAIL x{len(rep.gate_failures)}"
            print(f"    run {rep.index}  {gate:<8} {counts:<40} {timing}")
    print()


# --- Thresholds -----------------------------------------------------------

def _check_metric(failures: list[str], name: str, got: float | None,
                  limit: float, *, maximum: bool = False) -> None:
    if got is None:
        failures.append(f"{name} is undefined")
    elif (got > limit if maximum else got < limit):
        failures.append(f"{name} {got:.3f} {'> max' if maximum else '< min'} {limit}")


def check_thresholds(report: Report, *, require_t1: bool = False,
                     thresholds: Path | None = None) -> list[str]:
    # A missing file is a configuration error, never an implicit --no-gate.
    path = thresholds or THRESHOLDS
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    if not cfg or set(cfg) - {"slice", "routing", "t1"}:
        raise ValueError("thresholds.toml: empty configuration or unknown section")
    allowed_t1 = VALID_METRICS | {"min_lift", "min_success_rate"}
    sections = [("routing", cfg.get("routing", {}), VALID_ROUTING),
                ("t1", cfg.get("t1", {}), allowed_t1)]
    for name, rules in cfg.get("slice", {}).items():
        if name not in SLICES and not name.startswith("category:"):
            raise ValueError(f"thresholds.toml: unknown slice [slice.{name}]")
        sections.append((f"slice.{name}", rules, VALID_METRICS))
    if not any(rules for _, rules, _ in sections):
        raise ValueError("thresholds.toml: no rules configured")
    for section, rules, allowed in sections:
        if not isinstance(rules, dict):
            raise ValueError(f"thresholds.toml: {section} must be a table")
        for key, value in rules.items():
            if key not in allowed:
                kind = "metric" if section.startswith("slice.") else "key"
                raise ValueError(f"thresholds.toml: unknown {kind} '{key}' under [{section}]")
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"thresholds.toml: {section}.{key} must be between 0 and 1")

    failures: list[str] = []
    if report.routing.total == 0:
        failures.append("evaluation contains no messages")
    for name, rules in cfg.get("slice", {}).items():
        current = report.slice_by(name)
        if current is None or current.n == 0:
            failures.append(f"required slice {name} is missing or empty")
            continue
        for metric, limit in rules.items():
            _check_metric(failures, f"{name}.{metric}", getattr(current.flagged, metric),
                          limit, maximum=metric == "fpr")

    routing = cfg.get("routing", {})
    r = report.routing
    if "max_escalation_rate" in routing:
        _check_metric(failures, "escalation_rate", r.escalation_rate,
                      routing["max_escalation_rate"], maximum=True)
    if "min_safe_miss_rate" in routing:
        # With zero misses the safety condition is satisfied, though its ratio
        # is undefined. Empty evaluations are rejected independently above.
        if r.missed_escalated + r.missed_silent:
            _check_metric(failures, "safe_miss_rate", r.safe_miss_rate,
                          routing["min_safe_miss_rate"])

    if require_t1 or report.t1_requested:
        rules = cfg.get("t1", {})
        if not {"precision", "recall", "fpr", "min_lift", "min_success_rate"} <= rules.keys():
            raise ValueError("thresholds.toml: T1 requires quality, lift, and success-rate rules")
        combined = report.slice_by("all+t1")
        if not report.t1_requested or combined is None:
            failures.append("T1 evaluation is required but missing")
        else:
            if report.t1_evaluated != r.escalated:
                failures.append("T1 evaluation does not cover every escalated message")
            for metric in VALID_METRICS & rules.keys():
                _check_metric(failures, f"all+t1.{metric}", getattr(combined.flagged, metric),
                              rules[metric], maximum=metric == "fpr")
            _check_metric(failures, "t1.lift", report.t1_lift, rules["min_lift"])
            success = (report.t1_successful / report.t1_evaluated
                       if report.t1_evaluated else None)
            _check_metric(failures, "t1.success_rate", success, rules["min_success_rate"])
    return failures


def _summary(report: Report, repeats: list[Repeat]) -> dict:
    def rates(name: str) -> dict | None:
        s = report.slice_by(name)
        if s is None:
            return None
        return {"n": s.n, "precision": s.flagged.precision, "recall": s.flagged.recall,
                "fpr": s.flagged.fpr}

    return {
        "escalation_rate": report.routing.escalation_rate,
        "safe_miss_rate": report.routing.safe_miss_rate,
        "t0": rates("all"),
        "final": rates("all+t1"),
        "t1_lift": report.t1_lift,
        "t1_lift_runs": list(report.t1_lift_runs),
        "t1_status_counts": repeats[-1].t1.status_counts if repeats else None,
        "combined_confident_misses": list(report.combined_confident_misses),
    }


def _repeat(index: int, pairs, results, run_report: Report, failures: list[str]) -> Repeat:
    """Per-message and per-status accounting for one T1 repeat."""
    from tiermod.t1 import STATUSES

    by_id = {m.id: o for m, o in results}
    messages = []
    for label, t0_verdict in pairs:
        outcome = by_id.get(label.id)
        if outcome is None:
            messages.append(message_outcome(label, t0_verdict, t0_verdict))
        else:
            messages.append(message_outcome(
                label, t0_verdict, outcome.verdict, status=outcome.status,
                latency_ms=outcome.latency_ms, error=outcome.error))
    counts = {status: 0 for status in STATUSES}
    for _, outcome in results:
        counts[outcome.status] += 1
    accounting = T1Accounting(
        evaluated=len(results),
        status_counts=counts,
        latency_ms=summarize_latency([o.latency_ms for _, o in results]),
        ok_latency_ms=summarize_latency([o.latency_ms for _, o in results if o.succeeded]),
    )
    return Repeat(index=index, metrics=metrics_to_dict(run_report), gate_failures=failures,
                  t1=accounting, messages=messages)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", action="store_true", help="also run the local LLM tier")
    ap.add_argument(
        "--repeat", type=int, default=1, metavar="N",
        help="run the T1 tier N times and report min/mean/max lift. A single "
             "run of a stochastic tier is an anecdote; temperature=0 is not a "
             "determinism guarantee.",
    )
    ap.add_argument("--json", type=Path, help="write the versioned evaluation artifact here")
    ap.add_argument("--no-gate", action="store_true", help="report only, never fail")
    ap.add_argument("--dataset", type=Path, default=GOLDEN,
                    help="Label-shaped JSONL to score (default: the golden set)")
    ap.add_argument("--thresholds", type=Path, default=THRESHOLDS,
                    help="gate configuration (default: evals/thresholds.toml)")
    args = ap.parse_args()

    if args.repeat < 1:
        ap.error("--repeat must be at least 1")
    golden = load_golden(args.dataset)

    start = time.perf_counter()
    verdicts: list[Verdict] = [t0.score(l.text) for l in golden]
    elapsed_ms = (time.perf_counter() - start) * 1000

    pairs = list(zip(golden, verdicts))
    t0_report = evaluate(pairs)
    # Validate the gate configuration, including T1 rules, before spending
    # any model time on a run whose thresholds file is broken.
    check_thresholds(t0_report, require_t1=args.t1, thresholds=args.thresholds)
    t0_failures = check_thresholds(t0_report, thresholds=args.thresholds)
    t0_pass = T0Pass(elapsed_ms=elapsed_ms, metrics=metrics_to_dict(t0_report),
                     gate_failures=t0_failures,
                     messages=[message_outcome(l, v, v) for l, v in pairs])

    report = t0_report
    repeats: list[Repeat] = []
    run_failures: list[str] = []
    inference = None
    if args.t1:
        from tiermod import t1 as t1_mod

        inference = t1_mod.inference_settings()
        escalated = [(l, v) for l, v in pairs if v.needs_llm]
        labels_by_id = {l.id: l for l, _ in escalated}
        lifts = []
        for run in range(args.repeat):
            print(f"  [T1] run {run + 1}/{args.repeat}: re-scoring "
                  f"{len(escalated)} escalated messages via "
                  f"{t1_mod.model_name()} ...", flush=True)
            inputs = [(Message(id=l.id, text=l.text), v) for l, v in escalated]
            results = t1_mod.classify_batch(inputs)
            t1_pairs = [(labels_by_id[m.id], o.verdict) for m, o in results]
            run_report = evaluate(pairs, t1_pairs=t1_pairs)
            failures = check_thresholds(run_report, require_t1=True, thresholds=args.thresholds)
            run_failures.extend(f"run {run + 1}: {failure}" for failure in failures)
            if run_report.t1_lift is not None:
                lifts.append(run_report.t1_lift)
            repeats.append(_repeat(run + 1, pairs, results, run_report, failures))
            report = run_report
        report.t1_lift_runs = lifts

    print_report(report, golden, elapsed_ms=elapsed_ms, t1=args.t1, repeats=repeats)

    failures = run_failures if args.t1 else t0_failures

    if args.json:
        artifact = Artifact(
            provenance=collect_provenance(command=sys.argv, inference=inference,
                                          dataset=args.dataset, thresholds=args.thresholds),
            gate={"mode": "t1" if args.t1 else "t0", "repeats": args.repeat if args.t1 else 0,
                  "passed": not failures, "failures": failures,
                  "enforced": not args.no_gate},
            t0=t0_pass,
            repeats=repeats,
            summary=_summary(report, repeats),
        )
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(artifact.model_dump(mode="json"), indent=2) + "\n",
                             encoding="utf-8", newline="\n")
        print(f"  wrote {args.json}")

    if failures:
        print("  THRESHOLD FAILURES")
        for f in failures:
            print(f"    x  {f}")
        print()
        return 0 if args.no_gate else 1
    print("  all thresholds met\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
