"""n4c-decision-broker command line interface."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from n4c_decision_broker import __version__
from n4c_decision_broker.audit import AuditLog
from n4c_decision_broker.broker import ModelBroker
from n4c_decision_broker.cache import DecisionCache
from n4c_decision_broker.client import OllamaClient as JevClient
from n4c_decision_broker.fallback import HoldBackend, LLMFallbackBackend
from n4c_decision_broker.models import QuestionPolicy, QuestionSpec
from n4c_decision_broker.testing import FakeJev, demo_questions, demo_records


def _split_head(spec: str, flag: str) -> tuple[str, str, list[str]]:
    """'id=instruction|rest1|rest2' -> (id, instruction, [rest...])."""
    qid, eq, rest = spec.partition("=")
    if not eq:
        raise SystemExit(f"{flag} expects id=instruction|... (got {spec!r})")
    parts = rest.split("|")
    if not parts[0].strip():
        raise SystemExit(f"{flag} is missing its instruction (got {spec!r})")
    return qid.strip(), parts[0].strip(), [p.strip() for p in parts[1:] if p.strip()]


def _parse_choice(spec: str) -> QuestionSpec:
    qid, instruction, parts = _split_head(spec, "--choice")
    if not parts:
        raise SystemExit(f"--choice expects at least one option: id=instruction|key:desc (got {spec!r})")
    criteria: dict[str, str] = {}
    for part in parts:
        key, _, desc = part.partition(":")
        if not key:
            raise SystemExit(f"malformed choice option {part!r} in {spec!r}")
        criteria[key.strip()] = desc.strip()
    return QuestionSpec(id=qid, type="choice", instructions=instruction, criteria=criteria)


def _parse_score(spec: str) -> QuestionSpec:
    qid, instruction, levels = _split_head(spec, "--score")
    if not levels:
        raise SystemExit(f"--score expects levels: id=instruction|level1|level2 (got {spec!r})")
    return QuestionSpec(id=qid, type="score", instructions=instruction, criteria=levels)


def _parse_noul(spec: str) -> QuestionSpec:
    qid, _, rest = spec.partition("=")
    if not rest:
        raise SystemExit(f"--noul expects id=instruction (got {spec!r})")
    return QuestionSpec(id=qid.strip(), type="noul", instructions=rest.strip())


def _load_questions(args: argparse.Namespace) -> list[QuestionSpec]:
    questions: list[QuestionSpec] = []
    if args.questions_file:
        data = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = list(data.values())
        questions.extend(QuestionSpec.model_validate(q) for q in data)
    for spec in args.choice or []:
        questions.append(_parse_choice(spec))
    for spec in args.score or []:
        questions.append(_parse_score(spec))
    for spec in args.noul or []:
        questions.append(_parse_noul(spec))
    if not questions:
        raise SystemExit("no questions provided (use --questions-file, --choice, --score or --noul)")
    return questions


def _load_policy(args: argparse.Namespace) -> QuestionPolicy:
    policy = QuestionPolicy()
    if getattr(args, "auto_threshold", None) is not None:
        policy = policy.model_copy(update={"auto_threshold": args.auto_threshold})
    if getattr(args, "review_threshold", None) is not None:
        policy = policy.model_copy(update={"review_threshold": args.review_threshold})
    return policy


def _build_broker(args: argparse.Namespace, offline: bool = False) -> ModelBroker:
    audit = AuditLog(Path(args.audit_log))
    cache = DecisionCache(path=Path(args.cache_file)) if not args.no_cache else None
    if offline:
        client: Any = FakeJev(seed="n4c-decision-broker-demo")
        fallback: Any = HoldBackend()
    else:
        client = JevClient(model=args.model)
        fallback = LLMFallbackBackend() if args.llm_fallback else HoldBackend()
    return ModelBroker(
        client=client,
        fallback=fallback,
        cache=cache,
        audit=audit,
        policy=_load_policy(args),
    )


def _print_response(resp: Any, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(resp.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return
    print(f"request {resp.request_id}  state_sha256={resp.state_sha256[:12]}…  "
          f"{resp.latency_ms} ms  cost≈${resp.cost_estimate_usd or 0}")
    for a in resp.answers:
        value = a.choice or (a.noul_label if a.noul is not None else (a.score if a.score is not None else ""))
        conf = f" conf={a.confidence:.2f}" if a.confidence is not None else ""
        flag = "" if a.status.value == "decided" else "  ← " + a.status.value.upper()
        print(f"  {a.question_id:<16} {str(value):<14} src={a.source:<14}{conf}{flag}")
        if a.error:
            print(f"    error: {a.error}")


def cmd_decide(args: argparse.Namespace) -> int:
    broker = _build_broker(args)
    try:
        resp = broker.decide(state=args.state, questions=_load_questions(args), use_cache=not args.no_cache)
    finally:
        broker.close()
    _print_response(resp, as_json=args.json)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    broker = _build_broker(args, offline=True)
    questions = demo_questions()
    records = demo_records()
    print(f"offline demo — FakeJev, {len(records)} records, {len(questions)} questions each\n")
    results = broker.batch(records, questions)
    for i, resp in enumerate(results, start=1):
        print(f"record {i}: {records[i-1]!r}")
        for a in resp.answers:
            value = a.choice or (a.noul_label if a.noul is not None else (a.score if a.score is not None else ""))
            conf = f"conf={a.confidence:.2f}  " if a.confidence is not None else "conf=-        "
            probs = f"p={a.probabilities}" if a.probabilities else ""
            print(f"   - {a.question_id:<12} -> {str(value):<14} {a.status.value:<10} {conf}{probs}")
        print()
    print("metrics:", json.dumps(broker.metrics()))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = records.get("records", [records])
    broker = _build_broker(args)
    try:
        results = broker.batch(records, _load_questions(args), max_workers=args.workers)
    finally:
        broker.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n")
    print(f"wrote {len(results)} decisions to {out}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from n4c_decision_broker.calibration import (
        calibrate, collect, load_labeled, load_observations, save_observations,
    )

    if args.from_observations:  # recompute offline from a previous run, no model calls
        obs = load_observations(args.from_observations)
    else:
        if not args.labeled:
            raise SystemExit("--labeled is required (or pass --from-observations)")
        records = load_labeled(args.labeled)
        questions = _load_questions(args)
        client = JevClient(model=args.model)
        try:
            obs = collect(client, records, questions,
                          progress=lambda i, n: print(f"\r{i}/{n} records", end="", file=sys.stderr))
        finally:
            client.close()
        print(file=sys.stderr)
        save_observations(obs, args.obs_out)
    report = calibrate(obs, target_auto=args.target_auto, target_review=args.target_review,
                       min_support=args.min_support)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _models(spec: str) -> list[str]:
    return [m for m in spec.replace(",", " ").split() if m]


def _build_ensemble(args: argparse.Namespace):
    from n4c_decision_broker.sparql import (
        SparqlEnsemble, WikidataLinker, default_kgs, load_examples, load_policy_file,
    )

    policies = load_policy_file(args.sparql_policy) if args.sparql_policy else {}
    models = _models(args.sparql_models) if args.sparql_models else []
    if not models:  # default: the calibrated models, best first
        models = next((p.models for p in policies.values() if p.models), [])
    if not models:
        raise SystemExit("no models: pass --sparql-models or a --sparql-policy file with models")
    return SparqlEnsemble(
        models=models,
        kgs=default_kgs(args.user_agent),
        policies=policies,
        examples=load_examples(args.examples or []),
        shots=args.shots,
        linker=WikidataLinker(args.user_agent, cache_path=args.link_cache, concurrency=args.link_concurrency),
        audit=AuditLog(Path(args.audit_log)),
    )


def cmd_sparql(args: argparse.Namespace) -> int:
    ens = _build_ensemble(args)
    try:
        d = ens.answer(args.question, kg=args.kg, language=args.language)
    finally:
        ens.close()
    if args.json:
        print(json.dumps(d.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0
    print(f"{d.status.value.upper()}  {d.votes}/{d.n_models} models agree  ({d.latency_ms / 1000:.1f} s)")
    for c in d.candidates:
        mark = "*" if c.model == d.model else " "
        out = c.error or (f"{c.rows} rows" if c.rows is not None else c.result_hash)
        print(f" {mark} {c.model:<24} {str(out)[:60]:<60} {c.result_hash or ''}")
    if d.sparql:
        print("\n" + d.sparql)
    if d.result is not None:
        bindings = (d.result.get("results") or {}).get("bindings")
        if bindings is None:
            print(f"\nASK -> {d.result.get('boolean')}")
        else:
            print(f"\n{len(bindings)} rows" + (" (truncated)" if d.truncated else ""))
            for b in bindings[:10]:
                print("  " + ", ".join(f"{k}={v.get('value')}" for k, v in b.items()))
    return 0


def cmd_sparql_batch(args: argparse.Namespace) -> int:
    from n4c_decision_broker.sparql import run_batch

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    ens = _build_ensemble(args)
    try:
        counts = run_batch(ens, rows, args.out, workers=args.workers,
                           log=lambda m: print(m, file=sys.stderr, flush=True))
    finally:
        ens.close()
    print(json.dumps({"out": str(args.out), "this_run": counts}))
    return 1 if counts.get("error") else 0


def cmd_link_cache(args: argparse.Namespace) -> int:
    """Fill the Wikidata search cache for every Wikidata example of the few-shot pool, so that at
    answer time only the question itself has to be linked."""
    from n4c_decision_broker.sparql import SOURCE_KG, WikidataLinker, load_examples

    skip = {r["id"] for r in load_examples(args.exclude or [])}
    rows = [r for r in load_examples(args.examples)
            if SOURCE_KG.get(r.get("source"), r.get("source")) == "wikidata" and r["id"] not in skip]
    if args.limit:
        rows = rows[: args.limit]
    linker = WikidataLinker(args.user_agent, cache_path=args.link_cache, concurrency=args.link_concurrency)
    started, ran = time.time(), 0
    try:
        for i in range(0, len(rows), 50):
            ran += linker.prefetch([(r["question"], r["language"]) for r in rows[i:i + 50]], strict=False)
            print(f"  {min(i + 50, len(rows))}/{len(rows)} examples  {ran} searches  "
                  f"{len(linker.failures)} failed  {linker.throttled} throttled (429)  "
                  f"interval {linker.interval:.2f}s  {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    finally:
        linker.close()
    for f in linker.failures[:10]:
        print(f"  failed: {f}", file=sys.stderr)
    print(json.dumps({"examples": len(rows), "searches": ran, "failed": len(linker.failures),
                      "throttled": linker.throttled, "cached": len(linker.cache), "cache": str(args.link_cache)}))
    # failed searches are only missing from the cache (searched live later): fail the job only if
    # most of them failed, which means Wikidata is unreachable or blocking us
    return 1 if ran and len(linker.failures) > ran / 2 else 0


def cmd_calibrate_sparql(args: argparse.Namespace) -> int:
    from n4c_decision_broker.sparql import calibrate_agreement

    records = []
    for path in args.scores:
        records += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    policies = calibrate_agreement(records, _models(args.models), auto_accuracy=args.target_auto,
                                   review_accuracy=args.target_review, min_n=args.min_n)
    report = {
        "scores": [str(p) for p in args.scores],
        "targets": {"auto_accuracy": args.target_auto, "review_accuracy": args.target_review, "min_n": args.min_n},
        "kgs": {kg: p.model_dump(mode="json") for kg, p in policies.items()},
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from n4c_decision_broker.server import create_app, load_api_keys
    except ImportError as exc:
        raise SystemExit("server extras missing — install with: pip install 'n4c-decision-broker[server]'") from exc
    keys = load_api_keys()
    if not keys and args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(
            f"refusing to listen on {args.host} without authentication: "
            "set N4C_BROKER_API_KEYS (comma-separated) or bind to 127.0.0.1"
        )
    if not keys:
        print("warning: no N4C_BROKER_API_KEYS set — REST API is unauthenticated (loopback only)", file=sys.stderr)
    broker = _build_broker(args)
    sparql = _build_ensemble(args) if (args.sparql_models or args.sparql_policy) else None
    uvicorn.run(create_app(broker, api_keys=keys, sparql=sparql), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    broker = _build_broker(args)
    print(json.dumps(broker.metrics(), ensure_ascii=False, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    log = AuditLog(Path(args.audit_log))
    entries = log.recent(limit=args.limit)
    if not entries:
        print("(no audit entries yet)")
        return 0
    for e in entries:
        print(json.dumps(e, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="n4c-decision-broker", description="Confidence-governed broker over local Ollama System One models (e.g. nimble)")
    parser.add_argument("--version", action="version", version=f"n4c-decision-broker {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--questions-file", type=Path, help="JSON list/dict of QuestionSpec objects")
        p.add_argument("--choice", action="append", metavar="id=instruction|opt:desc|opt:desc", help="add a choice question")
        p.add_argument("--score", action="append", metavar="id=instruction|level1|level2", help="add a score question")
        p.add_argument("--noul", action="append", metavar="id=instruction", help="add a noul question")
        p.add_argument("--auto-threshold", type=float, default=None)
        p.add_argument("--review-threshold", type=float, default=None)
        p.add_argument("--model", default=None, help="Ollama model (default: nimble)")
        p.add_argument("--llm-fallback", action="store_true", help="use FALLBACK_LLM_* env for escalations")
        p.add_argument("--audit-log", default="audit/decisions.jsonl")
        p.add_argument("--cache-file", default="audit/cache.json")
        p.add_argument("--no-cache", action="store_true")

    p_decide = sub.add_parser("decide", help="ask a single governed decision (live Jev call)")
    add_common(p_decide)
    p_decide.add_argument("--state", required=True)
    p_decide.add_argument("--json", action="store_true", help="JSON output")
    p_decide.set_defaults(func=cmd_decide)

    p_demo = sub.add_parser("demo", help="offline demo with a deterministic FakeJev (no API key)")
    add_common(p_demo)
    p_demo.set_defaults(func=cmd_demo)

    p_batch = sub.add_parser("batch", help="enrich a JSON list of records")
    add_common(p_batch)
    p_batch.add_argument("--input", required=True, type=Path)
    p_batch.add_argument("--workers", type=int, default=4, help="parallel records (default 4)")
    p_batch.add_argument("--out", default="audit/batch.jsonl", type=Path)
    p_batch.set_defaults(func=cmd_batch)

    p_cal = sub.add_parser("calibrate", help="calibrate routing thresholds on labeled records")
    add_common(p_cal)
    p_cal.add_argument("--from-observations", type=Path, help="reuse saved observations (no model calls)")
    p_cal.add_argument("--obs-out", type=Path, default=Path("audit/calibration_observations.json"))
    p_cal.add_argument("--labeled", type=Path,
                       help='JSON list of {"state": ..., "labels": {question_id: value}}')
    p_cal.add_argument("--target-auto", type=float, default=0.95, help="min accuracy of auto-decided answers")
    p_cal.add_argument("--target-review", type=float, default=0.80, help="min accuracy above the review threshold")
    p_cal.add_argument("--min-support", type=int, default=5, help="min answers backing a threshold")
    p_cal.add_argument("--out", type=Path, default=Path("audit/calibration.json"))
    p_cal.set_defaults(func=cmd_calibrate)

    def add_sparql(p: argparse.ArgumentParser) -> None:
        p.add_argument("--sparql-models", help="Ollama models that vote (default: those in --sparql-policy)")
        p.add_argument("--sparql-policy", type=Path, help="per-KG thresholds from calibrate-sparql")
        p.add_argument("--examples", type=Path, action="append",
                       help="few-shot pool: normalized dataset JSONL (repeatable)")
        p.add_argument("--shots", type=int, default=3)
        p.add_argument("--user-agent", default=None,
                       help="contact info for Wikidata (default: N4C_EVAL_USER_AGENT)")
        p.add_argument("--link-cache", type=Path, help="Wikidata search cache (JSONL)")
        p.add_argument("--link-concurrency", type=int, default=3,
                       help="parallel Wikidata searches (request starts stay >= 0.2 s apart; 1 = serial)")

    p_serve = sub.add_parser("serve", help="run the REST server")
    add_common(p_serve)
    add_sparql(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8787)
    p_serve.set_defaults(func=cmd_serve)

    p_sparql = sub.add_parser("sparql", help="text-to-SPARQL: several models vote on the result")
    add_sparql(p_sparql)
    p_sparql.add_argument("--question", required=True)
    p_sparql.add_argument("--kg", default="wikidata", help="wikidata | golem")
    p_sparql.add_argument("--language", default="en")
    p_sparql.add_argument("--audit-log", default="audit/decisions.jsonl")
    p_sparql.add_argument("--json", action="store_true", help="JSON output")
    p_sparql.set_defaults(func=cmd_sparql)

    p_spb = sub.add_parser("sparql-batch",
                           help="text-to-SPARQL over a JSONL of dataset rows (validation; resumable)")
    add_sparql(p_spb)
    p_spb.add_argument("--input", required=True, type=Path,
                       help="JSONL rows: id, question, language, source (or kg); group/sparql optional")
    p_spb.add_argument("--out", required=True, type=Path, help="decisions JSONL (appended; done ids skipped)")
    p_spb.add_argument("--workers", type=int, default=2, help="questions in parallel (each runs all models)")
    p_spb.add_argument("--limit", type=int, default=0, help="only the first N rows")
    p_spb.add_argument("--audit-log", default="audit/decisions.jsonl")
    p_spb.set_defaults(func=cmd_sparql_batch)

    p_lc = sub.add_parser("link-cache",
                          help="pre-fill the Wikidata search cache for the few-shot examples (resumable)")
    p_lc.add_argument("--examples", type=Path, action="append", required=True,
                      help="normalized dataset JSONL (repeatable); only Wikidata sources are linked")
    p_lc.add_argument("--link-cache", type=Path, required=True)
    p_lc.add_argument("--link-concurrency", type=int, default=1,
                      help="parallel searches (default 1: bulk traffic is better serial for Wikidata)")
    p_lc.add_argument("--user-agent", default=None, help="contact info for Wikidata (default: N4C_EVAL_USER_AGENT)")
    p_lc.add_argument("--exclude", type=Path, action="append",
                      help="JSONL whose ids are not linked (e.g. the questions to answer, for honest latency)")
    p_lc.add_argument("--limit", type=int, default=0)
    p_lc.set_defaults(func=cmd_link_cache)

    p_csp = sub.add_parser("calibrate-sparql",
                           help="per-KG agreement thresholds from scored evaluation runs (item_scores.jsonl)")
    p_csp.add_argument("--scores", type=Path, action="append", required=True, help="item_scores.jsonl (repeatable)")
    p_csp.add_argument("--models", required=True, help="the models that vote")
    p_csp.add_argument("--target-auto", type=float, default=0.7, help="min accuracy of decided answers")
    p_csp.add_argument("--target-review", type=float, default=0.3, help="min accuracy of review answers")
    p_csp.add_argument("--min-n", type=int, default=10, help="min questions backing an agreement level")
    p_csp.add_argument("--out", type=Path)
    p_csp.set_defaults(func=cmd_calibrate_sparql)

    p_metrics = sub.add_parser("metrics", help="print broker metrics")
    add_common(p_metrics)
    p_metrics.set_defaults(func=cmd_metrics)

    p_audit = sub.add_parser("audit", help="show recent audit entries")
    p_audit.add_argument("--audit-log", default="audit/decisions.jsonl")
    p_audit.add_argument("--limit", type=int, default=20)
    p_audit.set_defaults(func=cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
