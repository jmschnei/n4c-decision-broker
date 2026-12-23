#!/usr/bin/env python3
"""Score the SPARQL broker's decisions (n4c-decision-broker sparql-batch) against gold queries.

Uses score.py's execution scoring (same exec_match: column order ignored, gold failed/empty
excluded), so the numbers are comparable to the evaluation and to the calibration table.

    python3 -I tools/eval/score_broker.py --rows results/broker/heldout.jsonl \
        --decisions results/broker/decisions.jsonl \
        --policy evaluation/sparql_agreement_policy.json --out results/broker/scores

Writes
  item_scores.jsonl  one row per (question, model) in score.py's format (exec_match, exec_hash),
                     so calibrate-sparql, route.py and compare.py work on it too
  broker_scores.jsonl one row per question: status, votes, winner, exec_match of the answer
  report.md / report.json
    - per KG and status: share of questions and accuracy of the answer, next to the accuracy
      the calibration predicted for those agreement levels
    - per KG and votes: the same, per agreement level
    - per KG: each model alone, the vote (status ignored), the oracle
    - latency of the decisions (all models in parallel) and of each model
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

SOURCE_KG = {"qald10": "wikidata", "qald9plus": "wikidata"}
STATUSES = ("decided", "review", "escalated")


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def pct(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)


def latest(decisions: list[dict]) -> dict[str, dict]:
    """Last successful decision per id (sparql-batch appends; failed rows are retried)."""
    out = {}
    for d in decisions:
        if not d.get("error"):
            out[d["id"]] = d
    return out


def score_decisions(ex, rows: dict[str, dict], decisions: dict[str, dict]) -> tuple[list[dict], list[dict], dict]:
    items, questions = [], []
    skipped = defaultdict(int)
    for qid, d in sorted(decisions.items()):
        row = rows.get(qid)
        if row is None:
            skipped["unknown_id"] += 1
            continue
        per_model, excluded = {}, None
        for c in d["candidates"]:
            s = score.exec_scores(ex, row, c.get("sparql") or "")
            for flag in ("exec_unavailable", "exec_gold_failed", "exec_gold_empty"):
                if s.get(flag):
                    excluded = flag
            item = {"id": qid, "model": c["model"], "source": row["source"], "language": row["language"],
                    "group": row["group"], "split": "heldout", "latency_s": (c.get("latency_ms") or 0) / 1000,
                    "sparql_generated": c.get("sparql") or "", "broker_hash": c.get("result_hash"),
                    "broker_error": c.get("error"), **s}
            items.append(item)
            per_model[c["model"]] = s.get("exec_match")
        if excluded:
            skipped[excluded] += 1
            continue
        winner = d.get("model")
        questions.append({
            "id": qid, "source": row["source"], "kg": d["kg"], "language": row["language"],
            "complexity": row.get("complexity"),
            "status": d["status"], "votes": d["votes"], "n_models": d["n_models"], "model": winner,
            "exec_match": bool(per_model.get(winner)) if winner else False,
            "answered": winner is not None, "models": per_model,
            "oracle": any(bool(v) for v in per_model.values()), "latency_ms": d.get("latency_ms"),
        })
    return items, questions, dict(skipped)


def expected(policy: dict | None, votes: list[int]) -> float | None:
    """Accuracy the calibration table predicts for these agreement levels (weighted by n)."""
    if not policy:
        return None
    table = {r["votes"]: r for r in policy.get("table", [])}
    rows = [table[v] for v in votes if v in table]
    n = sum(r["n"] for r in rows)
    return round(sum(r["accuracy"] * r["n"] for r in rows) / n, 3) if n else None


def report(questions: list[dict], items: list[dict], policies: dict) -> dict:
    out: dict = {"n_questions": len(questions), "kgs": {}}
    by_kg: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        by_kg[q["kg"]].append(q)
    for kg, qs in sorted(by_kg.items()):
        pol = policies.get(kg)
        n_models = max(q["n_models"] for q in qs)
        dec = pol["decided_min_votes"] if pol else n_models
        rev = pol["review_min_votes"] if pol else min(2, n_models)
        levels = {"decided": [v for v in range(dec, n_models + 1)],
                  "review": [v for v in range(rev, min(dec, n_models + 1))],
                  "escalated": [v for v in range(0, rev)]}
        status_rows = []
        for st in STATUSES:
            sub = [q for q in qs if q["status"] == st]
            k = sum(q["exec_match"] for q in sub)
            status_rows.append({"status": st, "n": len(sub), "share": round(len(sub) / len(qs), 3),
                                "accuracy": round(k / len(sub), 3) if sub else None, "ci": wilson(k, len(sub)),
                                "calibration": expected(pol, levels[st])})
        vote_rows = []
        for v in range(n_models, -1, -1):
            sub = [q for q in qs if q["votes"] == v]
            k = sum(q["exec_match"] for q in sub)
            vote_rows.append({"votes": v, "n": len(sub), "share": round(len(sub) / len(qs), 3),
                              "accuracy": round(k / len(sub), 3) if sub else None, "ci": wilson(k, len(sub)),
                              "calibration": expected(pol, [v])})
        models = sorted({m for q in qs for m in q["models"]})
        model_rows = [{"model": m, "accuracy": round(sum(bool(q["models"].get(m)) for q in qs) / len(qs), 3)}
                      for m in models]
        lat = [q["latency_ms"] / 1000 for q in qs if q.get("latency_ms") is not None]
        mlat = {m: [i["latency_s"] for i in items if i["model"] == m and SOURCE_KG.get(i["source"], i["source"]) == kg]
                for m in models}
        out["kgs"][kg] = {
            "n": len(qs), "policy": {"decided_min_votes": dec, "review_min_votes": rev},
            "by_status": status_rows, "by_votes": vote_rows, "models": model_rows,
            "vote_accuracy": round(sum(q["exec_match"] for q in qs) / len(qs), 3),
            "oracle": round(sum(q["oracle"] for q in qs) / len(qs), 3),
            "latency_s": {"p50": pct(lat, 0.5), "p90": pct(lat, 0.9),
                          "models": {m: {"p50": pct(v, 0.5), "p90": pct(v, 0.9)} for m, v in mlat.items()}},
            # complexity comes from the gold query: the broker cannot see it, but the mix of easy
            # and hard questions moves every accuracy (the evaluation sample oversampled hard ones)
            "by_complexity": [{"complexity": c, "votes": v, "n": len(s), "accuracy": round(sum(q["exec_match"] for q in s) / len(s), 3)}
                              for c in ("easy", "medium", "hard") for v in range(n_models, -1, -1)
                              for s in [[q for q in qs if q.get("complexity") == c and q["votes"] == v]] if s],
            "by_source": {src: {"n": len(s), "vote_accuracy": round(sum(q["exec_match"] for q in s) / len(s), 3),
                                "decided": sum(q["status"] == "decided" for q in s)}
                          for src in sorted({q["source"] for q in qs})
                          for s in [[q for q in qs if q["source"] == src]]},
        }
    return out


def fmt(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def acc_ci(s: dict) -> str:
    return "-" if not s["n"] else f"{s['accuracy']:.3f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]"


def to_markdown(rep: dict, skipped: dict) -> str:
    out = ["# SPARQL broker on held-out questions", "",
           f"{rep['n_questions']} questions scored. Excluded: {skipped or 'none'} "
           "(gold query failed or empty, endpoint unavailable). `accuracy` = exec_match of the "
           "returned answer (no answer counts as wrong), 95% Wilson CI; `calibration` = what the "
           "evaluation sample predicted for the same agreement levels.", ""]
    for kg, r in rep["kgs"].items():
        p = r["policy"]
        out += [f"## {kg} (n={r['n']}; decided >= {p['decided_min_votes']} votes, review >= {p['review_min_votes']})", "",
                "| status | n | share | accuracy [95% CI] | calibration |", "|---|---|---|---|---|"]
        for s in r["by_status"]:
            out.append(f"| {s['status']} | {s['n']} | {s['share']:.3f} | {acc_ci(s)} | {fmt(s['calibration'])} |")
        out += ["", "| votes | n | share | accuracy [95% CI] | calibration |", "|---|---|---|---|---|"]
        for s in r["by_votes"]:
            out.append(f"| {s['votes']} | {s['n']} | {s['share']:.3f} | {acc_ci(s)} | {fmt(s['calibration'])} |")
        lat = r["latency_s"]
        out += ["", "| | exec_match | latency p50 / p90 (s) |", "|---|---|---|"]
        for m in r["models"]:
            ml = lat["models"].get(m["model"], {})
            out.append(f"| {m['model']} | {m['accuracy']:.3f} | {fmt(ml.get('p50'), 1)} / {fmt(ml.get('p90'), 1)} |")
        out.append(f"| **vote** (broker answer) | {r['vote_accuracy']:.3f} | {fmt(lat['p50'], 1)} / {fmt(lat['p90'], 1)} |")
        out.append(f"| oracle (any model right) | {r['oracle']:.3f} | |")
        if r.get("by_complexity"):
            out += ["", "| complexity | votes | n | accuracy |", "|---|---|---|---|"]
            for c in r["by_complexity"]:
                out.append(f"| {c['complexity']} | {c['votes']} | {c['n']} | {c['accuracy']:.3f} |")
        if len(r["by_source"]) > 1:
            out += ["", "| source | n | vote accuracy | decided |", "|---|---|---|---|"]
            for src, s in r["by_source"].items():
                out.append(f"| {src} | {s['n']} | {s['vote_accuracy']:.3f} | {s['decided']} |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, type=Path, help="the JSONL given to sparql-batch --input (with gold sparql)")
    ap.add_argument("--decisions", required=True, type=Path, help="sparql-batch --out")
    ap.add_argument("--policy", type=Path, help="agreement policy file (calibration accuracy for comparison)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--qald-endpoint", help="SPARQL endpoint for QALD (default: WDQS)")
    ap.add_argument("--user-agent", default=os.environ.get("N4C_EVAL_USER_AGENT", "n4c-decision-broker-eval/0.1"))
    args = ap.parse_args()
    if args.qald_endpoint:
        score.ENDPOINTS["qald10"] = score.ENDPOINTS["qald9plus"] = args.qald_endpoint
    rows = {r["id"]: r for r in read(args.rows)}
    decisions = latest(read(args.decisions))
    policies = json.loads(args.policy.read_text())["kgs"] if args.policy else {}
    args.out.mkdir(parents=True, exist_ok=True)
    ex = score.Executor(args.out / "exec_cache.jsonl", user_agent=args.user_agent)
    try:
        items, questions, skipped = score_decisions(ex, rows, decisions)
    finally:
        ex.close()
    rep = report(questions, items, policies)
    rep["excluded"] = skipped
    for name, data in (("item_scores.jsonl", items), ("broker_scores.jsonl", questions)):
        (args.out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(rep, skipped)
    (args.out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
