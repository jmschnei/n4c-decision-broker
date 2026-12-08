"""Paired comparison of two scoring runs (e.g. without vs. with entity linking).

Only (question, model) pairs present in both runs and executable in both
(exec_match not None) are compared; 95% CIs come from a paired bootstrap.

    python3 -I tools/eval/compare.py \
        --base evaluation/eval-2026-12-04/item_scores.jsonl \
        --new evaluation/eval-linked-2026-12-08/item_scores.jsonl \
        --out evaluation/eval-linked-2026-12-08/compare.md
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    with path.open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[(r["id"], r["model"])] = r
    return out


def bootstrap(diffs: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float]:
    if not diffs:
        return 0.0, 0.0
    rnd = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def is_empty(r: dict) -> bool:
    return r.get("exec_hash") in ("empty", "bool:False")


def compare(base: dict, new: dict, keys=("model", "source", "language")) -> dict:
    shared = [k for k in new if k in base]
    groups: dict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    for k in shared:
        a, b = base[k], new[k]
        groups[(b["model"],)].append((a, b))
        for key in keys[1:]:
            groups[(b["model"], f"{key}={b.get(key)}")].append((a, b))
    rows = []
    for g, pairs in sorted(groups.items()):
        ex = [(a, b) for a, b in pairs if a.get("exec_match") is not None and b.get("exec_match") is not None]
        d = [float(b["exec_match"]) - float(a["exec_match"]) for a, b in ex]
        lo, hi = bootstrap(d)
        rows.append({
            "group": " | ".join(g),
            "n": len(ex),
            "base": round(mean(float(a["exec_match"]) for a, _ in ex), 3),
            "new": round(mean(float(b["exec_match"]) for _, b in ex), 3),
            "diff": round(mean(d), 3),
            "ci": [round(lo, 3), round(hi, 3)],
            "fixed": sum(1 for x in d if x > 0),
            "broken": sum(1 for x in d if x < 0),
            "iri_recall": [round(mean(a.get("iri_recall") or 0 for a, _ in pairs), 3),
                           round(mean(b.get("iri_recall") or 0 for _, b in pairs), 3)],
            "empty": [sum(is_empty(a) for a, _ in pairs), sum(is_empty(b) for _, b in pairs)],
            "exec_error": [sum(bool(a.get("exec_error")) for a, _ in pairs),
                           sum(bool(b.get("exec_error")) for _, b in pairs)],
            "latency_p50": [round(statistics.median(a.get("latency_s") or 0 for a, _ in pairs), 2),
                            round(statistics.median(b.get("latency_s") or 0 for _, b in pairs), 2)],
        })
    return {"pairs": len(shared), "rows": rows}


def to_markdown(rep: dict, base_name: str, new_name: str) -> str:
    out = [f"# {new_name} vs {base_name}", "",
           f"{rep['pairs']} shared (question, model) pairs. `exec_match` compared on pairs executable "
           "in both runs; `diff` = new - base with 95% paired-bootstrap CI; fixed/broken = questions "
           "that flipped. iri_recall, empty results, execution errors and median latency are "
           "`base -> new` over all shared pairs.", "",
           "| group | n | base | new | diff [95% CI] | fixed / broken | iri_recall | empty | exec_error | latency p50 (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        out.append(
            f"| {r['group']} | {r['n']} | {r['base']:.3f} | {r['new']:.3f} | "
            f"{r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['fixed']} / {r['broken']} | "
            f"{r['iri_recall'][0]:.3f} -> {r['iri_recall'][1]:.3f} | {r['empty'][0]} -> {r['empty'][1]} | "
            f"{r['exec_error'][0]} -> {r['exec_error'][1]} | {r['latency_p50'][0]} -> {r['latency_p50'][1]} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="markdown report (a .json twin is written next to it)")
    args = ap.parse_args()
    rep = compare(load(args.base), load(args.new))
    md = to_markdown(rep, args.base.parent.name, args.new.parent.name)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md)
        args.out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(md)


if __name__ == "__main__":
    main()
