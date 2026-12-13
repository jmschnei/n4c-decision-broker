#!/usr/bin/env python3
"""Held-out questions for validating the SPARQL broker: rows that were NOT in eval_sample.jsonl.

The agreement thresholds (evaluation/sparql_agreement_policy.json) were calibrated on the
evaluation sample, so their accuracy has to be checked on other questions.

    python3 -I tools/eval/heldout.py --data datasets/normalized \
        --n golem=150,qald10=100,qald9plus=100 --out results/broker/heldout.jsonl

QALD: questions whose group (question id, i.e. any language version) is in the sample are
excluded too. GOLEM: every template is in the sample, so held-out rows are new instances of
known templates (only the rows themselves are excluded); that is also what the broker sees in
production. Picks are seeded, balanced over languages and spread over groups.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def pick(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n rows, languages balanced, at most ceil(n / #groups) per group while that is possible."""
    rows = sorted(rows, key=lambda r: r["id"])
    rng.shuffle(rows)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)
    langs = sorted(by_lang)
    cap = max(1, math.ceil(n / max(1, len({r["group"] for r in rows}))))
    picked, per_group, used = [], Counter(), set()
    for limit in (cap, None):  # second pass fills up if the cap left us short
        queues = {lang: list(by_lang[lang]) for lang in langs}
        while len(picked) < n and any(queues.values()):
            for lang in langs:
                q = queues[lang]
                while q:
                    r = q.pop(0)
                    if r["id"] in used or (limit is not None and per_group[r["group"]] >= limit):
                        continue
                    picked.append(r)
                    used.add(r["id"])
                    per_group[r["group"]] += 1
                    break
                if len(picked) == n:
                    break
        if len(picked) == n:
            break
    return picked


def select(data: Path, wanted: dict[str, int], seed: int = 1) -> tuple[list[dict], dict]:
    sample = read(data / "eval_sample.jsonl")
    ids = {r["id"] for r in sample}
    groups = {r["group"] for r in sample}
    out, report = [], {}
    for src, n in wanted.items():
        rows = [r for r in read(data / f"{src}.jsonl") if r["id"] not in ids]
        unseen = [r for r in rows if r["group"] not in groups]
        # Unseen groups only, unless that leaves too few (GOLEM: all templates are in the sample).
        pool, strict = (unseen, True) if len(unseen) >= n else (rows, False)
        got = pick(pool, n, random.Random(f"{seed}:{src}"))
        out += got
        report[src] = {"n": len(got), "pool": len(pool), "unseen_groups_only": strict,
                       "languages": dict(Counter(r["language"] for r in got)),
                       "groups": len({r["group"] for r in got})}
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="normalized dir (eval_sample.jsonl + <source>.jsonl)")
    ap.add_argument("--n", default="golem=150,qald10=100,qald9plus=100", help="source=count,...")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    wanted = {k: int(v) for k, v in (kv.split("=") for kv in args.n.split(","))}
    rows, report = select(args.data, wanted, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "rows": len(rows), "by_source": report}, indent=2))


if __name__ == "__main__":
    main()
