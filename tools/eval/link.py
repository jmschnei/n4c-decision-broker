#!/usr/bin/env python3
"""Step 0b: entity linking for the Wikidata questions (QALD), run once WITH internet.

    N4C_EVAL_USER_AGENT='n4c-eval/0.1 (mailto:you@institution)' \
    python3 -I tools/eval/link.py --data datasets/normalized [--sources qald10,qald9plus]

Compute nodes have no internet, so candidates are looked up here and written to
<data>/links.jsonl ({"id", "entities": [...], "properties": [...]}); generate.py --links reads it.
Only the question text is used: spans of content words are searched with Wikidata's
wbsearchentities (items and properties, in the question's language). The few-shot examples that
generate.py will pick for each question are linked too, so prompts show the format consistently.

Recall against the gold query's wd:/wdt: IRIs is reported as a diagnostic only; gold is never
used to pick candidates. Lookups are cached in <data>/wikidata_search_cache.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # tools/eval
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # tools/
import httpx  # noqa: E402

API = "https://www.wikidata.org/w/api.php"
WIKIDATA_SOURCES = ("qald10", "qald9plus")
import generate  # noqa: E402  (loads the broker's stdlib-only text2sparql module)

# Spans, title detection and the junk filter live in n4c_decision_broker/text2sparql.py,
# shared with the broker's live linker.
t2s = generate.t2s
STOP, TOKEN, TITLE_GLUE, JUNK = t2s.STOP, t2s.TOKEN, t2s.TITLE_GLUE, t2s.JUNK
spans, titles, is_junk = t2s.spans, t2s.titles, t2s.is_junk


class Searcher:
    """wbsearchentities with an on-disk cache and polite spacing."""

    def __init__(self, cache_path: Path, user_agent: str, interval: float = 0.2, offline: bool = False):
        self.path, self.interval, self.last, self.offline = cache_path, interval, 0.0, offline
        self.http = httpx.Client(timeout=30, headers={"User-Agent": user_agent})
        self.cache: dict[str, list] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line:
                    d = json.loads(line)
                    self.cache[d["key"]] = d["hits"]
        self.calls = 0

    def search(self, text: str, lang: str, kind: str, limit: int) -> list[dict]:
        key = f"{kind}|{lang}|{limit}|{text.lower()}"
        if key in self.cache:
            return self.cache[key]
        if self.offline:  # cache only: for tuning the linker without API calls
            return []
        for attempt in range(4):
            wait = self.interval - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            r = self.http.get(API, params={"action": "wbsearchentities", "search": text, "language": lang,
                                           "uselang": lang, "type": kind, "limit": limit, "format": "json"})
            self.last = time.time()
            if r.status_code == 403 and "robot policy" in r.text:
                raise SystemExit("Wikidata rejected the User-Agent (403, https://w.wiki/4wJS): set "
                                 "N4C_EVAL_USER_AGENT='n4c-eval/0.1 (mailto:you@institution)'")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * 2 ** attempt)
                continue
            r.raise_for_status()
            hits = [{"id": h["id"], "label": h.get("label") or "", "description": h.get("description") or ""}
                    for h in r.json().get("search", [])]
            break
        else:
            raise SystemExit(f"Wikidata search kept failing for {text!r}")
        self.calls += 1
        self.cache[key] = hits
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "hits": hits}, ensure_ascii=False) + "\n")
        return hits


def link(row: dict, s: Searcher, max_entities: int = 12, max_props: int = 8) -> dict:
    return {"id": row["id"], **t2s.link_candidates(row["question"], row["language"], s.search,
                                                   max_entities, max_props)}


def gold_ids(sparql: str) -> tuple[set[str], set[str]]:
    ents = set(re.findall(r"(?:wd:|/entity/)(Q\d+)", sparql))
    props = set(re.findall(r"(?:wdt:|p:|ps:|pq:|/prop/(?:direct/|statement/|qualifier/)?)(P\d+)", sparql))
    return ents, props


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--sources", default=",".join(WIKIDATA_SOURCES))
    ap.add_argument("--shots", type=int, default=3, help="also link the few-shot examples generate.py picks")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N questions")
    ap.add_argument("--user-agent", default=os.environ.get("N4C_EVAL_USER_AGENT", ""))
    ap.add_argument("--offline", action="store_true", help="use only cached searches (no API calls)")
    args = ap.parse_args()
    if not args.offline and "@" not in args.user_agent and "http" not in args.user_agent:
        ap.error("Wikidata needs contact info in the User-Agent: --user-agent or N4C_EVAL_USER_AGENT="
                 "'n4c-eval/0.1 (mailto:you@institution)'")

    keep = set(args.sources.split(","))
    sample = [json.loads(l) for l in (args.data / "eval_sample.jsonl").read_text(encoding="utf-8").splitlines() if l]
    sample = [r for r in sample if r["source"] in keep]
    if args.limit:
        sample = sample[: args.limit]
    pool_rows = []
    for src in sorted(keep):
        pool_rows += [json.loads(l) for l in (args.data / f"{src}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    pool = generate.ShotPool(pool_rows)
    todo = {r["id"]: r for r in sample}
    for r in sample:
        for shot in pool.shots(r, args.shots):
            todo.setdefault(shot["id"], shot)

    out_path = args.data / "links.jsonl"
    links = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line:
                d = json.loads(line)
                links[d["id"]] = d
    s = Searcher(args.data / "wikidata_search_cache.jsonl", args.user_agent, offline=args.offline)
    for n, (qid, row) in enumerate(sorted(todo.items()), 1):
        links[qid] = link(row, s)
        if n % 25 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} linked, {s.calls} API calls", file=sys.stderr, flush=True)
    out_path.write_text("".join(json.dumps(links[k], ensure_ascii=False) + "\n" for k in sorted(links)),
                        encoding="utf-8")

    # diagnostic: does the gold query's IRIs appear among the candidates? (never used above)
    common_e = {i for i, _ in generate.WIKIDATA_COMMON_ITEMS}
    common_p = {i for i, _ in generate.WIKIDATA_COMMON_PROPS}
    rec = {k: [] for k in ("e", "e+common", "p", "p+common")}
    for r in sample:
        ge, gp = gold_ids(r["sparql"])
        ce = {e["id"] for e in links[r["id"]]["entities"]}
        cp = {p["id"] for p in links[r["id"]]["properties"]}
        if ge:
            rec["e"].append(len(ge & ce) / len(ge))
            rec["e+common"].append(len(ge & (ce | common_e)) / len(ge))
        if gp:
            rec["p"].append(len(gp & cp) / len(gp))
            rec["p+common"].append(len(gp & (cp | common_p)) / len(gp))
    print(f"{len(sample)} questions (+{len(todo) - len(sample)} few-shot examples) -> {out_path}")
    print("gold recall (diagnostic): " + ", ".join(f"{k} {statistics.fmean(v):.3f}" for k, v in rec.items() if v)
          + f"  (n={len(rec['e'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
