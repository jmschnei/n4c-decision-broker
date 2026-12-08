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
STOP = set("""
a an the of in on at to for from by with and or not no is are was were be been being do does did has have had
who whom whose what which when where why how many much me give list show tell name all any some there this that
these those it its his her their my your our as than more most less least also into about after before between
during over under up down out off again then once can could would should will shall may might must
der die das den dem des ein eine einer eines einem einen und oder nicht kein keine ist sind war waren wird werden
wurde wurden hat haben hatte hatten wer wen wem wessen was welche welcher welches welchen wann wo wie viele viel
gib zeige nenne liste alle es sie er im in am an auf aus bei mit nach von vor zu zum zur über unter durch für
gegen um als auch noch ob dass seit bis wieviele sich gibt
el la los las un una unos unas y o no es son fue fueron era eran ha han había quién quiénes qué cuál cuáles
cuándo dónde cómo cuántos cuántas cuánto dame muestra nombra lista todos todas de del en con por para sin sobre
entre desde hasta al se su sus que como más menos hay está están
""".split())
TOKEN = re.compile(r"[\w'’-]+", re.UNICODE)


def spans(question: str, max_len: int = 4, lang: str = "en") -> list[str]:
    """Search strings: runs of content words and their sub-spans, longest first. German genitive
    nouns also get a variant without -s/-es ("Harzgebirges" -> "Harzgebirge"): labels are nominative."""
    toks = [re.sub(r"['’]s?$", "", t) for t in TOKEN.findall(question)]  # Aristotle's -> Aristotle
    toks = [t for t in toks if t]
    runs, cur = [], []
    for t in toks:
        if (t.lower() in STOP and not (t.isupper() and len(t) > 1)) or t.isdigit():  # "UN" is not "un"
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        runs.append(cur)
    out = titles(question, lang)  # quoted and Title Case names keep their inner stopwords
    for run in runs:
        for n in range(min(max_len, len(run)), 0, -1):
            for i in range(len(run) - n + 1):
                s = " ".join(run[i:i + n])
                if (len(s) > 2 or s.isupper()) and s not in out:  # UN, EU: acronyms are kept
                    out.append(s)
                if (lang == "de" and n == 1 and len(s) > 5 and s[0].isupper() and s.endswith("s")
                        and not s.endswith(("is", "us", "ss", "os", "as"))):
                    base = s[:-1]
                    if base not in out:
                        out.append(base)
    return sorted(out, key=lambda x: -len(x.split()))  # stable: longest spans first


TITLE_GLUE = {"of", "the", "in", "and", "a", "on", "for", "von", "der", "die", "das", "des", "und", "im",
              "de", "del", "la", "el", "los", "las", "y", "en"}


def titles(question: str, lang: str = "en") -> list[str]:
    """Names that contain stopwords: "quoted text" and Title Case runs glued by of/the/de...
    (not in German, where every noun is capitalized)."""
    out = [m.strip() for m in re.findall(r"[\"“„«‚']([^\"“”„«»‘’']{3,80})[\"”“»‘’']", question)]
    toks = TOKEN.findall(question) if lang != "de" else []
    i = 0
    while i < len(toks):
        if toks[i][:1].isupper() and i > 0:  # sentence-initial word is capitalized anyway
            j = i + 1
            while j < len(toks) and (toks[j][:1].isupper() or
                                     (toks[j].lower() in TITLE_GLUE and j + 1 < len(toks) and toks[j + 1][:1].isupper())):
                j += 1
            if j - i >= 3 and any(t.lower() in TITLE_GLUE for t in toks[i:j]):
                start = i - 1 if toks[i - 1].lower() == "the" else i
                out.append(" ".join(toks[start:j]))
            i = j
        else:
            i += 1
    return [re.sub(r"['’]s$", "", t) for t in dict.fromkeys(out)]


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


# Search hits that are never what a question means: scholarly articles, disambiguation/list pages
# and sentence-like labels (wbsearchentities matches title prefixes).
JUNK = re.compile(r"(?i)scholarly article|scientific article|wissenschaftlicher artikel|art[ií]culo cient[ií]fico|"
                  r"wikimedia|begriffskl[aä]rung|desambiguaci[oó]n|disambiguation")


def is_junk(h: dict) -> bool:
    label = h.get("label") or ""
    return bool(JUNK.search(h.get("description") or "")) or len(label.split()) > 6 or label.endswith("?")


def link(row: dict, s: Searcher, max_entities: int = 12, max_props: int = 8) -> dict:
    lang = row["language"] if row["language"] in ("en", "de", "es") else "en"
    ents, props = {}, {}
    for span in spans(row["question"], lang=lang):
        for rank, h in enumerate(x for x in s.search(span, lang, "item", 3) if not is_junk(x)):
            ents.setdefault(h["id"], {**h, "mention": span, "_score": (len(span.split()), -rank)})
        if len(span.split()) <= 2:  # relations are short phrases ("born", "population")
            for rank, h in enumerate(s.search(span, lang, "property", 2)):
                props.setdefault(h["id"], {**h, "mention": span, "_score": (len(span.split()), -rank)})

    def top(d, k):
        best = sorted(d.values(), key=lambda h: (-h["_score"][0], -h["_score"][1], h["id"]))[:k]
        return [{k2: v for k2, v in h.items() if k2 != "_score"} for h in best]
    return {"id": row["id"], "entities": top(ents, max_entities), "properties": top(props, max_props)}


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
    import generate  # ShotPool: link exactly the examples the prompts will use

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
