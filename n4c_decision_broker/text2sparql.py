"""Text-to-SPARQL prompting shared by the broker (n4c_decision_broker.sparql) and the
evaluation scripts (tools/eval). Standard library only: the eval container has httpx but not
pydantic, so tools/eval loads this file directly (see tools/eval/generate.py) instead of
importing the package. Keeping one copy guarantees the broker prompts exactly as evaluated.

- prompts: system note per KG, few-shot retrieval (ShotPool), Wikidata candidate block,
  GOLEM schema, extraction of the query from a model reply
- linking: question spans and filtering of Wikidata label-search hits
- results: order-insensitive hash of a SPARQL JSON result (cross-model voting)
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Callable

# --------------------------------------------------------------------------- prompts
SOURCES_NOTE = {
    "spider4sparql": "Write the query for a small knowledge graph from the Spider benchmark "
                     "(prefix ':' is the graph's default namespace).",
    "golem": "The knowledge graph is GOLEM, metadata about fan fiction stories "
             "(prefixes golem:, gc:, dc:).",
    "qald10": "The knowledge graph is Wikidata (entities wd:Q..., properties wdt:P...).",
    "qald9plus": "The knowledge graph is Wikidata (entities wd:Q..., properties wdt:P...).",
}
# GOLEM schema shown with --schema, read from the endpoint (predicate counts, one story's
# triples, value counts of the categorical predicates; 2026-12), not from the gold queries.
GOLEM_SCHEMA = """GOLEM schema. Every story is a node ?story with these predicates (prefix golem: <https://golemlab.eu/graph/>):
- golem:title, golem:summary: plain strings (match titles exactly, e.g. ?story golem:title "Two Hearts Divided")
- golem:fandom: plain string, e.g. "Harry Potter - J. K. Rowling" (golem:category usually repeats it)
- golem:author: author id string, e.g. "A000030202"
- golem:characters: one value per character, e.g. "Draco Malfoy"; golem:socialRelationships: pairings, e.g. "Draco Malfoy/Harry Potter"
- golem:keyword (and golem:genre): one value per tag, e.g. "Fluff and Angst", "Happy Ending"
- golem:romanticCategory: "M/M", "F/M", "Gen", "F/F", "Multi", "Other"
- golem:contentWarning: "No Archive Warnings Apply", "Creator Chose Not To Use Archive Warnings", "Graphic Depictions Of Violence", "Major Character Death", "Rape/Non-Con", "Underage"
- golem:rating: "General Audiences", "Teen And Up Audiences", "Mature", "Explicit", "Not Rated"
- golem:publicationStatus: "Completed", "In-Progress"
- golem:series, golem:collections: plain strings ("None" when absent)
- golem:numberOfWords, golem:numberOfChapters, golem:numberOfKudos, golem:numberOfComments, golem:story_id: integers
- golem:datePublished, golem:dateModified: strings "YYYY-MM-DD" (use YEAR(xsd:dateTime(?date)) for years)
- golem:language (e.g. "English"), golem:publisher ("archiveofourown.org"), golem:story_url
Use only these predicates; there is no golem:description, golem:character or golem:collection."""

# Generic Wikidata schema shown with --links (same for every question): classes and values that
# questions imply without naming ("how many films", "female") and the most frequent properties.
WIKIDATA_COMMON_ITEMS = [
    ("Q5", "human"), ("Q6581097", "male"), ("Q6581072", "female"), ("Q6256", "country"),
    ("Q3624078", "sovereign state"), ("Q515", "city"), ("Q11424", "film"), ("Q5398426", "television series"),
    ("Q7725634", "literary work"), ("Q571", "book"), ("Q482994", "album"), ("Q7366", "song"),
    ("Q215380", "musical group"), ("Q4830453", "business"), ("Q3918", "university"), ("Q7889", "video game"),
]
WIKIDATA_COMMON_PROPS = [
    ("P31", "instance of"), ("P279", "subclass of"), ("P17", "country"),
    ("P131", "located in the administrative territorial entity"), ("P30", "continent"), ("P36", "capital"),
    ("P1082", "population"), ("P2046", "area"), ("P571", "inception"), ("P577", "publication date"),
    ("P580", "start time"), ("P582", "end time"), ("P585", "point in time"), ("P569", "date of birth"),
    ("P570", "date of death"), ("P19", "place of birth"), ("P20", "place of death"), ("P21", "sex or gender"),
    ("P27", "country of citizenship"), ("P106", "occupation"), ("P39", "position held"), ("P26", "spouse"),
    ("P40", "child"), ("P22", "father"), ("P25", "mother"), ("P3373", "sibling"), ("P69", "educated at"),
    ("P108", "employer"), ("P463", "member of"), ("P102", "member of political party"), ("P166", "award received"),
    ("P800", "notable work"), ("P50", "author"), ("P57", "director"), ("P161", "cast member"), ("P175", "performer"),
    ("P86", "composer"), ("P123", "publisher"), ("P178", "developer"), ("P136", "genre"), ("P495", "country of origin"),
    ("P364", "original language of film or TV show"), ("P407", "language of work or name"),
    ("P1412", "languages spoken, written or signed"), ("P37", "official language"), ("P35", "head of state"),
    ("P6", "head of government"), ("P112", "founded by"), ("P159", "headquarters location"), ("P2048", "height"),
    ("P1066", "student of"), ("P361", "part of"), ("P527", "has part(s)"), ("P155", "follows"), ("P156", "followed by"),
]
WIKIDATA_COMMON = ("Common Wikidata IDs: " + ", ".join(f"wd:{i} {lab}" for i, lab in WIKIDATA_COMMON_ITEMS)
                   + "; " + ", ".join(f"wdt:{i} {lab}" for i, lab in WIKIDATA_COMMON_PROPS)
                   + " (qualifiers: p:/ps:/pq: with the same P ids).")
SYSTEM = ("You translate natural-language questions into SPARQL 1.1 queries. "
          "Answer with exactly one query inside a ```sparql code block and nothing else.")
WORD = re.compile(r"\w+", re.UNICODE)


def compact_prefixes(sparql: str) -> str:
    """Drop PREFIX declarations the query body never uses (keeps few-shot prompts short)."""
    decl = re.compile(r"(?i)\bprefix\s+([\w-]*):\s*<[^>]*>")
    body = decl.sub(" ", sparql)
    kept = [m.group(0) for m in decl.finditer(sparql)
            if re.search(r"(?<![\w-])" + re.escape(m.group(1)) + r":", body)]
    return (" ".join(kept) + "\n" + " ".join(body.split())).strip()


def words(text: str) -> set[str]:
    return {w.lower() for w in WORD.findall(text)}


class ShotPool:
    """Few-shot candidates per source, retrieved by Jaccard overlap, excluding the item's group."""

    def __init__(self, rows: list[dict]):
        self.by_source: dict[str, list[tuple[set[str], dict]]] = defaultdict(list)
        for r in rows:
            self.by_source[r["source"]].append((words(r["question"]), r))

    def shots(self, row: dict, k: int) -> list[dict]:
        qw = words(row["question"])
        own_sparql = compact_prefixes(row["sparql"])
        # group = question id (QALD) or SPARQL skeleton (GOLEM): never reuse it, or the shot
        # is a translation/instance of the answer. For Spider4SPARQL the group is the KG itself:
        # same-KG shots are the only way to show the (unknown) schema, so only the item's own
        # query is excluded.
        exclude_group = row["source"] != "spider4sparql"
        scored = []
        for w, cand in self.by_source[row["source"]]:
            if cand["id"] == row["id"] or cand["language"] != row["language"]:
                continue
            if exclude_group and cand["group"] == row["group"]:
                continue
            if compact_prefixes(cand["sparql"]) == own_sparql:
                continue
            union = len(qw | w) or 1
            scored.append((len(qw & w) / union, cand["id"], cand))
        scored.sort(key=lambda t: (-t[0], t[1]))  # deterministic
        picked, seen_sparql = [], set()
        for _, _, cand in scored:
            key = compact_prefixes(cand["sparql"])
            if key in seen_sparql:
                continue
            seen_sparql.add(key)
            picked.append(cand)
            if len(picked) == k:
                break
        return picked


def link_context(link: dict | None) -> str:
    """Wikidata candidates from tools/eval/link.py, as a short block before the question."""
    if not link or not (link.get("entities") or link.get("properties")):
        return ""
    lines = ["Candidate Wikidata IDs from a label search (may be incomplete or wrong):"]
    lines += [f"wd:{e['id']} = {e['label']}" + (f" ({e['description']})" if e.get("description") else "")
              for e in link.get("entities", [])]
    lines += [f"wdt:{p['id']} = {p['label']}" + (f" ({p['description']})" if p.get("description") else "")
              for p in link.get("properties", [])]
    return "\n".join(lines) + "\n\nQuestion: "


def build_messages(row: dict, shots: list[dict], links: dict | None = None,
                   schema: bool = False) -> list[dict]:
    system = SYSTEM + " " + SOURCES_NOTE.get(row["source"], "")
    if schema and row["source"] == "golem":
        system += "\n" + GOLEM_SCHEMA
    if links and row["source"] in ("qald10", "qald9plus"):
        system += "\n" + WIKIDATA_COMMON
    links = links or {}
    msgs = [{"role": "system", "content": system}]
    for s in shots:
        msgs.append({"role": "user", "content": link_context(links.get(s["id"])) + s["question"]})
        msgs.append({"role": "assistant", "content": "```sparql\n" + compact_prefixes(s["sparql"]) + "\n```"})
    msgs.append({"role": "user", "content": link_context(links.get(row["id"])) + row["question"]})
    return msgs


def extract_sparql(text: str) -> str:
    """Pull the query out of a model reply (fenced block, or from the first SPARQL keyword)."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text or "")
    m = re.search(r"```(?:sparql|sql|turtle)?\s*\n?([\s\S]*?)```", text, flags=re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(?is)\b(prefix|select|ask|construct|describe)\b[\s\S]*", text)
    return m.group(0).strip() if m else text.strip()


# --------------------------------------------------------------------------- linking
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


# Search hits that are never what a question means: scholarly articles, disambiguation/list pages
# and sentence-like labels (wbsearchentities matches title prefixes).
JUNK = re.compile(r"(?i)scholarly article|scientific article|wissenschaftlicher artikel|art[ií]culo cient[ií]fico|"
                  r"wikimedia|begriffskl[aä]rung|desambiguaci[oó]n|disambiguation")


def is_junk(h: dict) -> bool:
    label = h.get("label") or ""
    return bool(JUNK.search(h.get("description") or "")) or len(label.split()) > 6 or label.endswith("?")


def link_candidates(question: str, language: str, search: Callable[[str, str, str, int], list[dict]],
                    max_entities: int = 12, max_props: int = 8) -> dict:
    """Wikidata candidates for the spans of a question. ``search(text, lang, kind, limit)`` returns
    wbsearchentities hits ({id, label, description}); only the question text is ever searched."""
    lang = language if language in ("en", "de", "es") else "en"
    ents, props = {}, {}
    for span in spans(question, lang=lang):
        for rank, h in enumerate(x for x in search(span, lang, "item", 3) if not is_junk(x)):
            ents.setdefault(h["id"], {**h, "mention": span, "_score": (len(span.split()), -rank)})
        if len(span.split()) <= 2:  # relations are short phrases ("born", "population")
            for rank, h in enumerate(search(span, lang, "property", 2)):
                props.setdefault(h["id"], {**h, "mention": span, "_score": (len(span.split()), -rank)})

    def top(d, k):
        best = sorted(d.values(), key=lambda h: (-h["_score"][0], -h["_score"][1], h["id"]))[:k]
        return [{k2: v for k2, v in h.items() if k2 != "_score"} for h in best]
    return {"entities": top(ents, max_entities), "properties": top(props, max_props)}


# --------------------------------------------------------------------------- results
def result_rows(results: dict) -> dict:
    """SPARQL JSON results -> {"bool": b} or {"rows": [json row, ...]} (sorted, values only)."""
    if "boolean" in results:
        return {"bool": results["boolean"]}
    vars_ = results.get("head", {}).get("vars", [])
    rows = sorted(json.dumps([b.get(v, {}).get("value") for v in vars_], ensure_ascii=False)
                  for b in results.get("results", {}).get("bindings", []))
    return {"rows": rows}


def result_hash(res: dict) -> str:
    """Hash of a result_rows() value, ignoring row and column order: two models that return the
    same answer hash alike. "empty" for no rows; "bool:True/False" for ASK. Same as
    tools/eval/score.py result_signals(), which the calibration data was scored with."""
    if "bool" in res:
        return f"bool:{bool(res['bool'])}"
    rows = sorted(json.dumps(sorted(json.loads(r), key=lambda v: (v is None, str(v))), ensure_ascii=False)
                  for r in res["rows"])
    return hashlib.sha1("\n".join(rows).encode()).hexdigest()[:16] if rows else "empty"


def useful(h: str | None) -> bool:
    """A result worth voting for: executed, non-empty, not a false ASK (those are almost never right)."""
    return h is not None and h not in ("empty", "bool:False")
