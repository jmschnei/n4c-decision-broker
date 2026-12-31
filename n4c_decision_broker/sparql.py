"""Governed text-to-SPARQL: several models vote on the *result*, agreement is the confidence.

The evaluation (README, "Model evaluation") showed that no single model is reliable, but that
the result of K models run in parallel is a gold-free confidence signal: when all three return
the same non-empty result on Wikidata (QALD), it is correct 72% of the time; when they
disagree, rarely. ``SparqlEnsemble`` turns that into the broker's statuses:

    question --> K Ollama models (same prompts as tools/eval) --> K queries --> run on the KG
             --> group identical results (order-insensitive hash) --> biggest group wins
             --> votes >= decided_min_votes: decided | >= review_min_votes: review | else escalated

Thresholds are per knowledge graph (``AgreementPolicy``) because agreement means different
things on different KGs (GOLEM: 3/3 agree is right only 54% of the time, because all models
miss the benchmark's fixed answer format alike). ``calibrate_agreement`` derives them from
scored evaluation runs (tools/eval/score.py item_scores.jsonl).

Prompting (few-shot retrieval, Wikidata candidates, GOLEM schema) is shared with tools/eval via
``n4c_decision_broker.text2sparql`` so the broker prompts exactly as it was evaluated.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

from pydantic import BaseModel, Field, model_validator

from n4c_decision_broker import text2sparql as t2s
from n4c_decision_broker.audit import AuditLog
from n4c_decision_broker.client import default_base_url
from n4c_decision_broker.models import DecisionStatus

__all__ = [
    "AgreementPolicy",
    "KnowledgeGraph",
    "SparqlCandidate",
    "SparqlDecision",
    "SparqlEnsemble",
    "WikidataLinker",
    "WikidataError",
    "WikidataUserAgentError",
    "calibrate_agreement",
    "load_examples",
    "load_policy_file",
    "default_kgs",
    "run_batch",
    "vote",
]

# Evaluation sources that are the same KG for the broker (pooled when calibrating).
SOURCE_KG = {"qald10": "wikidata", "qald9plus": "wikidata"}


# --------------------------------------------------------------------------- config
@dataclass
class KnowledgeGraph:
    """A SPARQL endpoint plus how to prompt for it.

    ``profile`` selects the prompt note of an evaluated source (golem, qald10, qald9plus,
    spider4sparql); ``schema`` adds the GOLEM schema block; ``link_wikidata`` adds Wikidata
    label-search candidates (needs a ``WikidataLinker`` on the ensemble).
    """

    name: str
    endpoint: str
    profile: str
    schema: bool = False
    link_wikidata: bool = False
    headers: dict[str, str] = field(default_factory=dict)


def default_kgs(user_agent: Optional[str] = None) -> dict[str, KnowledgeGraph]:
    """The two public KGs of the evaluation, configured as in their best runs."""
    ua = user_agent or os.environ.get("N4C_EVAL_USER_AGENT") or "n4c-decision-broker/0.1"
    return {
        "wikidata": KnowledgeGraph("wikidata", "https://query.wikidata.org/sparql", "qald10",
                                   link_wikidata=True, headers={"User-Agent": ua}),
        "golem": KnowledgeGraph("golem", "http://graph.golemlab.eu:8890/sparql", "golem",
                                schema=True, headers={"User-Agent": ua}),
    }


class AgreementPolicy(BaseModel):
    """How many models must return the winning (non-empty) result for each status."""

    decided_min_votes: int = Field(3, ge=1, description="votes >= this -> decided")
    review_min_votes: int = Field(2, ge=1, description="votes >= this -> review, else escalated")
    models: list[str] = Field(default_factory=list,
                              description="tie-break order (best first); empty = ensemble order")
    table: list[dict[str, Any]] = Field(default_factory=list,
                                        description="calibration: accuracy per agreement level")

    @model_validator(mode="after")
    def _ordered(self) -> "AgreementPolicy":
        if self.review_min_votes > self.decided_min_votes:
            raise ValueError("review_min_votes must be <= decided_min_votes")
        return self

    def status(self, votes: int) -> DecisionStatus:
        if votes >= self.decided_min_votes:
            return DecisionStatus.DECIDED
        if votes >= self.review_min_votes and votes > 0:
            return DecisionStatus.REVIEW
        return DecisionStatus.ESCALATED


class SparqlCandidate(BaseModel):
    model: str
    sparql: Optional[str] = None
    result_hash: Optional[str] = None  # None: generation or execution failed
    rows: Optional[int] = None
    error: Optional[str] = None
    latency_ms: float = 0.0


class SparqlDecision(BaseModel):
    request_id: str
    kg: str
    question: str
    language: str
    status: DecisionStatus
    votes: int = Field(..., description="models that returned the winning non-empty result")
    n_models: int
    agreement: float
    model: Optional[str] = Field(None, description="model whose query is returned (best of the winners)")
    sparql: Optional[str] = None
    result: Optional[dict[str, Any]] = Field(None, description="SPARQL JSON results of the winning query")
    truncated: bool = False
    candidates: list[SparqlCandidate]
    policy: AgreementPolicy
    latency_ms: float


def load_policy_file(path: Union[str, Path]) -> dict[str, AgreementPolicy]:
    """Policies written by ``calibrate_agreement`` / ``n4c-decision-broker calibrate-sparql``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {kg: AgreementPolicy.model_validate(p) for kg, p in data.get("kgs", data).items()}


def load_examples(paths: Iterable[Union[str, Path]]) -> list[dict]:
    """Few-shot pool: normalized dataset rows (id, source, language, group, question, sparql)."""
    rows = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


# --------------------------------------------------------------------------- voting
def vote(hashes: dict[str, Optional[str]], ranked: list[str]) -> tuple[Optional[str], int]:
    """Winning model and its vote count. Votes go to useful results (non-empty, not ASK false);
    the biggest group wins, ties go to the better-ranked model. (None, 0) if nothing is useful.
    Same rule as tools/eval/route.py vote_pick, which the thresholds were calibrated with."""
    counts: dict[str, int] = defaultdict(int)
    for m in ranked:
        if t2s.useful(hashes.get(m)):
            counts[hashes[m]] += 1
    if not counts:
        return None, 0
    top = max(counts.values())
    return next(m for m in ranked if counts.get(hashes.get(m)) == top), top


# --------------------------------------------------------------------------- calibration
def calibrate_agreement(
    records: Iterable[dict],
    models: list[str],
    auto_accuracy: float = 0.7,
    review_accuracy: float = 0.3,
    min_n: int = 10,
    kg_of: Optional[Callable[[str], str]] = None,
) -> dict[str, AgreementPolicy]:
    """Per-KG thresholds from scored evaluation records (item_scores.jsonl rows).

    For every question that all ``models`` answered and that is executable (exec_match not
    None), count the votes of the winning result and whether it is correct. Going down from
    full agreement, levels with accuracy >= ``auto_accuracy`` are decided and then levels with
    accuracy >= ``review_accuracy`` are review; the rest is escalated. A level with fewer than
    ``min_n`` questions does not qualify (too little evidence). Tie-break order = models by
    accuracy on that KG.
    """
    kg_of = kg_of or (lambda s: SOURCE_KG.get(s, s))
    by_q: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in records:
        if r.get("model") in models:
            by_q[r["id"]][r["model"]] = r
    per_kg: dict[str, list[dict[str, dict]]] = defaultdict(list)
    for rs in by_q.values():
        if len(rs) == len(models) and all(r.get("exec_match") is not None for r in rs.values()):
            per_kg[kg_of(next(iter(rs.values()))["source"])].append(rs)

    out = {}
    for kg, items in sorted(per_kg.items()):
        acc = {m: sum(bool(rs[m]["exec_match"]) for rs in items) / len(items) for m in models}
        ranked = sorted(models, key=lambda m: (-acc[m], models.index(m)))
        levels: dict[int, list[bool]] = defaultdict(list)
        for rs in items:
            winner, votes = vote({m: rs[m].get("exec_hash") for m in ranked}, ranked)
            levels[votes].append(bool(winner and rs[winner]["exec_match"]))
        table = [{"votes": v, "n": len(levels[v]), "share": round(len(levels[v]) / len(items), 3),
                  "accuracy": round(sum(levels[v]) / len(levels[v]), 3)}
                 for v in sorted(levels, reverse=True)]
        decided = review = len(models) + 1  # "never" until a level qualifies
        stage = "decided"
        for row in table:
            if row["votes"] == 0:
                break
            ok_n = row["n"] >= min_n
            if stage == "decided" and ok_n and row["accuracy"] >= auto_accuracy:
                decided = review = row["votes"]
                continue
            stage = "review"
            if ok_n and row["accuracy"] >= review_accuracy:
                review = row["votes"]
            else:
                break
        review = min(review, decided)
        out[kg] = AgreementPolicy(decided_min_votes=decided, review_min_votes=review,
                                  models=ranked, table=table)
    return out


# --------------------------------------------------------------------------- Wikidata linking
class WikidataError(RuntimeError):
    """A Wikidata search failed (after retries)."""


class WikidataUserAgentError(WikidataError):
    """403 robot policy: no contact info in the User-Agent. Every request will fail alike."""


class WikidataLinker:
    """Live Wikidata label search for question spans (same spans/filter as tools/eval/link.py).

    Wikidata requires contact info in the User-Agent (403 otherwise). ``cache_path`` may point
    to the evaluation's wikidata_search_cache.jsonl (same format) to reuse earlier lookups.

    The searches a question needs do not depend on each other's results, so ``link`` and
    ``link_many`` first collect them and run up to ``concurrency`` at once. Request starts stay
    at least ``interval`` seconds apart (at most 1/interval requests per second), whatever the
    concurrency. ``concurrency=1`` is the strictly serial behaviour of the evaluation. The
    candidates are identical either way: only the order of the network calls changes.
    """

    API = "https://www.wikidata.org/w/api.php"

    def __init__(self, user_agent: Optional[str] = None, cache_path: Optional[Union[str, Path]] = None,
                 timeout: float = 30.0, interval: float = 0.2, transport: Optional[Any] = None,
                 concurrency: int = 3):
        import httpx

        ua = user_agent or os.environ.get("N4C_EVAL_USER_AGENT") or ""
        self.http = httpx.Client(timeout=timeout, headers={"User-Agent": ua or "n4c-decision-broker/0.1"},
                                 transport=transport)
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, list] = {}
        self.interval, self._last = interval, 0.0
        self.concurrency = max(1, concurrency)
        self._lock = threading.Lock()                      # cache and cache file
        self._rate = threading.Lock()                      # spacing of request starts
        self._slots = threading.Semaphore(self.concurrency)
        self.requests = 0
        self.throttled = 0                                 # 429 answers seen
        self.failures: list[str] = []                      # searches given up by prefetch(strict=False)
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # cut off by a killed run
                    self.cache[d["key"]] = d["hits"]

    @staticmethod
    def _key(text: str, lang: str, kind: str, limit: int) -> str:
        return f"{kind}|{lang}|{limit}|{text.lower()}"

    def search(self, text: str, lang: str, kind: str, limit: int) -> list[dict]:
        key = self._key(text, lang, kind, limit)
        with self._lock:
            if key in self.cache:
                return self.cache[key]
        with self._slots:
            hits = self._fetch(text, lang, kind, limit)
        with self._lock:
            if key not in self.cache:
                self.cache[key] = hits
                if self.cache_path:
                    with self.cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"key": key, "hits": hits}, ensure_ascii=False) + "\n")
            return self.cache[key]

    def _fetch(self, text: str, lang: str, kind: str, limit: int, attempts: int = 6) -> list[dict]:
        """One search. 429 and 5xx are retried with backoff (Retry-After honoured, up to 60 s).
        A 429 also doubles the spacing between requests for the rest of the run (up to 2 s):
        the cluster shares one IP, and Wikidata throttles bursts from it."""
        status = None
        for attempt in range(attempts):
            with self._rate:
                wait = self.interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
                self.requests += 1
            r = self.http.get(self.API, params={
                "action": "wbsearchentities", "search": text, "language": lang, "uselang": lang,
                "type": kind, "limit": limit, "format": "json"})
            status = r.status_code
            if status == 403 and "robot policy" in r.text:
                raise WikidataUserAgentError(
                    "Wikidata rejected the User-Agent (403): set contact info, e.g. "
                    "N4C_EVAL_USER_AGENT='n4c-broker/0.1 (mailto:you@institution)'")
            if status == 429 or status >= 500:
                if status == 429:
                    with self._rate:
                        self.throttled += 1
                        self.interval = min(2.0, max(0.5, self.interval * 2))
                try:
                    pause = float(r.headers.get("Retry-After") or 0)
                except ValueError:
                    pause = 0.0
                time.sleep(min(60.0, max(pause, 2.0 * 2 ** attempt)))
                continue
            r.raise_for_status()
            return [{"id": h["id"], "label": h.get("label") or "", "description": h.get("description") or ""}
                    for h in r.json().get("search", [])]
        raise WikidataError(f"Wikidata search kept failing for {text!r} (HTTP {status}, {attempts} attempts)")

    def prefetch(self, items: Iterable[tuple[str, str]], strict: bool = True) -> int:
        """Run (in parallel) every search that linking these (question, language) pairs needs and
        is not cached yet. Returns how many were run. ``strict=False`` (cache warm-up): a search
        that keeps failing is recorded in ``failures`` and skipped (it is simply searched again
        when needed); a User-Agent rejection still raises."""
        wanted: dict[str, tuple] = {}
        for question, language in items:
            t2s.link_candidates(question, language,
                                lambda *a: wanted.setdefault(self._key(*a), a) and [])
        with self._lock:
            todo = [a for k, a in wanted.items() if k not in self.cache]

        def one(a: tuple) -> None:
            try:
                self.search(*a)
            except WikidataUserAgentError:
                raise
            except Exception as exc:  # noqa: BLE001 - network errors too
                if strict:
                    raise
                with self._lock:
                    self.failures.append(f"{a[0]!r}: {type(exc).__name__}: {exc}"[:200])
        if self.concurrency == 1 or len(todo) <= 1:
            for a in todo:
                one(a)
        else:
            with ThreadPoolExecutor(max_workers=min(self.concurrency, len(todo))) as pool:
                list(pool.map(one, todo))
        return len(todo)

    def link(self, question: str, language: str) -> dict:
        return self.link_many([(question, language)])[0]

    def link_many(self, items: list[tuple[str, str]]) -> list[dict]:
        """Candidates for several questions (a question and its few-shot examples) at once."""
        self.prefetch(items)
        return [t2s.link_candidates(q, lang, self.search) for q, lang in items]

    def close(self) -> None:
        self.http.close()


# --------------------------------------------------------------------------- the ensemble
GenerateFn = Callable[[str, list[dict]], str]   # (model, chat messages) -> reply text
ExecuteFn = Callable[[KnowledgeGraph, str], dict]  # (kg, query) -> SPARQL JSON results


class SparqlEnsemble:
    """Ask K models for a query, run each on the KG, vote on the results.

        ens = SparqlEnsemble(
            models=["qwen3-coder:30b", "glm-4.7-flash:latest", "qwen3.8:27b"],
            policies=load_policy_file("evaluation/sparql_agreement_policy.json"),
            examples=load_examples(["datasets/normalized/qald10.jsonl", ...]),
            linker=WikidataLinker(user_agent="my-app/1.0 (mailto:me@example.org)"),
        )
        d = ens.answer("Who directed Solaris?", kg="wikidata", language="en")
        d.status, d.votes, d.sparql, d.result

    ``generate`` and ``execute`` can be replaced (tests, other providers); by default they call
    Ollama's /api/chat (temperature 0, as in the evaluation) and the KG's endpoint.
    """

    def __init__(
        self,
        models: list[str],
        kgs: Optional[dict[str, KnowledgeGraph]] = None,
        policies: Optional[dict[str, AgreementPolicy]] = None,
        examples: Optional[list[dict]] = None,
        shots: int = 3,
        linker: Optional[WikidataLinker] = None,
        audit: Optional[AuditLog] = None,
        base_url: Optional[str] = None,
        generate: Optional[GenerateFn] = None,
        execute: Optional[ExecuteFn] = None,
        max_workers: Optional[int] = None,
        llm_timeout: float = 600.0,
        query_timeout: float = 60.0,
        num_ctx: int = 8192,
        max_tokens: int = 1024,
        max_result_rows: int = 100_000,
        max_answer_rows: int = 1000,
        query_retries: int = 3,
        retry_backoff: float = 2.0,
        transport: Optional[Any] = None,
    ):
        if not models:
            raise ValueError("at least one model is required")
        self.models = list(models)
        self.kgs = kgs or default_kgs()
        self.policies = policies or {}
        for kg, p in self.policies.items():
            if p.models and set(p.models) != set(self.models):
                warnings.warn(f"agreement policy for {kg!r} was calibrated on {p.models}, not on "
                              f"{self.models}: its thresholds do not carry over", stacklevel=2)
        self.pool = t2s.ShotPool(examples or [])
        self.shots = shots
        self.linker = linker
        self.audit = audit
        self.max_workers = max_workers or len(self.models)
        self.num_ctx, self.max_tokens = num_ctx, max_tokens
        self.max_result_rows, self.max_answer_rows = max_result_rows, max_answer_rows
        self.query_retries, self.retry_backoff = query_retries, retry_backoff
        self._generate = generate or self._ollama_chat
        self._execute = execute or self._run_query
        self._http = None
        self._llm = None
        if generate is None or execute is None:
            import httpx

            self._http = httpx.Client(timeout=query_timeout, transport=transport)
            self._llm = httpx.Client(base_url=base_url or default_base_url(), timeout=llm_timeout,
                                     transport=transport)
        self.calls = 0
        self._lock = threading.Lock()

    # -- defaults -----------------------------------------------------------
    def _ollama_chat(self, model: str, messages: list[dict]) -> str:
        body = {"model": model, "messages": messages, "stream": False, "think": False,
                "options": {"temperature": 0, "seed": 0, "num_predict": self.max_tokens,
                            "num_ctx": self.num_ctx}}
        r = self._llm.post("/api/chat", json=body)
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content") or ""

    def _run_query(self, kg: KnowledgeGraph, query: str) -> dict:
        """POST the query. Rate limits (429), 5xx and connection errors are retried with backoff
        (Retry-After honoured, at most 30 s): public endpoints throw them under load, and each
        one would cost a vote. Query errors (4xx), the server's own query timeout and a read
        timeout (the query already ran ``query_timeout`` seconds) are final."""
        import httpx

        headers = {"Accept": "application/sparql-results+json", **kg.headers}
        for attempt in range(self.query_retries + 1):
            last = attempt == self.query_retries
            try:
                r = self._http.post(kg.endpoint, data={"query": query}, headers=headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.PoolTimeout):
                if last:
                    raise
                self._backoff(attempt, None)
                continue
            server_timeout = any(t in r.text[:2000] for t in ("TimeoutException", "S1T00", "Query timeout"))
            if (r.status_code == 429 or r.status_code >= 500) and not server_timeout and not last:
                self._backoff(attempt, r.headers.get("Retry-After"))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            return r.json()
        raise RuntimeError("unreachable")  # pragma: no cover

    def _backoff(self, attempt: int, retry_after: Optional[str]) -> None:
        try:
            wait = float(retry_after) if retry_after else self.retry_backoff * 2 ** attempt
        except ValueError:
            wait = self.retry_backoff * 2 ** attempt
        time.sleep(min(30.0, wait))

    # -- prompting ----------------------------------------------------------
    def messages(self, question: str, kg: KnowledgeGraph, language: str,
                 item: Optional[dict] = None) -> list[dict]:
        """The exact chat the models see (same builder as tools/eval/generate.py).

        ``item`` is for validation on a dataset: the question's own row (id, source, group,
        sparql), so few-shot retrieval excludes it, its translations and its template exactly as
        the evaluation did. A live question has no row, so nothing is excluded."""
        row = {"id": "__query__", "source": kg.profile, "language": language, "group": None,
               "question": question, "sparql": ""}
        if item is not None:
            row.update(id=item["id"], source=item.get("source") or kg.profile,
                       group=item.get("group"), sparql=item.get("sparql") or "")
        shots = self.pool.shots(row, self.shots) if self.shots else []
        links = None
        if kg.link_wikidata and self.linker is not None:
            rows = [row, *shots]
            link_many = getattr(self.linker, "link_many", None)
            found = (link_many([(r["question"], language) for r in rows]) if link_many
                     else [self.linker.link(r["question"], language) for r in rows])
            links = {r["id"]: f for r, f in zip(rows, found)}
        return t2s.build_messages(row, shots, links, kg.schema)

    # -- one candidate -------------------------------------------------------
    def _candidate(self, model: str, messages: list[dict], kg: KnowledgeGraph,
                   results: dict[str, dict]) -> SparqlCandidate:
        t0 = time.perf_counter()
        c = SparqlCandidate(model=model)
        try:
            c.sparql = t2s.extract_sparql(self._generate(model, messages)) or None
            if not c.sparql:
                c.error = "no query in the reply"
            else:
                res = self._execute(kg, c.sparql)
                rows = t2s.result_rows(res)
                if len(rows.get("rows", ())) > self.max_result_rows:
                    c.error = "too large"
                else:
                    c.result_hash = t2s.result_hash(rows)
                    c.rows = None if "bool" in rows else len(rows["rows"])
                    results[model] = res
        except Exception as exc:  # noqa: BLE001 - one failing model is a missing vote, not an error
            c.error = f"{type(exc).__name__}: {exc}"[:300]
        c.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return c

    # -- public --------------------------------------------------------------
    def answer(self, question: str, kg: str, language: str = "en",
               request_id: Optional[str] = None, item: Optional[dict] = None) -> SparqlDecision:
        if kg not in self.kgs:
            raise ValueError(f"unknown knowledge graph {kg!r} (known: {sorted(self.kgs)})")
        graph = self.kgs[kg]
        policy = self.policies.get(kg) or AgreementPolicy(
            decided_min_votes=len(self.models), review_min_votes=min(2, len(self.models)))
        ranked = [m for m in policy.models if m in self.models] + \
                 [m for m in self.models if m not in policy.models]
        request_id = request_id or uuid.uuid4().hex
        started = time.perf_counter()
        msgs = self.messages(question, graph, language, item)
        results: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            cands = list(pool.map(lambda m: self._candidate(m, msgs, graph, results), ranked))
        with self._lock:
            self.calls += 1
        winner, votes = vote({c.model: c.result_hash for c in cands}, ranked)
        result, truncated = None, False
        if winner is not None:
            result = results[winner]
            bindings = (result.get("results") or {}).get("bindings")
            if bindings is not None and len(bindings) > self.max_answer_rows:
                result = {**result, "results": {**result["results"], "bindings": bindings[: self.max_answer_rows]}}
                truncated = True
        decision = SparqlDecision(
            request_id=request_id, kg=kg, question=question, language=language,
            status=policy.status(votes), votes=votes, n_models=len(ranked),
            agreement=round(votes / len(ranked), 3), model=winner,
            sparql=next((c.sparql for c in cands if c.model == winner), None),
            result=result, truncated=truncated, candidates=cands, policy=policy,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
        )
        if self.audit is not None:
            self.audit.record({
                "type": "sparql", "request_id": request_id, "kg": kg, "language": language,
                **({"item_id": item["id"]} if item is not None else {}),
                "question": question, "status": decision.status.value, "votes": votes,
                "n_models": decision.n_models, "model": winner, "sparql": decision.sparql,
                "latency_ms": decision.latency_ms,
                "policy": {"decided_min_votes": policy.decided_min_votes,
                           "review_min_votes": policy.review_min_votes},
                "candidates": [c.model_dump(mode="json") for c in cands],
            })
        return decision

    def metrics(self) -> dict:
        return {"calls": self.calls, "models": self.models, "kgs": sorted(self.kgs),
                "policies": {k: {"decided_min_votes": p.decided_min_votes,
                                 "review_min_votes": p.review_min_votes} for k, p in self.policies.items()}}

    def close(self) -> None:
        for c in (self._http, self._llm, self.linker):
            if c is not None:
                c.close()


# --------------------------------------------------------------------------- batch validation
def kg_for_row(row: dict) -> str:
    """Broker KG of a dataset row: its source mapped through SOURCE_KG, else its ``kg``."""
    if row.get("source"):
        return SOURCE_KG.get(row["source"], row["source"])
    return row["kg"]


def run_batch(ens: SparqlEnsemble, rows: list[dict], out: Union[str, Path], workers: int = 1,
              log: Callable[[str], None] = print) -> dict:
    """Answer every row through the ensemble and append one JSON line per row to ``out``.

    Rows are dataset rows (id, question, language, source or kg; group/sparql optional). Rows
    with a ``source`` are passed as ``item``, so few-shot retrieval excludes them as in the
    evaluation. Resumable: ids already in ``out`` (without an error) are skipped. The answer
    rows are not stored (re-run the winning query to get them): the file stays small.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue  # cut off by a killed run
            if not d.get("error"):
                done.add(d["id"])
    todo = [r for r in rows if r["id"] not in done]
    log(f"sparql-batch: {len(rows)} rows, {len(done)} done, {len(todo)} to run -> {out}")
    lock, counts, started = threading.Lock(), defaultdict(int), time.time()

    def work(row: dict) -> None:
        rec: dict[str, Any] = {"id": row["id"], "source": row.get("source"), "language": row.get("language", "en")}
        try:
            kg = kg_for_row(row)
            d = ens.answer(row["question"], kg=kg, language=rec["language"], request_id=row["id"],
                           item=row if row.get("source") else None)
            rec.update(d.model_dump(mode="json", exclude={"result", "policy"}))
            rec["policy"] = {"decided_min_votes": d.policy.decided_min_votes,
                             "review_min_votes": d.policy.review_min_votes}
        except WikidataUserAgentError:
            raise  # misconfigured User-Agent: every other row would fail the same way
        except Exception as exc:  # noqa: BLE001 - recorded, retried on the next run
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
        with lock:
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["error" if rec.get("error") else rec["status"]] += 1
            n = sum(counts.values())
            if n % 10 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)}  {time.time() - started:.0f}s  {dict(counts)}")

    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        for f in [pool.submit(work, r) for r in todo]:
            f.result()  # re-raises WikidataUserAgentError
    finally:
        pool.shutdown(cancel_futures=True)
    return dict(counts)
