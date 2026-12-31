"""Governed text-to-SPARQL (n4c_decision_broker.sparql): voting, thresholds, calibration (offline)."""
import json
from collections import defaultdict
import sys
from pathlib import Path

import pytest

from n4c_decision_broker import text2sparql as t2s
from n4c_decision_broker.audit import AuditLog
from n4c_decision_broker.sparql import (
    AgreementPolicy,
    KnowledgeGraph,
    SparqlEnsemble,
    WikidataLinker,
    calibrate_agreement,
    vote,
)

KG = {"golem": KnowledgeGraph("golem", "http://kg.invalid/sparql", "golem", schema=True),
      "wikidata": KnowledgeGraph("wikidata", "http://wd.invalid/sparql", "qald10", link_wikidata=True)}


def bindings(*values):
    return {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"type": "literal", "value": v}} for v in values]}}


def fake(replies: dict, answers: dict):
    """replies: model -> query text; answers: query -> SPARQL JSON (or an Exception to raise)."""
    seen = []

    def generate(model, messages):
        seen.append(messages)
        return f"```sparql\n{replies[model]}\n```"

    def execute(kg, query):
        a = answers[query]
        if isinstance(a, Exception):
            raise a
        return a
    return generate, execute, seen


def ensemble(replies, answers, policy=None, **kw):
    gen, ex, seen = fake(replies, answers)
    ens = SparqlEnsemble(models=list(replies), kgs=KG, policies={"golem": policy} if policy else None,
                         generate=gen, execute=ex, **kw)
    return ens, seen


def test_vote_counts_only_useful_results_and_breaks_ties_by_rank():
    assert vote({"a": "h1", "b": "h2", "c": "h2"}, ["a", "b", "c"]) == ("b", 2)
    assert vote({"a": "h1", "b": "h2"}, ["a", "b"]) == ("a", 1)  # tie -> better ranked
    assert vote({"a": "empty", "b": "bool:False", "c": None}, ["a", "b", "c"]) == (None, 0)


def test_policy_statuses():
    p = AgreementPolicy(decided_min_votes=3, review_min_votes=2)
    assert [p.status(v).value for v in (3, 2, 1, 0)] == ["decided", "review", "escalated", "escalated"]
    with pytest.raises(ValueError):
        AgreementPolicy(decided_min_votes=1, review_min_votes=2)


def test_all_agree_is_decided_and_returns_the_best_ranked_query(tmp_path):
    # same answer, different queries and row order: the result hash ignores the order
    replies = {"m1": "SELECT ?x WHERE { A }", "m2": "SELECT ?x WHERE { B }", "m3": "SELECT ?x WHERE { C }"}
    answers = {"SELECT ?x WHERE { A }": bindings("1", "2"), "SELECT ?x WHERE { B }": bindings("2", "1"),
               "SELECT ?x WHERE { C }": bindings("1", "2")}
    policy = AgreementPolicy(decided_min_votes=3, review_min_votes=2, models=["m2", "m1", "m3"])
    ens, _ = ensemble(replies, answers, policy, audit=AuditLog(tmp_path / "a.jsonl"))
    d = ens.answer("Who wrote X?", kg="golem")
    assert d.status.value == "decided" and d.votes == 3 and d.agreement == 1.0
    assert d.model == "m2" and d.sparql == "SELECT ?x WHERE { B }"   # policy ranking decides the tie
    assert len(d.result["results"]["bindings"]) == 2
    entry = json.loads((tmp_path / "a.jsonl").read_text())
    assert entry["type"] == "sparql" and entry["status"] == "decided" and len(entry["candidates"]) == 3


def test_partial_agreement_failures_and_empty_results():
    replies = {"m1": "Q1", "m2": "Q2", "m3": "Q3"}
    answers = {"Q1": bindings("a"), "Q2": bindings("a"), "Q3": RuntimeError("HTTP 500")}
    ens, _ = ensemble(replies, answers, AgreementPolicy(decided_min_votes=3, review_min_votes=2))
    d = ens.answer("q", kg="golem")
    assert d.status.value == "review" and d.votes == 2
    assert next(c for c in d.candidates if c.model == "m3").error.startswith("RuntimeError")

    answers = {"Q1": bindings(), "Q2": {"boolean": False}, "Q3": bindings("b")}
    ens, _ = ensemble(replies, answers, AgreementPolicy(decided_min_votes=3, review_min_votes=2))
    d = ens.answer("q", kg="golem")
    assert d.status.value == "escalated" and d.votes == 1 and d.model == "m3"

    answers = {"Q1": bindings(), "Q2": bindings(), "Q3": bindings()}
    ens, _ = ensemble(replies, answers)
    d = ens.answer("q", kg="golem")
    assert d.status.value == "escalated" and d.votes == 0 and d.model is None and d.result is None


def test_golem_never_decided_with_calibrated_policy():
    replies = {"m1": "Q", "m2": "Q", "m3": "Q"}
    ens, _ = ensemble(replies, {"Q": bindings("a")}, AgreementPolicy(decided_min_votes=4, review_min_votes=2))
    assert ens.answer("q", kg="golem").status.value == "review"


def test_answer_rows_are_truncated_but_votes_use_the_full_result():
    replies = {"m1": "Q", "m2": "Q"}
    ens, _ = ensemble(replies, {"Q": bindings(*[str(i) for i in range(50)])}, max_answer_rows=10)
    d = ens.answer("q", kg="golem")
    assert d.truncated and len(d.result["results"]["bindings"]) == 10
    assert all(c.rows == 50 for c in d.candidates)


def test_prompt_matches_the_evaluation_builder():
    examples = [{"id": "g1", "source": "golem", "language": "en", "group": "t1",
                 "question": "Who wrote Two Hearts?", "sparql": "SELECT ?a WHERE { ?s golem:author ?a }"}]
    ens, seen = ensemble({"m1": "Q"}, {"Q": bindings("a")}, examples=examples)
    ens.answer("Who wrote Surprise?", kg="golem")
    msgs = seen[0]
    assert "golem:contentWarning" in msgs[0]["content"]               # GOLEM schema
    assert msgs[1]["content"] == "Who wrote Two Hearts?"              # few-shot example
    assert msgs[-1]["content"] == "Who wrote Surprise?"
    row = {"id": "__query__", "source": "golem", "language": "en", "group": None,
           "question": "Who wrote Surprise?", "sparql": ""}
    assert msgs == t2s.build_messages(row, examples, None, True)


def test_wikidata_candidates_are_linked_for_question_and_shots():
    httpx = pytest.importorskip("httpx")

    def handler(req):
        q = req.url.params["search"]
        hits = {"Solaris": [{"id": "Q1", "label": "Solaris", "description": "film"}],
                "Stalker": [{"id": "Q2", "label": "Stalker", "description": "film"}]}.get(q, [])
        return httpx.Response(200, json={"search": hits if req.url.params["type"] == "item" else []})
    linker = WikidataLinker("test (mailto:t@example.org)", interval=0, transport=httpx.MockTransport(handler))
    examples = [{"id": "e1", "source": "qald10", "language": "en", "group": "g", "question": "Who directed Stalker?",
                 "sparql": "SELECT ?d WHERE { wd:Q2 wdt:P57 ?d }"}]
    ens, seen = ensemble({"m1": "Q"}, {"Q": bindings("a")}, examples=examples, linker=linker)
    ens.answer("Who directed Solaris?", kg="wikidata")
    msgs = seen[0]
    assert "Common Wikidata IDs" in msgs[0]["content"]
    assert "wd:Q2 = Stalker" in msgs[1]["content"] and "wd:Q1 = Solaris" in msgs[-1]["content"]


def test_unknown_kg_is_rejected():
    ens, _ = ensemble({"m1": "Q"}, {"Q": bindings("a")})
    with pytest.raises(ValueError):
        ens.answer("q", kg="dbpedia")


def _rec(qid, model, source, h, ok):
    return {"id": qid, "model": model, "source": source, "exec_hash": h, "exec_match": ok}


def test_calibration_thresholds_and_ranking():
    models = ["a", "b", "c"]
    recs = []
    for i in range(20):   # all agree, 90% right
        recs += [_rec(f"q{i}", m, "qald10", "h", i < 18) for m in models]
    for i in range(20):   # two agree, 40% right
        recs += [_rec(f"r{i}", "a", "qald9plus", "h", i < 8), _rec(f"r{i}", "b", "qald9plus", "h", i < 8),
                 _rec(f"r{i}", "c", "qald9plus", "x", False)]
    for i in range(20):   # nobody agrees, the winner (best ranked) is right 10% of the time
        recs += [_rec(f"s{i}", "a", "qald10", "u", i < 2), _rec(f"s{i}", "b", "qald10", "v", False),
                 _rec(f"s{i}", "c", "qald10", "w", False)]
    recs += [_rec("x", "a", "golem", "h", None), _rec("x", "b", "golem", "h", True)]  # not executable / incomplete
    pol = calibrate_agreement(recs, models)
    assert set(pol) == {"wikidata"}                     # qald10 + qald9plus pooled, golem item skipped
    p = pol["wikidata"]
    assert (p.decided_min_votes, p.review_min_votes) == (3, 2)
    assert p.models[0] == "a"
    assert [r["votes"] for r in p.table] == [3, 2, 1]
    # too few questions at a level -> it does not qualify
    assert calibrate_agreement(recs, models, min_n=25)["wikidata"].decided_min_votes == 4


def test_result_hash_matches_the_evaluation_scorer():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "eval"))
    score = pytest.importorskip("score")
    res = {"head": {"vars": ["a", "b"]}, "results": {"bindings": [
        {"a": {"value": "1"}, "b": {"value": "x"}}, {"a": {"value": "2"}}]}}
    assert t2s.result_hash(t2s.result_rows(res)) == score.result_signals(score.normalize_results(res))["exec_hash"]
    assert t2s.result_hash(t2s.result_rows({"boolean": True})) == "bool:True"


def test_cli_calibrate_sparql(tmp_path, capsys):
    from n4c_decision_broker.cli import main

    scores = tmp_path / "s.jsonl"
    scores.write_text("".join(json.dumps(_rec(f"q{i}", m, "golem", "h", i < 5)) + "\n"
                              for i in range(12) for m in ("a", "b")))
    out = tmp_path / "policy.json"
    assert main(["calibrate-sparql", "--scores", str(scores), "--models", "a b", "--out", str(out)]) == 0
    from n4c_decision_broker.sparql import load_policy_file
    p = load_policy_file(out)["golem"]
    assert (p.decided_min_votes, p.review_min_votes) == (3, 2)   # 5/12 right: review, never decided


def test_server_sparql_endpoint(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from n4c_decision_broker import ModelBroker
    from n4c_decision_broker.server import create_app
    from n4c_decision_broker.testing import FakeJev

    ens, _ = ensemble({"m1": "Q", "m2": "Q"}, {"Q": bindings("a")})
    client = TestClient(create_app(ModelBroker(client=FakeJev(seed="s")), sparql=ens))
    r = client.post("/v1/broker/sparql", json={"question": "q", "kg": "golem"})
    assert r.status_code == 200 and r.json()["status"] == "decided" and r.json()["votes"] == 2
    assert client.post("/v1/broker/sparql", json={"question": "q", "kg": "nope"}).status_code == 422
    assert client.get("/v1/broker/metrics").json()["sparql"]["calls"] == 1


def test_policy_calibrated_on_other_models_warns():
    gen, ex, _ = fake({"m1": "Q"}, {"Q": bindings("a")})
    with pytest.warns(UserWarning, match="calibrated on"):
        SparqlEnsemble(models=["m1"], kgs=KG, generate=gen, execute=ex,
                       policies={"golem": AgreementPolicy(models=["m1", "m2", "m3"])})


# --------------------------------------------------------------------------- batch validation
def _golem_rows():
    return [{"id": f"g{i}", "source": "golem", "kg": "golem", "language": "en", "group": f"t{i % 2}",
             "question": f"Who wrote story {i}?", "sparql": f"SELECT ?a WHERE {{ ?s golem:author ?a . # {i}\n}}"}
            for i in range(4)]


def test_item_excludes_its_own_row_and_template_from_the_shots():
    rows = _golem_rows()
    ens, seen = ensemble({"m1": "Q"}, {"Q": bindings("a")}, examples=rows)
    ens.answer(rows[0]["question"], kg="golem", item=rows[0])
    shot_questions = [m["content"] for m in seen[0][1:-1:2]]
    assert rows[0]["question"] not in shot_questions                    # itself
    assert rows[2]["question"] not in shot_questions                    # same template t0
    assert seen[0] == t2s.build_messages(rows[0], ens.pool.shots(rows[0], 3), None, True)
    ens.answer(rows[0]["question"], kg="golem")                         # live: nothing excluded
    assert rows[0]["question"] in [m["content"] for m in seen[1][1:-1:2]]


def test_run_batch_is_resumable_and_retries_errors(tmp_path):
    from n4c_decision_broker.sparql import run_batch

    rows = _golem_rows()
    rows.append({"id": "x", "source": "dbpedia", "language": "en", "question": "q", "sparql": ""})
    ens, seen = ensemble({"m1": "Q", "m2": "Q"}, {"Q": bindings("a")}, examples=rows[:4])
    out = tmp_path / "d.jsonl"
    counts = run_batch(ens, rows, out, workers=2, log=lambda m: None)
    assert counts == {"decided": 4, "error": 1}
    recs = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert recs["g1"]["status"] == "decided" and recs["g1"]["request_id"] == "g1"
    assert "result" not in recs["g1"] and recs["g1"]["policy"]["decided_min_votes"] == 2
    assert recs["x"]["error"].startswith("ValueError")
    n_calls = len(seen)
    assert run_batch(ens, rows, out, log=lambda m: None) == {"error": 1}  # only the failed row again
    assert len(seen) == n_calls


def test_run_batch_stops_on_wikidata_user_agent_errors(tmp_path):
    from n4c_decision_broker.sparql import WikidataUserAgentError, run_batch

    class Bad:
        def link(self, q, lang):
            raise WikidataUserAgentError("403")
    gen, ex, _ = fake({"m1": "Q"}, {"Q": bindings("a")})
    ens = SparqlEnsemble(models=["m1"], kgs=KG, generate=gen, execute=ex, linker=Bad())
    rows = [{"id": "w1", "source": "qald10", "language": "en", "group": "g", "question": "q", "sparql": ""}]
    with pytest.raises(WikidataUserAgentError):
        run_batch(ens, rows, tmp_path / "d.jsonl", log=lambda m: None)


def test_cli_sparql_batch(tmp_path, monkeypatch, capsys):
    from n4c_decision_broker import cli

    rows = _golem_rows()
    inp = tmp_path / "rows.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    gen, ex, _ = fake({"m1": "Q"}, {"Q": bindings("a")})
    real = SparqlEnsemble

    def build(args):
        assert args.sparql_models == "m1" and args.workers == 3
        return real(models=["m1"], kgs=KG, generate=gen, execute=ex,
                    examples=__import__("n4c_decision_broker.sparql", fromlist=["x"]).load_examples(args.examples))
    monkeypatch.setattr(cli, "_build_ensemble", build)
    out = tmp_path / "d.jsonl"
    assert cli.main(["sparql-batch", "--sparql-models", "m1", "--examples", str(inp), "--input", str(inp),
                     "--out", str(out), "--workers", "3", "--limit", "2"]) == 0
    assert sorted(json.loads(l)["id"] for l in out.read_text().splitlines()) == ["g0", "g1"]


def test_query_retries_rate_limits_and_5xx_but_not_query_errors(monkeypatch):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr("n4c_decision_broker.sparql.time.sleep", lambda s: None)
    script = {"Q1": [429, 502, 200], "Q2": [400], "Q3": [500], "Q4": [503] * 10}
    calls = defaultdict(int)

    def handler(req):
        q = dict(httpx.QueryParams(req.content.decode()))["query"]
        code = script[q][min(calls[q], len(script[q]) - 1)]
        calls[q] += 1
        if code == 200:
            return httpx.Response(200, json=bindings("a"))
        body = "java.util.concurrent.TimeoutException" if q == "Q3" else "busy"
        return httpx.Response(code, text=body, headers={"Retry-After": "1"} if code == 429 else {})
    gen, _, _ = fake({"m1": "Q"}, {})
    ens = SparqlEnsemble(models=["m1"], kgs=KG, generate=gen, transport=httpx.MockTransport(handler),
                         query_retries=3)
    kg = KG["golem"]
    assert ens._run_query(kg, "Q1")["results"]["bindings"] and calls["Q1"] == 3
    for q in ("Q2", "Q3"):                       # query error / server-side query timeout: final
        with pytest.raises(RuntimeError):
            ens._run_query(kg, q)
        assert calls[q] == 1
    with pytest.raises(RuntimeError, match="503"):
        ens._run_query(kg, "Q4")
    assert calls["Q4"] == 4                      # 1 + 3 retries
    ens.close()


def _wd_handler(httpx, delay=0.0, starts=None):
    import threading
    import time as _t
    lock = threading.Lock()

    def handler(req):
        if starts is not None:
            with lock:
                starts.append(_t.perf_counter())
        _t.sleep(delay)
        q, kind = req.url.params["search"], req.url.params["type"]
        n = sum(map(ord, q)) % 3   # deterministic, different per span
        hits = [{"id": f"{'Q' if kind == 'item' else 'P'}{sum(map(ord, q)) + i}", "label": q, "description": "x"}
                for i in range(n)]
        return httpx.Response(200, json={"search": hits})
    return handler


QUESTIONS = [("Who directed the film Solaris based on the novel by Stanislaw Lem?", "en"),
             ("Wie viele Einwohner hat die Hauptstadt von Frankreich?", "de"),
             ("Which river flows through Berlin and Dresden?", "en")]


def test_parallel_linking_gives_the_serial_candidates_faster(tmp_path):
    httpx = pytest.importorskip("httpx")
    import time as _t

    def run(concurrency):
        lk = WikidataLinker("t (mailto:t@example.org)", interval=0, concurrency=concurrency,
                            transport=httpx.MockTransport(_wd_handler(httpx, delay=0.02)))
        t0 = _t.perf_counter()
        out = lk.link_many(QUESTIONS)
        return out, _t.perf_counter() - t0, lk.requests
    serial, t_serial, n_serial = run(1)
    parallel, t_parallel, n_parallel = run(4)
    assert parallel == serial and n_parallel == n_serial > 10
    assert t_parallel < t_serial / 2


def test_linker_spaces_request_starts_and_reuses_its_cache(tmp_path):
    httpx = pytest.importorskip("httpx")
    starts = []
    cache = tmp_path / "c.jsonl"
    lk = WikidataLinker("t (mailto:t@example.org)", interval=0.03, concurrency=4, cache_path=cache,
                        transport=httpx.MockTransport(_wd_handler(httpx, delay=0.05, starts=starts)))
    first = lk.link(*QUESTIONS[0])
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert len(starts) > 3 and min(gaps) >= 0.025          # at most 1/interval requests per second
    n = lk.requests
    assert lk.link(*QUESTIONS[0]) == first and lk.requests == n   # in-memory cache
    again = WikidataLinker("t (mailto:t@example.org)", cache_path=cache,
                           transport=httpx.MockTransport(lambda r: pytest.fail("cache miss")))
    assert again.link(*QUESTIONS[0]) == first                     # on-disk cache, same format


def test_cli_link_cache_prefills_only_wikidata_examples(tmp_path, monkeypatch, capsys):
    httpx = pytest.importorskip("httpx")
    from n4c_decision_broker import cli, sparql

    real = sparql.WikidataLinker
    monkeypatch.setattr(sparql, "WikidataLinker", lambda *a, **kw: real(
        *a, **{**kw, "interval": 0}, transport=httpx.MockTransport(_wd_handler(httpx))))
    ex = tmp_path / "ex.jsonl"
    ex.write_text("".join(json.dumps(r) + "\n" for r in [
        {"id": "a", "source": "qald10", "language": "en", "group": "a", "question": QUESTIONS[0][0], "sparql": ""},
        {"id": "b", "source": "golem", "language": "en", "group": "b", "question": "Who wrote X?", "sparql": ""}]))
    cache = tmp_path / "c.jsonl"
    assert cli.main(["link-cache", "--examples", str(ex), "--link-cache", str(cache)]) == 0
    first = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert first["examples"] == 1                                   # the golem example is not linked
    assert first["searches"] > 0 and first["searches"] == len(cache.read_text().splitlines())
    assert cli.main(["link-cache", "--examples", str(ex), "--link-cache", str(cache)]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["searches"] == 0   # resumable
    excl = tmp_path / "x.jsonl"
    excl.write_text(json.dumps({"id": "a"}) + "\n")
    assert cli.main(["link-cache", "--examples", str(ex), "--exclude", str(excl),
                     "--link-cache", str(tmp_path / "c2.jsonl")]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["examples"] == 0


def test_linker_backs_off_on_429_and_warm_up_skips_failing_searches(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from n4c_decision_broker.sparql import WikidataError, WikidataUserAgentError

    sleeps = []
    monkeypatch.setattr("n4c_decision_broker.sparql.time.sleep", lambda s: sleeps.append(s))
    calls = defaultdict(int)

    def handler(req):
        q = req.url.params["search"]
        calls[q] += 1
        if q == "aller":                                   # always throttled
            return httpx.Response(429, headers={"Retry-After": "7"})
        if calls[q] == 1 and q == "Berlin":                # throttled once
            return httpx.Response(429)
        return httpx.Response(200, json={"search": [{"id": "Q64", "label": q}]})
    lk = WikidataLinker("t (mailto:t@example.org)", interval=0.2, concurrency=2,
                        transport=httpx.MockTransport(handler))
    assert lk.search("Berlin", "en", "item", 3)[0]["id"] == "Q64"
    assert lk.throttled == 1 and lk.interval == 0.5             # slows down for the rest of the run
    with pytest.raises(WikidataError, match="HTTP 429, 6 attempts"):
        lk.search("aller", "fr", "item", 3)
    assert 7 in sleeps and calls["aller"] == 6                  # Retry-After honoured
    lk.failures.clear()
    n = lk.prefetch([("Tous aller Berlin", "en"), ("aller", "en")], strict=False)
    assert n > 0 and lk.failures and all("aller" in f for f in lk.failures)
    with pytest.raises(WikidataError):
        lk.prefetch([("aller", "de")])                          # strict (answering): raises

    ua = WikidataLinker("x", transport=httpx.MockTransport(
        lambda r: httpx.Response(403, text="see our robot policy")))
    with pytest.raises(WikidataUserAgentError):
        ua.prefetch([("Berlin", "en")], strict=False)           # never swallowed


def test_run_batch_records_transient_wikidata_failures_and_goes_on(tmp_path):
    from n4c_decision_broker.sparql import WikidataError, run_batch

    class Flaky:
        def link(self, q, lang):
            if "1" in q:
                raise WikidataError("kept failing")
            return {"entities": [], "properties": []}
    gen, ex, _ = fake({"m1": "Q"}, {"Q": bindings("a")})
    ens = SparqlEnsemble(models=["m1"], kgs=KG, generate=gen, execute=ex, linker=Flaky())
    rows = [{"id": f"w{i}", "source": "qald10", "language": "en", "group": f"g{i}", "question": f"q{i}", "sparql": ""}
            for i in range(3)]
    counts = run_batch(ens, rows, tmp_path / "d.jsonl", log=lambda m: None)
    assert counts.get("error") == 1 and sum(counts.values()) == 3
