"""Evaluation tooling (tools/eval): pure helpers, no model or network."""
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "eval"))
generate = pytest.importorskip("generate")
score = pytest.importorskip("score")


def test_extract_sparql_variants():
    assert generate.extract_sparql("Sure:\n```sparql\nSELECT * WHERE {?s ?p ?o}\n```\nbye") == "SELECT * WHERE {?s ?p ?o}"
    assert generate.extract_sparql("<think>hmm</think>SELECT ?x WHERE {?x a ?y}").startswith("SELECT ?x")
    assert generate.extract_sparql("Here you go: ASK {?s ?p ?o}") == "ASK {?s ?p ?o}"
    assert generate.extract_sparql("") == ""


def test_compact_prefixes_keeps_only_used():
    q = "PREFIX wd: <http://w/> PREFIX wdt: <http://t/> SELECT ?x WHERE { wd:Q1 wdt:P1 ?x }"
    out = generate.compact_prefixes(q)
    assert out.count("PREFIX") == 2
    q2 = "PREFIX wd: <http://w/> PREFIX unused: <http://u/> SELECT ?x WHERE { wd:Q1 ?p ?x }"
    assert "unused" not in generate.compact_prefixes(q2)


def _row(i, source, group, q, sparql, lang="en"):
    return {"id": f"{source}:{i}", "source": source, "group": f"{source}:{group}",
            "question": q, "sparql": sparql, "language": lang}


def test_shots_never_leak_own_group_or_query():
    rows = [_row(1, "qald10", "g1", "who wrote hamlet", "SELECT ?a WHERE {wd:Q1 wdt:P50 ?a}"),
            _row(2, "qald10", "g1", "who wrote hamlet again", "SELECT ?a WHERE {wd:Q1 wdt:P50 ?a}"),
            _row(3, "qald10", "g2", "who wrote macbeth", "SELECT ?a WHERE {wd:Q2 wdt:P50 ?a}"),
            _row(4, "qald10", "g3", "capital of france", "SELECT ?c WHERE {wd:Q3 wdt:P36 ?c}"),
            _row(5, "qald10", "g4", "who wrote hamlet", "SELECT ?a WHERE {wd:Q1 wdt:P50 ?a}", lang="de")]
    pool = generate.ShotPool(rows)
    ids = [s["id"] for s in pool.shots(rows[0], 3)]
    assert "qald10:1" not in ids and "qald10:2" not in ids  # same group
    assert "qald10:5" not in ids                            # other language
    assert ids[0] == "qald10:3"                             # most similar first


def test_spider_shots_may_share_the_kg_but_not_the_query():
    rows = [_row(1, "spider4sparql", "kgA", "how many singers", "select (count(*) as ?n) where {?s a :singer}"),
            _row(2, "spider4sparql", "kgA", "list singer names", "select ?n where {?s :singer#name ?n}"),
            _row(3, "spider4sparql", "kgA", "count the singers", "select (count(*) as ?n) where {?s a :singer}")]
    ids = [s["id"] for s in generate.ShotPool(rows).shots(rows[0], 3)]
    assert ids == ["spider4sparql:2"]


def test_prf_and_iri_set():
    assert score.prf({"a", "b"}, {"a", "b"}) == (1.0, 1.0, 1.0)
    p, r, f = score.prf({"a"}, {"a", "b"})
    assert (p, r) == (1.0, 0.5) and f == pytest.approx(0.6667, abs=1e-3)
    a = score.iri_set("PREFIX wd: <http://www.wikidata.org/entity/> SELECT ?x WHERE { wd:Q42 ?p ?x }")
    b = score.iri_set("SELECT ?x WHERE { <http://www.wikidata.org/entity/Q42> ?p ?x }")
    assert a == b == {"http://www.wikidata.org/entity/Q42"}


def test_offline_scores_perfect_and_empty():
    gold = "SELECT DISTINCT ?t WHERE { ?s <http://x/title> ?t . }"
    row = {"source": "golem", "sparql": gold}
    good = score.offline_scores(row, gold)
    assert good["exact_match"] and good["skeleton_match"] and good["iri_f1"] == 1.0
    empty = score.offline_scores(row, "")
    assert not empty["syntax_valid"] and not empty["exact_match"] and empty["iri_f1"] == 0.0


def test_normalize_results_and_aggregate():
    r = score.normalize_results({"head": {"vars": ["x"]}, "results": {"bindings": [
        {"x": {"value": "b"}}, {"x": {"value": "a"}}]}})
    assert r["rows"] == ['["a"]', '["b"]']
    assert score.normalize_results({"boolean": True}) == {"bool": True}
    items = [{"model": "m", "syntax_valid": True, "exact_match": False, "skeleton_match": False,
              "iri_f1": 0.5, "feature_match": True, "latency_s": 1.0, "tokens_per_s": 10.0},
             {"model": "m", "syntax_valid": False, "exact_match": False, "skeleton_match": False,
              "iri_f1": 0.0, "feature_match": False, "latency_s": 3.0, "tokens_per_s": None,
              "error": "x"}]
    agg = score.aggregate(items, ("model",))["m"]
    assert agg["n"] == 2 and agg["syntax_valid"] == 0.5 and agg["errors"] == 1 and agg["exec_n"] == 0


def test_column_order_is_ignored():
    gold = ['["97", "mazda"]', '["88", "ford"]']
    assert score.best_column_order(gold, ['["mazda", "97"]', '["ford", "88"]']) == set(gold)
    assert score.best_column_order(gold, ['["x", "y"]']) == {'["x", "y"]'}   # nothing better
    assert score.best_column_order(gold, ['["97"]']) == {'["97"]'}           # other arity


class _FakeExec:
    """Executor stand-in: canned results per query, Spider routed to the local pseudo-endpoint."""
    local, remote = True, True

    def __init__(self, results):
        self.results = results

    def run(self, endpoint, query):
        return self.results[query]


def test_exec_scores_excludes_empty_and_failed_gold():
    row = {"source": "spider4sparql", "group": "spider4sparql:kg", "sparql": "GOLD"}
    ok = {"ok": True, "rows": {"rows": ['["1"]']}}
    empty = {"ok": True, "rows": {"rows": []}}
    assert score.exec_scores(_FakeExec({"GOLD": empty, "P": empty}), row, "P") == {"exec_gold_empty": True}
    assert score.exec_scores(_FakeExec({"GOLD": {"ok": False, "error": "empty KG"}}), row, "P") \
        == {"exec_gold_failed": True}
    assert score.exec_scores(_FakeExec({"GOLD": ok, "P": ok}), row, "P")["exec_match"] is True
    assert score.endpoint_for(_FakeExec({}), row) == "oxigraph:kg"


def test_wikidata_robot_policy_aborts(tmp_path):
    httpx = pytest.importorskip("httpx")
    ex = score.Executor(tmp_path / "cache.jsonl")
    ex.http = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(403, text="Please respect our robot policy https://w.wiki/4wJS")))
    with pytest.raises(SystemExit, match="User-Agent"):
        ex.run("https://query.wikidata.org/sparql", "ASK {}")
    assert not (tmp_path / "cache.jsonl").exists()  # not cached


def test_local_kg_execution(tmp_path):
    pytest.importorskip("pyoxigraph")
    ns = score.SPIDER_NS
    (tmp_path / "kg.ttl").write_text(
        f'<{ns}singer/1> a <{ns}singer> .\n<{ns}singer/1> <{ns}singer#name> "Ann" .\n'
        f'<{ns}singer/2> a <{ns}singer> .\n<{ns}singer/2> <{ns}singer#name> "Bo', encoding="utf-8")  # truncated
    (tmp_path / "empty.ttl").write_text("", encoding="utf-8")
    ex = score.Executor(tmp_path / "cache.jsonl", spider_kg=tmp_path, remote=False)
    try:
        r = ex.run("oxigraph:kg", "SELECT ?n WHERE { ?s a :singer ; :singer\\#name ?n }")
        assert r == {"ok": True, "rows": {"rows": ['["Ann"]']}}
        assert ex.run("oxigraph:kg", "ASK { ?s a :singer }") == {"ok": True, "rows": {"bool": True}}
        assert ex.run("oxigraph:kg", "SELECT WHERE {")["error"] == "HTTP 400"
        assert ex.run("oxigraph:empty", "ASK {}")["error"] == "empty KG"
        assert score.endpoint_for(ex, {"source": "qald10"}) is None  # remote disabled
    finally:
        ex.close()


def test_repair_spider_unescaped_hash():
    q = "SELECT ?n WHERE { ?s a :singer . ?s :singer#name ?n . FILTER(?n != 'a:b#c') }"
    fixed = score.repair_sparql(q, "spider4sparql")
    assert ":singer\\#name" in fixed and "'a:b#c'" in fixed          # strings untouched
    assert score.repair_sparql(fixed, "spider4sparql") == fixed       # idempotent
    iri = "SELECT ?n WHERE { ?s <http://valuenet/ontop/singer#name> ?n }"
    assert score.repair_sparql(iri, "spider4sparql") == iri           # full IRIs untouched
    assert score.repair_sparql(q, "golem") == q                       # Spider only
    assert score.syntax_valid(fixed, "spider4sparql") and not score.syntax_valid(q, "spider4sparql")


def _mock_executor(cache_dir, monkeypatch, responses):
    """Executor whose endpoint replays `responses` (callables or httpx.Response) in order."""
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr(score.time, "sleep", lambda s: None)
    calls = []

    def handler(req):
        calls.append(req)
        r = responses[min(len(calls), len(responses)) - 1]
        return r(req) if callable(r) else r
    cache_dir.mkdir(exist_ok=True)
    ex = score.Executor(cache_dir / "cache.jsonl")
    ex.http = httpx.Client(transport=httpx.MockTransport(handler))
    return ex, calls


def test_remote_retries_rate_limits_then_succeeds(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    ok = {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"value": "1"}}]}}
    ex, calls = _mock_executor(tmp_path, monkeypatch, [
        httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(503), httpx.Response(200, json=ok)])
    assert ex.run("http://golem/sparql", "Q") == {"ok": True, "rows": {"rows": ['["1"]']}}
    assert len(calls) == 3


def test_remote_timeouts_are_cached_transient_errors_are_not(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    ex, calls = _mock_executor(tmp_path / "a", monkeypatch, [
        httpx.Response(500, text="java.util.concurrent.TimeoutException")])
    assert ex.run("https://query.wikidata.org/sparql", "SLOW") == {"ok": False, "error": "timeout"}
    assert ex.run("https://query.wikidata.org/sparql", "SLOW")["error"] == "timeout"
    assert len(calls) == 1                                    # second time from the cache

    def raise_timeout(req):
        raise httpx.ReadTimeout("slow", request=req)
    ex, _ = _mock_executor(tmp_path / "b", monkeypatch, [raise_timeout])
    assert ex.run("http://golem/sparql", "SLOW")["error"] == "timeout"

    ex, calls = _mock_executor(tmp_path / "c", monkeypatch, [httpx.Response(503)])
    assert ex.run("http://golem/sparql", "Q")["error"] == "transient" and len(calls) == 4
    assert not (tmp_path / "c" / "cache.jsonl").exists()      # retried next run


def test_transient_failures_are_excluded_not_scored_wrong():
    row = {"source": "golem", "group": "golem:g", "sparql": "GOLD"}
    ok = {"ok": True, "rows": {"rows": ['["1"]']}}
    down = {"ok": False, "error": "transient"}
    assert score.exec_scores(_FakeExec({"GOLD": ok, "P": down}), row, "P") == {"exec_unavailable": True}
    assert score.exec_scores(_FakeExec({"GOLD": down}), row, "P") == {"exec_unavailable": True}
    timeout = {"ok": False, "error": "timeout"}
    assert score.exec_scores(_FakeExec({"GOLD": ok, "P": timeout}), row, "P")["exec_match"] is False


def test_oversized_results_are_too_large_not_kept(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr(score, "MAX_ROWS", 2)
    rows = {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"value": str(i)}} for i in range(3)]}}
    ex, _ = _mock_executor(tmp_path, monkeypatch, [httpx.Response(200, json=rows)])
    assert ex.run("http://golem/sparql", "BIG") == {"ok": False, "error": "too large"}
    monkeypatch.setattr(score, "MAX_BYTES", 10)
    ex, _ = _mock_executor(tmp_path / "b", monkeypatch, [httpx.Response(200, json=rows)])
    assert ex.run("http://golem/sparql", "BIG") == {"ok": False, "error": "too large"}
    row = {"source": "golem", "group": "golem:g", "sparql": "GOLD"}
    ok = {"ok": True, "rows": {"rows": ['["1"]']}}
    big = {"ok": False, "error": "too large"}
    assert score.exec_scores(_FakeExec({"GOLD": ok, "P": big}), row, "P")["exec_error"] == "too large"
    assert score.exec_scores(_FakeExec({"GOLD": big}), row, "P") == {"exec_gold_failed": True}


def test_cache_is_indexed_and_survives_a_cut_off_line(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    ok = {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"value": "1"}}]}}
    ex, calls = _mock_executor(tmp_path, monkeypatch, [httpx.Response(200, json=ok)])
    first = ex.run("http://golem/sparql", "Q")
    ex.close()
    with (tmp_path / "cache.jsonl").open("a") as fh:
        fh.write('{"key": "' + "0" * 64 + '", "res": {"ok": tr')       # killed mid-write
    ex, calls = _mock_executor(tmp_path, monkeypatch, [httpx.Response(200, json=ok)])
    assert ex.run("http://golem/sparql", "Q") == first and not calls  # from the cache
    assert isinstance(next(iter(ex.cache.values())), int)              # offsets, not results
    ex.run("http://golem/sparql", "Q2")
    ex.close()
    ex, calls = _mock_executor(tmp_path, monkeypatch, [])
    assert len(ex.cache) == 2 and ex.run("http://golem/sparql", "Q2")["ok"] and not calls


def test_local_kg_row_cap(tmp_path, monkeypatch):
    pytest.importorskip("pyoxigraph")
    monkeypatch.setenv("N4C_EXEC_MAX_ROWS", "3")  # the worker is a spawned process: reads the env
    ns = score.SPIDER_NS
    (tmp_path / "kg.ttl").write_text("".join(f"<{ns}s/{i}> a <{ns}s> .\n" for i in range(5)), encoding="utf-8")
    ex = score.Executor(tmp_path / "cache.jsonl", spider_kg=tmp_path, remote=False)
    try:
        assert ex.run("oxigraph:kg", "SELECT ?a ?b WHERE { ?a a :s . ?b a :s }")["error"] == "too large"
        assert len(ex.run("oxigraph:kg", "SELECT ?a WHERE { ?a a :s } LIMIT 3")["rows"]["rows"]) == 3
    finally:
        ex.close()


def test_router_learns_a_per_source_preference(tmp_path):
    route = pytest.importorskip("route")
    qs, scores = [], []
    for k in range(40):  # model "a" is right on golem, "b" on qald10; "b" is slower
        src = "golem" if k % 2 else "qald10"
        split = "calibration" if k < 20 else "test"
        qs.append({"id": f"q{k}", "source": src, "language": "en", "question": f"how many things {k}?",
                   "split": split})
        for m in ("a", "b"):
            right = (m == "a") == (src == "golem")
            scores.append({"id": f"q{k}", "model": m, "exec_match": right, "latency_s": 1.0 if m == "a" else 3.0})
    scores.append({"id": "q0", "model": "a"})  # never routed: no label for one model
    (tmp_path / "eval_sample.jsonl").write_text("\n".join(json.dumps(q) for q in qs), encoding="utf-8")
    (tmp_path / "s.jsonl").write_text("\n".join(json.dumps(s) for s in scores), encoding="utf-8")
    items, models = route.load(tmp_path, tmp_path / "s.jsonl")
    assert models == ["a", "b"] and "q0" not in {i["id"] for i in items}
    rep, _, _ = route.run(items, models, [0.0, 1.0])
    acc = {(r["router"], r["lam"]): r["accuracy"] for r in rep["results"]}
    assert acc[("per-source", 0.0)] == 1.0 and acc[("fixed:a", 0.0)] == 0.5
    assert acc[("per-source", 1.0)] < 1.0      # a high latency penalty always picks fast "a"
    assert acc[("oracle", None)] == 1.0


def test_result_signals_ignore_row_and_column_order():
    a = score.result_signals({"rows": ['["x", "1"]', '["y", "2"]']})
    b = score.result_signals({"rows": ['["2", "y"]', '["1", "x"]']})
    assert a == b and a["exec_rows"] == 2
    assert score.result_signals({"rows": []})["exec_hash"] == "empty"
    assert score.result_signals({"bool": True}) == {"exec_rows": None, "exec_hash": "bool:True"}
    row = {"source": "golem", "group": "golem:g", "sparql": "GOLD"}
    ok = {"ok": True, "rows": {"rows": ['["1"]']}}
    assert score.exec_scores(_FakeExec({"GOLD": ok, "P": ok}), row, "P")["exec_rows"] == 1


def test_vote_and_cascade_use_only_gold_free_signals():
    route = pytest.importorskip("route")
    item = {"y": {"a": 0.0, "b": 1.0, "c": 1.0}, "lat": {"a": 1.0, "b": 2.0, "c": 4.0},
            "hash": {"a": "h1", "b": "h2", "c": "h2"}}
    assert route.vote_pick(item, ["a", "b", "c"]) == ("b", 4.0, 7.0)   # 2 votes beat the top model
    item["hash"] = {"a": "empty", "b": None, "c": "h3"}
    assert route.cascade_pick(item, ["a", "b", "c"]) == ("c", 7.0, 7.0)  # empty / error -> next
    assert route.cascade_pick(item, ["a", "b"])[0] == "b"                # last one answers anyway
    assert route.vote_pick(item, ["a", "b"])[0] == "a"                   # nothing useful: top model


def test_agreement_table_groups_by_votes_for_the_winner():
    route = pytest.importorskip("route")
    t = [{"y": {"a": 1.0, "b": 1.0}, "lat": {"a": 1, "b": 1}, "hash": {"a": "h", "b": "h"}},
         {"y": {"a": 0.0, "b": 1.0}, "lat": {"a": 1, "b": 1}, "hash": {"a": "x", "b": "y"}},
         {"y": {"a": 0.0, "b": 0.0}, "lat": {"a": 1, "b": 1}, "hash": {"a": "empty", "b": None}}]
    rows = {r["agree"]: r for r in route.agreement_table(t, ["a", "b"])["rows"]}
    assert rows[2]["accuracy"] == 1.0 and rows[1]["accuracy"] == 0.0 and rows[0]["n"] == 1
    assert rows[0]["coverage_at_least"] == 1.0


def test_link_spans_skip_stopwords_longest_first():
    link = pytest.importorskip("link")
    s = link.spans("Who is the mayor of New York City?")
    assert s[0] == "New York City" and "mayor" in s and "the" not in s and "Who" not in s
    assert link.spans("Liegt ein Teil des Harzgebirges im Landkreis Nordhausen?", lang="de")[0] == "Landkreis Nordhausen"
    assert link.gold_ids("SELECT ?x { wd:Q60 wdt:P6 ?x . ?x p:P39 ?s }") == ({"Q60"}, {"P6", "P39"})


def test_link_uses_only_the_question_and_caches(tmp_path):
    httpx = pytest.importorskip("httpx")
    link = pytest.importorskip("link")
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        q, kind = req.url.params["search"], req.url.params["type"]
        hits = [{"id": "Q60", "label": "New York City", "description": "city"}] if (kind, q) == ("item", "New York City") \
            else [{"id": "P6", "label": "head of government"}] if (kind, q) == ("property", "mayor") else []
        return httpx.Response(200, json={"search": hits})
    s = link.Searcher(tmp_path / "c.jsonl", "test")
    s.http = httpx.Client(transport=httpx.MockTransport(handler))
    row = {"id": "q1", "language": "en", "question": "Who is the mayor of New York City?", "sparql": "wd:Q999"}
    out = link.link(row, s)
    assert out["entities"][0]["id"] == "Q60" and out["properties"][0]["id"] == "P6"
    assert all("Q999" not in json.dumps(p) for p in seen)          # gold never sent
    n = len(seen)
    s2 = link.Searcher(tmp_path / "c.jsonl", "test")
    s2.http = httpx.Client(transport=httpx.MockTransport(handler))
    assert link.link(row, s2) == out and len(seen) == n             # all from the cache


def test_prompt_carries_link_candidates_for_shots_and_question():
    links = {"q": {"entities": [{"id": "Q60", "label": "New York City", "description": "city"}],
                   "properties": [{"id": "P6", "label": "head of government", "description": ""}]},
             "s": {"entities": [{"id": "Q90", "label": "Paris", "description": ""}], "properties": []}}
    row = {"id": "q", "source": "qald10", "question": "Who is the mayor of NYC?"}
    shot = {"id": "s", "question": "Mayor of Paris?", "sparql": "SELECT ?m { wd:Q90 wdt:P6 ?m }"}
    msgs = generate.build_messages(row, [shot], links)
    assert "wd:Q90 = Paris" in msgs[1]["content"] and msgs[1]["content"].endswith("Question: Mayor of Paris?")
    assert "wd:Q60 = New York City (city)" in msgs[-1]["content"] and "wdt:P6 = head of government" in msgs[-1]["content"]
    assert generate.build_messages(row, [shot])[-1]["content"] == row["question"]  # unchanged without links


def test_link_titles_acronyms_and_possessives():
    link = pytest.importorskip("link")
    assert link.spans("How many literary works besides The Picture of Dorian Gray did its author write?")[0] \
        == "The Picture of Dorian Gray"
    assert link.spans('Wieviele Filme orientieren sich am "Ghost in the Shell"-Manga?', lang="de")[0] == "Ghost in the Shell"
    assert "UN" in link.spans("How many countries have never been members of the UN?")
    assert "Aristotle" in link.spans("Who was a student of Aristotle's?")
    assert link.is_junk({"label": "Foo", "description": "scholarly article published in 2001"})
    assert not link.is_junk({"label": "Harz", "description": "mountain range in Germany"})


def test_compare_pairs_only_items_executable_in_both_runs():
    compare = pytest.importorskip("compare")

    def r(i, model, m, h="x"):
        return {"id": i, "model": model, "source": "qald10", "language": "en",
                "exec_match": m, "exec_hash": h, "latency_s": 1.0, "iri_recall": 0.5}

    base = {(x["id"], x["model"]): x for x in [r("a", "m", False, "empty"), r("b", "m", True), r("c", "m", None)]}
    new = {(x["id"], x["model"]): x for x in [r("a", "m", True), r("b", "m", True), r("c", "m", True), r("d", "m", True)]}
    row = next(x for x in compare.compare(base, new)["rows"] if x["group"] == "m")
    assert row["n"] == 2 and row["base"] == 0.5 and row["new"] == 1.0
    assert (row["fixed"], row["broken"]) == (1, 0) and row["empty"] == [1, 0]


def test_golem_schema_only_for_golem_and_only_with_flag():
    golem = {"id": "g1", "source": "golem", "question": "Who wrote X?"}
    qald = {"id": "q1", "source": "qald10", "question": "Who wrote X?"}
    has = lambda row, flag: "golem:contentWarning" in generate.build_messages(row, [], None, flag)[0]["content"]
    assert has(golem, True) and not has(golem, False) and not has(qald, True)
