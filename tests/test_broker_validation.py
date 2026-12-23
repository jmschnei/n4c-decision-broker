"""Held-out selection and scoring of the broker's decisions (tools/eval/heldout.py, score_broker.py)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "eval"))
heldout = pytest.importorskip("heldout")


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_heldout_excludes_sample_rows_and_qald_groups(tmp_path):
    golem = [{"id": f"g{i}", "source": "golem", "language": "en" if i % 2 else "es", "group": f"t{i % 3}"}
             for i in range(30)]
    qald = [{"id": f"q{i}-{l}", "source": "qald10", "language": l, "group": f"q{i}"}
            for i in range(20) for l in ("en", "de")]
    _write(tmp_path / "golem.jsonl", golem)
    _write(tmp_path / "qald10.jsonl", qald)
    _write(tmp_path / "eval_sample.jsonl", golem[:5] + [qald[0]])   # q0-en in the sample
    rows, rep = heldout.select(tmp_path, {"golem": 10, "qald10": 10}, seed=1)
    ids = {r["id"] for r in rows}
    assert not ids & {r["id"] for r in golem[:5]}
    assert "q0-de" not in ids                       # same QALD question, other language
    assert rep["qald10"]["unseen_groups_only"] and not rep["golem"]["unseen_groups_only"]
    assert rep["golem"]["languages"] == {"en": 5, "es": 5} and rep["golem"]["groups"] == 3
    assert rows == heldout.select(tmp_path, {"golem": 10, "qald10": 10}, seed=1)[0]   # seeded


def test_score_broker_report(monkeypatch):
    sb = pytest.importorskip("score_broker")
    gold = {"gq": {"ok": True, "rows": {"rows": ['["a"]']}},
            "right": {"ok": True, "rows": {"rows": ['["a"]']}},
            "wrong": {"ok": True, "rows": {"rows": ['["b"]']}},
            "bad": {"ok": True, "rows": {"rows": []}}}

    class Ex:
        local, remote = None, True

        def run(self, ep, q):
            return gold[q]
    rows = {f"q{i}": {"id": f"q{i}", "source": "qald10", "language": "en", "group": f"q{i}",
                      "sparql": "gq" if i < 3 else "bad", "complexity": "easy" if i else "medium"} for i in range(4)}

    def dec(qid, status, votes, model, sparqls):
        return {"id": qid, "kg": "wikidata", "status": status, "votes": votes, "n_models": 2, "model": model,
                "latency_ms": 1000.0, "candidates": [{"model": m, "sparql": s, "latency_ms": 500.0}
                                                     for m, s in zip(("a", "b"), sparqls)]}
    decisions = sb.latest([
        dec("q0", "decided", 2, "a", ["right", "right"]),
        dec("q1", "review", 1, "a", ["wrong", "right"]),
        {"id": "q2", "error": "boom"},
        dec("q2", "escalated", 0, None, ["", "wrong"]),
        dec("q3", "decided", 2, "a", ["right", "right"]),          # gold empty: excluded
    ])
    items, questions, skipped = sb.score_decisions(Ex(), rows, decisions)
    assert skipped == {"exec_gold_empty": 1} and len(questions) == 3 and len(items) == 8
    pol = {"wikidata": {"decided_min_votes": 2, "review_min_votes": 1,
                        "table": [{"votes": 2, "n": 10, "accuracy": 0.8}, {"votes": 1, "n": 10, "accuracy": 0.4},
                                  {"votes": 0, "n": 10, "accuracy": 0.0}]}}
    rep = sb.report(questions, items, pol)["kgs"]["wikidata"]
    st = {r["status"]: r for r in rep["by_status"]}
    assert (st["decided"]["accuracy"], st["decided"]["calibration"]) == (1.0, 0.8)
    assert (st["review"]["accuracy"], st["review"]["calibration"]) == (0.0, 0.4)
    assert st["escalated"]["n"] == 1 and st["escalated"]["accuracy"] == 0.0
    assert rep["vote_accuracy"] == round(1 / 3, 3) and rep["oracle"] == round(2 / 3, 3)
    assert {m["model"]: m["accuracy"] for m in rep["models"]} == {"a": round(1 / 3, 3), "b": round(2 / 3, 3)}
    assert {(c["complexity"], c["votes"]): c["accuracy"] for c in rep["by_complexity"]} == \
        {("easy", 1): 0.0, ("easy", 0): 0.0, ("medium", 2): 1.0}
    assert "| decided | 1 |" in sb.to_markdown({"n_questions": 3, "kgs": {"wikidata": rep}}, skipped)
