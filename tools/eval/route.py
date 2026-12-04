#!/usr/bin/env python3
"""Step 3: learn which model to send each question to, from score.py's item_scores.jsonl.

    python3 -I tools/eval/route.py --data datasets/normalized \
        --scores evaluation/eval-2026-12-04/item_scores.jsonl --out results/routing \
        [--lam 0,0.01,0.02,0.05] [--predictions broker_routes.jsonl]

Routers are fitted on the `calibration` split and evaluated on `test` (splits are per group, so
templates/KGs never leak). Target: exec_match. Only questions every model was executed on count.

Features are what a router knows BEFORE generating: the target source (KG), the language and
the question text (cue words, length). `complexity`/`features` in the dataset are computed from
the gold SPARQL and would leak the answer, so they are not used.

Routers (each picks argmax over models of  P(correct) - lam * latency_s):
  fixed:<m>        always model m (the best on calibration is the baseline)
  per-source       success rate per (source, model)
  source+lang      per (source, language, model), shrunk towards per-source (m-estimate)
  logistic         one L2 logistic regression per model on the features above
  cascade:<chain>  run models in turn until one returns a non-empty result (chain fitted on calibration)
  vote:topK        run the K best models (in parallel); the result most of them return wins
  oracle           cheapest model that is correct, if any (upper bound)
cascade/vote only look at the prediction's own result (score.py's exec_hash, no gold), so they
need item_scores from score.py >= exec_hash: re-score older runs (fast: results are cached).
  external         --predictions JSONL {"id", "model"}: e.g. the broker's own recommendations

Writes report.md, report.json and policy.json (per-source / source+lang choice tables).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

TARGET = "exec_match"

# Cue words (en/de/es) hinting at query shape. Deliberately small and readable.
CUES = {
    "count": r"\bhow (many|much)\b|\bnumber of\b|\bcount\b|\bwie (viele|viel)\b|\banzahl\b|\bcu[aá]nt[oa]s?\b|\bn[uú]mero de\b",
    "superlative": r"\b(most|least|highest|lowest|largest|smallest|biggest|oldest|youngest|longest|shortest|"
                   r"first|last|top|maximum|minimum|average|meisten|h[oö]chste\w*|gr[oö][sß]te\w*|kleinste\w*|"
                   r"[aä]lteste\w*|erste\w*|letzte\w*|durchschnitt\w*|m[aá]s|menos|mayor|menor|primer\w*|"
                   r"[uú]ltim\w*|promedio)\b",
    "comparison": r"\b(more|less|fewer|greater|bigger|smaller|than|mehr|weniger|als|m[aá]s de|menos de|que)\b",
    "boolean": r"^\s*(is|are|was|were|does|do|did|has|have|had|can|ist|sind|war|waren|hat|haben|gibt es|"
               r"es|son|fue|tiene|hay)\b",
    "negation": r"\b(not|no|never|without|nicht|kein\w*|nie|ohne|nunca|sin)\b",
    "list": r"^\s*(list|show|give|find|return|name|which|what are|liste|zeige?|nenne|gib|welche\w*|"
            r"muestr\w*|lista|dame|cu[aá]les|qu[eé])\b",
    "when": r"\b(when|year|date|wann|jahr|datum|cu[aá]ndo|a[nñ]o|fecha)\b",
    "where": r"\b(where|wo|wohin|d[oó]nde)\b",
    "conj": r"\b(and|or|both|und|oder|sowohl|y|o|ambos)\b",
}
CUES = {k: re.compile(v, re.I) for k, v in CUES.items()}


def features(row: dict, sources: list[str], langs: list[str]) -> list[float]:
    q = row["question"] or ""
    x = [1.0]
    x += [float(row["source"] == s) for s in sources]
    x += [float(row["language"] == lang) for lang in langs]
    x.append(math.log1p(len(q.split())))
    x += [float(bool(c.search(q))) for c in CUES.values()]
    x.append(float(len(re.findall(r"\b[A-ZÄÖÜÁÉÍÓÚÑ][\w-]+", q[1:]))))  # capitalized words ~ entities
    return x


# ------------------------------------------------------------------ data
def load(data: Path, scores: Path):
    qs = {}
    for line in (data / "eval_sample.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            r = json.loads(line)
            qs[r["id"]] = r
    per_q: dict[str, dict] = defaultdict(dict)
    for line in scores.read_text(encoding="utf-8").splitlines():
        if line:
            it = json.loads(line)
            per_q[it["id"]][it["model"]] = it
    models = sorted({m for v in per_q.values() for m in v})
    items = []
    for qid, by_model in per_q.items():
        if qid not in qs or len(by_model) != len(models) or any(TARGET not in it for it in by_model.values()):
            continue  # need a label for every model
        items.append({
            "id": qid, "row": qs[qid], "split": qs[qid]["split"],
            "y": {m: float(by_model[m][TARGET]) for m in models},
            "lat": {m: by_model[m].get("latency_s") or 0.0 for m in models},
            # gold-free result of running the prediction (score.py >= exec_hash): None = error
            "hash": {m: by_model[m].get("exec_hash") if by_model[m].get("exec_ok") else None for m in models},
        })
    items.sort(key=lambda i: i["id"])
    return items, models


# ------------------------------------------------------------------ routers
class Router:
    name = "router"

    def fit(self, train, models):  # noqa: ARG002 - interface
        return self

    def proba(self, item) -> dict[str, float]:
        raise NotImplementedError


class Fixed(Router):
    def __init__(self, model):
        self.model, self.name = model, f"fixed:{model}"

    def proba(self, item):
        return {self.model: 1.0}


class Table(Router):
    """P(correct | key, model) with m-estimate shrinkage towards the coarser key (or global)."""

    def __init__(self, name, keys, m=5.0):
        self.name, self.keys, self.m = name, keys, m  # keys: coarse -> fine key functions

    def fit(self, train, models):
        self.models = models
        self.glob = {mo: statistics.fmean(i["y"][mo] for i in train) for mo in models}
        self.stats = [defaultdict(lambda: [0.0, 0]) for _ in self.keys]
        for i in train:
            for lvl, key in enumerate(self.keys):
                for mo in models:
                    s = self.stats[lvl][(key(i["row"]), mo)]
                    s[0] += i["y"][mo]
                    s[1] += 1
        return self

    def proba(self, item):
        out = {}
        for mo in self.models:
            p = self.glob[mo]
            for lvl, key in enumerate(self.keys):
                succ, n = self.stats[lvl].get((key(item["row"]), mo), (0.0, 0))
                p = (succ + self.m * p) / (n + self.m)
            out[mo] = p
        return out


class Logistic(Router):
    name = "logistic"

    def __init__(self, l2=1.0, epochs=400, lr=0.5):
        self.l2, self.epochs, self.lr = l2, epochs, lr

    def fit(self, train, models):
        self.models = models
        self.sources = sorted({i["row"]["source"] for i in train})
        self.langs = sorted({i["row"]["language"] for i in train})
        X = [features(i["row"], self.sources, self.langs) for i in train]
        d = len(X[0])
        cols = list(zip(*X))
        self.mu = [0.0] + [statistics.fmean(c) for c in cols[1:]]  # keep the bias column as is
        self.sd = [1.0] + [statistics.pstdev(c) or 1.0 for c in cols[1:]]
        X = [self._std(x) for x in X]
        self.w = {}
        n = len(X)
        for mo in models:
            y = [i["y"][mo] for i in train]
            w = [0.0] * d
            for _ in range(self.epochs):  # full-batch gradient descent: tiny data, no numpy needed
                g = [0.0] * d
                for x, t in zip(X, y):
                    err = _sigmoid(sum(a * b for a, b in zip(w, x))) - t
                    for j in range(d):
                        g[j] += err * x[j]
                w = [w[j] - self.lr * (g[j] / n + (self.l2 * w[j] / n if j else 0.0)) for j in range(d)]
            self.w[mo] = w
        return self

    def _std(self, x):
        return [(a - m) / s for a, m, s in zip(x, self.mu, self.sd)]

    def proba(self, item):
        x = self._std(features(item["row"], self.sources, self.langs))
        return {mo: _sigmoid(sum(a * b for a, b in zip(w, x))) for mo, w in self.w.items()}


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class External(Router):
    def __init__(self, path: Path):
        self.name = f"external:{path.stem}"
        self.choice = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                d = json.loads(line)
                self.choice[d["id"]] = d["model"]

    def proba(self, item):
        return {self.choice[item["id"]]: 1.0} if item["id"] in self.choice else {}


# ------------------------------------------------------------------ evaluation
def latency_table(train, models):
    """Expected latency per (source, model): median on calibration (known before routing)."""
    by = defaultdict(list)
    for i in train:
        for mo in models:
            by[(i["row"]["source"], mo)].append(i["lat"][mo])
    return {k: statistics.median(v) for k, v in by.items()}


def choose(router, item, lat, lam, fallback):
    p = router.proba(item)
    if not p:
        return fallback
    src = item["row"]["source"]
    return max(sorted(p), key=lambda mo: p[mo] - lam * lat.get((src, mo), 0.0))


def oracle_choice(item, lat):
    src = item["row"]["source"]
    ok = [mo for mo, y in item["y"].items() if y]
    pool = ok or list(item["y"])
    return min(sorted(pool), key=lambda mo: lat.get((src, mo), 0.0))


# ---- post-execution routers: run model(s), look at the result (no gold), pick an answer.
# A pick is (model whose answer is used, latency_s, compute_s = GPU seconds spent).
def useful(h) -> bool:
    """Executed and returned something: an empty or false result is never right in practice."""
    return h is not None and h not in ("empty", "bool:False")


def cascade_pick(item, chain):
    spent = 0.0
    for j, mo in enumerate(chain):
        spent += item["lat"][mo]
        if useful(item["hash"][mo]) or j == len(chain) - 1:
            return mo, spent, spent


def vote_pick(item, ranked):
    """Run `ranked` models in parallel; the answer most of them return wins (ties: better model)."""
    votes = defaultdict(int)
    for mo in ranked:
        if useful(item["hash"][mo]):
            votes[item["hash"][mo]] += 1
    pick = ranked[0]
    if votes:
        top = max(votes.values())
        pick = next(mo for mo in ranked if votes.get(item["hash"][mo]) == top)
    lats = [item["lat"][mo] for mo in ranked]
    return pick, max(lats), sum(lats)


def best_cascade(train, ranked, lam, max_len=3):
    """Chain (from the calibration ranking's top 5) maximizing accuracy - lam * latency."""
    from itertools import permutations
    best, best_u = (ranked[0],), -math.inf
    for n in range(1, max_len + 1):
        for chain in permutations(ranked[:5], n):
            picks = [cascade_pick(i, chain) for i in train]
            u = statistics.fmean(i["y"][p[0]] - lam * p[1] for i, p in zip(train, picks))
            if u > best_u + 1e-9:
                best, best_u = chain, u
    return best


def evaluate(test, picks) -> dict:
    picks = [p if isinstance(p, tuple) else (p, test[k]["lat"][p], test[k]["lat"][p]) for k, p in enumerate(picks)]
    return {"n": len(picks),
            "accuracy": round(statistics.fmean(i["y"][p[0]] for i, p in zip(test, picks)), 4),
            "mean_latency_s": round(statistics.fmean(p[1] for p in picks), 3),
            "mean_compute_s": round(statistics.fmean(p[2] for p in picks), 3),
            "models_used": dict(sorted(_count(p[0] for p in picks).items(), key=lambda kv: -kv[1]))}


def _count(xs):
    out = defaultdict(int)
    for x in xs:
        out[x] += 1
    return dict(out)


def bootstrap_diff(test, a: list, b: list, reps=2000, seed=0):
    """Paired bootstrap of accuracy(a) - accuracy(b) on the same test items: (diff, lo95, hi95)."""
    rng = random.Random(seed)
    m = [p[0] if isinstance(p, tuple) else p for p in a]
    d = [test[k]["y"][m[k]] - test[k]["y"][b[k]] for k in range(len(test))]
    n = len(d)
    sims = sorted(statistics.fmean(d[rng.randrange(n)] for _ in range(n)) for _ in range(reps))
    return round(statistics.fmean(d), 4), round(sims[int(0.025 * reps)], 4), round(sims[int(0.975 * reps)], 4)


def run(items, models, lams, external=None):
    train = [i for i in items if i["split"] == "calibration"]
    test = [i for i in items if i["split"] == "test"]
    lat = latency_table(train, models)
    train_acc = {mo: statistics.fmean(i["y"][mo] for i in train) for mo in models}
    best = max(sorted(models), key=lambda mo: train_acc[mo])

    routers = [Fixed(mo) for mo in models] + [
        Table("per-source", [lambda r: r["source"]]),
        Table("source+lang", [lambda r: r["source"], lambda r: (r["source"], r["language"])]),
        Logistic(),
    ]
    if external:
        routers.append(external)
    for r in routers:
        r.fit(train, models)

    base_picks = [best] * len(test)
    results = []
    for lam in lams:
        for r in routers:
            if isinstance(r, (Fixed, External)) and lam != lams[0]:
                continue  # lam does not change a fixed choice
            picks = [choose(r, i, lat, lam, best) for i in test]
            res = {"router": r.name, "lam": lam, **evaluate(test, picks)}
            if not isinstance(r, Fixed) or r.model != best:
                res["vs_best_fixed"] = dict(zip(("diff", "lo95", "hi95"), bootstrap_diff(test, picks, base_picks)))
            results.append(res)

    def add(name, lam, picks):
        results.append({"router": name, "lam": lam, **evaluate(test, picks),
                        "vs_best_fixed": dict(zip(("diff", "lo95", "hi95"), bootstrap_diff(test, picks, base_picks)))})

    agreement = None
    has_signals = any(h is not None for i in items for h in i["hash"].values())
    if has_signals:  # needs score.py's exec_hash (re-score older runs)
        ranked = sorted(sorted(models), key=lambda mo: -train_acc[mo])
        for lam in lams:
            chain = best_cascade(train, ranked, lam)
            if len(chain) > 1:
                add("cascade:" + ">".join(chain), lam, [cascade_pick(i, chain) for i in test])
        for k in (3, 5, len(models)):
            add(f"vote:top{k}", None, [vote_pick(i, ranked[:k]) for i in test])
        agreement = {f"top{k}": agreement_table(test, ranked[:k]) for k in (3, len(models))}
    orc = [oracle_choice(i, lat) for i in test]
    add("oracle", None, orc)
    return {"target": TARGET, "n_train": len(train), "n_test": len(test), "models": models,
            "best_fixed_on_calibration": best, "calibration_accuracy": {k: round(v, 4) for k, v in train_acc.items()},
            "expected_latency_s": {f"{s}|{m}": round(v, 3) for (s, m), v in sorted(lat.items())},
            "results": results, "vote_agreement": agreement}, routers, lat


def agreement_table(test, ranked):
    """Accuracy of the vote by how many of the models returned the winning result: the agreement
    is a gold-free confidence (e.g. all agree -> decided, some -> review, none -> escalated)."""
    by = defaultdict(list)
    for i in test:
        votes = defaultdict(int)
        for mo in ranked:
            if useful(i["hash"][mo]):
                votes[i["hash"][mo]] += 1
        by[max(votes.values(), default=0)].append(i["y"][vote_pick(i, ranked)[0]])
    n = len(test)
    rows, covered = [], []
    for agree in sorted(by, reverse=True):
        covered += by[agree]
        rows.append({"agree": agree, "n": len(by[agree]), "share": round(len(by[agree]) / n, 3),
                     "accuracy": round(statistics.fmean(by[agree]), 3),
                     "coverage_at_least": round(len(covered) / n, 3),
                     "accuracy_at_least": round(statistics.fmean(covered), 3)})
    return {"models": ranked, "rows": rows}


def policy(routers, lat, items, models):
    """Choice tables of the table routers (lam=0), for use outside this script."""
    out = {}
    keys = sorted({(i["row"]["source"], i["row"]["language"]) for i in items})
    for r in routers:
        if isinstance(r, Table):
            tab = {}
            for s, lang in keys:
                fake = {"id": "", "row": {"source": s, "language": lang}}
                p = r.proba(fake)
                tab[f"{s}|{lang}"] = {"model": max(sorted(p), key=p.get),
                                      "p": {mo: round(v, 3) for mo, v in sorted(p.items(), key=lambda kv: -kv[1])}}
            out[r.name] = tab
    return out


def to_markdown(rep: dict) -> str:
    lines = [f"# Routing ({rep['target']}): fit on calibration (n={rep['n_train']}), "
             f"evaluated on test (n={rep['n_test']})\n",
             f"Baseline = best single model on calibration: **{rep['best_fixed_on_calibration']}**. "
             "`diff` = accuracy minus baseline on the same test questions, 95% paired-bootstrap CI. "
             "Latency = wall clock (vote: models in parallel); compute = GPU seconds spent "
             "(cascade/vote run several models).\n",
             "| router | lam | accuracy | latency (s) | compute (s) | diff vs baseline [95% CI] | answers from |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rep["results"], key=lambda r: (r["router"] == "oracle", -r["accuracy"], r["mean_latency_s"])):
        v = r.get("vs_best_fixed")
        diff = f"{v['diff']:+.3f} [{v['lo95']:+.3f}, {v['hi95']:+.3f}]" if v else "baseline"
        used = ", ".join(f"{m} {c}" for m, c in list(r["models_used"].items())[:3])
        lam = "" if r["lam"] is None else r["lam"]
        lines.append(f"| {r['router']} | {lam} | {r['accuracy']:.3f} | {r['mean_latency_s']:.2f} | "
                     f"{r['mean_compute_s']:.2f} | {diff} | {used} |")
    for name, tab in (rep.get("vote_agreement") or {}).items():
        lines += [f"\n## Agreement as confidence (vote:{name}: {', '.join(tab['models'])})\n",
                  "Models that returned the winning non-empty result (0 = all empty or failing). "
                  "'>= agree' = answer only at this agreement or higher.\n",
                  "| agree | n | share | accuracy | coverage (>=) | accuracy (>=) |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['agree']} | {r['n']} | {r['share']:.0%} | {r['accuracy']:.3f} | "
                  f"{r['coverage_at_least']:.0%} | {r['accuracy_at_least']:.3f} |" for r in tab["rows"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="dir with eval_sample.jsonl")
    ap.add_argument("--scores", required=True, type=Path, help="item_scores.jsonl from score.py --execute")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lam", default="0,0.01,0.02,0.05",
                    help="latency penalties: accuracy points traded per second (comma separated)")
    ap.add_argument("--predictions", type=Path, help='JSONL {"id", "model"} of an external router to compare')
    args = ap.parse_args()

    items, models = load(args.data, args.scores)
    if not items:
        ap.error(f"no question has {TARGET} for every model: score with --execute / --spider-kg")
    lams = [float(x) for x in args.lam.split(",")]
    rep, routers, lat = run(items, models, lams, External(args.predictions) if args.predictions else None)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "policy.json").write_text(json.dumps(policy(routers, lat, items, models), indent=2,
                                                     ensure_ascii=False), encoding="utf-8")
    md = to_markdown(rep)
    (args.out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
