"""Quality, behaviour and cost tables for the P and A runs, mean ± sd over repeats.

    uv run python -m agentic_factreasoner.report --out-dir runs/exp

Only answers valid in every run of every system are used. Quality is per gold atom
with NS as the positive class.
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import statistics
from urllib.parse import urlparse

Runs = dict[tuple[str, int], list[dict]]


# --------------------------------------------------------------------------- io

def load_runs(out_dir: str) -> Runs:
    runs: Runs = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "*-r*.jsonl"))):
        m = re.match(r"([A-Z]+)-r(\d+)\.jsonl$", os.path.basename(path))
        if not m:
            continue
        rows = {}
        with open(path) as f:
            for line in filter(str.strip, f):
                r = json.loads(line)
                if r["id"] not in rows or r.get("valid"):  # keep the last valid attempt
                    rows[r["id"]] = r
        runs[(m.group(1), int(m.group(2)))] = list(rows.values())
    return runs


def common_valid_ids(runs: Runs) -> set[str]:
    sets = [{r["id"] for r in rows if r.get("valid")} for rows in runs.values()]
    return set.intersection(*sets) if sets else set()


def _by_system(runs: Runs) -> dict[str, list[tuple[int, list[dict]]]]:
    out = collections.defaultdict(list)
    for (system, repeat), rows in sorted(runs.items()):
        out[system].append((repeat, rows))
    return out


def _mean_sd(per_run: list[dict], missing_is_zero: bool = False) -> tuple[dict, dict]:
    """Mean and sd per key across runs. NaN (undefined) values are skipped. With
    ``missing_is_zero`` (counts and rates), a key absent from a run counts as 0 there."""
    keys = sorted({k for d in per_run for k in d})
    mean, sd = {}, {}
    for k in keys:
        rows = [{**d, k: d.get(k, 0)} for d in per_run] if missing_is_zero else per_run
        vals = [d[k] for d in rows if k in d and isinstance(d[k], (int, float)) and not math.isnan(d[k])]
        mean[k] = statistics.fmean(vals) if vals else float("nan")
        sd[k] = statistics.stdev(vals) if len(vals) > 1 else float("nan")
    return mean, sd


# --------------------------------------------------------------------------- quality

def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p + r and not math.isnan(p + r) else float("nan")
    return p, r, f


def gold_metrics(atoms):
    """atoms: (gold, predicted, p_supported). NS is the positive class."""
    tp = sum(g == "NS" and p == "NS" for g, p, _ in atoms)
    fp = sum(g == "S" and p == "NS" for g, p, _ in atoms)
    fn = sum(g == "NS" and p == "S" for g, p, _ in atoms)
    tn = sum(g == "S" and p == "S" for g, p, _ in atoms)
    prec, rec, f1 = prf(tp, fp, fn)
    _, _, s_f1 = prf(tn, fn, fp)
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "atoms": len(atoms), "gold_NS": tp + fn, "NS_precision": prec, "NS_recall": rec, "NS_F1": f1, "S_F1": s_f1,
        "macro_F1": (f1 + s_f1) / 2 if not math.isnan(f1 + s_f1) else float("nan"),
        "accuracy": (tp + tn) / len(atoms) if atoms else float("nan"),
        "balanced_acc": (rec + spec) / 2,
        "AUROC": auroc([1 - ps for g, _, ps in atoms if g == "NS"], [1 - ps for g, _, ps in atoms if g == "S"]),
    }


def _atoms(row: dict, exclude_fallback_atoms: bool):
    res = row["results"]
    p_s = {k: v["score"] for d in res["factuality_score_per_atom"] for k, v in d.items()}
    skip = set()
    if exclude_fallback_atoms:
        skip = {a["atom_id"] for a in row.get("atom_runs", []) if a.get("fallback")}
    for aid, gold in res["references"].items():
        if aid in skip:
            continue
        if aid not in res["predictions"]:
            raise ValueError(f"{row['system']} r{row['repeat']} {row['id']}: no prediction for gold atom {aid}")
        yield gold, res["predictions"][aid], p_s.get(aid, 0.5), row["side"], row["corruption_type"]


def quality(runs: Runs, ids: set[str], exclude_fallback_atoms: bool = False) -> dict:
    out = {}
    for system, reps in _by_system(runs).items():
        per_run, by_side, by_type = [], collections.defaultdict(list), collections.defaultdict(list)
        for _, rows in reps:
            atoms = [a for r in rows if r["id"] in ids for a in _atoms(r, exclude_fallback_atoms)]
            per_run.append(gold_metrics([a[:3] for a in atoms]))
            for side in sorted({a[3] for a in atoms}):
                by_side[side].append(gold_metrics([a[:3] for a in atoms if a[3] == side]))
            for ct in sorted({a[4] for a in atoms}):
                by_type[ct].append(gold_metrics([a[:3] for a in atoms if a[4] == ct]))
        mean, sd = _mean_sd(per_run)
        out[system] = {"runs": per_run, "mean": mean, "sd": sd,
                       "by_side": {k: dict(zip(("mean", "sd"), _mean_sd(v))) for k, v in by_side.items()},
                       "by_corruption_type": {k: dict(zip(("mean", "sd"), _mean_sd(v))) for k, v in by_type.items()}}
    return out


# --------------------------------------------------------------------------- behaviour

def _domain(link: str) -> str:
    host = urlparse(link).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def behaviour(runs: Runs, ids: set[str]) -> dict:
    out = {}
    p_links = {repeat: {r["id"]: r.get("evidence_links", {}) for r in rows} for (s, repeat), rows in runs.items() if s == "P"}
    for system, reps in _by_system(runs).items():
        per_run = []
        for repeat, rows in reps:
            rows = [r for r in rows if r["id"] in ids]
            d = {}
            links = [r.get("evidence_links", {}) for r in rows]
            d["distinct_domains_per_answer"] = statistics.fmean(
                [len({_domain(u) for us in lk.values() for u in us}) for lk in links]) if links else float("nan")
            fb = collections.Counter()
            for r in rows:
                fb.update(r.get("fallbacks", {}))
            d.update({f"fr_fallback:{k}": v / len(rows) for k, v in fb.items()} if rows else {})
            n_atoms = sum(len(r["results"]["references"]) for r in rows)
            d["query_fallback_per_atom"] = (sum(e.get("type") == "query_fallback" for r in rows for e in r.get("events", []))
                                            / n_atoms) if n_atoms else float("nan")
            d["passages_per_atom"] = statistics.fmean([len(us) for lk in links for us in lk.values()]) if links else float("nan")
            ars = [a for r in rows for a in r.get("atom_runs", [])]
            if ars:
                qs = [q for a in ars for q in a["queries"]]
                n = len(ars)
                d["queries_per_atom"] = len(qs) / n
                for outcome in ("accepted", "rewritten", "discarded"):
                    d[f"{outcome}_rate"] = sum(q.get("outcome") == outcome for q in qs) / len(qs) if qs else float("nan")
                d["controller_written_query_rate"] = sum(q.get("origin") == "controller" for q in qs) / len(qs) if qs else float("nan")
                d["tool_calls_per_atom"] = statistics.fmean(a.get("tool_calls", 0) for a in ars)
                d["hits_assessed_per_atom"] = statistics.fmean(len(a.get("assessed", [])) for a in ars)
                d["pool_size_per_atom"] = statistics.fmean(a.get("pool_size", 0) for a in ars)
                d["fallback_rate"] = sum(bool(a.get("fallback")) for a in ars) / n
                for reason in ("budget_exhausted", "controller_error", "no_usable_evidence"):
                    d[f"fallback:{reason}"] = sum(a.get("fallback") == reason for a in ars) / n
                d["tool_name_repairs_per_atom"] = statistics.fmean(a.get("tool_name_repairs", 0) for a in ars)
                d["finish_by_text_rate"] = sum(a.get("finish_mode") == "text" for a in ars) / n
            if system != "P" and repeat in p_links:
                jac = []
                for r in rows:
                    for aid, us in r.get("evidence_links", {}).items():
                        a, b = set(us), set(p_links[repeat].get(r["id"], {}).get(aid, []))
                        if a or b:
                            jac.append(len(a & b) / len(a | b))
                d["link_overlap_with_P"] = statistics.fmean(jac) if jac else float("nan")
            per_run.append(d)
        mean, sd = _mean_sd(per_run, missing_is_zero=True)
        out[system] = {"runs": per_run, "mean": mean, "sd": sd}
    return out


# --------------------------------------------------------------------------- cost

def cost(runs: Runs, ids: set[str]) -> dict:
    out = {}
    for system, reps in _by_system(runs).items():
        per_run = []
        for _, rows in reps:
            rows = [r for r in rows if r["id"] in ids]
            n_atoms = sum(len(r["results"]["references"]) for r in rows) or 1
            n = len(rows) or 1
            tok = collections.Counter()
            for r in rows:
                for u in r.get("usage", []):
                    t = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
                    tok[f"tokens_per_answer:{u.get('role', 'unknown')}"] += t
                    tok[f"tokens_per_answer:step:{u.get('step', 'unknown')}"] += t
                    tok["tokens_per_answer"] += t
                    tok["llm_calls_per_answer"] += 1
            d = {k: v / n for k, v in tok.items()}
            d["tokens_per_atom"] = tok["tokens_per_answer"] / n_atoms
            d["wall_seconds_per_answer"] = statistics.fmean(r["wall_seconds"] for r in rows) if rows else float("nan")
            step_s = collections.Counter()
            for r in rows:
                for t in r.get("timings", []):
                    step_s[t["name"]] += t["seconds"]
            # Atoms run in parallel, so step timings overlap: these are summed thread-seconds,
            # not wall-clock. wall_seconds_per_answer is the elapsed time.
            d.update({f"summed_step_seconds_per_answer:{k}": v / n for k, v in step_s.items()})
            per_run.append(d)
        mean, sd = _mean_sd(per_run, missing_is_zero=True)
        out[system] = {"runs": per_run, "mean": mean, "sd": sd}
    return out


# --------------------------------------------------------------------------- render

def _fmt(m, s):
    if isinstance(m, float) and math.isnan(m):
        return "—"
    big = abs(m) >= 100
    txt = f"{m:,.0f}" if big else f"{m:.3f}"
    if isinstance(s, float) and not math.isnan(s):
        txt += f" ± {s:,.0f}" if big else f" ± {s:.3f}"
    return txt


def _table(block: dict, keys: list[str]) -> str:
    systems = sorted(block)
    lines = ["| system | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for s in systems:
        lines.append(f"| {s} | " + " | ".join(_fmt(block[s]["mean"].get(k, float("nan")), block[s]["sd"].get(k, float("nan"))) for k in keys) + " |")
    return "\n".join(lines)


QUALITY_KEYS = ["atoms", "accuracy", "macro_F1", "NS_F1", "S_F1", "AUROC", "balanced_acc"]


def render(runs: Runs) -> str:
    ids = common_valid_ids(runs)
    reps = {s: sorted(r for (s2, r) in runs if s2 == s) for s in {s for s, _ in runs}}
    q, qx, b, c = quality(runs, ids), quality(runs, ids, exclude_fallback_atoms=True), behaviour(runs, ids), cost(runs, ids)
    out = [f"# Pipeline (P) vs agent (A)\n",
           f"Answers valid in every run: {len(ids)}. Repeats: " + ", ".join(f"{s}: {len(r)}" for s, r in sorted(reps.items())) + ". Mean ± sd over repeats.\n",
           "## Quality (per gold atom, NS = positive class)\n", _table(q, QUALITY_KEYS), "",
           "A excluding fallback atoms (still scored against the pooled evidence):\n",
           _table({k: v for k, v in qx.items() if k != "P"}, QUALITY_KEYS), ""]
    for side in ("original", "corrupted"):
        blk = {s: v["by_side"][side] for s, v in q.items() if side in v["by_side"]}
        if blk:
            out += [f"### {side} answers\n", _table(blk, QUALITY_KEYS), ""]
    out += ["### By corruption type (macro F1)\n"]
    types = sorted({t for v in q.values() for t in v["by_corruption_type"]})
    out += [_table({s: {"mean": {t: v["by_corruption_type"][t]["mean"]["macro_F1"] for t in types if t in v["by_corruption_type"]},
                        "sd": {t: v["by_corruption_type"][t]["sd"]["macro_F1"] for t in types if t in v["by_corruption_type"]}}
                    for s, v in q.items()}, types), ""]
    bkeys = sorted({k for v in b.values() for k in v["mean"]})
    out += ["## Behaviour\n", _table(b, bkeys), ""]
    ckeys = sorted({k for v in c.values() for k in v["mean"]})
    out += ["## Cost\n", _table(c, ckeys), ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    runs = load_runs(args.out_dir)
    ids = common_valid_ids(runs)
    md = render(runs)
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump({"valid_ids": sorted(ids), "quality": quality(runs, ids),
                   "quality_excluding_fallback_atoms": quality(runs, ids, exclude_fallback_atoms=True),
                   "behaviour": behaviour(runs, ids), "cost": cost(runs, ids)}, f, indent=1, default=str)
    print(md)


if __name__ == "__main__":
    main()
