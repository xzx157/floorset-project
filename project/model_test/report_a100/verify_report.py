"""Read-only audit of the course report. Run with Python 3.10+ from any directory."""
import csv
import hashlib
import json
import math
from statistics import mean

from summarize import ROOT, WEIGHTS, analyze, read, weighted
from module_scores import scores

DATA = ROOT / "evidence"
PROJECT = ROOT.parents[1]
SCALE = 25.17 / 96.4282608


def medians(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected reference file: {path}")
    rows = list(csv.DictReader(raw.decode().splitlines()))
    m = {int(x["test_id"]): float(x["median_runtime_s"]) for x in rows}
    assert len(rows) == 100 and set(m) == set(range(100)) and min(m.values()) > 0
    return m


def scenarios(rows):
    alpha = medians(PROJECT / "docs/official/alpha_median_runtimes.csv",
                    "aef528e9df4cf2e405bd56ca64974abe799ca97d9e8da6638dd0359f2e6a7056")
    # Beta is hidden. Reuse times by index for sensitivity only, never as matched designs.
    beta = medians(DATA / "beta_medians.csv",
                   "3769dc842971f5af24f74fa089001a11e429e963a2906448a5643af16faa54a1")
    for label, med, scale in [("Alpha", alpha, 1), ("Beta-ID", beta, 1),
                              ("Scaled", alpha, SCALE)]:
        cases = []
        for r in rows:
            i = int(r["test_id"])
            ratio = r["solve_seconds"] / max(.01, med[i] * scale)
            t = max(.7, max(.01, ratio)**.3)
            p = r["violation_factor"]
            q = 1 + .5 * (max(0., r["hpwl_gap"]) + max(0., r["area_gap"]))
            assert math.isclose(q, r["quality_factor"])
            cost = min(9.999999, p*q*t)  # All formal layouts passed feasibility checks.
            if label == "Scaled":
                assert math.isclose(cost, r["estimate"]) and math.isclose(t, r["time_factor"])
            if label == "Alpha":
                assert math.isclose(cost, r["alpha_reference_cost"])
            cases.append(dict(test_id=i, repeat=r["repeat"], P=p, Q_geo=q, T=t, cost=cost))
        rounds = [[x for x in cases if x["repeat"] == k] for k in (1, 2, 3)]
        terms = [mean(weighted(sub, key) for sub in rounds) for key in ("P", "Q_geo", "T", "cost")]
        print(f"{label:9}", *(f"{x:.6f}" for x in terms), "floor", sum(x["T"] == .7 for x in cases))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that evidence checks are enabled.")
    meta = json.loads((DATA / "audit.json").read_text())
    summary = json.loads(analyze(DATA))  # Validates hashes, sample ordering and score products.
    formal = summary["formal"]
    print("Table 1: local cost, zero soft violations, seconds (sample SD)")
    for name, v in formal.items():
        print(name, f"{v['local_cost']:.6f}", v["clean"], f"{v['seconds']:.3f} ({v['sd']:.3f})")
    q, rule = formal["v160"], formal["rule"]
    print("Q vs rule: local {:+.3%}, seconds {:+.2%}".format(
        q["local_cost"]/rule["local_cost"]-1, q["seconds"]/rule["seconds"]-1))
    print("Table 2: stage cost, cumulative wall/group/MIB violations")
    for name, v in summary["profiles"].items():
        print(name, f"{v['cost']:.6f}", v["soft"])
    paired = read(DATA / "paired.csv", meta)
    delta = [mean(x["ordered"] - x["final"] for x in paired if x["test_id"] == i)
             for i in range(100)]
    gain = sum(w*d for w, d in zip(WEIGHTS, delta))
    print("Q wins by mean cost per ID", [i for i,d in enumerate(delta) if d > 1e-6],
          "losses", [i for i,d in enumerate(delta) if d < -1e-6],
          "case 86 share", f"{WEIGHTS[86]*delta[86]/gain:.1%}")
    training = PROJECT / "ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json"
    v = json.loads(training.read_text(encoding="utf-8"))["validation"]
    print("Internal", v["cases"], "rule/Q", *(f"{v[k]['local']:.6f}" for k in ("rule", "policy")))
    print("Table 3 and room ablations: cost, worse, better, accepted")
    for name, row in scores().items():
        print(name, f"{row['cost']:.6f}", row["worse"], row["better"], row["accepted"])
    print("Table 4: P Q_geo T cost, times at floor / 300")
    public = read(DATA / "public.csv", meta)
    for variant in ("v160", "rule"):
        print(variant)
        scenarios([x for x in public if x["variant"] == variant])


if __name__ == "__main__":
    main()
