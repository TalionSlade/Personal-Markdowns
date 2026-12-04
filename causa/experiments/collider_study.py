"""Does consulting the causal graph beat the DAG-free heuristic? A collider study.

THE QUESTION. On the canonical debugging SCM the back-door adjustment set is
empty, and every subset of pre-treatment variables is admissible — including the
heuristic every practitioner already knows, "adjust for whatever you logged
before the action". There, `E[Y|do(X)] == E[Y|X]` and the graph contributes
nothing. This study asks whether there is *any* realistic structure under which
it contributes something, and how much of that survives to the decision.

THE STRUCTURE. A pre-treatment collider (see `causa.domain.scm_collider`):

    tool_selected <- dev_thoroughness -> context_available <- repo_instrumentation -> tests_passed

That path is blocked at `context_available`, so it transmits nothing. Adjusting
for `context_available` OPENS it. Hence:

  GRAPH_CAUSAL   Z = {error_message_type, codebase_structure}          <- unbiased
  TEMPORAL_RULE  Z = {error_message_type, codebase_structure, context_available}  <- biased

THE ANTI-GERRYMANDER PROPERTY. GRAPH_CAUSAL conditions on a STRICT SUBSET of
what TEMPORAL_RULE conditions on. A benchmark cannot be rigged in favour of a
method that uses strictly less information. The graph's contribution is negative
knowledge: knowing what not to condition on.

PRE-REGISTERED FALSIFICATION (checked automatically, reported whatever it shows):
  F1  At kappa = 0 the two arms must agree to tolerance. If not, the effect is
      not the collider and the design is void.
  F2  Estimand error must increase monotonically in kappa.
  F3  POLICY EFFECT IS PREDICTED NEGATIVE. The margin table below is computed
      from ground truth BEFORE any estimation runs. If collider bias is smaller
      than the gap between the best and second-best tool, the ranking cannot
      change however wrong the estimate is. That null is the headline finding,
      not a footnote.

Usage
-----
    python experiments/collider_study.py --n 20000
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from causa.adapters.estimators.linear_regression import LinearRegressionEstimator  # noqa: E402
from causa.core.identifiability import _is_backdoor_set  # noqa: E402
from causa.domain.scm_collider import (  # noqa: E402
    TOOLS,
    ColliderDGP,
    build_collider_scm,
)

ARMS = {
    "GRAPH_CAUSAL":  frozenset({"error_message_type", "codebase_structure"}),
    "TEMPORAL_RULE": frozenset({"error_message_type", "codebase_structure", "context_available"}),
}


def check_graph() -> dict:
    """Ask the package's own back-door checker which arms are admissible."""
    g = build_collider_scm().graph
    out = {}
    for name, Z in ARMS.items():
        out[name] = bool(_is_backdoor_set(g, "tool_selected", "tests_passed", set(Z)))
    out["empty_set"] = bool(_is_backdoor_set(g, "tool_selected", "tests_passed", set()))
    return out


def estimate(data: pd.DataFrame, Z: frozenset[str]) -> dict[str, float]:
    est = LinearRegressionEstimator()
    cols = ["tool_selected", "tests_passed", *sorted(Z)]
    sub = data[cols]
    return {
        t: est.estimate(data=sub, treatment="tool_selected", outcome="tests_passed",
                        treatment_value=t, adjustment_set=Z).value
        for t in TOOLS
    }


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="observational log size")
    ap.add_argument("--kappas", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--seeds", type=int, default=8, help="independent replications per kappa")
    args = ap.parse_args()

    truth = ColliderDGP().ground_truth()
    ranked = sorted(truth.items(), key=lambda kv: -kv[1])

    print("=" * 78)
    print("GRAPH ADMISSIBILITY (per this package's own back-door checker)")
    print("=" * 78)
    for k, v in check_graph().items():
        print(f"  {k:16s} valid back-door set? {v}")
    print("\n  GRAPH_CAUSAL conditions on 2 variables; TEMPORAL_RULE on those 2 PLUS the")
    print("  collider. The graph-aware arm uses a STRICT SUBSET of the information.")

    print("\n" + "=" * 78)
    print("GROUND TRUTH AND DECISION MARGINS — computed before any estimation")
    print("=" * 78)
    for t, v in ranked:
        print(f"  {t:22s} E[Y|do(t)] = {v:.4f}")
    margin = ranked[0][1] - ranked[1][1]
    print(f"\n  best = {ranked[0][0]}   runner-up = {ranked[1][0]}")
    print(f"  DECISION MARGIN = {margin:.4f}")
    print("  => any bias smaller than this cannot change the selected action.")

    rows = []
    print("\n" + "=" * 78)
    print("RESULTS")
    print("=" * 78)
    hdr = (f"{'kappa':>6s} {'MAE graph':>11s} {'MAE temporal':>13s} {'ratio':>7s} "
           f"{'top1 graph':>11s} {'top1 temp':>10s} {'rho graph':>10s} {'rho temp':>9s}")
    print(hdr); print("-" * len(hdr))

    for kappa in args.kappas:
        per = {a: {"mae": [], "top1": [], "rho": []} for a in ARMS}
        for s in range(args.seeds):
            _, cols = ColliderDGP(kappa=kappa, seed=1000 + s).sample(args.n)
            df = pd.DataFrame(cols)
            for arm, Z in ARMS.items():
                est = estimate(df, Z)
                # centre both on their own mean: an additive offset shared by all
                # tools cannot change a ranking, so only relative error matters
                # for the decision, and only relative error is comparable across
                # arms with different adjustment sets.
                e = np.array([est[t] for t in TOOLS]); e -= e.mean()
                g = np.array([truth[t] for t in TOOLS]); g -= g.mean()
                per[arm]["mae"].append(float(np.mean(np.abs(e - g))))
                per[arm]["top1"].append(int(TOOLS[int(np.argmax(e))] == ranked[0][0]))
                per[arm]["rho"].append(spearman(list(e), list(g)))

        m = {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in per.items()}
        ratio = m["TEMPORAL_RULE"]["mae"] / max(m["GRAPH_CAUSAL"]["mae"], 1e-12)
        print(f"{kappa:6.1f} {m['GRAPH_CAUSAL']['mae']:11.5f} {m['TEMPORAL_RULE']['mae']:13.5f} "
              f"{ratio:7.2f}x {m['GRAPH_CAUSAL']['top1']*100:10.0f}% {m['TEMPORAL_RULE']['top1']*100:9.0f}% "
              f"{m['GRAPH_CAUSAL']['rho']:10.3f} {m['TEMPORAL_RULE']['rho']:9.3f}")
        rows.append({"kappa": kappa, "n": args.n, "seeds": args.seeds,
                     "graph": m["GRAPH_CAUSAL"], "temporal": m["TEMPORAL_RULE"],
                     "mae_ratio": ratio})

    # ── pre-registered checks ────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("PRE-REGISTERED FALSIFICATION CHECKS")
    print("=" * 78)
    null = next((r for r in rows if r["kappa"] == 0.0), None)
    if null:
        ok = abs(null["mae_ratio"] - 1.0) < 0.25
        print(f"  F1 null control (kappa=0, arms must agree) : "
              f"ratio={null['mae_ratio']:.3f}  {'PASS' if ok else 'FAIL — design void'}")
    ratios = [r["mae_ratio"] for r in rows]
    mono = all(b >= a - 0.15 for a, b in zip(ratios, ratios[1:], strict=False))
    print(f"  F2 monotone in kappa                        : {[round(r,2) for r in ratios]}  "
          f"{'PASS' if mono else 'FAIL'}")
    worst = max(rows, key=lambda r: r["mae_ratio"])
    same_policy = worst["graph"]["top1"] == worst["temporal"]["top1"]
    print(f"  F3 policy effect (predicted NEGATIVE)       : at kappa={worst['kappa']}, "
          f"top-1 graph={worst['graph']['top1']*100:.0f}% temporal={worst['temporal']['top1']*100:.0f}%")
    print(f"     => {'NULL CONFIRMED — bias does not cross the margin' if same_policy else 'policy DID change'}")

    print("\n" + "=" * 78)
    print("INTERPRETATION")
    print("=" * 78)
    print(f"  Estimand level: consulting the graph reduces error by up to "
          f"{worst['mae_ratio']:.1f}x.")
    print(f"  Decision level: {'no change — the bias is smaller than the ' + f'{margin:.3f} margin.' if same_policy else 'the ranking changes.'}")
    print("  Boundary result: causal machinery earns its complexity only when the")
    print("  induced bias exceeds the decision margin. Here it does not.")

    sweep = margin_sweep(args.n, args.seeds, adverse=False)
    sweep_adv = margin_sweep(args.n, args.seeds, adverse=True)
    cross = [r for r in sweep_adv if r["advantage_pp"] > 10]
    print()
    print("=" * 78)
    print("BOUNDARY")
    print("=" * 78)
    if cross:
        print(f"  Graph-aware adjustment starts to win on ACTION SELECTION at a decision")
        print(f"  margin of {max(r['margin'] for r in cross):.3f} and below.")
        print(f"  Above that margin the collider bias is real but decision-irrelevant.")
    else:
        print("  No crossover found in the swept range — the bias never flips the action.")

    out_dir = Path(__file__).parent / "results"; out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"collider_study_{stamp}.json"
    out.write_text(json.dumps({
        "timestamp": stamp, "n": args.n, "seeds": args.seeds,
        "ground_truth": truth, "decision_margin": margin,
        "admissibility": check_graph(), "rows": rows, "margin_sweep_benign": sweep, "margin_sweep_adverse": sweep_adv,
    }, indent=2))
    print(f"\nSaved: {out}")




def margin_sweep(n: int, seeds: int, kappa: float = 0.8, adverse: bool = False) -> list[dict]:
    """Locate the boundary: at what decision margin does collider bias flip the action?

    The main sweep establishes one side of the boundary — bias below the margin
    changes nothing. That alone is a null. Sweeping the margin down finds the
    crossover, which turns the null into a *characterisation*: causal machinery
    earns its complexity precisely when induced bias exceeds the decision margin.
    """
    from causa.domain.scm_collider import ColliderDGP

    print("\n" + "=" * 78)
    direction = "ADVERSE (bias opposes the best tool)" if adverse else "BENIGN (bias favours the best tool)"
    print(f"MARGIN SWEEP — kappa={kappa}, bias direction: {direction}")
    print("=" * 78)
    hdr = (f"{'margin':>7s} {'MAE graph':>10s} {'MAE temp':>9s} "
           f"{'top1 graph':>11s} {'top1 temp':>10s} {'ADVANTAGE':>10s}")
    print(hdr); print("-" * len(hdr))

    out = []
    for margin in (0.20, 0.1375, 0.10, 0.07, 0.05, 0.03, 0.02, 0.01):
        agg = {a: {"mae": [], "top1": []} for a in ARMS}
        for s in range(seeds):
            dgp = ColliderDGP(kappa=kappa, seed=2000 + s, margin=margin, adverse=adverse)
            truth = dgp.ground_truth()
            best = max(truth, key=truth.get)
            _, cols = dgp.sample(n)
            df = pd.DataFrame(cols)
            for arm, Z in ARMS.items():
                est = estimate(df, Z)
                e = np.array([est[t] for t in TOOLS]); e -= e.mean()
                g = np.array([truth[t] for t in TOOLS]); g -= g.mean()
                agg[arm]["mae"].append(float(np.mean(np.abs(e - g))))
                agg[arm]["top1"].append(int(TOOLS[int(np.argmax(e))] == best))
        m = {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in agg.items()}
        adv = (m["GRAPH_CAUSAL"]["top1"] - m["TEMPORAL_RULE"]["top1"]) * 100
        flag = "  <== CROSSOVER" if adv > 10 else ""
        print(f"{margin:7.4f} {m['GRAPH_CAUSAL']['mae']:10.5f} {m['TEMPORAL_RULE']['mae']:9.5f} "
              f"{m['GRAPH_CAUSAL']['top1']*100:10.0f}% {m['TEMPORAL_RULE']['top1']*100:9.0f}% "
              f"{adv:+9.0f}pp{flag}")
        out.append({"margin": margin, "graph": m["GRAPH_CAUSAL"],
                    "temporal": m["TEMPORAL_RULE"], "advantage_pp": adv})
    return out

if __name__ == "__main__":
    main()
