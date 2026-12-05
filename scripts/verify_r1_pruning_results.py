"""Verify the archived PR #57 pruning benchmark without GPU or datasets.

Run: python scripts/verify_r1_pruning_results.py
"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "results" / "r1-pruning-4dir"


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected, label, tolerance=0):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: calculated {actual}, archived {expected}")


def key(row):
    return (row["set"], row["traj"], row["k"])


def main():
    comparison = {r["variant"]: r for r in read_csv("comparison.csv")}
    baseline_keys = None
    base_time = float(comparison["r1"]["wall_seconds"])
    for variant in ("r1", "prune25", "prune50"):
        summary = comparison[variant]
        steps = read_csv(f"{variant}_steps.csv")
        segments = read_csv(f"{variant}_segments.csv")
        architecture = json.loads((ROOT / f"{variant}_architecture.json").read_text(encoding="utf-8"))
        keys = {key(r) for r in steps}
        check(len(keys), len(steps), f"{variant} unique frame keys")
        if baseline_keys is None:
            baseline_keys = keys
        elif keys != baseline_keys:
            raise ValueError(f"{variant}: frame identities differ from baseline")
        evaluated = [r for r in steps if int(r["k"]) > 0]
        errors = [float(r["err_m"]) for r in evaluated]
        final = [float(r["final_err_m"]) for r in segments]
        check(len(segments), summary["segments"], f"{variant} segments")
        check(len(evaluated), summary["steps"], f"{variant} evaluated steps")
        check(len(steps), len(evaluated) + len(segments), f"{variant} initial frames")
        check(sum(int(r["n_steps"]) for r in segments), len(steps), f"{variant} segment frame counts")
        check(architecture["parameters"], summary["parameters"], f"{variant} parameters")
        for threshold in (10, 20, 32):
            check(100 * mean(x < threshold for x in errors), summary[f"w{threshold}"],
                  f"{variant} within {threshold}m", 0.051)
        check(median(errors), summary["med_err_m"], f"{variant} median error", 0.051)
        check(median(final), summary["final_med_m"], f"{variant} final median", 0.051)
        check(100 * mean(x <= 40 for x in final), summary["final_le40"],
              f"{variant} final <=40m", 0.051)
        for field in ("unknown", "outside_block"):
            check(100 * mean(int(r[field]) for r in evaluated), summary[field],
                  f"{variant} {field}", 0.051)
        check(mean(int(r["n_ang"]) for r in evaluated), summary["mean_angles"],
              f"{variant} mean angles", 1e-8)
        wall = float(summary["wall_seconds"])
        if not math.isfinite(wall) or wall <= 0:
            raise ValueError(f"{variant}: invalid wall time")
        check(base_time / wall, summary["speedup_vs_r1"], f"{variant} speedup", 1e-8)
        check(wall / len(steps), summary["seconds_per_frame"], f"{variant} seconds/frame", 1e-8)
        print(f"{variant}: {len(evaluated)} evaluated steps, {len(segments)} segments; PASS")
    print("Archived metric consistency checks passed. No inference or timing rerun.")


if __name__ == "__main__":
    main()
