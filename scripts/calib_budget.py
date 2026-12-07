from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import experiment_config, run_dir          # noqa: E402
from fedllf.runner import build_stages_cached as build_stages, calibrate_stage      # noqa: E402

FIELDS = ["dataset", "scale", "seed", "granularity", "max_steps", "steps_used",
          "best_step", "val_metric"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["california_housing", "communities_crime", "adult"])
    parser.add_argument("--scale", default="100k")
    parser.add_argument("--allocation", default="equal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 0, 0])
    parser.add_argument("--budgets", nargs="+", type=int, default=[100, 250, 500])
    parser.add_argument("--objective", default="task", choices=["task", "psc"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg = experiment_config()
    rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            stages = build_stages(dataset, args.scale, args.allocation, seed, cfg, device)
            init = stages["initial"]
            for budget in args.budgets:
                res = calibrate_stage(init, args.objective, device,
                                      max_steps_override=budget)
                rows.append({"dataset": dataset, "scale": args.scale, "seed": seed,
                             "granularity": "coordinate", "max_steps": budget,
                             "steps_used": res.steps_run, "best_step": res.best_step,
                             "val_metric": round(res.validation["metric"], 6)})
                print(f"[calib] {dataset} seed={seed} budget={budget} "
                      f"steps_used={res.steps_run} best={res.best_step} "
                      f"val={res.validation['metric']:.4f}", flush=True)
    path = run_dir("calibration") / f"calib_budget_{args.scale}_{args.objective}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()