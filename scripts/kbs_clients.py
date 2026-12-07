from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import CLIENTS, experiment_config, run_dir
from fedllf.runner import build_stages_cached as build_stages, calibrate_stage, score_state
from fedllf.methods import proportional
from fedllf.fusion import merge

FIELDS = ["dataset", "seed", "clients", "stage", "method", "test_metric", "val_metric"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["california_housing", "communities_crime", "adult"])
    parser.add_argument("--scales", nargs="+", default=["100k"])
    parser.add_argument("--allocations", nargs="+", default=["equal"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 0, 0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    device = torch.device(args.device)
    cfg = experiment_config()
    rows = []
    for dataset in args.datasets:
        for scale in args.scales:
            for allocation in args.allocations:
                for seed in args.seeds:
                    print(f"[kclients] {dataset} {scale} {allocation} seed={seed} K={CLIENTS}",
                          flush=True)
                    stages = build_stages(dataset, scale, allocation, seed, cfg, device)
                    weights = calibrate_stage(stages["initial"], "task", device).weights
                    for stage_name in ("initial", "update_3"):
                        st = stages[stage_name]
                        fused = merge([{k: v.to(device) for k, v in s.items()} for s in st.states],
                                      {k: v.to(device) for k, v in weights.items()})
                        sc = score_state(st, fused, device)
                        rows.append({"dataset": dataset, "seed": seed, "clients": CLIENTS,
                                     "stage": stage_name, "method": "weavefuse",
                                     "test_metric": round(sc["test"]["metric"], 6),
                                     "val_metric": round(sc["validation"]["metric"], 6)})
                        prop = proportional(st.states, st.sample_sizes)
                        pc = score_state(st, prop, device)
                        rows.append({"dataset": dataset, "seed": seed, "clients": CLIENTS,
                                     "stage": stage_name, "method": "proportional",
                                     "test_metric": round(pc["test"]["metric"], 6),
                                     "val_metric": round(pc["validation"]["metric"], 6)})
                        best = max(st.states,
                                   key=lambda s: float(torch.tensor(0)))  # placeholder
                        scored = [score_state(st, s, device) for s in st.states]
                        bi = max(range(CLIENTS),
                                 key=lambda i: -scored[i]["validation"]["metric"])
                        rows.append({"dataset": dataset, "seed": seed, "clients": CLIENTS,
                                     "stage": stage_name, "method": "best_local",
                                     "test_metric": round(scored[bi]["test"]["metric"], 6),
                                     "val_metric": round(scored[bi]["validation"]["metric"], 6)})
    path = run_dir("kbs") / f"kclients_{CLIENTS}{args.tag}.csv"
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()