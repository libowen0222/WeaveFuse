from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import CLIENTS, experiment_config, run_dir, stable_seed, train_settings  # noqa: E402
from fedllf.data import load_dataset                                    # noqa: E402
from fedllf.engine import evaluate, train_local                          # noqa: E402
from fedllf.fusion import merge                                          # noqa: E402
from fedllf.methods import proportional                                  # noqa: E402
from fedllf.model import build_model, rebuild                            # noqa: E402
from fedllf.runner import build_stages_cached as build_stages, calibrate_stage                  # noqa: E402

FIELDS = ["dataset", "seed", "round", "task_type", "weavefuse_metric",
          "proportional_metric", "margin"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["california_housing", "communities_crime", "adult"])
    parser.add_argument("--scale", default="100k")
    parser.add_argument("--allocation", default="equal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 0, 0])
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg = experiment_config()
    rows = []
    for dataset in args.datasets:
        arrays, meta = load_dataset(dataset)
        task = meta["task_type"]
        tf = meta.get("target_transform")
        batch = train_settings(cfg)["batch_size"]
        for seed in args.seeds:
            stages = build_stages(dataset, args.scale, args.allocation, seed, cfg, device)
            init = stages["initial"]
            weights = calibrate_stage(init, "task", device).weights
            template, spec = build_model(meta, cfg, args.scale)
            torch.manual_seed(stable_seed(seed, dataset, args.scale, "shared_init"))
            init_model, _ = build_model(meta, cfg, args.scale)
            init_state = {k: v.detach().cpu().clone()
                          for k, v in init_model.state_dict().items()}
            chunks = _chunks(arrays, args.rounds)
            for r in range(1, args.rounds + 1):
                states = []
                for client in range(CLIENTS):
                    model, _ = build_model(meta, cfg, args.scale)
                    model.load_state_dict(init_state)
                    x, y = _cumulative(arrays, chunks, r, client, meta)
                    states.append(train_local(model, x, y, cfg, device, task,
                                              stable_seed(seed, dataset, args.scale,
                                                          "round", r, client), tf))
                fused = merge([{k: v.to(device) for k, v in s.items()} for s in states], weights)
                prop = proportional(states, [int((arrays["g_pool"] == c).sum())
                                             for c in range(CLIENTS)])
                wf = _score(fused, template, spec, cfg, arrays, batch, device, task, tf)
                pr = _score(prop, template, spec, cfg, arrays, batch, device, task, tf)
                rows.append({"dataset": dataset, "seed": seed, "round": r, "task_type": task,
                             "weavefuse_metric": round(wf, 6),
                             "proportional_metric": round(pr, 6),
                             "margin": round((pr - wf) / pr if task == "regression"
                                             else (wf - pr) / pr, 6)})
                print(f"[longevity] {dataset} seed={seed} r{r} wf={wf:.4f} prop={pr:.4f}",
                      flush=True)
    path = run_dir("longevity") / "longevity.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def _chunks(arrays, rounds):
    """Split the three update parts into ``rounds`` roughly equal chunks."""
    x = np.concatenate([arrays[f"x_update_{i}"] for i in (1, 2, 3)], axis=0)
    y = np.concatenate([arrays[f"y_update_{i}"] for i in (1, 2, 3)], axis=0)
    g = np.concatenate([arrays[f"g_update_{i}"] for i in (1, 2, 3)], axis=0)
    order = np.arange(len(y))
    return [(x[order[i::rounds]], y[order[i::rounds]], g[order[i::rounds]])
            for i in range(rounds)]


def _cumulative(arrays, chunks, r, client, meta):
    xs = [arrays["x_pool"][arrays["g_pool"] == client]]
    ys = [arrays["y_pool"][arrays["g_pool"] == client]]
    for i in range(r):
        xc, yc, gc = chunks[i]
        keep = gc == client
        xs.append(xc[keep]); ys.append(yc[keep])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _score(state, template, spec, cfg, arrays, batch, device, task, tf):
    model = rebuild({"input_dim": spec["input_dim"], "output_dim": spec["out_dim"]}, spec,
                    float(cfg["model"]["dropout"]))
    model.load_state_dict({k: v.cpu() for k, v in state.items()})
    out = evaluate(model.to(device), arrays["x_test"], arrays["y_test"], batch, device, task, tf)
    return float(out["metric"])


if __name__ == "__main__":
    main()