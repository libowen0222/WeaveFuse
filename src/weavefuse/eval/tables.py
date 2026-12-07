from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import (CLIENTS, experiment_config, run_dir, security_config,  # noqa: E402
                           stable_seed, train_settings)
from fedllf.data import load_dataset, stage_slice                                # noqa: E402
from fedllf.engine import evaluate                                              # noqa: E402
from fedllf.fusion import merge                                                 # noqa: E402
from fedllf.methods import proportional                                          # noqa: E402
from fedllf.model import build_model, rebuild                                    # noqa: E402
from fedllf.run_byzantine import Cusum, rel_l2, _Fused                           # noqa: E402
from fedllf.runner import build_stages_cached as build_stages, calibrate_stage                          # noqa: E402


def matrix_cost(device, cfg, args, rows):
    """Bytes needed to store / transfer the fusion matrix once per round."""
    for dataset in args.datasets:
        for seed in args.seeds:
            for scale in args.scales:
                stages = build_stages(dataset, scale, "equal", seed, cfg, device)
                spec = stages["initial"].spec
                d = spec["parameter_count"]
                for method in ("coordinate", "neuronwise", "layerwise", "scalar"):
                    from fedllf.fusion import FusionMatrix
                    fm = FusionMatrix(stages["initial"].states[0], CLIENTS, method, True)
                    free = fm.free_parameters()
                    rows.append({
                        "dataset": dataset, "seed": seed, "scale": scale,
                        "granularity": method, "model_parameters": d,
                        "matrix_parameters": free,
                        "matrix_bytes": free * 4,
                        "matrix_mb": round(free * 4 / 1e6, 3),
                        "ratio_to_model_mb": round(free * 4 / (d * 4), 4),
                    })
                print(f"[D1] {dataset} {scale} seed={seed} done", flush=True)


def calibration_time(device, cfg, args, rows):
    for dataset in args.datasets:
        for seed in args.seeds:
            for scale in args.scales:
                stages = build_stages(dataset, scale, "equal", seed, cfg, device)
                for objective in ("task", "psc"):
                    t0 = time.perf_counter()
                    res = calibrate_stage(stages["initial"], objective, device)
                    elapsed = time.perf_counter() - t0
                    rows.append({
                        "dataset": dataset, "seed": seed, "scale": scale,
                        "objective": objective, "steps_run": res.steps_run,
                        "best_step": res.best_step,
                        "calibration_seconds": round(elapsed, 3),
                        "ms_per_step": round(elapsed / max(res.steps_run, 1) * 1000, 2),
                    })
                    print(f"[D2] {dataset} {scale} {objective} {elapsed:.2f}s", flush=True)


def tau_values(device, cfg, args, rows):
    """Reproduce the threshold rule the gate actually uses and report tau_k."""
    sec = security_config()
    multiplier = float(sec["gate"]["multiplier"])
    minimum = float(sec["gate"]["minimum_threshold"])
    for dataset in args.datasets:
        for seed in args.seeds:
            stages = build_stages(dataset, args.scale, "equal", seed, cfg, device)
            anchor = stages["update_1"].states
            for client in range(CLIENTS):
                d2 = rel_l2(stages["update_2"].states[client], anchor[client])
                tau = max(multiplier * d2, minimum)
                rows.append({
                    "dataset": dataset, "seed": seed, "client": client,
                    "delta_update2_vs_anchor": round(d2, 6),
                    "tau_k": round(tau, 6),
                    "tau_from_floor": int(multiplier * d2 < minimum),
                })
            print(f"[D3] {dataset} seed={seed} done", flush=True)


TOLERANCES = (0.02, 0.05, 0.10, 0.20, 0.50)


def clean_gate_activity(device, cfg, args, rows):
    """Run the gate over twelve clean rounds and record every trigger."""
    sec = security_config()
    multiplier = float(sec["gate"]["multiplier"])
    minimum = float(sec["gate"]["minimum_threshold"])
    tol = float(sec.get("watchdog_tolerance", 0.02))
    arrays, meta = load_dataset(args.datasets[0])
    task, tf = meta["task_type"], meta.get("target_transform")
    for dataset in args.datasets:
        arrays, meta = load_dataset(dataset)
        task, tf = meta["task_type"], meta.get("target_transform")
        batch = train_settings(cfg)["batch_size"]
        for seed in args.seeds:
            stages = build_stages(dataset, args.scale, "equal", seed, cfg, device)
            weights = {k: v.to(device) for k, v in
                       calibrate_stage(stages["initial"], "task", device).weights.items()}
            template, spec = build_model(meta, cfg, args.scale)
            template = template.to(device)
            anchor = [{k: v.to(device) for k, v in s.items()}
                      for s in stages["update_1"].states]
            ref_val = float(evaluate(_Fused(template, merge(anchor, weights)),
                                     arrays["x_validation"], arrays["y_validation"],
                                     batch, device, task, tf)["loss"])
            natural = float(np.mean([rel_l2(stages["update_2"].states[c], anchor[c])
                                     for c in range(CLIENTS)]))
            for policy in ("rolling", "anchored", "anchored+cusum",
                           "anchored+cusum+watchdog"):
                safe = [copy.deepcopy(s) for s in anchor]
                history = {c: [rel_l2(stages["update_2"].states[c], anchor[c])]
                           for c in range(CLIENTS)}
                cusum = {c: Cusum(natural, natural) for c in range(CLIENTS)}
                for stage_name in ("update_2", "update_3"):
                    submitted = [{k: v.to(device) for k, v in s.items()}
                                 for s in stages[stage_name].states]
                    flags, accepted = [], []
                    for c in range(CLIENTS):
                        base = anchor[c] if policy != "rolling" else safe[c]
                        distance = rel_l2(submitted[c], base)
                        tau = max(multiplier * max(history[c]), minimum)
                        if distance <= tau:
                            accepted.append(submitted[c])
                            history[c].append(distance)
                            if policy == "rolling":
                                safe[c] = submitted[c]
                        else:
                            accepted.append(anchor[c] if policy != "rolling" else safe[c])
                            flags.append(c)
                    fused = merge(accepted, weights)
                    vl_clean = float(evaluate(_Fused(template, fused),
                                              arrays["x_validation"], arrays["y_validation"],
                                              batch, device, task, tf)["loss"])
                    for tol_i in TOLERANCES:
                        watchdog = 0
                        out_fused = fused
                        if "watchdog" in policy and vl_clean > ref_val * (1 + tol_i):
                            watchdog = 1
                            out_fused = merge(anchor, weights)
                        rows.append({"dataset": dataset, "seed": seed, "policy": policy,
                                     "stage": stage_name, "tolerance": tol_i,
                                     "val_loss_ratio": round(vl_clean / ref_val, 6),
                                     "clients_flagged": len(flags),
                                     "watchdog_fired": watchdog,
                                     "false_alarm": int(len(flags) > 0 or watchdog),
                                     "test_metric": round(float(evaluate(
                                         _Fused(template, out_fused), arrays["x_test"],
                                         arrays["y_test"], batch, device, task, tf)["metric"]), 6)})
                print(f"[D4] {dataset} seed={seed} {policy} done", flush=True)


def partial_participation(device, cfg, args, rows):
    """One client is absent each round; its weight column is renormalised away."""
    for dataset in args.datasets:
        for seed in args.seeds:
            stages = build_stages(dataset, args.scale, "equal", seed, cfg, device)
            weights = {k: v.cpu() for k, v in
                       calibrate_stage(stages["initial"], "task", device).weights.items()}
            for stage_name in ("update_1", "update_2", "update_3"):
                st = stages[stage_name]
                full = merge([{k: v.to(device) for k, v in s.items()} for s in st.states],
                             {k: v.to(device) for k, v in weights.items()})
                sc_full = _score(st, full, device)
                for absent in range(CLIENTS):
                    present = [c for c in range(CLIENTS) if c != absent]
                    renorm = {}
                    for k, v in weights.items():
                        w = v.clone().float()
                        w[absent] = 0.0
                        denom = w.sum(dim=0, keepdim=True).clamp_min(1e-12)
                        renorm[k] = w / denom
                    fused = merge([{k: st.states[c][k].to(device) for k in st.states[c]}
                                   for c in present],
                                  {k: v[present].to(device) for k, v in renorm.items()})
                    rows.append({"dataset": dataset, "seed": seed, "stage": stage_name,
                                 "absent_client": absent,
                                 "test_full": round(sc_full, 6),
                                 "test_partial": round(_score(st, fused, device), 6)})
                print(f"[D5] {dataset} seed={seed} {stage_name} done", flush=True)


def _score(stage, state, device):
    from fedllf.runner import score_state
    return float(score_state(stage, state, device)["test"]["metric"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["california_housing", "communities_crime", "adult"])
    parser.add_argument("--scales", nargs="+", default=["20k", "100k", "300k"])
    parser.add_argument("--scale", default="100k")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 0, 0])
    parser.add_argument("--what", nargs="+",
                        default=["D1", "D2", "D3", "D4", "D5"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    cfg = experiment_config()
    out = run_dir("diagnostics")
    jobs = {
        "D1": ("matrix_cost.csv", ["dataset", "seed", "scale", "granularity",
                                   "model_parameters", "matrix_parameters", "matrix_bytes",
                                   "matrix_mb", "ratio_to_model_mb"], matrix_cost),
        "D2": ("calibration_time.csv", ["dataset", "seed", "scale", "objective", "steps_run",
                                        "best_step", "calibration_seconds", "ms_per_step"],
               calibration_time),
        "D3": ("tau_values.csv", ["dataset", "seed", "client", "delta_update2_vs_anchor",
                                  "tau_k", "tau_from_floor"], tau_values),
        "D4": ("clean_gate.csv", ["dataset", "seed", "policy", "stage", "tolerance",
                                  "val_loss_ratio", "clients_flagged", "watchdog_fired",
                                  "false_alarm", "test_metric"], clean_gate_activity),
        "D5": ("partial_participation.csv", ["dataset", "seed", "stage", "absent_client",
                                             "test_full", "test_partial"],
               partial_participation),
    }
    for key in args.what:
        name, fields, fn = jobs[key]
        rows: list[dict] = []
        fn(device, cfg, args, rows)
        path = out / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()