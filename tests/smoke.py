import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import CLIENTS, experiment_config, stable_seed   # noqa: E402
from fedllf.data import load_dataset, stage_slice                  # noqa: E402
from fedllf.fusion import FusionMatrix, merge, matrix_softmax      # noqa: E402
from fedllf.runner import build_stages, calibrate_stage, score_state  # noqa: E402

DATASET, SCALE, SEED = "california_housing", "20k", 0
DEVICE = torch.device("cpu")

cfg = experiment_config()
arrays, meta = load_dataset(DATASET)
print(f"[1] split sizes {meta['rows']}  clients {meta['client_pool_sizes']}")
assert meta["rows"]["test"] > 0, "test partition must not be empty"

st = build_stages(DATASET, SCALE, "equal", SEED, cfg, DEVICE)
init = st["initial"]
print(f"[2] clients at initial: {[len(s) for s in init.states]} tensors, "
      f"params={init.spec['parameter_count']}")
scores = [score_state(init, s, DEVICE) for s in init.states]
for i, s in enumerate(scores):
    assert np.isfinite(s["test"]["rmse"]), f"client {i} produced a non-finite RMSE"
print(f"    per-client test RMSE: {[round(s['test']['rmse'], 4) for s in scores]}")

fm = FusionMatrix(init.reference_state, CLIENTS)
w0 = fm.weights(init.sample_sizes)
merged0 = merge([{k: v.float() for k, v in s.items()} for s in init.states], w0)
sizes = np.array(init.sample_sizes, dtype=float)
ref = {}
for name in merged0:
    stacked = torch.stack([s[name].float() for s in init.states], dim=0)
    ref[name] = sum((sizes[k] / sizes.sum()) * stacked[k] for k in range(CLIENTS))
max_diff = max(float((merged0[k] - ref[k]).abs().max()) for k in merged0)
print(f"[3] zero-logit fusion vs proportional averaging: max |diff| = {max_diff:.2e}")
assert max_diff < 1e-6, "zero logits must reproduce proportional averaging"

res_psc = calibrate_stage(init, "psc", DEVICE, max_steps_override=60)
print(f"[4] PSC: best_step={res_psc.best_step} steps_run={res_psc.steps_run} "
      f"val_rmse={res_psc.validation['rmse']:.4f}")
assert res_psc.steps_run > 0

res_task = calibrate_stage(init, "task", DEVICE, max_steps_override=60)
print(f"[5] task: best_step={res_task.best_step} steps_run={res_task.steps_run} "
      f"val_rmse={res_task.validation['rmse']:.4f}")
assert np.isfinite(res_task.validation["rmse"])

a = merge([{k: v.float() for k, v in s.items()} for s in init.states], res_task.weights)
b = merge([{k: v.float() for k, v in s.items()} for s in init.states], res_task.weights)
assert all(torch.equal(a[k], b[k]) for k in a), "frozen reuse must be deterministic"
print("[6] frozen reuse reproducible bit-for-bit")
print("\nSMOKE TEST PASSED")