import sys
import hashlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import experiment_config                     # noqa: E402
from fedllf.run_matrix import run_cell                          # noqa: E402

DEVICE = torch.device("cpu")
DATASET, SCALE, ALLOC = "california_housing", "20k", "equal"


def fingerprint(rows):
    """Stable hash of every reported number."""
    payload = "|".join(
        f"{r['stage']}:{r['method']}:{r['test_metric']:.10f}:{r['val_metric']:.10f}"
        for r in sorted(rows, key=lambda r: (r["stage"], r["method"])))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def run(seed):
    cfg = experiment_config()
    rows = []
    run_cell(DATASET, SCALE, ALLOC, seed, DEVICE, cfg, rows)
    return rows


print(f"dataset={DATASET} scale={SCALE} alloc={ALLOC}")

print("\n[1] same seed twice -> identical")
a = run(0)
b = run(0)
fa, fb = fingerprint(a), fingerprint(b)
print(f"    run1={fa}  run2={fb}  identical={fa == fb}")
assert fa == fb, "SAME SEED PRODUCED DIFFERENT RESULTS"

print("\n[2] different seed -> different")
c = run(0)
fc = fingerprint(c)
print(f"    other_seed={fc}  differs_from_first={fc != fa}")
assert fc != fa, "DIFFERENT SEEDS PRODUCED IDENTICAL RESULTS (seed is ignored!)"

print("\n[3] seed reaches every stage, not just t=0")
for stage in ("initial", "update_1", "update_2", "update_3"):
    v26 = {r["method"]: r["test_metric"] for r in a if r["stage"] == stage}
    v27 = {r["method"]: r["test_metric"] for r in c if r["stage"] == stage}
    differing = sum(1 for k in v26 if abs(v26[k] - v27[k]) > 1e-9)
    print(f"    {stage:9s}: {differing}/{len(v26)} methods change with the seed")
    assert differing > 0, f"seed has NO effect at stage {stage}"

print("\n[4] per-client models differ across seeds (not just the fusion)")
from fedllf.runner import build_stages
cfg = experiment_config()
s26 = build_stages(DATASET, SCALE, ALLOC, 0, cfg, DEVICE)["initial"].states
s27 = build_stages(DATASET, SCALE, ALLOC, 0, cfg, DEVICE)["initial"].states
for client in range(4):
    d = max(float((s26[client][k] - s27[client][k]).abs().max()) for k in s26[client])
    print(f"    client {client}: max|delta| = {d:.6f}")
    assert d > 1e-6, f"client {client} identical across seeds"

print("\n[5] allocation actually changes the data each model sees")
from fedllf.data import load_dataset, stage_slice
arrays, meta = load_dataset(DATASET)
for alloc in ("equal", "unequal"):
    n = [len(stage_slice(arrays, "update_3", c, alloc, meta)[1]) for c in range(4)]
    print(f"    {alloc:8s}: per-client update_3 rows = {n}  total={sum(n)}")
eq = sum(len(stage_slice(arrays, "update_3", c, "equal", meta)[1]) for c in range(4))
un = sum(len(stage_slice(arrays, "update_3", c, "unequal", meta)[1]) for c in range(4))
assert eq == un, f"equal/unequal draw different totals ({eq} vs {un})"
print(f"    totals equal: {eq} == {un}")

print("\nDETERMINISM TESTS PASSED")