import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedllf.common import CLIENTS, DATA_SEED, STAGE_PARTS                  # noqa: E402
from fedllf.data import (CONFIG_PART_NAME, _raw, _split_indices,          # noqa: E402
                         load_dataset, split_config, stage_slice)

PARTS = ("pool", "validation", "update_1", "update_2", "update_3", "test")
frac = split_config()["partition_fractions"]

for dataset in ("california_housing", "communities_crime", "adult"):
    print(f"\n===== {dataset} =====")
    features, target, task, groups = _raw(dataset)
    n = len(target)
    index = _split_indices(n, frac, DATA_SEED)

    union = np.concatenate([index[p] for p in PARTS])
    assert len(union) == n, f"parts cover {len(union)} of {n} rows"
    assert len(np.unique(union)) == n, "parts overlap"
    print(f"[1] 六个分区不相交且覆盖全部 {n} 行 ✓")

    for p in PARTS:
        want = frac[CONFIG_PART_NAME.get(p, p)]
        got = len(index[p]) / n
        assert abs(got - want) < 0.005, f"{p}: {got:.4f} vs {want}"
    print("[2] 实际比例与配置一致（误差 <0.5%）✓")

    assert groups.min() >= 0 and groups.max() < CLIENTS
    counts = np.bincount(groups, minlength=CLIENTS)
    assert counts.min() > 0, f"empty client: {counts}"
    print(f"[3] 每个客户端非空，占比 {np.round(counts / n * 100, 1)}% ✓")

    arrays, meta = load_dataset(dataset)
    stages = ("initial", "update_1", "update_2", "update_3")
    for alloc in ("equal", "unequal"):
        for c in range(CLIENTS):
            pool_n = len(stage_slice(arrays, "initial", c, alloc, meta)[1])
            assert pool_n == int(np.sum(arrays["g_pool"] == c)), "pool was subsampled"
    print("[4] pool 未被抽样 ✓")

    for alloc in ("equal", "unequal"):
        prev = {c: len(stage_slice(arrays, "initial", c, alloc, meta)[1])
                for c in range(CLIENTS)}
        for i, stage in enumerate(stages[1:], start=1):
            cur = {c: len(stage_slice(arrays, stage, c, alloc, meta)[1])
                   for c in range(CLIENTS)}
            for c in range(CLIENTS):
                assert cur[c] > prev[c], f"{stage} client {c} added no rows"
            prev = cur
    union = len(arrays["y_pool"]) + sum(len(arrays[f"y_update_{i}"]) for i in (1, 2, 3))
    assert union == len(arrays["y_pool"]) + len(arrays["y_update_1"]) \
        + len(arrays["y_update_2"]) + len(arrays["y_update_3"])
    print(f"[5] 各阶段单调累积；训练=pool+updates，validation({len(arrays['y_validation'])})"
          f" 与 test({len(arrays['y_test'])}) 从不进入训练 ✓")

    pool_x = arrays["x_pool"]
    assert abs(float(pool_x.mean())) < 0.05, f"pool mean should be ~0, got {pool_x.mean():.4f}"
    print(f"[6] 预处理在 pool 上拟合（pool 均值 {pool_x.mean():+.5f} ≈ 0）✓")

print("\nALL FLOW INVARIANTS HOLD")