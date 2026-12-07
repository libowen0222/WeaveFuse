from __future__ import annotations

import json as _json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weavefuse.utils.seed import (CLIENTS, DATA_SEED, DATA_DIR, STAGE_PARTS, load_json,
                     split_config, stable_seed)

from weavefuse.utils.seed import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT.parents[1] / "data" / "raw"

CAL_TARGET = "medianHouseValue"
COM_TARGET = "ViolentCrimesPerPop"
COM_DROP = ("state", "county", "community", "communityname", "fold")
ADULT_TARGET = "income"
ADULT_NUMERIC = ("age", "education-num", "capital-gain", "capital-loss", "hours-per-week")
ADULT_CATEGORICAL = ("workclass", "education", "marital-status", "occupation",
                     "relationship", "race", "sex", "native-country")
ADULT_COLUMNS = ("age", "workclass", "fnlwgt", "education", "education-num",
                 "marital-status", "occupation", "relationship", "race", "sex",
                 "capital-gain", "capital-loss", "hours-per-week",
                 "native-country", "income")
REGION_FIPS = {
    "northeast": {9, 23, 25, 33, 44, 50, 34, 36, 42},
    "midwest": {18, 17, 26, 39, 55, 19, 20, 27, 29, 31, 38, 46},
    "south": {10, 11, 12, 13, 24, 37, 45, 51, 54, 1, 21, 28, 47, 5, 22, 40, 48},
    "west": {4, 8, 16, 30, 32, 35, 49, 56, 2, 6, 15, 41, 53},
}


def _load_california() -> tuple[pd.DataFrame, np.ndarray, str, str]:
    frame = pd.read_csv(RAW_DIR / "california_housing" / "CaliforniaHousing" / "cal_housing.data",
                        header=None)
    frame.columns = ["longitude", "latitude", "housingMedianAge", "totalRooms",
                     "totalBedrooms", "population", "households", "medianIncome", CAL_TARGET]
    features = [c for c in frame.columns if c != CAL_TARGET]
    lon_mid = float(frame["longitude"].median())
    west = frame["longitude"].to_numpy() < lon_mid
    lat = frame["latitude"].to_numpy()
    lat_mid_west = float(np.median(lat[west]))
    lat_mid_east = float(np.median(lat[~west]))
    groups = np.empty(len(frame), dtype=int)
    groups[west & (lat < lat_mid_west)] = 0   # west-south
    groups[west & (lat >= lat_mid_west)] = 1  # west-north
    groups[~west & (lat < lat_mid_east)] = 2  # east-south
    groups[~west & (lat >= lat_mid_east)] = 3 # east-north
    target = frame[CAL_TARGET].to_numpy(dtype=float) / 1.0e5
    return frame[features], target, "regression", groups


def _load_communities() -> tuple[pd.DataFrame, np.ndarray, str, np.ndarray]:
    frame = pd.read_csv(RAW_DIR / "communities_crime" / "communities.data", header=None, na_values="?")
    frame.columns = [f"c{i}" for i in range(frame.shape[1])]
    target = frame["c127"].to_numpy(dtype=float)
    state = frame["c0"].to_numpy()
    frame = frame.drop(columns=["c0", *[c for c in frame.columns if c in
                                        ("c1", "c2", "c3", "c4", "c127")]])
    frame = frame.apply(pd.to_numeric, errors="coerce")
    region_of = {}
    for name, fips in REGION_FIPS.items():
        for value in fips:
            region_of[value] = name
    regions = np.array([region_of.get(int(s), "south") for s in state])
    groups = np.searchsorted(["midwest", "northeast", "south", "west"], regions)
    return frame, target, "regression", groups.astype(int)


def _load_adult() -> tuple[pd.DataFrame, np.ndarray, str, np.ndarray]:
    rows = []
    for name, skip in (("adult.data", 0), ("adult.test", 1)):
        part = pd.read_csv(RAW_DIR / "adult" / name, header=None, names=ADULT_COLUMNS,
                           skipinitialspace=True, skiprows=skip, na_values="?")
        rows.append(part)
    frame = pd.concat(rows, ignore_index=True)
    frame = frame[frame["income"].notna()].copy()
    label = frame["income"].astype(str).str.strip().str.rstrip(".").str.replace(" ", "")
    target = (label == ">50K").to_numpy(dtype=np.int64)
    age = pd.to_numeric(frame["age"], errors="coerce").to_numpy(dtype=float)
    groups = np.digitize(age, [30.0, 45.0, 60.0])  # <30, 30-44, 45-59, 60+
    numeric = frame[list(ADULT_NUMERIC)].apply(pd.to_numeric, errors="coerce")
    categorical = frame[list(ADULT_CATEGORICAL)].fillna("MISSING").astype(str)
    features = pd.concat([numeric, pd.get_dummies(categorical, dtype=float)], axis=1)
    return features, target, "classification", groups.astype(int)


BIKE_DROP = ("instant", "dteday", "casual", "registered")
BIKE_CATEGORICAL = ("season", "mnth", "hr", "weekday", "weathersit")


def _load_bike_sharing() -> tuple[pd.DataFrame, np.ndarray, str, np.ndarray]:
    """Hourly bike rentals; the season attribute defines four clients.

    ``cnt`` is the target (regression). ``casual``/``registered`` leak the
    target by construction and are dropped alongside identifiers. The season
    column is a latent client attribute and is excluded from model inputs.
    """
    frame = pd.read_csv(RAW_DIR / "bike_sharing" / "hour.csv")
    target = frame["cnt"].to_numpy(dtype=np.float32)
    groups = frame["season"].to_numpy(dtype=np.int64) - 1  # 0..3
    features = frame.drop(columns=["cnt", "season", *BIKE_DROP])
    numeric = features.drop(columns=[c for c in BIKE_CATEGORICAL
                                     if c in features.columns]).apply(
        pd.to_numeric, errors="coerce")
    categorical = features[[c for c in BIKE_CATEGORICAL if c in features.columns]]
    categorical = categorical.astype(str)
    features = pd.concat([numeric, pd.get_dummies(categorical, dtype=float)], axis=1)
    return features, target, "regression", groups


def _balanced_split(xy: np.ndarray, k: int) -> np.ndarray:
    """Partition into ``k`` cells with equal counts by recursive median splits.

    Each split carries a leaf budget, so the final cells differ by at most one
    row. This matters because the attack-share analysis uses the fraction of data
    a compromised set of clients holds: a partition with a cluster holding a third
    of the rows would confound that analysis with partition imbalance.
    """
    xy = np.asarray(xy, dtype=float)
    xy = (xy - xy.mean(0)) / np.where(xy.std(0) > 0, xy.std(0), 1.0)
    cells: list[np.ndarray] = []

    def cut(idx: np.ndarray, leaves: int) -> None:
        if leaves <= 1 or len(idx) < 2:
            cells.append(idx)
            return
        left = leaves // 2
        right = leaves - left
        spread = xy[idx].std(0)
        axis = int(np.argmax(spread))
        order = idx[np.argsort(xy[idx, axis], kind="mergesort")]
        split = int(round(len(order) * left / leaves))
        split = min(max(split, 1), len(order) - 1)
        cut(order[:split], left)
        cut(order[split:], right)

    cut(np.arange(len(xy)), k)
    groups = np.empty(len(xy), dtype=np.int64)
    for gid, idx in enumerate(cells):
        groups[idx] = gid
    return groups


def _kway_groups(dataset: str, features: pd.DataFrame, target: np.ndarray,
                 k: int) -> np.ndarray:
    """Label-free K-client partition.

    Only attributes that are *not* the prediction target are used: age for Adult,
    hour for Bike Sharing, coordinates for California, and the first two principal
    components of the standardised community attributes for Communities and Crime.
    """
    if k == 4:
        raise ValueError("k=4 uses the semantic partition, not this helper")
    if dataset in ("adult", "bike_sharing"):
        if dataset == "adult":
            value = features["age"].to_numpy(dtype=float)
        else:
            cols = [c for c in features.columns if str(c).startswith("hr_")]
            value = features[cols].to_numpy(dtype=float).argmax(axis=1).astype(float)
        order = np.argsort(value, kind="mergesort")
        groups = np.empty(len(value), dtype=np.int64)
        boundaries = np.linspace(0, len(value), k + 1).round().astype(int)
        for gid in range(k):
            groups[order[boundaries[gid]:boundaries[gid + 1]]] = gid
        return groups
    if dataset == "california_housing":
        return _balanced_split(features[["longitude", "latitude"]].to_numpy(), k)
    x = features.apply(pd.to_numeric, errors="coerce")
    x = x.fillna(x.median()).to_numpy(dtype=float)
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.0)
    u, sv, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    xy = u[:, :2] * sv[:2]
    return _balanced_split(xy, k)


LOADERS = {
    "california_housing": _load_california,
    "communities_crime": _load_communities,
    "adult": _load_adult,
    "bike_sharing": _load_bike_sharing,
}


def _raw(dataset: str):
    return LOADERS[dataset]()


CONFIG_PART_NAME = {"pool": "client_pool"}


def _split_indices(n: int, fractions: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """Split by cumulative boundaries so every part gets its exact share."""
    names = ("pool", "validation", "update_1", "update_2", "update_3", "test")
    weights = np.array([fractions[CONFIG_PART_NAME.get(k, k)] for k in names], dtype=float)
    weights = weights / weights.sum()                 # guard against rounding drift
    bounds = np.floor(np.concatenate([[0.0], np.cumsum(weights)]) * n).astype(int)
    bounds[-1] = n
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    return {k: np.sort(order[bounds[i]:bounds[i + 1]]) for i, k in enumerate(names)}


def _fit_transform(train_X: pd.DataFrame, others: list[pd.DataFrame]):
    """Median-impute and standardise, fitting **on the pool only**.

    Fitting on the concatenation of every partition would leak the validation and
    test distributions into preprocessing, which the paper explicitly rules out.
    """
    medians = train_X.median(numeric_only=True)
    pool = train_X.fillna(medians)
    means = pool.mean(numeric_only=True)
    stds = pool.std(numeric_only=True).replace(0.0, 1.0)
    out = [((pool - means) / stds).fillna(0.0).to_numpy(dtype=np.float32)]
    for part in others:
        out.append((((part.fillna(medians)) - means) / stds).fillna(0.0)
                   .to_numpy(dtype=np.float32))
    return out


def prepare_dataset(dataset: str, quiet: bool = False) -> dict[str, Any]:
    """Build and persist the fixed split for one dataset. Deterministic."""
    cfg = split_config()
    fractions = cfg["partition_fractions"]
    features, target, task, groups = _raw(dataset)
    if CLIENTS != 4:
        groups = _kway_groups(dataset, features, target, CLIENTS)
    assert features.shape[0] == target.shape[0] == groups.shape[0]
    index = _split_indices(features.shape[0], fractions, DATA_SEED)

    parts = ["pool", "validation", "update_1", "update_2", "update_3", "test"]
    arrays = _fit_transform(features.iloc[index["pool"]],
                            [features.iloc[index[p]] for p in parts if p != "pool"])
    matrices = dict(zip(parts, arrays))

    pool_groups = groups[index["pool"]]
    client_rows = {c: np.where(pool_groups == c)[0] for c in range(CLIENTS)}
    sizes = {c: int(len(v)) for c, v in client_rows.items()}
    if any(v == 0 for v in sizes.values()):
        raise RuntimeError(f"{dataset}: empty client after partition ({sizes})")

    meta = {
        "dataset": dataset,
        "task_type": task,
        "num_classes": int(target.max()) + 1 if task == "classification" else 1,
        "input_dim": int(features.shape[1]),
        "output_dim": 1 if task == "regression" else int(target.max()) + 1,
        "rows": {p: int(len(index[p])) for p in parts},
        "client_pool_sizes": sizes,
        "client_rule": ({
            "california_housing": "geographic quadrant by median longitude/latitude",
            "communities_crime": "US Census region from state FIPS",
            "adult": "age band (<30, 30-44, 45-59, 60+)",
            "bike_sharing": "meteorological season (1-4)",
        }[dataset] if CLIENTS == 4 else
            f"label-free K={CLIENTS} partition "
            "(age/hour quantiles, or KMeans on geography/attributes)"),
        "clients": CLIENTS,
        "split_seed": DATA_SEED,
        "partition_fractions": fractions,
        "feature_names": list(features.columns),
        "target_transform": (
            {"mean": float(np.mean(target[index["pool"]])),
             "scale": float(np.std(target[index["pool"]])) or 1.0}
            if task == "regression" else None
        ),
    }
    out = DATA_DIR / dataset / f"seed_{DATA_SEED}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "arrays.npz",
        **{f"x_{p}": matrices[p] for p in parts},
        **{f"y_{p}": target[index[p]] for p in parts},
        **{f"g_{p}": groups[index[p]] for p in parts},
    )
    (out / "metadata.json").write_text(_json.dumps(meta, indent=1), encoding="utf-8")
    if not quiet:
        print(f"{dataset}: rows={meta['rows']} clients={sizes} dim={meta['input_dim']}", flush=True)
    return meta


def load_dataset(dataset: str) -> tuple[dict[str, np.ndarray], dict]:
    out = DATA_DIR / dataset / f"seed_{DATA_SEED}"
    if not (out / "arrays.npz").exists():
        prepare_dataset(dataset, quiet=True)
    payload = np.load(out / "arrays.npz")
    arrays = {k: payload[k] for k in payload.files}
    meta = _json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    return arrays, meta


def update_quota(arrays: dict[str, np.ndarray], meta: dict, allocation: str,
                 part: str = "update_1") -> dict[int, int]:
    """Rows each client contributes to one update batch under an allocation.

    Both allocations must draw the *same total* number of rows, otherwise the
    equal/unequal comparison is confounded by data volume. We therefore pick one
    target total ``T`` that is feasible for both schemes and then distribute it:

        equal    -> T/4 rows per client
        unequal  -> 1:2:3:4 by ascending pool size

    ``T`` is the largest value for which every client can still meet its share of
    whichever scheme is the more demanding, so no client is ever over-drawn.
    """
    pool = {int(k): int(v) for k, v in meta["client_pool_sizes"].items()}
    available = {c: int((arrays[f"g_{part}"] == c).sum()) for c in range(CLIENTS)}
    order = sorted(range(CLIENTS), key=lambda c: pool[c])
    unequal_share = {c: rank + 1 for rank, c in enumerate(order)}   # 1:2:3:4
    equal_share = {c: 1 for c in range(CLIENTS)}
    if allocation not in ("equal", "unequal"):
        raise ValueError(f"unknown allocation {allocation}")

    def feasible_total(share: dict[int, int], avail: dict[int, int]) -> int:
        norm = sum(share.values())
        return min(avail[c] * norm // share[c] for c in range(CLIENTS))

    def part_available(name: str) -> dict[int, int]:
        return {c: int((arrays[f"g_{name}"] == c).sum()) for c in range(CLIENTS)}

    target = min(
        min(feasible_total(equal_share, part_available(p)),
            feasible_total(unequal_share, part_available(p)))
        for p in ("update_1", "update_2", "update_3")
    )
    share = equal_share if allocation == "equal" else unequal_share
    norm = sum(share.values())
    caps = {c: target * share[c] // norm for c in range(CLIENTS)}
    remainder = target - sum(caps.values())
    for c in sorted(range(CLIENTS), key=lambda c: -share[c]):
        if remainder <= 0:
            break
        room = available[c] - caps[c]
        add = min(room, remainder)
        caps[c] += add
        remainder -= add
    return caps


def stage_slice(arrays: dict[str, np.ndarray], stage: str, client: int | None = None,
                allocation: str = "equal", meta: dict | None = None):
    """Cumulative (x, y) for a stage, optionally restricted to one client.

    For update parts the client's contribution is truncated to its allocation
    quota, so ``equal`` and ``unequal`` differ only in how the same total number
    of update rows is distributed across clients.
    """
    xs, ys = [], []
    for part in STAGE_PARTS[stage]:
        x, y, g = arrays[f"x_{part}"], arrays[f"y_{part}"], arrays[f"g_{part}"]
        if client is not None:
            keep = g == client
            x, y = x[keep], y[keep]
            if part.startswith("update_") and meta is not None:
                cap = update_quota(arrays, meta, allocation, part)[client]
                if len(y) > cap:
                    rng = np.random.default_rng(
                        stable_seed(client, part, allocation, "quota"))
                    idx = np.sort(rng.permutation(len(y))[:cap])
                    x, y = x[idx], y[idx]
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)