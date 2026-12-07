from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "outputs"

DATA_SEED = int(os.environ.get("WV_DATA_SEED", "0"))
CLIENTS = int(os.environ.get("WV_CLIENTS", "4"))
STAGES = ("initial", "update_1", "update_2", "update_3")
PREVIOUS_STAGE = {"initial": None, "update_1": "initial",
                  "update_2": "update_1", "update_3": "update_2"}
STAGE_PARTS = {
    "initial": ("pool",),
    "update_1": ("pool", "update_1"),
    "update_2": ("pool", "update_1", "update_2"),
    "update_3": ("pool", "update_1", "update_2", "update_3"),
}

HASHED_CONFIG_PATHS = (
    "clients",
    "model",
    "optimizer",
    "training.epochs",
    "training.batch_size",
    "fusion.type",
    "fusion.learning_rate",
    "fusion.weight_decay",
)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment_config() -> dict:
    return load_json(CONFIG_DIR / "experiment.json")


def split_config() -> dict:
    return load_json(CONFIG_DIR / "data_split.json")


def security_config() -> dict:
    return load_json(CONFIG_DIR / "byzantine.json")


def _dig(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def config_hash(cfg: dict) -> str:
    """Hash only the fields in HASHED_CONFIG_PATHS."""
    subset = {p: _dig(cfg, p) for p in HASHED_CONFIG_PATHS}
    payload = json.dumps(subset, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_seed(*parts: object) -> int:
    """Deterministic 64-bit seed from an identifier tuple.

    Eight bytes rather than four: with a few thousand identifier tuples the
    32-bit space already has a small but non-zero birthday-collision risk, and a
    collision would hand two different clients the same initialisation, silently
    destroying the diversity the method depends on. ``torch.manual_seed`` accepts
    the full 64-bit range, so the wider digest costs nothing.
    """
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def run_dir(kind: str, *parts: object) -> Path:
    """outputs/<kind>/<part1>/<part2>/..."""
    path = OUT_DIR.joinpath(kind, *[str(p) for p in parts])
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def train_settings(cfg: dict) -> dict:
    """Per-dataset training settings with a documented default fallback."""
    default = dict(cfg.get("training", {}).get("default", {}))
    return {"epochs": int(default["epochs"]), "batch_size": int(default["batch_size"])}


def optimizer_settings(cfg: dict) -> dict:
    opt = cfg.get("optimizer", {})
    return {"learning_rate": float(opt["learning_rate"]),
            "weight_decay": float(opt["weight_decay"])}