"""Fixed training schedules and versioned, independently reusable checkpoints."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .atomic import signature, transaction, write_report
from .calendar import F
from .design import Design, standardize
from .network import ModelSpec, Trellis, quantile_loss


@dataclass(frozen=True)
class Recipe:
    epochs: int = 16
    batch: int = 48
    seed: int = 5129
    lr: float = 0.002
    peak_weight: float = 0.3
    exchange: bool = True
    width: int = 40
    blocks: int = 3
    heads: int = 2

    def __post_init__(self):
        if (
            type(self.epochs) is not int
            or not 1 <= self.epochs <= 1000
            or not 1 <= self.batch <= 1024
            or not 0 <= self.peak_weight <= 1
            or not 0 < self.lr < 1
            or not 0 <= self.seed < 2**31
        ):
            raise ValueError("invalid training recipe")


VARIANTS = {
    "graph": Recipe(),
    "local": Recipe(exchange=False),
    "flat": Recipe(peak_weight=0.0),
}


def identity(data: Design, recipe: Recipe, spec: ModelSpec) -> dict:
    ids = data.train
    return {
        "format": 1,
        "architecture": asdict(spec),
        "recipe": asdict(recipe),
        "sites": list(data.locations),
        "scale": data.scale.tolist(),
        "train_stop": data.train_stop,
        "source": signature({}, data.days[ids], data.local[ids], data.target[ids], data.prior[ids]),
    }


def train(data: Design, recipe: Recipe, progress: bool = True) -> tuple[Trellis, list[dict]]:
    """Supervised fit never uses calibration or test labels, even for early stopping."""
    ids = data.train
    if not len(ids):
        raise ValueError("no complete training windows")
    all_x = data.inputs()
    center, spread = standardize(all_x, ids)
    x = torch.from_numpy(all_x[ids])
    p = torch.from_numpy(data.prior[ids])
    y = torch.from_numpy(data.target[ids])
    spec = ModelSpec(
        len(data.locations), x.shape[-1], recipe.width, recipe.blocks, recipe.heads, recipe.exchange
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(recipe.seed)
        model = Trellis(spec)
    model.center.copy_(torch.from_numpy(center))
    model.spread.copy_(torch.from_numpy(spread))
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=0.02)
    rng = torch.Generator().manual_seed(recipe.seed + 1)
    steps = math.ceil(len(ids) / recipe.batch) * recipe.epochs
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=recipe.lr * 0.05
    )
    log = []
    for e in range(recipe.epochs):
        running = 0.0
        max_norm = 0.0
        for batch in torch.randperm(len(ids), generator=rng).split(recipe.batch):
            optimizer.zero_grad(set_to_none=True)
            prior = p[batch]
            q = model(x[batch], prior)
            loss = quantile_loss(q, y[batch], prior, recipe.peak_weight)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            max_norm = max(max_norm, float(norm))
            optimizer.step()
            schedule.step()
            running += float(loss.detach()) * len(batch)
        record = {
            "epoch": e + 1,
            "training_loss": running / len(ids),
            "learning_rate": schedule.get_last_lr()[0],
            "max_norm": max_norm,
        }
        if progress:
            print(record, flush=True)
        log.append(record)
    return model.eval(), log


def store(path: Path, data: Design, recipe: Recipe, model: Trellis, log: list[dict]) -> None:
    meta = identity(data, recipe, model.spec)
    meta["trained_with"] = {"torch": str(torch.__version__), "threads": torch.get_num_threads()}
    meta["parameters"] = sum(p.numel() for p in model.parameters())
    report = {**meta, "curve": log}
    with transaction(path) as tmp:
        save_file(
            model.state_dict(), str(tmp), metadata={"run": json.dumps(report, sort_keys=True)}
        )
    write_report(path.with_suffix(".json"), report)


def restore(path: Path, data: Design, recipe: Recipe) -> Trellis:
    with safe_open(path, framework="pt", device="cpu") as stream:
        meta = json.loads(stream.metadata()["run"])
        spec = ModelSpec(**meta["architecture"])
        expected = identity(data, recipe, spec)
        if any(meta[k] != v for k, v in expected.items()):
            raise ValueError("checkpoint training fingerprint does not match this panel")
        model = Trellis(spec)
        model.load_state_dict({key: stream.get_tensor(key) for key in stream.keys()}, strict=True)
    return model.eval()


@torch.inference_mode()
def predict(model: Trellis, data: Design, rows: np.ndarray, batch: int = 32) -> F:
    if (
        batch < 1
        or rows.ndim != 1
        or not len(rows)
        or rows.min() < 0
        or rows.max() >= len(data.days)
    ):
        raise ValueError("invalid prediction rows")
    x = torch.from_numpy(data.inputs())
    p = torch.from_numpy(data.prior)
    output = []
    for left in range(0, len(rows), batch):
        select = rows[left : left + batch]
        output.append(model(x[select], p[select]).cpu().numpy())
    out = np.concatenate(output)
    if not np.isfinite(out).all() or (np.diff(out, axis=-1) < 0).any():
        raise FloatingPointError("network produced invalid quantiles")
    return out


def fit_variant(folder: Path, data: Design, name: str, recipe: Recipe | None = None) -> Trellis:
    if name not in VARIANTS:
        raise ValueError("unknown forecaster")
    config = recipe or VARIANTS[name]
    path = folder / (name + ".safetensors")
    if path.is_file():
        return restore(path, data, config)
    model, log = train(data, config)
    store(path, data, config, model, log)
    return restore(path, data, config)
