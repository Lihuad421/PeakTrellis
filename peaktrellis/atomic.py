"""Plain NumPy caches with schema checks. No Python object deserialization."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def transaction(path: Path) -> Iterator[Path]:
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=path.parent) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_report(path: Path, document: dict) -> None:
    with transaction(path) as tmp:
        tmp.write_text(json.dumps(document, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def signature(recipe: dict, *data: np.ndarray) -> str:
    state = hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode())
    for x in data:
        if x.dtype.hasobject:
            raise TypeError("expected numeric forecasts")
        state.update(str((x.shape, x.dtype)).encode("ascii"))
        state.update(x.tobytes())
    return state.hexdigest()


def save(path: Path, recipe: dict, **fields: np.ndarray) -> None:
    arrays = [fields[k] for k in sorted(fields)]
    digest = signature(recipe, *arrays)
    with transaction(path) as tmp, tmp.open("wb") as out:
        np.savez_compressed(out, _hash=digest, _recipe=json.dumps(recipe, sort_keys=True), **fields)


def restore(path: Path, recipe: dict) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as pack:
        if json.loads(str(pack["_recipe"])) != json.loads(json.dumps(recipe)):
            raise ValueError(f"stale cache: {path}")
        data = {k: pack[k] for k in pack.files if not k.startswith("_")}
        arrays = [data[k] for k in sorted(data)]
        if str(pack["_hash"]) != signature(recipe, *arrays):
            raise ValueError(f"corrupt cache: {path}")
    return data
