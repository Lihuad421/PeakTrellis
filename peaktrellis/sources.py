"""Versioned, hash-checked inputs. Fetching is always an explicit command."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import requests

REV = "29ec3766d36d6f73f0696f85560a422f50e8498c"
UPSTREAM = f"https://huggingface.co/amazon/chronos-2/resolve/{REV}/"


@dataclass(frozen=True, slots=True)
class Source:
    name: str
    url: str
    size: int
    sha256: str


LOAD = Source(
    "opsd.csv",
    "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
    130339665,
    "6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8",
)
MODEL = (
    Source(
        "chronos-2/config.json",
        UPSTREAM + "config.json",
        1067,
        "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    ),
    Source(
        "chronos-2/model.safetensors",
        UPSTREAM + "model.safetensors",
        477930472,
        "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    ),
)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path: Path, src: Source) -> None:
    if path.stat().st_size != src.size or digest(path) != src.sha256:
        raise ValueError(f"size or SHA-256 mismatch for {path}")


def _transfer(out: BinaryIO, source: Source) -> None:
    # Accept a whole-file 200 only on the first request. Never append it
    # after a partial response from a misbehaving caching proxy.
    while out.tell() < source.size:
        start = out.tell()
        end = min(source.size, start + 8 * 1024**2) - 1
        for attempt in range(4):
            try:
                headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
                with requests.get(source.url, stream=True, headers=headers, timeout=(20, 90)) as r:
                    r.raise_for_status()
                    if r.status_code == 206:
                        expected = f"bytes {start}-{end}/{source.size}"
                        if r.headers.get("Content-Range") != expected:
                            raise ValueError("inconsistent range")
                        stop = end + 1
                    elif r.status_code == 200 and not start:
                        stop = source.size
                    else:
                        raise ValueError("server changed range semantics")
                    for chunk in r.iter_content(1 << 18):
                        if out.tell() + len(chunk) > stop:
                            raise ValueError("oversized response")
                        out.write(chunk)
                    if out.tell() != stop:
                        raise OSError("incomplete download")
                    break
            except (requests.RequestException, OSError):
                out.seek(start)
                out.truncate()
                if attempt == 3:
                    raise


def collect(folder: Path, source: Source) -> Path:
    path = folder / source.name
    if path.exists():
        verify(path, source)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as f:
            _transfer(f, source)
        verify(temp, source)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
