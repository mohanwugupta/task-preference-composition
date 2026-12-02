"""Immutable local artifacts; no network dependencies."""

import csv, hashlib, json, os
from pathlib import Path
import numpy as np


def canonical(value):
    def native(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=native,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def freeze(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError("Immutable artifact differs: " + str(path))
    else:
        with path.open("x") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    return sha(path)


def csv_read(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path, rows, fields=None):
    iterator = iter(rows)
    first = next(iterator)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(first))
        writer.writeheader()
        for r in __import__("itertools").chain([first], iterator):
            writer.writerow(
                {
                    k: canonical(v) if isinstance(v, (dict, list, tuple)) else v
                    for k, v in r.items()
                }
            )
