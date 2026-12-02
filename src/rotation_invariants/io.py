"""Small helpers for experiment records and dataset discovery."""

import csv
import hashlib
import json
import tempfile
from importlib.resources import files
from pathlib import Path


def protocol(name):
    return json.loads(
        files("rotation_invariants").joinpath("protocols", name + ".json").read_text()
    )


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_index(root, suffixes):
    index = {}
    for path in sorted(Path(root).rglob("*")):
        if path.suffix.lower() in suffixes and not any(
            part.startswith(".") for part in path.relative_to(root).parts
        ):
            if path.name in index:
                if digest(path.read_bytes()) != digest(index[path.name].read_bytes()):
                    raise ValueError(f"Ambiguous dataset filename: {path.name}")
            index[path.name] = path
    return index


def source_bytes(index, row):
    name = Path(row["file"]).name
    if name not in index:
        raise ValueError(f"Missing {name}; check the extracted dataset directory")
    data = index[name].read_bytes()
    if digest(data) != row["sha256"]:
        raise ValueError(f"Dataset image differs from the paper source: {name}")
    return data
