"""Offline file handling and allow-listed measured channels only."""
import csv
import json
import os
from pathlib import Path
import re
import tempfile
import numpy as np
from p5_solver import Reject, numeric, phase_sign

COLUMNS = ("ZSensor", "Amplitude", "Phase", "Deflection", "Segment")
LEVER = ("k", "Q", "f0", "fd")
OPTIONAL = ("phase_sign",)


def write_json(path, record):
    data = json.dumps(record, indent=2, allow_nan=False, default=lambda x: x.item())
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=dest.parent, delete=False) as f:
        f.write(data+"\n")
    os.replace(f.name, dest)


def read_json(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict):
        raise Reject("expected JSON object")
    return doc


def lever_only(data):
    lever = {k: numeric(data.get(k), k) for k in LEVER}
    if data.get("phase_sign") is not None:
        lever["phase_sign"] = phase_sign(data)
    return lever


def channels(data):
    result = {}
    for name in COLUMNS:
        keys = [key for key in data if re.fullmatch(re.escape(name)+r"(?:\s*[\[(].*[\])])?", key.strip(), re.I)]
        if len(keys) != 1:
            raise Reject("need one " + name + " column with units if applicable")
        key = keys[0]
        suffix = key.lower().strip()[len(name):].strip(" ()[]").replace("µ", "u").replace("μ", "u")
        if name == "Phase":
            scale = {"": 1, "deg": 1, "degrees": 1, "°": 1, "rad": 180/np.pi}.get(suffix)
        elif name == "Segment":
            scale = 1 if suffix in ("", "1", "-") else None
        else:
            scale = {"": 1, "m": 1, "nm": 1e-9, "um": 1e-6}.get(suffix)
        if scale is None:
            raise Reject(f"unsupported units in {key}")
        result[name] = np.asarray(data[key], dtype=float)*scale
    return result


def load_curve(path, lever_path=None):
    p = Path(path)
    lever = lever_only(read_json(lever_path)) if lever_path else None
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            if lever is None:
                lever = lever_only({k: data[k].item() for k in LEVER+OPTIONAL if k in data})
            return channels(data), lever
    if lever is None:
        raise Reject("CSV input needs --lever with k, Q, f0 and fd")
    with p.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        fields = next(reader, [])
        if not fields or len(fields) != len(set(fields)):
            raise Reject("missing or duplicate CSV headers")
        rows = [r for r in reader if r]
        if not rows or any(len(r) != len(fields) for r in rows):
            raise Reject("empty or incomplete CSV")
        return channels(dict(zip(fields, zip(*rows)))), lever


def save_curve(path, raw, lever):
    np.savez_compressed(path, **channels(raw), **lever_only(lever))


def load_height(path):
    """Read only measured heights and pitch, never model-only data or stored labels."""
    def pitch(axis):
        axis = np.asarray(axis, float)
        if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
            raise Reject("missing pixel coordinates")
        step = np.diff(axis)
        if step[0] == 0 or not np.allclose(step, step[0], rtol=1e-5, atol=1e-8):
            raise Reject("nonuniform pixel pitch or missing scan rows")
        return abs(float(step[0]))*1e-9

    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        if {"height_m", "dx_m", "dy_m"} <= names:
            return (data["height_m"], data["dx_m"].item(), data["dy_m"].item(),
                    data["retrace_m"] if "retrace_m" in names else None)
        if {"Htr", "Hrt", "x", "y"} <= names:
            x, y = data["x"], data["y"]
            h = data["Htr"]
            if h.shape != (y.size, x.size):
                raise Reject("coordinate shape mismatch")
            return h*1e-9, pitch(x), pitch(y), data["Hrt"]*1e-9
        raise Reject("expected a measured height NPZ or fold-test case file")
