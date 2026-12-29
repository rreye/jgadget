# SPDX-License-Identifier: GPL-3.0-or-later
"""Reader for GDUMP1 validation dumps (see docs/formats/gdump1.md)."""
import re
from pathlib import Path

import numpy as np


def files(prefix):
    """Returns the per-task files <prefix>.<task>, sorted by task number."""
    prefix = Path(prefix)
    pat = re.compile(re.escape(prefix.name) + r"\.(\d+)$")
    found = [(int(m.group(1)), p) for p in prefix.parent.iterdir() if (m := pat.match(p.name))]
    if not found:
        raise FileNotFoundError(f"no GDUMP1 files {prefix}.<task>")
    return [p for _, p in sorted(found)]


def _read_one(path):
    data = Path(path).read_bytes()
    nl = data.index(b"\n")
    words = data[:nl].decode("ascii").split()
    if words[0] != "GDUMP1":
        raise ValueError(f"{path}: not a GDUMP1 file")
    step, time, nfields = int(words[1]), float(words[2]), int(words[3])
    names = words[4:4 + nfields]
    count = int(np.frombuffer(data, "<i8", 1, nl + 1)[0])
    rec = np.frombuffer(data, [("id", "<i8"), ("f", "<f8", (nfields,))], count, nl + 9)
    return step, time, names, rec


def read(prefix):
    """Merges all tasks of one dump and sorts by particle ID.

    Returns a dict with 'step', 'time', 'names', 'id' and one array per field.
    """
    parts = [_read_one(p) for p in files(prefix)]
    step, time, names, _ = parts[0]
    rec = np.concatenate([p[3] for p in parts])
    order = np.argsort(rec["id"], kind="stable")
    rec = rec[order]
    out = {"step": step, "time": time, "names": names, "id": rec["id"]}
    for k, name in enumerate(names):
        out[name] = rec["f"][:, k]
    return out


def is_gdump(prefix):
    try:
        with open(files(prefix)[0], "rb") as f:
            return f.read(6) == b"GDUMP1"
    except (FileNotFoundError, OSError):
        return False
