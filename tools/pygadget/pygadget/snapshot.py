# SPDX-License-Identifier: GPL-3.0-or-later
"""Reader for Gadget-2 snapshot / initial-condition files (format 1 and 2).

Handles both byte orders, multi-file sets (``name.0``, ``name.1``, ...), the
partial MASS block and the optional output blocks (RHO, HSML, POT, ACCE, ENDT,
TSTP). The returned ``MASS`` array always holds one mass per particle, taken
from the header mass table where the file has no MASS entry.
"""
from pathlib import Path

import numpy as np

HEADER_DTYPE = [
    ("npart", "i4", 6), ("mass", "f8", 6), ("time", "f8"), ("redshift", "f8"),
    ("flag_sfr", "i4"), ("flag_feedback", "i4"), ("npartTotal", "u4", 6),
    ("flag_cooling", "i4"), ("num_files", "i4"), ("BoxSize", "f8"),
    ("Omega0", "f8"), ("OmegaLambda", "f8"), ("HubbleParam", "f8"),
    ("flag_stellarage", "i4"), ("flag_metals", "i4"),
    ("npartTotalHighWord", "u4", 6), ("flag_entropy_instead_u", "i4"),
    ("fill", "u1", 60),
]

# Optional blocks after U, in the order Gadget-2 writes them, with
# (components, gas_only).
_OPTIONAL = [("RHO", 1, True), ("HSML", 1, True), ("POT", 1, False),
             ("ACCE", 3, False), ("ENDT", 1, True), ("TSTP", 1, False)]


class _Records:
    """Sequential Fortran-record reader over one file."""

    def __init__(self, data):
        self.data = data
        self.pos = 0
        first = int(np.frombuffer(data, "<i4", 1)[0])
        if first in (256, 8):
            self.endian = "<"
        elif int(np.frombuffer(data, ">i4", 1)[0]) in (256, 8):
            self.endian = ">"
        else:
            raise ValueError("not a Gadget file (bad first record marker)")
        self.format = 2 if int(np.frombuffer(data, self.endian + "i4", 1)[0]) == 8 else 1

    def more(self):
        return self.pos < len(self.data)

    def next(self):
        e = self.endian
        n = int(np.frombuffer(self.data, e + "i4", 1, self.pos)[0])
        body = self.data[self.pos + 4:self.pos + 4 + n]
        end = int(np.frombuffer(self.data, e + "i4", 1, self.pos + 4 + n)[0])
        if end != n or len(body) != n:
            raise ValueError(f"record marker mismatch at byte {self.pos}")
        self.pos += 8 + n
        return body

    def block(self):
        """Returns (label or None, body)."""
        if self.format == 2:
            tag = self.next()
            label = tag[:4].decode("ascii").strip()
            return label, self.next()
        return None, self.next()


def _files(path):
    path = Path(path)
    if path.exists():
        return [path]
    files = []
    i = 0
    while Path(f"{path}.{i}").exists():
        files.append(Path(f"{path}.{i}"))
        i += 1
    if not files:
        raise FileNotFoundError(path)
    return files


def _read_one(path):
    rec = _Records(Path(path).read_bytes())
    e = rec.endian
    _, hbody = rec.block()
    h = np.frombuffer(hbody, np.dtype(HEADER_DTYPE).newbyteorder(e), 1)[0]
    npart = h["npart"].astype(np.int64)
    n, ngas = int(npart.sum()), int(npart[0])
    with_mass = [t for t in range(6) if npart[t] > 0 and h["mass"][t] == 0]
    blocks = {}

    def floats(body, comps):
        return np.frombuffer(body, e + "f4").astype(np.float64).reshape(-1, comps) if comps > 1 \
            else np.frombuffer(body, e + "f4").astype(np.float64)

    expected = ["POS", "VEL", "ID"] + (["MASS"] if with_mass else []) + (["U"] if ngas else [])
    optional = list(_OPTIONAL)
    while rec.more():
        label, body = rec.block()
        if label is None:
            if expected:
                label = expected.pop(0)
            else:
                while optional:
                    name, comps, gas = optional.pop(0)
                    if len(body) == 4 * comps * (ngas if gas else n):
                        label = name
                        break
                if label is None:
                    raise ValueError(f"unexpected block of {len(body)} bytes in {path}")
        if label == "ID":
            blocks["ID"] = np.frombuffer(body, e + ("i8" if len(body) == 8 * n else "u4")).astype(np.int64)
        elif label in ("POS", "VEL", "ACCE"):
            blocks[label] = floats(body, 3)
        else:
            blocks[label] = floats(body, 1)

    masses = np.empty(n)
    file_masses = blocks.get("MASS", np.empty(0))
    off = moff = 0
    for t in range(6):
        k = int(npart[t])
        if t in with_mass:
            masses[off:off + k] = file_masses[moff:moff + k]
            moff += k
        else:
            masses[off:off + k] = h["mass"][t]
        off += k
    blocks["MASS"] = masses
    blocks["TYPE"] = np.repeat(np.arange(6), npart)
    return h, blocks


def read(path):
    """Reads a (possibly multi-file) snapshot. Returns (header dict, blocks dict)."""
    parts = [_read_one(f) for f in _files(path)]
    h0 = parts[0][0]
    header = {name: (np.array(h0[name]) if np.ndim(h0[name]) else h0[name].item())
              for name, *_ in HEADER_DTYPE if name != "fill"}
    header["npart"] = sum(np.array(p[0]["npart"], dtype=np.int64) for p in parts)
    header["npartTotal"] = (np.array(h0["npartTotal"], dtype=np.int64)
                            + (np.array(h0["npartTotalHighWord"], dtype=np.int64) << 32))
    # Concatenate per type so that the result keeps the gas-first type order.
    blocks = {}
    names = []  # union over all files, in order of first appearance
    for _, b in parts:
        names.extend(n for n in b if n not in names)
    for name in names:
        gas_only = name in ("U", "RHO", "HSML", "ENDT")
        pieces = []
        for t in ([0] if gas_only else range(6)):
            for h, b in parts:
                npart = np.array(h["npart"], dtype=np.int64)
                start = 0 if gas_only else int(npart[:t].sum())
                pieces.append(_block_or_empty(b, name)[start:start + int(npart[t])])
        blocks[name] = np.concatenate(pieces)
    return header, blocks


def _block_or_empty(b, name):
    """The block of one file, or an empty array when the file has none."""
    if name in b:
        return b[name]
    if name in ("POS", "VEL", "ACCE"):
        return np.empty((0, 3))
    return np.empty(0, np.int64 if name in ("ID", "TYPE") else np.float64)
