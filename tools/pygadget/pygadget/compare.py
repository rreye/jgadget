# SPDX-License-Identifier: GPL-3.0-or-later
"""Compares two particle sets (GDUMP1 dumps and/or Gadget snapshots) by ID.

Usage: python -m pygadget.compare A B [--fields pos,vel,...] [--rtol X] [--box X]

For every field it prints the relative error per particle, |a-b| / |b|
(vector norm for 3-vectors; 0 when both are 0): maximum, median and 99th
percentile. Exit status 1 if some maximum exceeds --rtol.
With --box the difference of the positions is taken to the nearest periodic image.
Fields: pos, vel, acc, pm, mass, u, type (availability depends on the input).
"""
import argparse
import sys

import numpy as np

from pygadget import gdump, snapshot

_SNAP = {"pos": "POS", "vel": "VEL", "acc": "ACCE", "mass": "MASS", "u": "U", "type": "TYPE"}


def load(path):
    """Returns (ids, {field: array}) for a GDUMP1 prefix or a snapshot."""
    if gdump.is_gdump(path):
        d = gdump.read(path)
        fields = {}
        for f in ("pos", "vel", "acc", "pm"):
            cols = [f"{f}{c}" for c in "xyz"]
            if all(c in d for c in cols):
                fields[f] = np.column_stack([d[c] for c in cols])
        if "type" in d:
            fields["type"] = d["type"]
        return d["id"], fields
    header, blocks = snapshot.read(path)
    ids = blocks["ID"]
    fields = {}
    for f, b in _SNAP.items():
        if b in blocks:
            arr = blocks[b]
            if len(arr) == len(ids):
                fields[f] = arr
            else:  # gas-only block: pad the non-gas particles with NaN
                full = np.full(len(ids), np.nan)
                full[:len(arr)] = arr
                fields[f] = full
    return ids, fields


def nearest_image(d, box):
    """Coordinate differences `d` reduced to the nearest periodic image of a box of side `box` (None: unchanged)."""
    return d if box is None else d - box * np.round(d / box)


def relative_errors(a, b, box=None):
    """|a-b| / |b| per particle; with `box` (positions only) a-b is taken to the nearest periodic image."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = nearest_image(a - b, box)
    if a.ndim == 2:
        num = np.linalg.norm(d, axis=1)
        den = np.linalg.norm(b, axis=1)
    else:
        num, den = np.abs(d), np.abs(b)
    ok = ~(np.isnan(num) | np.isnan(den))
    num, den = num[ok], den[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(num == 0, 0.0, num / den)
    return rel


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--fields", default="pos,vel,acc")
    p.add_argument("--rtol", type=float, default=None)
    p.add_argument("--box", type=float, default=None, help="periodic box size (applies to pos only)")
    args = p.parse_args(argv)

    ida, fa = load(args.a)
    idb, fb = load(args.b)
    common, ia, ib = np.intersect1d(ida, idb, assume_unique=True, return_indices=True)
    print(f"particles: A={len(ida)} B={len(idb)} matched={len(common)}")
    if len(common) != len(ida) or len(common) != len(idb):
        print("WARNING: particle ID sets differ")
    failed = len(common) == 0
    print(f"{'field':6} {'max':>12} {'median':>12} {'p99':>12}")
    for f in args.fields.split(","):
        if f not in fa or f not in fb:
            print(f"{f:6} (not available in both inputs)")
            failed = True
            continue
        rel = relative_errors(fa[f][ia], fb[f][ib], args.box if f == "pos" else None)
        if len(rel) == 0:
            print(f"{f:6} (no values)")
            continue
        mx, med, p99 = rel.max(), np.median(rel), np.percentile(rel, 99)
        print(f"{f:6} {mx:12.4e} {med:12.4e} {p99:12.4e}")
        if args.rtol is not None and mx > args.rtol:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
