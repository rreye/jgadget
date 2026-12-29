# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the pygadget readers and comparison tool.

The ICs are those of the Gadget-2.0.7 distribution copied to src/test/resources/ics.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pygadget import compare, gdump, snapshot

ICS = Path(__file__).resolve().parents[3] / "src" / "test" / "resources" / "ics"


def test_header_gassphere():
    header, _ = snapshot.read(ICS / "gassphere_littleendian.dat")
    assert header["npart"].tolist() == [1472, 0, 0, 0, 0, 0]
    assert header["num_files"] == 0


def test_header_lcdm():
    header, blocks = snapshot.read(ICS / "lcdm_gas_littleendian.dat")
    assert header["npart"].tolist() == [32768, 32768, 0, 0, 0, 0]
    assert header["mass"][0] == pytest.approx(4.235076384894417, rel=1e-15)
    assert header["time"] == pytest.approx(0.09090909090909091, rel=1e-15)
    assert blocks["POS"].shape == (65536, 3)
    assert blocks["U"].shape == (32768,)


def test_big_little_equal():
    _, le = snapshot.read(ICS / "gassphere_littleendian.dat")
    _, be = snapshot.read(ICS / "gassphere_bigendian.dat")
    np.testing.assert_array_equal(le["POS"], be["POS"])
    np.testing.assert_array_equal(le["ID"], be["ID"])


def _write_gdump(path, step, time, names, ids, data):
    with open(path, "wb") as f:
        f.write(f"GDUMP1 {step} {time!r} {len(names)} {' '.join(names)}\n".encode())
        f.write(np.int64(len(ids)).tobytes())
        rec = np.zeros(len(ids), dtype=[("id", "<i8"), ("f", "<f8", (len(names),))])
        rec["id"] = ids
        rec["f"] = data
        f.write(rec.tobytes())


def test_gdump_roundtrip(tmp_path):
    names = ["type", "posx", "accx"]
    _write_gdump(tmp_path / "gdump_3.1", 3, 0.5, names, [7, 2], [[1, 0.1, -2.0], [0, 0.2, 3.0]])
    _write_gdump(tmp_path / "gdump_3.0", 3, 0.5, names, [5], [[1, 0.3, 4.0]])
    d = gdump.read(tmp_path / "gdump_3")
    assert d["step"] == 3 and d["time"] == 0.5
    assert d["id"].tolist() == [2, 5, 7]
    assert d["accx"].tolist() == [3.0, 4.0, -2.0]


def test_compare_identical_is_zero(tmp_path):
    names = ["posx", "posy", "posz"]
    data = np.random.default_rng(1).random((10, 3))
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        _write_gdump(tmp_path / d / "gdump_0.0", 0, 0.0, names, np.arange(10), data)
    r = subprocess.run(
        [sys.executable, "-m", "pygadget.compare", str(tmp_path / "a" / "gdump_0"),
         str(tmp_path / "b" / "gdump_0"), "--fields", "pos", "--rtol", "0"],
        capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pos" in r.stdout


def _write_snapshot(path, npart, with_gas_blocks=True, seed=0):
    """Writes a little-endian format-1 file with a nonzero mass table (no MASS block)."""
    rng = np.random.default_rng(seed)
    n, ngas = sum(npart), npart[0]
    h = np.zeros(1, dtype=snapshot.HEADER_DTYPE)
    h["npart"] = npart
    h["mass"] = 1.0
    h["num_files"] = 2
    h["BoxSize"] = 1.0

    def rec(arr):
        body = arr.tobytes()
        m = np.int32(len(body)).tobytes()
        return m + body + m

    out = rec(h)
    if n:
        out += rec(rng.random((n, 3), dtype=np.float32))
        out += rec(rng.random((n, 3), dtype=np.float32))
        out += rec(np.arange(n, dtype="<u4"))
        if ngas and with_gas_blocks:
            out += rec(np.full(ngas, 7.0, dtype=np.float32))
    Path(path).write_bytes(out)


def test_multifile_second_file_without_gas(tmp_path):
    _write_snapshot(tmp_path / "s.0", [3, 2, 0, 0, 0, 0])
    _write_snapshot(tmp_path / "s.1", [0, 4, 0, 0, 0, 0], seed=1)
    header, blocks = snapshot.read(tmp_path / "s")
    assert header["npart"].tolist() == [3, 6, 0, 0, 0, 0]
    assert blocks["U"].tolist() == [7.0] * 3
    assert blocks["POS"].shape == (9, 3)
    assert blocks["TYPE"].tolist() == [0] * 3 + [1] * 6


def test_multifile_first_file_without_gas(tmp_path):
    _write_snapshot(tmp_path / "s.0", [0, 2, 0, 0, 0, 0])
    _write_snapshot(tmp_path / "s.1", [3, 1, 0, 0, 0, 0], seed=1)
    header, blocks = snapshot.read(tmp_path / "s")
    assert header["npart"].tolist() == [3, 3, 0, 0, 0, 0]
    assert blocks["U"].tolist() == [7.0] * 3
    assert blocks["POS"].shape == (6, 3)
    assert blocks["TYPE"].tolist() == [0] * 3 + [1] * 3


def test_multifile_with_header_only_file(tmp_path):
    _write_snapshot(tmp_path / "s.0", [2, 1, 0, 0, 0, 0])
    _write_snapshot(tmp_path / "s.1", [0, 0, 0, 0, 0, 0])
    _write_snapshot(tmp_path / "s.2", [1, 1, 0, 0, 0, 0], seed=2)
    header, blocks = snapshot.read(tmp_path / "s")
    assert header["npart"].tolist() == [3, 2, 0, 0, 0, 0]
    assert blocks["U"].tolist() == [7.0] * 3
    assert blocks["POS"].shape == (5, 3)
    assert blocks["ID"].shape == (5,)


def test_periodic_position_error():
    a, b = np.array([[0.001, 10.0, 10.0]]), np.array([[49999.999, 10.0, 10.0]])
    assert compare.relative_errors(a, b)[0] == pytest.approx(1.0, rel=1e-3)
    assert compare.relative_errors(a, b, box=50000.0)[0] == pytest.approx(4e-8, rel=1e-3)
    assert compare.relative_errors(a[:, 0], b[:, 0], box=50000.0)[0] == pytest.approx(4e-8, rel=1e-3)
    assert compare.relative_errors(b, a, box=50000.0)[0] == pytest.approx(0.002 / np.hypot(10, 10), rel=1e-3)


def test_compare_box_applies_to_positions_only(monkeypatch, capsys):
    ids = np.array([1])
    a, b = np.array([[0.001, 10.0, 10.0]]), np.array([[49999.999, 10.0, 10.0]])
    monkeypatch.setattr(compare, "load", lambda p: (ids, {"pos": a, "vel": a} if p == "A" else {"pos": b, "vel": b}))
    assert compare.main(["A", "B", "--fields", "pos", "--box", "50000", "--rtol", "1e-6"]) == 0
    assert compare.main(["A", "B", "--fields", "pos", "--rtol", "1e-6"]) == 1
    assert compare.main(["A", "B", "--fields", "vel", "--box", "50000", "--rtol", "1e-6"]) == 1
