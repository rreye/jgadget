# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for tools/bench/same.py; the runs are short shell commands."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import same as S  # noqa: E402

FILES = {"gdump_000600": b"gg", "gdump2_000600": b"g2", "snapshot_000": b"ss", "energy.txt": b"e\n", "info.txt": b"i\n"}


@pytest.fixture(autouse=True)
def work(tmp_path, monkeypatch):
    """The tests do not depend on JGNG_WORK."""
    monkeypatch.setattr(S.bench, "WORK", tmp_path)


def output(root, files):
    root.mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


def test_equal_outputs_have_no_differences(tmp_path):
    a = output(tmp_path / "a", FILES)
    b = output(tmp_path / "b", {**FILES, "cpu.txt": b"other times", "timings.txt": b"1"})
    assert S.differences(a, b) == []


@pytest.mark.parametrize("name", FILES)
def test_one_byte_or_a_missing_file_is_a_difference(tmp_path, name):
    a = output(tmp_path / "a", FILES)
    b = output(tmp_path / "b", {**FILES, name: FILES[name][:-1] + b"x"})
    c = output(tmp_path / "c", {k: v for k, v in FILES.items() if k != name})
    assert S.differences(a, b) == S.differences(a, c) == S.differences(c, a) == [name]


def test_no_output_files_is_an_error(tmp_path):
    a = output(tmp_path / "a", FILES)
    b = output(tmp_path / "b", {"cpu.txt": b"1"})
    for pair in ((a, b), (b, a), (a, tmp_path / "none")):
        with pytest.raises((ValueError, OSError)):
            S.differences(*pair)


@pytest.fixture
def fake(monkeypatch):
    """Runs `script` in the place of jgadget; returns a function that sets it."""
    monkeypatch.setattr(S.bench, "prepare", lambda run, case: (run / "output").mkdir(parents=True))
    monkeypatch.setattr(S.bench, "environment", lambda config, jdk, stop=None: {"PATH": "/usr/bin:/bin", "STOP": str(stop)})

    def script(text):
        monkeypatch.setattr(S.bench, "command", lambda run, case, config, n, repo: ["sh", "-c", text, "sh", case, str(n), str(repo)])
    return script


WRITE = 'echo "$1 $2 $JGADGET_DUMP_STEPS $STOP" > output/gdump_1; echo e > output/energy.txt'


def test_run_and_compare(tmp_path, fake, capsys):
    fake(WRITE)
    for out in ("a", "b"):
        assert S.main(["run", "--repo", str(tmp_path), "--out", str(tmp_path / out)]) == 0
    assert (tmp_path / "a/cluster/np4/output/gdump_1").read_text() == "cluster 4 20 20\n"
    assert (tmp_path / "a/galaxy/np1/output/gdump_1").read_text() == "galaxy 1 2000 None\n"
    assert S.main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert "10 runs, 20 files: identical" in capsys.readouterr().out
    (tmp_path / "b/lcdm_gas_l/np4/output/gdump_1").write_text("x")
    assert S.main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 1
    assert "lcdm_gas_l/np4: ['gdump_1']" in capsys.readouterr().out
    assert S.main(["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--case", "galaxy", "--np", "1"]) == 0


def test_a_run_that_was_not_made_is_an_error(tmp_path, fake):
    fake(WRITE)
    for out, np_ in (("a", ["1", "4"]), ("b", ["1"])):
        assert S.main(["run", "--repo", str(tmp_path), "--out", str(tmp_path / out), "--np", *np_]) == 0
    assert S.main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 2


def test_only_run_needs_the_work_directory(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "JGNG_WORK"}

    def same(*args):
        p = subprocess.run([sys.executable, S.__file__, *map(str, args), "--case", "galaxy", "--np", "1"], env=env,
                           capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr
    assert same("run", "--repo", tmp_path, "--out", tmp_path / "a") == (2, "", "source tools/env.sh first\n")
    assert not (tmp_path / "a").exists()
    for d in ("b", "c"):
        output(tmp_path / d / "galaxy" / "np1" / "output", FILES)
    assert same("compare", tmp_path / "b", tmp_path / "c") == (0, "1 runs, 5 files: identical\n", "")


def test_run_does_not_overwrite(tmp_path, fake):
    fake(WRITE)
    args = ["run", "--repo", str(tmp_path), "--out", str(tmp_path / "a"), "--case", "galaxy"]
    assert S.main(args) == 0
    assert S.main(args) == 2


@pytest.mark.parametrize("text", [WRITE + '; test "$2" = 1', "echo e > output/energy.txt"])
def test_a_run_that_fails_or_writes_no_dump_is_an_error(tmp_path, fake, text, capsys):
    fake(text)
    assert S.main(["run", "--repo", str(tmp_path), "--out", str(tmp_path / "a"), "--case", "galaxy"]) == 1
    assert "galaxy/np4" in capsys.readouterr().err


def test_never_more_than_eight_ranks_at_once(tmp_path, fake):
    fake(f'echo "+$2" >> {tmp_path}/log; sleep 0.2; echo "-$2" >> {tmp_path}/log; {WRITE}')
    assert S.main(["run", "--repo", str(tmp_path), "--out", str(tmp_path / "a")]) == 0
    level, top = 0, 0
    for change in (tmp_path / "log").read_text().split():
        level += int(change)
        top = max(top, level)
    assert level == 0 and 4 < top <= 8
