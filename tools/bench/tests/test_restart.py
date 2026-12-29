# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for tools/bench/restart.py; the only processes that they start are short shell scripts."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402
import restart as R  # noqa: E402

O, M, CW, CN = R.IN_OPEN, R.IN_MODIFY, R.IN_CLOSE_WRITE, R.IN_CLOSE_NOWRITE


@pytest.fixture(autouse=True)
def work(tmp_path, monkeypatch):
    """The tests do not depend on JGNG_WORK."""
    monkeypatch.setattr(bench, "WORK", tmp_path)


def test_write_goes_from_the_first_open_to_the_last_change_and_sync_to_the_last_close():
    events = [(1.0, O, "restart.0.tmp"), (1.5, M, "restart.0.tmp"), (2.0, M, "restart.0.tmp"), (2.25, CW, "restart.0.tmp"),
              (2.3, O, "restart.1.tmp"), (3.0, M, "restart.1.tmp"), (3.5, CW, "restart.1.tmp")]
    out = R.intervals(events)
    assert out["write"] == {"begin": 1.0, "changed": 3.0, "end": 3.5, "files": 2, "closing": pytest.approx(0.75)}
    assert out["read"] is None


def test_read_covers_the_two_passes_of_java_and_ignores_other_files():
    events = [(0.5, O, "info.txt"), (1.0, O, "restart.0"), (1.1, CN, "restart.0"), (2.0, O, "restart.0"), (4.0, CN, "restart.0"),
              (5.0, O, "restart.0.bak"), (6.0, CN, "restart.0.bak"), (7.0, M, "info.txt")]
    out = R.intervals(events)
    assert out["read"] == {"begin": 1.0, "end": 4.0, "files": 1}
    assert out["write"] is None


def test_reading_before_writing_is_told_apart():
    events = [(1.0, O, "restart.0"), (2.0, CN, "restart.0"), (8.0, O, "restart.0"), (8.5, M, "restart.0"), (9.0, CW, "restart.0")]
    out = R.intervals(events)
    assert (out["read"]["begin"], out["read"]["end"]) == (1.0, 2.0)
    assert (out["write"]["begin"], out["write"]["end"]) == (8.0, 9.0)


@pytest.mark.parametrize("events", [[(1.0, O, "restart.0")], [(1.0, CW, "restart.0")], [(1.0, R.IN_Q_OVERFLOW, "")]])
def test_lost_events_are_an_error(events):
    with pytest.raises(ValueError):
        R.intervals(events)


def test_the_watcher_sees_what_a_process_does(tmp_path):
    f = tmp_path / "restart.3"
    script = f"sleep 0.2; exec 5> {f}; echo a >&5; sleep 0.3; echo b >&5; sleep 0.2; exec 5>&-; sleep 0.2; cat {f} > /dev/null"
    with R.Events(tmp_path) as events:
        assert bench.subprocess.run(["bash", "-c", script]).returncode == 0
    out = R.intervals(events.seen)
    w = out["write"]
    assert 0.25 < w["changed"] - w["begin"] < 0.6 and 0.15 < w["closing"] < 0.5
    assert out["read"]["begin"] > w["end"]


def test_dropped_files_are_not_in_memory(tmp_path):
    f = Path(__file__).resolve().parents[3] / "target" / f"restart-cache-{os.getpid()}"  # not in tmp_path: a tmpfs has no disk
    f.parent.mkdir(exist_ok=True)
    try:
        f.write_bytes(b"x" * (1 << 22))
        assert R.cached_bytes([f]) > 0
        R.drop_cache([f])
        assert R.cached_bytes([f]) == 0
    finally:
        f.unlink()


def test_resume_command_has_the_flag_where_each_code_reads_it(tmp_path):
    c = R.resume_command(tmp_path, "lcdm_gas", "c-bind", 8, bench.REPO)
    java = R.resume_command(tmp_path, "lcdm_gas", "smdev-bind", 8, bench.REPO)
    assert c[-2:] == ["lcdm_gas.param", "1"]
    assert java[-4:] == [str(tmp_path / "lcdm_gas.param"), "1", "--config", str(tmp_path / "Config.sh")]


# ---------------------------------------------------------------- run and report, with fake programs

FAKE = """
import re, sys, time
from pathlib import Path
param = Path(sys.argv[1]).read_text()
out = Path(re.search(r"^OutputDir\\s+(\\S+)", param, re.M).group(1))
limit = float(re.search(r"^TimeLimitCPU\\s+(\\S+)", param, re.M).group(1))
resume, n = len(sys.argv) > 2 and sys.argv[2] == "1", int(sys.argv[3])
row = "  1.00" * %d
cpu = out / "cpu.txt"
step = 0
if resume:
    for t in range(n):
        with open(out / f"restart.{t}", "rb") as f:
            assert f.read()
            time.sleep(0.1)
    step = cpu.read_text().count("Step") if RESUMES else 0
with open(cpu, "a" if resume else "w") as f:
    for s in range(step, step + (1 if limit == 0 else 3)):
        f.write(f"Step {s}, Time: 0.5, CPUs: 1\\n{row}\\n")
for t in range(n):
    with open(out / f"restart.{t}", "wb", buffering=0) as f:
        time.sleep(0.2)
        f.write(b"x" * 1000)
        time.sleep(0.1)
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """bench.WORK in tmp_path and a program that behaves as both codes do."""
    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(bench, "wait_idle", lambda: 0.0)
    monkeypatch.setattr(bench, "identity", lambda *a, **k: {"program": "x"})
    monkeypatch.setattr(R, "drop_cache", lambda files: None)
    real = bench.execute

    def execute(run, cmd, env, meta=None, bound=0):
        rec = real(run, cmd, env, meta=meta, bound=0)
        rec["valid"] = rec["exit"] == 0  # the pytest of a busy machine is not a measurement
        return rec
    monkeypatch.setattr(bench, "execute", execute)

    def prepare(run, case):
        (run / "output").mkdir(parents=True)
        (run / f"{case}.param").write_text(f"OutputDir   {run}/output/\nTimeLimitCPU   36000\n")
        (run / "Config.sh").write_text("")
    monkeypatch.setattr(bench, "prepare", prepare)

    def use(resumes=True):
        prog = tmp_path / "fake.py"
        prog.write_text(FAKE.replace("RESUMES", str(resumes)) % len(bench.COLUMNS))
        monkeypatch.setattr(bench, "command", lambda run, case, config, n, repo=None:
                            [sys.executable, str(prog), str(run / f"{case}.param"), "0", str(n)])
        monkeypatch.setattr(R, "resume_command", lambda run, case, config, n, repo=None:
                            [sys.executable, str(prog), str(run / f"{case}.param"), "1", str(n)])
    use()
    return use


ARGS = ["run", "--campaign", "t", "--case", "lcdm_gas", "--np", "2", "--config", "c-bind", "smdev-bind", "--reps", "1", "--seconds", "5"]


@pytest.mark.parametrize("args", [[*ARGS, "--dry-run"], ["report", "--campaign", "t"]])
def test_without_the_work_directory_it_says_what_to_do(args):
    env = {k: v for k, v in os.environ.items() if k != "JGNG_WORK"}
    p = subprocess.run([sys.executable, R.__file__, *args], env=env, capture_output=True, text=True)
    assert (p.returncode, p.stdout, p.stderr) == (2, "", "source tools/env.sh first\n")


def test_run_measures_and_leaves_no_restart_files(fake, tmp_path, capsys):
    assert R.main(ARGS) == 0
    run = tmp_path / "bench" / "t" / "lcdm_gas" / "c-bind" / "np2" / "r1"
    rec = json.loads((run / "restart.json").read_text())
    assert rec["valid"] and rec["bytes"] == 2000 and rec["steps"] == [[0, 1.0], [1, 1.0], [2, 1.0]]
    assert 0.4 <= rec["write"] < 0.55 and 0.2 <= rec["closing"] < 0.3 and 0.2 <= rec["read"] < 0.3 and rec["start"] > 0  # two ranks
    assert not list((run / "output").glob("restart.*"))
    assert "TimeLimitCPU   5.9" in (run / "lcdm_gas.param").read_text()
    capsys.readouterr()
    assert R.main([*ARGS, "--dry-run"]) == 0
    assert capsys.readouterr().out == ""  # nothing is missing


def test_a_run_that_did_not_resume_is_invalid(fake, tmp_path):
    fake(resumes=False)
    assert R.main(ARGS) == 1
    rec = json.loads((tmp_path / "bench/t/lcdm_gas/c-bind/np2/r1/restart.json").read_text())
    assert not rec["valid"] and "resume" in rec["why"]


def record(root, config, rep, write, read, steps, valid=True, program="x"):
    run = root / "bench" / "t" / "lcdm_gas_xl" / config / "np8" / f"r{rep}"
    run.mkdir(parents=True)
    (run / "restart.json").write_text(json.dumps({"valid": valid, "why": "", "identity": {"program": program}, "write": write, "closing": 0.5,
        "start": 1.0, "read": read, "bytes": 2_000_000_000, "rss_mb": 7000, "steps": steps}))


def test_report_gives_medians_and_the_cost_up_to_the_last_common_step(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench, "WORK", tmp_path)
    for rep, w in enumerate((1.0, 2.0, 4.0), 1):
        record(tmp_path, "c-bind", rep, w, 1.0, [[0, 10.0], [1, 20.0], [2, 30.0]])
        record(tmp_path, "niodev-bind", rep, w + 1, 2.0, [[0, 15.0], [1, 26.0 + rep]])
    record(tmp_path, "niodev-bind", 4, 99.0, 99.0, [[0, 1.0]], valid=False)
    assert R.main(["report", "--campaign", "t"]) == 0
    out = capsys.readouterr().out
    assert "| lcdm_gas_xl | 8 | c-bind | 3 | 2000 | 2.00 [1.00, 4.00] | 0.50 [0.50, 0.50] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 7000 | 20.00 [20.00, 20.00] |" in out
    assert "| lcdm_gas_xl | 8 | niodev-bind | 3 | 2000 | 3.00 [2.00, 5.00] |" in out
    assert "| 28.00 [27.00, 29.00] |" in out
    assert "steps 0-1" in out and "left out, invalid: lcdm_gas_xl/niodev-bind/np8/r4" in out


def test_report_refuses_to_mix_programs(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "WORK", tmp_path)
    record(tmp_path, "c-bind", 1, 1.0, 1.0, [[0, 1.0]])
    record(tmp_path, "c-bind", 2, 1.0, 1.0, [[0, 1.0]], program="y")
    assert R.main(["report", "--campaign", "t"]) == 2
