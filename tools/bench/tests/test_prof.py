# SPDX-License-Identifier: GPL-3.0-or-later
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402
import prof  # noqa: E402

RUN = Path("/run")


@pytest.fixture(autouse=True)
def work(tmp_path, monkeypatch):
    """The tests do not depend on JGNG_WORK."""
    monkeypatch.setattr(bench, "WORK", tmp_path)


def test_without_the_work_directory_it_says_what_to_do():
    env = {k: v for k, v in os.environ.items() if k != "JGNG_WORK"}
    args = ["run", "--campaign", "x", "--case", "lcdm_gas", "--np", "1", "--config", "c-bind", "--tool", "perf-stat", "--dry-run"]
    p = subprocess.run([sys.executable, prof.__file__, *args], env=env, capture_output=True, text=True)
    assert (p.returncode, p.stdout, p.stderr) == (2, "", "source tools/env.sh first\n")


@pytest.mark.parametrize("tool, program", [("perf-record", "record"), ("perf-stat", "stat")])
def test_perf_runs_inside_the_mask(tool, program):
    cmd = bench.command(RUN, "lcdm_gas", "c-bind", 8)
    out = prof.wrap(tool, RUN, cmd)
    assert out[:5] == cmd[:3] + ["perf", program]
    assert out[out.index("--") + 1:] == cmd[3:]


@pytest.mark.parametrize("tool", ["ap", "jfr", "comm", "comm-barrier"])
def test_the_other_tools_do_not_change_the_command(tool):
    cmd = bench.command(RUN, "lcdm_gas", "smdev-bind", 8)
    assert prof.wrap(tool, RUN, cmd) == cmd


@pytest.mark.parametrize("tool", prof.TOOLS)
def test_the_options_of_the_jvm_are_those_of_bench_plus_the_tool(tool):
    base = bench.environment("niodev-bind", "17")["JGADGET_JVM_OPTS"]
    opts = prof.environment(tool, RUN, "niodev-bind")["JGADGET_JVM_OPTS"]
    assert opts.startswith(base)
    assert opts[len(base):].strip() == prof.jvm_options(tool, RUN)


def test_only_comm_changes_the_main_class():
    assert "JGADGET_MAIN" not in prof.environment("ap", RUN, "smdev-bind")
    assert prof.environment("comm", RUN, "smdev-bind")["JGADGET_MAIN"].endswith("CommProfile")


def test_c_skips_the_tools_of_java(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(prof, "PARANOID", tmp_path / "p")
    (tmp_path / "p").write_text("1\n")
    monkeypatch.setattr(bench, "WORK", tmp_path)
    assert prof.main(["run", "--campaign", "x", "--case", "lcdm_gas", "--np", "1", "--config", "c-bind", "--tool", *prof.TOOLS,
                      "--dry-run"]) == 0
    assert [Path(s).name for s in capsys.readouterr().out.split()] == ["perf-record", "perf-stat"]


def test_perf_not_permitted_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(prof, "PARANOID", tmp_path / "p")
    (tmp_path / "p").write_text("3\n")
    args = ["run", "--campaign", "x", "--case", "lcdm_gas", "--np", "1", "--config", "c-bind", "--tool"]
    assert prof.main([*args, "perf-stat", "--dry-run"]) == 2


def test_limit_time_changes_only_its_line(tmp_path):
    f = tmp_path / "a.param"
    f.write_text("TimeMax 1\nTimeLimitCPU   36000  % s\nResubmitOn 0\n")
    prof.limit_time(f, 85)
    assert f.read_text() == "TimeMax 1\nTimeLimitCPU   100.0  % s\nResubmitOn 0\n"


def test_limit_time_needs_the_parameter(tmp_path):
    (tmp_path / "a.param").write_text("TimeMax 1\n")
    with pytest.raises(ValueError):
        prof.limit_time(tmp_path / "a.param", 85)
