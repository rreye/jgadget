# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for tools/bench/bench.py; the only processes that they start are short sleeps."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench as B  # noqa: E402


@pytest.fixture(autouse=True)
def work(tmp_path, monkeypatch):
    """The tests do not depend on JGNG_WORK."""
    monkeypatch.setattr(B, "WORK", tmp_path)


def cpu_text(*steps):
    row = "  {:.2f}" * len(B.COLUMNS)
    return "".join(f"Step {s}, Time: 0.5, CPUs: 1\n{row.format(*[t] * len(B.COLUMNS))}\n" for s, t in steps)


def make(root, config, rep, total, n=1, case="lcdm_gas", program="x", valid=True, last=3, mhz=4000.0):
    run = root / "bench" / "t" / case / config / f"np{n}" / f"r{rep}"
    (run / "output").mkdir(parents=True)
    (run / "output" / "cpu.txt").write_text(cpu_text((0, 1), (1, 2), (last, total)))
    (run / "run.json").write_text(json.dumps({"valid": valid, "identity": {"program": program}, "wall": total + 1,
                                              "rss_mb": 1, "max_mhz": mhz}))


@pytest.mark.parametrize("args", [
    ["run", "--case", "galaxy", "--np", "1", "--config", "c", "--reps", "1", "--dry-run"], ["report"], ["scaling"],
    ["compare", "--base", "a", "--new", "b", "--column", "pm"]])
@pytest.mark.parametrize("value", [None, ""])
def test_without_the_work_directory_it_says_what_to_do(args, value):
    env = {k: v for k, v in os.environ.items() if k != "JGNG_WORK"} | ({} if value is None else {"JGNG_WORK": value})
    p = subprocess.run([sys.executable, B.__file__, *args, "--campaign", "t"], env=env, capture_output=True, text=True)
    assert (p.returncode, p.stdout, p.stderr) == (2, "", "source tools/env.sh first\n")


def test_config_options_keeps_only_the_defines():
    assert B.config_options("-DPERIODIC -O3 -DPMGRID=128") == ["PERIODIC", "PMGRID=128"]
    assert B.config_options("-DPERIODIC", ("PERIODIC", "PMGRID=64")) == ["PERIODIC", "PMGRID=64"]


def distribution(monkeypatch, tmp_path, work="w"):
    """A distribution of Gadget-2 in `work`, relative to tmp_path, which may not fit in the 99 characters of Gadget-2."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(B, "WORK", Path(work))
    monkeypatch.setattr(B, "c_build", lambda case, config: tmp_path)
    (tmp_path / "OPTS").write_text("-DPERIODIC -O3 -DPMGRID=128\n")
    params = Path(work) / "src" / "Gadget-2.0.7" / "Gadget2" / "parameterfiles"
    params.mkdir(parents=True)
    (params / "galaxy.param").write_text("InitCondFile  a.dat\nOutputDir  out/\nTimeMax 3\n")
    (params / "cluster.param").write_text("InitCondFile  a.dat\nOutputDir  out/\nOutputListFilename  b.txt\n")


def test_prepare_writes_the_parameters_and_the_options_of_the_c_build(tmp_path, monkeypatch):
    distribution(monkeypatch, tmp_path)
    B.prepare(Path("r"), "galaxy")
    assert Path("r/galaxy.param").read_text() == \
        "InitCondFile  w/src/Gadget-2.0.7/ICs/galaxy_littleendian.dat\nOutputDir  r/output/\nTimeMax 3\n"
    assert Path("r/Config.sh").read_text() == "PERIODIC\nPMGRID=128\n"


@pytest.mark.parametrize("name, case, work, run", [
    ("InitCondFile", "galaxy", 99 - len("/src/Gadget-2.0.7/ICs/galaxy_littleendian.dat"), 1),
    ("OutputListFilename", "cluster", 99 - len("/src/Gadget-2.0.7/Gadget2/parameterfiles/outputs_lcdm_gas.txt"), 1),
    ("OutputDir", "galaxy", 1, 99 - len("/output/"))])
def test_prepare_refuses_a_path_that_gadget2_cannot_hold(tmp_path, monkeypatch, name, case, work, run):
    distribution(monkeypatch, tmp_path, "w" * work)
    B.prepare(Path("r" * run), case)
    text = (Path("r" * run) / f"{case}.param").read_text()
    assert len(dict(x.split() for x in text.splitlines())[name]) == 99
    longer = (tmp_path / "x", "w" * (work + 1), "s") if run == 1 else (tmp_path / "x", "w", "r" * (run + 1))
    longer[0].mkdir()
    distribution(monkeypatch, *longer[:2])
    with pytest.raises(ValueError, match=f"{name} has 100 characters.*99.*JGNG_WORK"):
        B.prepare(Path(longer[2]), case)
    assert not Path(longer[2]).exists()  # the next try finds nothing


def test_parse_cpus():
    assert B.parse_cpus("0-3,8\n") == {0, 1, 2, 3, 8}


def test_mask_is_one_cpu_of_each_of_eight_cores():
    assert len(B.MASK) == 8 and all(c % 2 == 0 and c < 16 for c in B.MASK)


def test_busy_cpus():
    assert B.busy_cpus([0] * 10, [0, 0, 0, 100, 0, 0, 0, 0, 0, 0]) == 0
    assert B.busy_cpus([0] * 10, [50, 0, 0, 40, 10, 0, 0, 0, 0, 0]) == pytest.approx(os.cpu_count() / 2)


def test_jobs_interleave_and_rotate():
    got = [j[2] for j in B.jobs(["galaxy"], [1], ("c", "smdev", "niodev"), 3)]
    assert got == ["c", "smdev", "niodev", "smdev", "niodev", "c", "niodev", "c", "smdev"]


SPIN = "end=$(($(date +%s) + 2)); while [ $(date +%s) -lt $end ]; do i=0; while [ $i -lt 9999 ]; do i=$((i+1)); done; done"


@pytest.mark.parametrize("pin,valid", [("0,2", True), ("0,1", False)])
def test_a_thread_outside_the_mask_invalidates_the_run(tmp_path, pin, valid):
    # a grandchild process, which must be found too
    rec = B.execute(tmp_path, ["taskset", "-c", pin, "sh", "-c", SPIN], dict(os.environ), mask=(0, 2))
    assert rec["valid"] is valid and rec["exit"] == 0 and rec["threads"] >= 1
    assert bool(rec["outside"]) is not valid


def test_child_that_leaves_the_mask_is_seen(tmp_path):
    cmd = ["taskset", "-c", "0", "sh", "-c", f"taskset -c 1 sh -c '{SPIN}'; true"]
    rec = B.execute(tmp_path, cmd, dict(os.environ), mask=(0,))
    assert rec["outside"] == ["sh"] and not rec["valid"]


def test_an_idle_thread_may_leave_the_mask(tmp_path):
    rec = B.execute(tmp_path, ["taskset", "-c", "0", "sh", "-c", "taskset -c 1 sleep 1.5; true"], dict(os.environ), mask=(0,))
    assert rec["valid"] and rec["outside"] == []


def test_failed_command_is_invalid(tmp_path):
    assert not B.execute(tmp_path, ["taskset", "-c", "0", "false"], dict(os.environ), mask=(0,))["valid"]


def test_a_run_that_hangs_is_ended_and_is_invalid(tmp_path):
    t0 = time.monotonic()
    rec = B.execute(tmp_path, ["taskset", "-c", "0", "sh", "-c", "sleep 60 & wait"], dict(os.environ), mask=(0,), limit=1)
    assert rec["exit"] == -9 and not rec["valid"] and time.monotonic() - t0 < 10


def test_foreign_cpus():
    quiet = [(t, 8.0 * t, 8.0 * t) for t in range(60)]
    assert B.foreign_cpus(quiet) == 0
    # another process uses one CPU from 30 to 42 s
    noisy = [(t, 8.0 * t + min(max(t - 30, 0), 12), 8.0 * t) for t in range(60)]
    assert B.foreign_cpus(noisy) == pytest.approx(1.0)
    assert B.foreign_cpus(noisy[:5]) == 0  # shorter than the window


@pytest.fixture
def no_cpufreq(tmp_path, monkeypatch):
    """A machine that does not tell the frequency of its CPUs, as many virtual ones."""
    monkeypatch.setattr(B, "CPUFREQ", str(tmp_path / "none" / "cpu{}"))


@pytest.mark.parametrize("machine", ["this one", "without cpufreq"])
def test_another_process_invalidates_the_run(tmp_path, monkeypatch, machine, request):
    if machine == "without cpufreq":
        request.getfixturevalue("no_cpufreq")
    monkeypatch.setattr(B, "FOREIGN_BUSY", 0.5)
    monkeypatch.setattr(B.foreign_cpus, "__defaults__", (2,))
    busy = B.subprocess.Popen(["sh", "-c", "while :; do :; done"])
    try:
        rec = B.execute(tmp_path, ["taskset", "-c", "0", "sleep", "5"], dict(os.environ), mask=(0,))
    finally:
        busy.kill()
        busy.wait()
    assert rec["exit"] == 0 and not rec["outside"] and rec["foreign_cpus"] > 0.5 and not rec["valid"]
    if machine == "without cpufreq":
        assert rec["max_mhz"] is None


def test_the_cpu_of_a_process_that_ended_between_two_samples_is_of_the_run():
    p = B.subprocess.Popen(["sh", "-c", "timeout 1 sh -c 'while :; do :; done'; sleep 2"])
    try:
        w = B.Watcher(p.pid)
        time.sleep(0.3)
        w.sample()
        time.sleep(1.2)
        w.sample()
    finally:
        p.kill()
        p.wait()
    assert w.use[0][2] < 0.4 and 0.8 < w.use[1][2] < 1.3


def test_steady_state():
    cpu = [(0, [1.0]), (1, [3.0]), (5, [10.0])]
    assert B.steady(cpu, 1) == [7.0]
    for skip in (2, 5):
        with pytest.raises(ValueError):
            B.steady(cpu, skip)


def test_half_written_cpu_file(tmp_path):
    (tmp_path / "cpu.txt").write_text(cpu_text((0, 1)) + "Step 1, Time: 1, CPUs: 1\n")
    with pytest.raises(ValueError):
        B.read_cpu(tmp_path / "cpu.txt")


def test_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "WORK", tmp_path)
    for rep, total in enumerate((10, 30, 12), 1):
        make(tmp_path, "c", rep, total)
        make(tmp_path, "smdev", rep, 2 * total)
    make(tmp_path, "smdev", 4, 1000, valid=False)
    assert B.main(["report", "--campaign", "t", "--skip-steps", "1"]) == 0
    out = capsys.readouterr().out
    assert "| total | 12.00 | 24.00 | 2.00 |" in out and "| total | 10.00 | 22.00 | 2.20 |" in out
    assert "left out, invalid: lcdm_gas/smdev/np1/r4" in out


def test_report_of_runs_without_a_frequency(tmp_path, capsys):
    make(tmp_path, "c", 1, 10, mhz=None)
    assert B.main(["report", "--campaign", "t"]) == 0
    assert "- c: 1 runs, last step 3, wall 11.00 [11.00, 11.00] s, 1 MB, unknown MHz\n" in capsys.readouterr().out


@pytest.mark.parametrize("other", [dict(program="y"), dict(last=4)])
def test_report_refuses_to_mix(tmp_path, monkeypatch, other, capsys):
    monkeypatch.setattr(B, "WORK", tmp_path)
    make(tmp_path, "c", 1, 10)
    make(tmp_path, "c", 2, 10, **other)
    assert B.main(["report", "--campaign", "t"]) == 2
    assert "different" in capsys.readouterr().err


def test_environment_drops_what_the_shell_sets(monkeypatch):
    monkeypatch.setenv("JGADGET_DUMP_STEPS", "1")
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "-Xmx1g")
    env = B.environment("niodev", "17", "-Dx=1")
    assert "JGADGET_DUMP_STEPS" not in env and "JAVA_TOOL_OPTIONS" not in env
    assert env["JGADGET_DEV"] == "niodev" and env["JGADGET_JVM_OPTS"].endswith("-XX:+UseG1GC -Dx=1")


def siblings(cpu):
    try:
        return B.core_cpus(cpu)
    except OSError:
        return set()


def bound_ranks(*cpus):
    return ["taskset", "-c", "0,2", "sh", "-c", "".join(f"taskset -c {c} sh -c '{SPIN}' & " for c in cpus) + "wait"]


@pytest.mark.skipif(not (siblings(0) == {0, 1} and siblings(2) == {2, 3} and {0, 1, 2, 3, 4, 5} <= os.sched_getaffinity(0)),
                    reason="needs the CPUs 0 to 5, with 0-1 and 2-3 the two of a core each")
@pytest.mark.parametrize("cpus,bound,valid", [
    (("0,1", "2,3"), 2, True),
    (("0,1", "0,1"), 2, False),  # two ranks on one core
    (("0,2", "0,2"), 2, False),  # not bound
    (("0,1", "4,5"), 2, False),  # a core that is not of the mask
    (("0,1", "2,3"), 0, False),  # bound, but the configuration is not
])
def test_bound_run_needs_a_core_for_each_rank(tmp_path, cpus, bound, valid):
    rec = B.execute(tmp_path, bound_ranks(*cpus), dict(os.environ), mask=(0, 2), bound=bound)
    assert rec["exit"] == 0 and rec["valid"] is valid


def test_bind_changes_the_command_of_both_codes(tmp_path):
    for config, value in (("c", "none"), ("c-bind", "core"), ("c-native-bind", "core")):
        cmd = B.command(tmp_path, "lcdm_gas", config, 8)
        assert cmd[cmd.index("--bind-to") + 1] == value
    assert B.command(tmp_path, "lcdm_gas", "c-bind", 8)[-2] == str(B.c_build("lcdm_gas", "c") / "Gadget2")
    assert "-cpu-bind" not in B.environment("smdev", "17")["JGADGET_JVM_OPTS"]
    env = B.environment("smdev-bind", "17")
    assert env["JGADGET_DEV"] == "smdev" and env["JGADGET_JVM_OPTS"].endswith("-cpu-bind core")


def test_mpj_express_has_a_launcher_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "core_cpus", lambda c: {c, c + 1})
    cmd = B.command(tmp_path, "galaxy", "mpjx-multicore-bind", 2, Path("/tree"))
    assert cmd[:3] == ["taskset", "-c", ",".join(map(str, B.MASK))]
    assert cmd[4:8] == [str(Path(B.__file__).with_name("mpjexpress.py")), "multicore", "2", "/tree/target/classes"]
    assert cmd[8:] == ["--cores", "0,1", "2,3", "--", str(tmp_path / "galaxy.param"), "--config", str(tmp_path / "Config.sh")]
    assert "--cores" not in B.command(tmp_path, "galaxy", "mpjx-niodev", 2)


def test_both_libraries_get_the_same_heap():
    for ours, theirs in (("smdev", "mpjx-multicore"), ("niodev", "mpjx-niodev")):
        assert B.environment(ours, "17")["JGADGET_JVM_OPTS"] == B.environment(theirs + "-bind", "17")["JGADGET_JVM_OPTS"]


def test_the_identity_of_a_run_of_mpj_express(tmp_path, monkeypatch):
    lib = tmp_path / "mpj-v0_44" / "lib"
    lib.mkdir(parents=True)
    for name in ("smpdev.jar", "mpj.jar"):
        (lib / name).write_bytes(name.encode())
    monkeypatch.setenv("MPJ_HOME", str(lib.parent))
    monkeypatch.delenv("FMPJ_HOME", raising=False)
    monkeypatch.setattr(B, "c_build", lambda case, config: tmp_path)
    (tmp_path / "OPTS").write_text("-DPERIODIC\n")
    a, b = (B.identity("galaxy", f"mpjx-{d}-bind", "17", fake_build(tmp_path / d, b"1")) for d in ("multicore", "niodev"))
    assert a["mpjexpress"] == b["mpjexpress"] == "mpj-v0_44" and "fastmpj" not in a
    assert a["device"] != b["device"] and a["bind"] and a["program"] == b["program"]


def test_a_run_of_mpj_express_cannot_be_cut(tmp_path, capsys):
    args = ["run", "--campaign", "t", "--case", "galaxy", "--np", "1", "--config", "mpjx-niodev", "--reps", "1", "--dry-run"]
    assert B.main(args) == 0
    assert B.main([*args, "--stop-after-step", "3"]) == 2
    assert "MPJ Express" in capsys.readouterr().err


def test_report_compares_with_c_of_the_same_binding(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "WORK", tmp_path)
    for config, total in (("c", 10), ("smdev", 20), ("c-bind", 5), ("smdev-bind", 20)):
        make(tmp_path, config, 1, total)
    assert B.main(["report", "--campaign", "t"]) == 0
    out = capsys.readouterr().out
    assert "smdev/c | smdev-bind/c-bind |" in out
    assert "| total | 10.00 | 5.00 | 20.00 | 20.00 | 2.00 | 4.00 |" in out


def fake_build(root, content):
    (root / "target" / "classes").mkdir(parents=True)
    (root / "target" / "classes" / "A.class").write_bytes(content)
    (root / "bin").mkdir()
    (root / "bin" / "jgadget").write_text("#!/bin/sh\n")
    return root


def test_build_is_interleaved_and_has_its_own_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "WORK", tmp_path)
    old, new = fake_build(tmp_path / "o", b"1"), fake_build(tmp_path / "n", b"2")
    assert B.main(["run", "--campaign", "t", "--case", "galaxy", "--np", "1", "--config", "smdev-bind", "--reps", "2", "--dry-run",
                   "--build", f"before={old}", f"after={new}"]) == 0
    assert capsys.readouterr().out.split() == [f"galaxy/smdev-bind@{x}/np1/r{r}" for x, r in
                                               (("before", 1), ("after", 1), ("after", 2), ("before", 2))]


def test_build_uses_its_own_launcher_and_classes(tmp_path, monkeypatch):
    monkeypatch.setenv("FMPJ_HOME", str(tmp_path / "fmpj"))
    (tmp_path / "fmpj" / "lib").mkdir(parents=True)
    (tmp_path / "fmpj" / "lib" / "smdev-shared.jar").write_bytes(b"j")
    monkeypatch.setattr(B, "c_build", lambda case, config: tmp_path)
    (tmp_path / "OPTS").write_text("-DPERIODIC\n")
    old, new = fake_build(tmp_path / "o", b"1"), fake_build(tmp_path / "n", b"2")
    assert B.command(tmp_path, "galaxy", "smdev-bind", 4, new)[3:5] == [str(new / "bin" / "jgadget"), "4"]
    ids = [B.identity("galaxy", "smdev-bind", "17", repo) for repo in (old, new, old)]
    assert ids[0]["program"] != ids[1]["program"] and ids[0] == ids[2]


def test_stop_after_step_is_part_of_the_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("FMPJ_HOME", str(tmp_path / "fmpj"))
    (tmp_path / "fmpj" / "lib").mkdir(parents=True)
    (tmp_path / "fmpj" / "lib" / "smdev-shared.jar").write_bytes(b"j")
    monkeypatch.setattr(B, "c_build", lambda case, config: tmp_path)
    (tmp_path / "OPTS").write_text("-DPERIODIC\n")
    repo = fake_build(tmp_path / "o", b"1")
    whole, cut = (B.identity("galaxy", "smdev", "17", repo, stop) for stop in (None, 12))
    assert whole != cut and "stop_after_step" not in whole
    assert B.environment("smdev", "17", stop=12)["JGADGET_STOP_AFTER_STEP"] == "12"
    assert "JGADGET_STOP_AFTER_STEP" not in B.environment("smdev", "17")


@pytest.mark.parametrize("extra", [["--build", "before={d}"], ["--stop-after-step", "3"]])
def test_build_and_stop_refuse_c(tmp_path, monkeypatch, extra, capsys):
    monkeypatch.setattr(B, "WORK", tmp_path)
    d = fake_build(tmp_path / "o", b"1")
    args = ["run", "--campaign", "t", "--case", "galaxy", "--np", "1", "--reps", "1", "--dry-run", *(a.format(d=d) for a in extra)]
    assert B.main([*args, "--config", "smdev"]) == 0
    assert B.main([*args, "--config", "smdev", "c-bind"]) == 2
    assert "Java" in capsys.readouterr().err


@pytest.mark.parametrize("build", ["before", "=x", "a/b={d}", "before={d}/none", "before={d}/source", "before={d} before={d}"])
def test_build_must_be_a_compiled_tree_with_a_label(tmp_path, monkeypatch, build):
    monkeypatch.setattr(B, "WORK", tmp_path)
    d = fake_build(tmp_path / "o", b"1")
    (d / "source" / "bin").mkdir(parents=True)  # not compiled
    (d / "source" / "bin" / "jgadget").write_text("#!/bin/sh\n")
    assert B.main(["run", "--campaign", "t", "--case", "galaxy", "--np", "1", "--reps", "1", "--dry-run", "--config", "smdev",
                   "--build", *build.format(d=d).split()]) == 2


def test_verdict():
    assert B.verdict([10, 11, 12], [7, 8, 9]) == "better"
    assert B.verdict([10, 11, 12], [9, 10, 11]) == "same"
    assert B.verdict([10, 11, 12], [13, 14, 15]) == "worse"
    assert B.verdict([10, 11, 12], [8, 9, 10]) == B.verdict([10, 11, 12], [12, 13, 14]) == "same"  # they touch


def compare(tmp_path, monkeypatch, old, new, energy=("e", "e")):
    monkeypatch.setattr(B, "WORK", tmp_path)
    for label, totals, text in (("before", old, energy[0]), ("after", new, energy[1])):
        for rep, total in enumerate(totals, 1):
            make(tmp_path, f"smdev-bind@{label}", rep, total, program=label)
            (tmp_path / "bench/t/lcdm_gas" / f"smdev-bind@{label}" / f"np1/r{rep}/output/energy.txt").write_text(text)
    return B.main(["compare", "--campaign", "t", "--base", "before", "--new", "after", "--column", "pm"])


def test_compare(tmp_path, monkeypatch, capsys):
    assert compare(tmp_path, monkeypatch, (10, 11, 12), (7, 8, 9)) == 0
    out = capsys.readouterr().out
    assert "| lcdm_gas | smdev-bind | 1 | total | 11.00 [10.00, 12.00] | 8.00 [7.00, 9.00] | -27.3 % | better |" in out
    assert "| lcdm_gas | smdev-bind | 1 | pm | 11.00 [10.00, 12.00] | 8.00 [7.00, 9.00] | -27.3 % | better |" in out


def test_compare_fails_when_the_total_is_worse(tmp_path, monkeypatch, capsys):
    assert compare(tmp_path, monkeypatch, (10, 11), (13, 14)) == 1
    assert "worse" in capsys.readouterr().out


def test_compare_fails_when_an_output_differs(tmp_path, monkeypatch, capsys):
    assert compare(tmp_path, monkeypatch, (10, 11), (7, 8), energy=("e", "f")) == 1
    assert "energy.txt" in capsys.readouterr().out


def test_compare_needs_both_builds(tmp_path, monkeypatch):
    assert compare(tmp_path, monkeypatch, (10, 11), ()) == 2


def test_run_works_without_cpufreq(tmp_path, monkeypatch, no_cpufreq):
    monkeypatch.setattr(B, "prepare", lambda run, case: (run / "output").mkdir(parents=True))
    monkeypatch.setattr(B, "wait_idle", lambda: 0.0)
    monkeypatch.setattr(B, "identity", lambda *a: {})
    monkeypatch.setattr(B, "command", lambda *a: ["taskset", "-c", "0", "sleep", "0.5"])
    assert B.main(["run", "--campaign", "t", "--case", "galaxy", "--np", "1", "--config", "c", "--reps", "1"]) == 0
    rec = json.loads((tmp_path / "bench/t/galaxy/c/np1/r1/run.json").read_text())
    assert rec["valid"] and rec["governor"] is None and rec["max_mhz"] is None


def test_repo_runs_another_tree_together_with_c(tmp_path, monkeypatch):
    tree, seen = tmp_path / "tree", []
    fake_build(tree, b"x")
    monkeypatch.setattr(B, "WORK", tmp_path)
    monkeypatch.setattr(B, "prepare", lambda run, case: (run / "output").mkdir(parents=True))
    monkeypatch.setattr(B, "wait_idle", lambda: 0.0)
    monkeypatch.setattr(B, "identity", lambda case, config, jdk, repo, stop: seen.append((config, repo)))
    monkeypatch.setattr(B, "execute", lambda run, cmd, env, **k: seen.append(cmd) or {"valid": True, "wall": 1.0})
    args = ["run", "--campaign", "t", "--case", "lcdm_gas", "--np", "1", "--config", "c-bind", "smdev-bind", "--reps", "1", "--repo", str(tree)]
    assert B.main(args) == 0
    assert seen[0][0] == "c-bind" and seen[2] == ("smdev-bind", tree)
    assert any(x.endswith("Gadget2") for x in seen[1]) and str(tree / "bin" / "jgadget") in seen[3]
    java = [a for a in args if a != "c-bind"] + ["--dry-run"]
    assert B.main(java) == 0 and B.main([*java, "--build", f"a={tree}"]) == 2
    (tree / "bin" / "jgadget").unlink()
    assert B.main(java) == 2


@pytest.mark.parametrize("label, other", [("before", "after"), ("after", "before")])
def test_compare_names_the_configurations_of_only_one_build(tmp_path, monkeypatch, capsys, label, other):
    make(tmp_path, f"smdev-bind@{label}", 1, 10, n=8, case="cluster")
    assert compare(tmp_path, monkeypatch, (10, 11), (7, 8)) == 2
    out = capsys.readouterr().out
    assert f"cluster, smdev-bind, np 8: NO VALID RUNS of {other}" in out
    assert "| lcdm_gas | smdev-bind | 1 | total |" in out


def test_compare_counts_the_runs(tmp_path, monkeypatch, capsys):
    assert compare(tmp_path, monkeypatch, (10, 11, 12), (7, 8)) == 0
    assert "lcdm_gas, smdev-bind, np 1: 3 and 2 runs, " in capsys.readouterr().out


def test_scaling(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "WORK", tmp_path)
    for config, n, totals in (("c-bind", 1, (80, 81, 79)), ("c-bind", 8, (20, 20, 20)), ("smdev-bind", 1, (100, 90, 95)),
                              ("smdev-bind", 8, (25, 24, 26)), ("smdev-bind-jdk25", 8, (30, 30, 30))):
        for rep, total in enumerate(totals, 1):
            make(tmp_path, config, rep, total, n=n, program=config)
    assert B.main(["scaling", "--campaign", "t"]) == 0
    out = capsys.readouterr().out
    assert "| c-bind | 1 | 3 | 80.00 [79.00, 81.00] | 1.00 | 1.00 | - |" in out
    assert "| c-bind | 8 | 3 | 20.00 [20.00, 20.00] | 4.00 | 0.50 | - |" in out
    assert "| smdev-bind | 8 | 3 | 25.00 [24.00, 26.00] | 3.80 | 0.47 | 1.25 |" in out
    assert "| smdev-bind-jdk25 | 8 | 3 | 30.00 [30.00, 30.00] | - | - | 1.50 |" in out  # no run with np 1
