# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for tools/bench/mpjexpress.py with an mpjrun.sh and a java that only imitate the real ones."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mpjexpress as M  # noqa: E402

two_cpus = pytest.mark.skipif(not {0, 1} <= os.sched_getaffinity(0), reason="needs the CPUs 0 and 1")


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)
    return path


def launch(tmp_path, body, *args, jvm="-Xmx1g -XX:+UseG1GC"):
    script(tmp_path / "mpj" / "bin" / "mpjrun.sh", body)
    env = dict(os.environ, MPJ_HOME=str(tmp_path / "mpj"), JAVA_HOME=str(tmp_path / "jdk"), JGADGET_JVM_OPTS=jvm)
    return subprocess.run([sys.executable, M.__file__, *args], cwd=tmp_path, env=env, capture_output=True, text=True)


START = "mkdir -p output; echo particles > output/snapshot_000; touch output/restart.0 output/restart.1\n"
END = START + "echo particles > output/snapshot_001\n"


def test_multicore_command(tmp_path):
    p = launch(tmp_path, 'echo "$@"; echo $PATH\n' + END, "multicore", "2", "/classes", "--", "x.param", "--config", "Config.sh")
    line, path = p.stdout.splitlines()
    assert p.returncode == 0
    assert line == f"-np 2 -dev multicore -Xmx1g -XX:+UseG1GC -cp /classes {M.MAIN} x.param --config Config.sh"
    assert path.startswith(f"{tmp_path}/jdk/bin:")


@pytest.mark.parametrize("body, code", [
    (END, 0),
    (END + "rm output/restart.1\n", 1),  # rank 1 did not reach the end; MPJ Express says 0
    ("exit 0\n", 1),
    (START, 1),  # without the final snapshot
    (START + "echo part > output/snapshot_001\n", 1),  # cut
    (END + "sleep 0.05; touch output/restart.0\n", 1),  # stopped by time after a snapshot
    (END + "exit 3\n", 3)])
def test_a_run_that_does_not_reach_the_end_fails(tmp_path, body, code):
    p = launch(tmp_path, body, "multicore", "2", "/classes", "--", "x.param")
    assert p.returncode == code
    assert ("did not reach the end" in p.stderr or "final snapshot" in p.stderr) is (code == 1)


RANKS = """
import os, threading, time
def rank(name):
    with open(f"/proc/self/task/{threading.get_native_id()}/comm", "w") as f:
        f.write(name)
    time.sleep(1)
    cpus[name] = os.sched_getaffinity(0)
cpus = {}
threads = [threading.Thread(target=rank, args=(name,)) for name in ("0", "1", "other")]
for t in threads: t.start()
for t in threads: t.join()
print(cpus["0"], cpus["1"], cpus["other"] == os.sched_getaffinity(os.getpid()) and len(cpus["other"]) > 1)
"""


@two_cpus
def test_the_threads_of_the_ranks_are_bound(tmp_path):
    (tmp_path / "ranks.py").write_text(RANKS)
    p = launch(tmp_path, f"{sys.executable} ranks.py\n" + END, "multicore", "2", "/classes", "--cores", "1", "0", "--", "x.param")
    assert (p.returncode, p.stdout) == (0, "{1} {0} True\n"), p.stderr


DAEMON = """
import socket, subprocess, time
s = socket.create_server(("127.0.0.1", 40055))
with open("rank.pid", "w") as f:
    f.write(str(subprocess.Popen(["sleep", "60"]).pid))
time.sleep(60)
"""


@pytest.mark.parametrize("starts", [True, False])
def test_the_daemon_of_niodev(tmp_path, monkeypatch, starts):
    monkeypatch.setenv("MPJX_ISOLATED", "1")
    (tmp_path / "daemon.py").write_text(DAEMON)
    script(tmp_path / "jdk" / "bin" / "java", f"exec {sys.executable} daemon.py\n" if starts else "exit 1\n")
    body = 'while [ ! -s rank.pid ]; do sleep 0.05; done; echo "$@"\n' + END
    p = launch(tmp_path, body, "niodev", "2", "/classes", *(["--cores", "0", "1"] if starts else []), "--", "x.param")
    if not starts:
        assert p.returncode == 1 and "the daemon of MPJ Express does not start" in p.stderr and "Traceback" not in p.stderr
        return
    assert p.returncode == 0 and f"-XX:ActiveProcessorCount={len(os.sched_getaffinity(0))} -cp" in p.stdout
    assert not Path(f"/proc/{(tmp_path / 'rank.pid').read_text()}").exists()  # a rank that was left is ended with the daemon


@two_cpus
def test_each_process_of_niodev_starts_bound(tmp_path):
    # arguments of a rank: ports, number of processes, device, host and port of the starter, rank, class
    script(tmp_path / "jdk" / "bin" / "java", 'taskset -cp $$ | sed "s/.*: //"; echo "$@"\n')
    java = M.write_java(tmp_path / "bin")
    env = dict(os.environ, JAVA_HOME=str(tmp_path / "jdk"), MPJX_CORES="0 1")
    for rank in (0, 1):
        args = ["-Xmx1g", "-cp", "a:b", "runtime.daemon.Wrapper", "p|o|r|t", "2", "niodev", "host", "40002", str(rank), "Main", "7"]
        out = subprocess.run([java, *args], env=env, capture_output=True, text=True, check=True).stdout.splitlines()
        assert out == [str(rank), " ".join(args)]


def test_the_cores_must_be_one_for_each_rank(tmp_path):
    p = launch(tmp_path, END, "multicore", "2", "/classes", "--cores", "0", "--", "x.param")
    assert p.returncode == 2 and "--cores" in p.stderr


def test_it_needs_mpj_home(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "MPJ_HOME"} | {"JAVA_HOME": "/j"}
    p = subprocess.run([sys.executable, M.__file__, "multicore", "1", "/c", "--", "x"], env=env, capture_output=True, text=True)
    assert p.returncode == 2 and "MPJ_HOME" in p.stderr
