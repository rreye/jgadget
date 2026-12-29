#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs jgadget on MPJ Express, for bench.py: what bin/jgadget does with FastMPJ.

    mpjexpress.py multicore|niodev NP CLASSES [--cores LIST...] -- ARGS...

Needs MPJ_HOME and JAVA_HOME; the options of the JVM of the ranks are those of JGADGET_JVM_OPTS. It must be a run to the end.

- multicore: each rank is a thread of one JVM. niodev: each rank is a JVM, and they communicate through sockets.
- --cores: the CPUs of each rank, such as 0,1 2,3. MPJ Express cannot bind the ranks. With multicore this program binds the
  threads of the ranks as soon as they appear; with niodev each JVM is started by taskset.
  So that the JVM sizes its GC and its compiler for the same CPUs as with FastMPJ, which binds it when it has already started,
  niodev gets -XX:ActiveProcessorCount.
- MPJ Express ends with status 0 even if the program fails. So the status here is 1 unless every rank has left its restart
  file in output/ and there is a whole snapshot after them, which is the last thing that jgadget writes.
- The daemon that starts the processes of niodev takes orders from the network, without a password. It runs in a network
  namespace that only has the loopback interface, for the time of the run.
"""
import argparse
import contextlib
import os
import signal
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import bench

MAIN = "es.udc.gac.jgadget.app.Main"
DAEMON_PORT = 40055  # that of conf/mpjexpress.conf
# The java that the daemon finds: the rank is the sixth argument after the class Wrapper
JAVA = """#!/bin/sh
n=0 rank=
for a do
    [ $n -gt 0 ] && n=$((n + 1))
    [ $n -eq 7 ] && rank=$a
    [ "$a" = runtime.daemon.Wrapper ] && n=1
done
exec taskset -c "$(echo "$MPJX_CORES" | cut -d ' ' -f $((rank + 1)))" "$JAVA_HOME/bin/java" "$@"
"""


def write_java(directory):
    directory.mkdir(parents=True, exist_ok=True)
    java = directory / "java"
    java.write_text(JAVA)
    java.chmod(0o755)
    return java


def bind_threads(pid, cores, stop):
    """Binds the threads called 0, 1... below `pid` to cores[0], cores[1]...; returns when all are bound."""
    left = {str(r): bench.parse_cpus(c) for r, c in enumerate(cores)}
    while left and not stop.wait(0.01):
        for p in bench.descendants(pid):
            try:
                for task in Path(f"/proc/{p}/task").iterdir():
                    name = (task / "comm").read_text().strip()
                    if name in left:
                        os.sched_setaffinity(int(task.name), left[name])
                        del left[name]
            except OSError:
                continue  # it has just ended


def listening(port):
    """Whether a TCP port of this network namespace is open, without connecting to it."""
    for name in ("tcp", "tcp6"):
        for line in Path(f"/proc/net/{name}").read_text().splitlines()[1:]:
            f = line.split()
            if f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                return True
    return False


def start_daemon(home, env, cores):
    path = env["PATH"]
    if cores:
        path = f"{write_java(Path('mpjx-bin').resolve()).parent}:{path}"
    log = open("daemon.log", "w")
    daemon = subprocess.Popen([f"{env['JAVA_HOME']}/bin/java", f"-Duser.home={Path.cwd()}", "-cp", f"{home}/lib/daemon.jar",
                               "runtime.daemon.MPJDaemon", str(DAEMON_PORT)],
                              env={**env, "PATH": path, "MPJX_CORES": " ".join(cores)}, stdout=log, stderr=subprocess.STDOUT)
    end = time.monotonic() + 20
    while not listening(DAEMON_PORT):
        if daemon.poll() is not None or time.monotonic() > end:
            daemon.kill()
            raise RuntimeError(f"the daemon of MPJ Express does not start: see {Path('daemon.log').resolve()}")
        time.sleep(0.02)
    return daemon


def stop_daemon(daemon):
    """Ends the daemon and the ranks that it has started: without it they would stay for ever."""
    ranks = bench.descendants(daemon.pid)[1:]
    daemon.terminate()
    daemon.wait()
    for p in ranks:
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, signal.SIGKILL)


def unfinished(np_, output=Path("output")):
    """What a run to the end should have left and is not there; None if all is right."""
    restart = [output / f"restart.{r}" for r in range(np_)]
    if lost := [r for r, f in enumerate(restart) if not f.exists()]:
        return f"ranks that did not reach the end: {lost}"
    snapshots = [f.stat() for f in sorted(output.glob("snapshot_*"))]
    if len(snapshots) < 2 or snapshots[-1].st_size != snapshots[0].st_size \
            or snapshots[-1].st_mtime_ns < max(f.stat().st_mtime_ns for f in restart):
        return "the final snapshot is not whole"
    return None


def isolate():
    """Starts this program again, as the same user, in a network namespace with only the loopback interface."""
    inner = ["unshare", "--user", f"--map-user={os.getuid()}", f"--map-group={os.getgid()}", sys.executable, *sys.argv]
    os.execvpe("unshare", ["unshare", "--map-root-user", "--net", "sh", "-c", f"ip link set lo up && exec {shlex.join(inner)}"],
               {**os.environ, "MPJX_ISOLATED": "1"})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("device", choices=("multicore", "niodev"))
    p.add_argument("np", type=int)
    p.add_argument("classes")
    p.add_argument("--cores", nargs="+", default=[])
    p.add_argument("args", nargs="+")
    a = p.parse_args()
    if a.cores and len(a.cores) != a.np:
        p.error(f"--cores needs {a.np} lists of CPUs")
    if missing := [v for v in ("MPJ_HOME", "JAVA_HOME") if not os.environ.get(v)]:
        p.error(f"{' and '.join(missing)} not set")
    if a.device == "niodev" and "MPJX_ISOLATED" not in os.environ:
        isolate()
    home = os.environ["MPJ_HOME"]
    env = {**os.environ, "PATH": f"{os.environ['JAVA_HOME']}/bin:{os.environ['PATH']}"}
    daemon, stop = None, threading.Event()
    try:
        if a.device == "niodev":
            Path("machines").write_text("localhost\n")
            daemon = start_daemon(home, env, a.cores)
        jvm = env.get("JGADGET_JVM_OPTS", "").split()
        if a.device == "niodev" and a.cores:
            jvm.append(f"-XX:ActiveProcessorCount={len(os.sched_getaffinity(0))}")
        run = subprocess.Popen([f"{home}/bin/mpjrun.sh", "-np", str(a.np), "-dev", a.device, *jvm, "-cp", a.classes, MAIN, *a.args],
                               env=env)
        if a.device == "multicore" and a.cores:
            threading.Thread(target=bind_threads, args=(run.pid, a.cores, stop), daemon=True).start()
        code = run.wait()
    except RuntimeError as e:
        print(f"mpjexpress.py: {e}", file=sys.stderr)
        return 1
    finally:
        stop.set()
        if daemon:
            stop_daemon(daemon)
    if code == 0 and (problem := unfinished(a.np)):
        print(f"mpjexpress.py: {problem}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
